"""
Overlay renderizado pela PLACA DE VÍDEO (OpenGL via GLFW).

Cria uma janela transparente, sem borda, sempre no topo e que deixa o clique
passar, do tamanho da tela. Nela a GPU desenha:
  - o círculo do PUXE TESTE (fixo no centro, raio ajustável);
  - a box do alvo travado, com uma cruz no ponto de mira.

A cor é a mesma do overlay do app (verde exato, sem antialias), então o detector
de jogadores apaga o desenho do quadro antes de analisar, como já faz com o resto.

Se glfw/PyOpenGL não existirem ou a GPU não suportar, `ok` fica False e o app
desenha o círculo pelo tkinter (CPU) no lugar.
"""
import ctypes
import math
import threading
import time

import jogadores
import puxe as _puxe

FPS_MAX = 60            # teto do overlay (monitor de 144 Hz não precisa redesenhar 144x)
SEGMENTOS = 128
ESPESSURA = 3.0


import streammode as _sm


class OverlayGPU:
    def __init__(self, puxe):
        self.puxe = puxe
        self.ok = None          # None = iniciando, True = rodando na GPU, False = falhou
        self.erro = None
        self.placa = ""
        self._parar = threading.Event()
        self._thread = None

    def iniciar(self):
        self._parar.clear()
        self._thread = threading.Thread(target=self._rodar, daemon=True)
        self._thread.start()

    def parar(self):
        self._parar.set()
        if self._thread:
            self._thread.join(timeout=1.0)

    # ------------------------------------------------------------------
    def _rodar(self):
        try:
            import glfw
            from OpenGL import GL as gl
        except Exception as e:  # noqa: BLE001
            self.erro, self.ok = f"sem glfw/PyOpenGL: {e}", False
            return
        janela = None
        iniciou = False
        try:
            if not glfw.init():
                raise RuntimeError("glfw.init falhou")
            iniciou = True
            modo = glfw.get_video_mode(glfw.get_primary_monitor())
            sw, sh = modo.size.width, modo.size.height

            glfw.window_hint(glfw.DECORATED, False)
            glfw.window_hint(glfw.RESIZABLE, False)
            glfw.window_hint(glfw.FLOATING, True)
            glfw.window_hint(glfw.TRANSPARENT_FRAMEBUFFER, True)
            glfw.window_hint(glfw.FOCUSED, False)
            glfw.window_hint(glfw.FOCUS_ON_SHOW, False)
            glfw.window_hint(glfw.SAMPLES, 0)       # sem antialias: cor exata
            passthrough = hasattr(glfw, "MOUSE_PASSTHROUGH")
            if passthrough:
                glfw.window_hint(glfw.MOUSE_PASSTHROUGH, True)

            # +1 de altura: janela do tamanho exato da tela vira "tela cheia" e perde a transparência
            janela = glfw.create_window(sw, sh + 1, "RPAuto GPU", None, None)
            if not janela:
                raise RuntimeError("não deu pra criar a janela OpenGL")
            glfw.set_window_pos(janela, 0, 0)
            glfw.make_context_current(janela)
            glfw.swap_interval(1)                   # sincroniza com o monitor
            if not passthrough:
                self._atravessar_cliques(glfw.get_win32_window(janela))
            try:
                self.placa = gl.glGetString(gl.GL_RENDERER).decode(errors="ignore")
            except Exception:  # noqa: BLE001
                self.placa = ""
            self.ok = True

            cor = [c / 255.0 for c in jogadores.COR_OVERLAY_RGB]
            ultima_chave, ultimo_desenho = None, 0.0
            aplicado = None   # stream mode já aplicado nesta janela
            while not self._parar.is_set() and not glfw.window_should_close(janela):
                t0 = time.monotonic()
                glfw.poll_events()
                if _sm.ATIVO != aplicado:   # STREAM MODE: janela some da captura
                    aplicado = _sm.ATIVO
                    _sm.aplicar(glfw.get_win32_window(janela), aplicado)
                # círculo parado e sem alvo novo = nada pra redesenhar: a GPU descansa
                p = self.puxe
                a = p.alvo_recente() if p.ativo else None
                chave = (p.ativo, round(p.raio), None if a is None else tuple(int(v) // 3 for v in a))
                if chave == ultima_chave and t0 - ultimo_desenho < 1.0:
                    time.sleep(1.0 / FPS_MAX)
                    continue
                ultima_chave, ultimo_desenho = chave, t0
                fw, fh = glfw.get_framebuffer_size(janela)
                gl.glViewport(0, 0, fw, fh)
                gl.glClearColor(0.0, 0.0, 0.0, 0.0)
                gl.glClear(gl.GL_COLOR_BUFFER_BIT)
                gl.glMatrixMode(gl.GL_PROJECTION)
                gl.glLoadIdentity()
                gl.glOrtho(0, fw, fh, 0, -1, 1)
                gl.glMatrixMode(gl.GL_MODELVIEW)
                gl.glLoadIdentity()
                gl.glColor4f(cor[0], cor[1], cor[2], 1.0)
                gl.glLineWidth(ESPESSURA)

                if p.ativo:
                    cx, cy = sw / 2.0 + _puxe.OFFSET_X, sh / 2.0 + _puxe.OFFSET_Y
                    self._circulo(gl, cx, cy, p.raio)
                    if a is not None:
                        x1, y1, x2, y2, ax, ay = a
                        gl.glBegin(gl.GL_LINE_LOOP)
                        for x, y in ((x1, y1), (x2, y1), (x2, y2), (x1, y2)):
                            gl.glVertex2f(x, y)
                        gl.glEnd()
                        self._circulo(gl, ax, ay, 8)
                glfw.swap_buffers(janela)
                resto = 1.0 / FPS_MAX - (time.monotonic() - t0)
                if resto > 0:
                    time.sleep(resto)
        except Exception as e:  # noqa: BLE001
            self.erro, self.ok = str(e), False
        finally:
            try:
                if janela:
                    glfw.destroy_window(janela)
                if iniciou:
                    glfw.terminate()
            except Exception:  # noqa: BLE001
                pass

    @staticmethod
    def _circulo(gl, cx, cy, r):
        gl.glBegin(gl.GL_LINE_LOOP)
        for i in range(SEGMENTOS):
            a = 2.0 * math.pi * i / SEGMENTOS
            gl.glVertex2f(cx + r * math.cos(a), cy + r * math.sin(a))
        gl.glEnd()

    @staticmethod
    def _atravessar_cliques(hwnd):
        """Reserva pra versões antigas do glfw sem MOUSE_PASSTHROUGH."""
        try:
            u = ctypes.windll.user32
            est = u.GetWindowLongW(hwnd, -20)
            # LAYERED | TRANSPARENT | TOOLWINDOW | NOACTIVATE
            u.SetWindowLongW(hwnd, -20, est | 0x80000 | 0x20 | 0x80 | 0x8000000)
            u.SetLayeredWindowAttributes(hwnd, 0, 255, 2)
        except Exception:  # noqa: BLE001
            pass

