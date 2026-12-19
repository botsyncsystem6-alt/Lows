"""
Overlay OpenGL do VER PLAYERS (esqueleto/caixa desenhado pela placa de vídeo)
com CONTROLE DE V-SYNC e da apresentação dos quadros.

Roda num PROCESSO SEPARADO (GLFW só pode ter um dono por processo: o overlay de outras
funções chama glfw.terminate() ao desligar e derrubaria esta janela). Pai e filho
conversam por memória compartilhada (nada de rede, nada de arquivo).

Controle de apresentação:
  VSYNC       swap_interval(1): 1 quadro por atualização do monitor (sem rasgo de imagem)
  VSYNC_2     swap_interval(2): metade da taxa do monitor (GPU mais folgada)
  ADAPTATIVO  swap_interval(-1): sincroniza, mas se atrasar apresenta na hora (sem travada
              pela metade); se o driver não suportar, vira VSYNC
  OFF         sem sincronização, com limite de quadros/s (LIMITE_FPS_OFF)
Além disso:
  - a taxa-alvo vem da taxa de atualização REAL do monitor (60, 144...), e se o driver
    ignorar o V-Sync (acontece com janela transparente no DWM) o próprio overlay segura o ritmo;
  - glFinish() depois de cada apresentação (FINALIZAR_QUADRO): a CPU não corre na frente da GPU,
    então não se acumulam quadros na fila (menos atraso entre a detecção e o desenho);
  - sem jogador na tela a janela não é redesenhada: a GPU descansa.

Desenha na cor exata COR_RGB (sem antialias) pra o detector apagar o desenho do quadro
antes de analisar (mesma cor do overlay do tkinter).
"""
import ctypes
import multiprocessing as mp
import threading
import time

import numpy as np

COR_RGB = (0, 255, 85)
KP_MIN = 0.25
OSSOS = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12),
         (11, 13), (13, 15), (12, 14), (14, 16), (0, 1), (0, 2), (1, 3), (2, 4)]

LIMITE_FPS_OFF = 240
FINALIZAR_QUADRO = True
ESPESSURA = 3.0
HZ_ALIMENTACAO = 240            # quantas vezes por segundo o pai manda a posição (já projetada pro agora) ao desenho

# (nome, swap_interval, texto)
MODOS_VSYNC = [("VSYNC", 1, "V-Sync ligado (1x do monitor)"),
               ("VSYNC_2", 2, "V-Sync 1/2 (metade do monitor)"),
               ("ADAPTATIVO", -1, "V-Sync adaptativo"),
               ("OFF", 0, f"V-Sync desligado (limite {LIMITE_FPS_OFF}/s)")]

# ---- memória compartilhada ----
MAXP = 12
BLOCO = 4 + 51                  # caixa(4) + 17 pontos x (x, y, confiança)
CAB = 8                         # 0 seq · 1 relógio do pai · 2 estilo · 3 modo vsync · 4 ligado · 5 nº pessoas · 6 limite fps · 7 glFinish
N_DADOS = CAB + MAXP * BLOCO
ESTILOS = {"esqueleto": 0, "caixa": 1}


def codigo_vsync(nome):
    for n, cod, _ in MODOS_VSYNC:
        if n == nome:
            return cod
    return 1


def escrever(dados, pessoas, estilo, modo_cod, agora=None, limite=LIMITE_FPS_OFF, finalizar=FINALIZAR_QUADRO):
    """Pai: grava o estado (com 'seqlock': o filho nunca lê uma mistura de dois quadros)."""
    dados[0] += 1                                   # ímpar = escrevendo
    dados[1] = time.time() if agora is None else agora
    dados[2], dados[3] = ESTILOS.get(estilo, 0), modo_cod
    dados[4], dados[6], dados[7] = 1, limite, 1 if finalizar else 0
    n = min(len(pessoas), MAXP)
    dados[5] = n
    for i in range(n):
        caixa, kps = pessoas[i]
        o = CAB + i * BLOCO
        dados[o:o + 4] = caixa
        if kps is None:
            dados[o + 4:o + BLOCO] = 0.0
        else:
            dados[o + 4:o + BLOCO] = np.asarray(kps, np.float64).reshape(-1)
    dados[0] += 1                                   # par = pronto


def ler(dados, tentativas=4):
    """Filho: cópia consistente do estado (ou None se o pai estava no meio da escrita)."""
    for _ in range(tentativas):
        s1 = dados[0]
        if int(s1) % 2:
            continue
        c = np.array(dados, copy=True)
        if dados[0] == s1:
            return c
    return None


def pessoas_de(c):
    n = int(c[5])
    return [(c[CAB + i * BLOCO:CAB + i * BLOCO + 4], c[CAB + i * BLOCO + 4:CAB + (i + 1) * BLOCO].reshape(17, 3))
            for i in range(n)]


def intervalo_alvo(modo_cod, hz_monitor, limite_off):
    """Tempo (s) entre quadros que o overlay deve manter."""
    hz = hz_monitor if hz_monitor and hz_monitor > 1 else 60
    if modo_cod == 0:
        return 1.0 / max(1.0, limite_off)
    return abs(modo_cod if modo_cod > 0 else 1) / float(hz)


# =====================================================================
#  FILHO: janela OpenGL
# =====================================================================
def executar(buf, status, texto, fluxo=None):
    """Ponto de entrada do processo do overlay (precisa ser função de módulo, por causa do 'spawn')."""
    def _texto(t):
        texto.value = t.encode("utf-8", "ignore")[:290]
    try:
        ctypes.windll.user32.SetProcessDPIAware()
        ctypes.windll.winmm.timeBeginPeriod(1)             # sleep de 1 ms (sem isso o Windows arredonda pra ~15 ms)
    except Exception:  # noqa: BLE001
        pass
    dados = np.frombuffer(buf, dtype=np.float64)
    try:
        import glfw
        from OpenGL import GL as gl
    except Exception as e:  # noqa: BLE001
        status[0] = -1
        _texto(f"|sem glfw/PyOpenGL: {e}")
        return
    janela = None
    try:
        if not glfw.init():
            raise RuntimeError("glfw.init falhou")
        modo_video = glfw.get_video_mode(glfw.get_primary_monitor())
        sw, sh = modo_video.size.width, modo_video.size.height
        hz_monitor = int(modo_video.refresh_rate or 60)

        glfw.window_hint(glfw.DECORATED, False)
        glfw.window_hint(glfw.RESIZABLE, False)
        glfw.window_hint(glfw.FLOATING, True)
        glfw.window_hint(glfw.TRANSPARENT_FRAMEBUFFER, True)
        glfw.window_hint(glfw.FOCUSED, False)
        glfw.window_hint(glfw.FOCUS_ON_SHOW, False)
        glfw.window_hint(glfw.SAMPLES, 0)                  # sem antialias: cor exata
        passthrough = hasattr(glfw, "MOUSE_PASSTHROUGH")
        if passthrough:
            glfw.window_hint(glfw.MOUSE_PASSTHROUGH, True)
        janela = glfw.create_window(sw, sh + 1, "RPAuto Players", None, None)   # +1: tela cheia exata perde a transparência
        if not janela:
            raise RuntimeError("não deu pra criar a janela OpenGL")
        glfw.set_window_pos(janela, 0, 0)
        glfw.make_context_current(janela)
        if not passthrough:
            try:
                u = ctypes.windll.user32
                hwnd = glfw.get_win32_window(janela)
                est = u.GetWindowLongW(hwnd, -20)
                u.SetWindowLongW(hwnd, -20, est | 0x80000 | 0x20 | 0x80 | 0x8000000)
                u.SetLayeredWindowAttributes(hwnd, 0, 255, 2)
            except Exception:  # noqa: BLE001
                pass
        try:
            placa = gl.glGetString(gl.GL_RENDERER).decode(errors="ignore")
        except Exception:  # noqa: BLE001
            placa = ""
        _texto(f"{placa}|")
        status[0], status[2] = 1, hz_monitor

        gl.glDisable(gl.GL_BLEND)
        gl.glDisable(gl.GL_LINE_SMOOTH)
        gl.glDisable(gl.GL_POINT_SMOOTH)
        cor = [c / 255.0 for c in COR_RGB]

        modo_atual, alvo = None, 1.0 / 60
        desenhado, fps = False, 0.0
        aplicado = -1   # stream mode já aplicado nesta janela (fluxo[0]: 1 = invisível na captura)
        while True:
            t0 = time.perf_counter()
            c = ler(dados)
            if c is None:                                   # pai escrevendo: tenta no próximo quadro
                time.sleep(0.001)
                continue
            if not c[4] or time.time() - c[1] > 2.0 or glfw.window_should_close(janela):
                break                                       # desligado, ou o app principal sumiu
            glfw.poll_events()
            if fluxo is not None and int(fluxo[0]) != aplicado:
                import streammode
                aplicado = int(fluxo[0])
                streammode.aplicar(glfw.get_win32_window(janela), bool(aplicado))
            modo = int(c[3])
            if modo != modo_atual:
                if modo == -1:
                    glfw.swap_interval(1)                   # base segura...
                    glfw.swap_interval(-1)                  # ...e tenta o adaptativo por cima
                else:
                    glfw.swap_interval(modo)
                modo_atual = modo
                alvo = intervalo_alvo(modo, hz_monitor, c[6])
                status[3] = alvo
            pessoas = pessoas_de(c)
            if not pessoas and not desenhado:               # nada na tela e nada pra apagar: GPU descansa
                time.sleep(1.0 / 30)
                continue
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
            _desenhar(gl, pessoas, int(c[2]), sw, sh)
            desenhado = bool(pessoas)
            glfw.swap_buffers(janela)
            if c[7]:
                gl.glFinish()                               # não deixa quadros acumulando na fila da GPU
            gasto = time.perf_counter() - t0
            if gasto < 0.7 * alvo:                          # V-Sync ignorado pelo driver / modo OFF: segura o ritmo
                time.sleep(alvo - gasto)
            dt = time.perf_counter() - t0
            fps = 0.9 * fps + 0.1 * (1.0 / max(dt, 1e-4))
            status[1] = fps
    except Exception as e:  # noqa: BLE001
        status[0] = -1
        _texto(f"|{e}")
    finally:
        try:
            if janela:
                glfw.destroy_window(janela)
            # sem glfw.terminate(): o processo inteiro acaba logo em seguida
        except Exception:  # noqa: BLE001
            pass


def _desenhar(gl, pessoas, estilo, sw, sh):
    import math
    for caixa, kps in pessoas:
        x1, y1, x2, y2 = caixa[0] * sw, caixa[1] * sh, caixa[2] * sw, caixa[3] * sh
        if estilo == 0 and kps[:, 2].max() > 0:
            ok = kps[:, 2] >= KP_MIN
            gl.glBegin(gl.GL_LINES)
            for p, q in OSSOS:
                if ok[p] and ok[q]:
                    gl.glVertex2f(kps[p, 0] * sw, kps[p, 1] * sh)
                    gl.glVertex2f(kps[q, 0] * sw, kps[q, 1] * sh)
            gl.glEnd()
            gl.glPointSize(7.0)
            gl.glBegin(gl.GL_POINTS)
            for i in range(17):
                if ok[i]:
                    gl.glVertex2f(kps[i, 0] * sw, kps[i, 1] * sh)
            gl.glEnd()
            if ok[0]:                                       # cabeça
                r = max(6.0, (y2 - y1) * 0.07)
                cx, cy = kps[0, 0] * sw, kps[0, 1] * sh
                gl.glBegin(gl.GL_LINE_LOOP)
                for i in range(28):
                    a = 2.0 * math.pi * i / 28
                    gl.glVertex2f(cx + r * math.cos(a), cy + r * math.sin(a))
                gl.glEnd()
        else:
            gl.glBegin(gl.GL_LINE_LOOP)
            for x, y in ((x1, y1), (x2, y1), (x2, y2), (x1, y2)):
                gl.glVertex2f(x, y)
            gl.glEnd()


# =====================================================================
#  PAI: sobe o processo e alimenta com as posições
# =====================================================================
class OverlayPlayers:
    def __init__(self, fonte, pegar_estilo, vsync="VSYNC"):
        self.fonte = fonte                  # precisa ter .pessoas() -> [(caixa, kps)]
        self.pegar_estilo = pegar_estilo
        self._vsync = codigo_vsync(vsync)
        self._parar = threading.Event()
        self._proc = None
        self._buf = self._st = self._txt = None
        self._fluxo = None
        self._stream = 0

    # --- estado visível pra interface ---
    @property
    def ok(self):
        if self._st is None:
            return None
        v = self._st[0]
        if v == 0 and self._proc is not None and not self._proc.is_alive():
            return False
        return None if v == 0 else v > 0

    @property
    def placa(self):
        return (self._txt.value.decode("utf-8", "ignore").split("|")[0]) if self._txt is not None else ""

    @property
    def erro(self):
        if self._txt is None:
            return None
        p = self._txt.value.decode("utf-8", "ignore").split("|")
        if len(p) > 1 and p[1]:
            return p[1]
        if self.ok is False:
            return "o processo do overlay terminou"
        return None

    @property
    def fps(self):
        return float(self._st[1]) if self._st is not None else 0.0

    @property
    def hz_monitor(self):
        return int(self._st[2]) if self._st is not None else 0

    def definir_vsync(self, nome):
        self._vsync = codigo_vsync(nome)

    def definir_stream(self, ligado):
        """STREAM MODE: a janela do overlay some de live/gravação (continua visível pra você)."""
        self._stream = int(bool(ligado))
        if self._fluxo is not None:
            self._fluxo[0] = float(self._stream)

    # --- ciclo de vida ---
    def iniciar(self):
        ctx = mp.get_context("spawn")
        self._buf = ctx.Array("d", N_DADOS, lock=False)
        self._st = ctx.Array("d", 4, lock=False)
        self._txt = ctx.Array(ctypes.c_char, 300, lock=False)
        self._fluxo = ctx.Array("d", 1, lock=False)
        self._fluxo[0] = float(self._stream)
        self._parar.clear()
        escrever(np.frombuffer(self._buf, dtype=np.float64), [], "esqueleto", self._vsync)
        self._proc = ctx.Process(target=executar, args=(self._buf, self._st, self._txt, self._fluxo), daemon=True)
        self._proc.start()
        self._feeder = threading.Thread(target=self._alimentar, daemon=True)
        self._feeder.start()

    def _alimentar(self):
        dados = np.frombuffer(self._buf, dtype=np.float64)
        passo = 1.0 / HZ_ALIMENTACAO
        try:
            ctypes.windll.winmm.timeBeginPeriod(1)
            k = ctypes.windll.kernel32
            k.GetCurrentThread.restype = ctypes.c_void_p
            k.SetThreadPriority.argtypes = [ctypes.c_void_p, ctypes.c_int]
            k.SetThreadPriority(k.GetCurrentThread(), 1)   # ABOVE_NORMAL
        except Exception:  # noqa: BLE001
            pass
        while not self._parar.is_set():
            t0 = time.perf_counter()
            try:
                escrever(dados, self.fonte.pessoas(), self.pegar_estilo(), self._vsync)
            except Exception:  # noqa: BLE001
                pass
            resto = passo - (time.perf_counter() - t0)
            if resto > 0:
                time.sleep(resto)

    def parar(self):
        self._parar.set()
        if getattr(self, "_feeder", None) is not None:
            self._feeder.join(timeout=0.5)                          # termina de escrever antes de desligar
        if self._buf is not None:
            np.frombuffer(self._buf, dtype=np.float64)[4] = 0     # filho fecha sozinho
        if self._proc is not None:
            self._proc.join(timeout=1.5)
            if self._proc.is_alive():
                self._proc.terminate()
