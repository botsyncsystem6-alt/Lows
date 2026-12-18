"""
RP Auto — versão local: sem servidor, sem chave de API, sem token.

Corre sem parar (W + Shift), pula a cada 3 s e desvia de parede olhando o
movimento da tela localmente (veja core.py). Tudo roda na sua máquina.

Atalho: F8 liga/desliga (funciona mesmo com o jogo em foco).
"""
import contextlib
import ctypes
import threading
import time
import tkinter as tk

import pydirectinput as pdi

import captura
import core
import gpu_overlay
import jogadores
import puxe

try:  # coordenadas reais da tela (overlay alinhado com a captura)
    ctypes.windll.user32.SetProcessDPIAware()
except Exception:  # noqa: BLE001
    pass

pdi.PAUSE = 0
pdi.FAILSAFE = False

BG, PANEL, PURPLE, FG, KEY = "#0d0d0f", "#1a1a20", "#c800ff", "#e8e8e8", "#010101"
KEY_OVERLAY = "#010102"
COR_CAIXA = "#%02x%02x%02x" % jogadores.COR_OVERLAY_RGB   # verde (não confunde com o vermelho; o detector apaga essa cor do quadro)
W, H, R = 420, 690, 18
VK_F8 = 0x77
VK_F9, VK_PGUP, VK_PGDN = 0x78, 0x21, 0x22   # F9 liga/desliga o puxe · PgUp/PgDn aumenta/diminui o círculo
PASSO_TECLA_RAIO = 6
DET_HZ_PADRAO = 30   # detecções por segundo (menos = placa de vídeo mais folgada)
CONTAGEM = 3  # segundos pra você clicar no jogo antes de começar


def rrect(c, x1, y1, x2, y2, r, **kw):
    pts = [x1+r, y1, x2-r, y1, x2, y1, x2, y1+r, x2, y2-r, x2, y2,
           x2-r, y2, x1+r, y2, x1, y2, x1, y2-r, x1, y1+r, x1, y1]
    return c.create_polygon(pts, smooth=True, **kw)


def lbl(parent, text, size=10, bold=False, color=FG):
    return tk.Label(parent, text=text, bg=BG, fg=color, anchor="w",
                    font=("Segoe UI", size, "bold" if bold else "normal"))


class Automacao:
    """Um único loop (~30 Hz): captura -> mede movimento -> decide teclas."""

    def __init__(self, on_status):
        self.on_status = on_status
        self._parar = threading.Event()

    def iniciar(self):
        self._parar.clear()
        threading.Thread(target=self._loop, daemon=True).start()

    def parar(self):
        self._parar.set()

    def _loop(self):
        visao = core.Visao()
        piloto = core.Piloto(pdi.keyDown, pdi.keyUp)
        intervalo = 1.0 / core.LOOP_HZ
        modo = "GPU (OpenCL)" if visao.gpu else "CPU"
        ultimo_status = 0.0
        cont_verm = 0
        try:
            # contagem pra dar tempo de focar a janela do jogo
            for i in range(CONTAGEM, 0, -1):
                if self._parar.is_set():
                    return
                self.on_status(f"Clique no jogo... começando em {i}s")
                time.sleep(1)
            piloto.reiniciar()
            with contextlib.nullcontext():
                while not self._parar.is_set():
                    inicio = time.monotonic()
                    try:
                        bgra = captura.capturar()
                        mov = visao.movimento(bgra)
                    except Exception as e:  # noqa: BLE001
                        self.on_status(f"erro na captura: {e}")
                        time.sleep(0.2)
                        continue
                    prop = visao.proprio()   # tira o seu personagem (cabelo ruivo) da conta
                    verm, cx = visao.vermelho([prop] if prop else None)
                    # exige 2 quadros seguidos com vermelho (ignora piscadas de 1 quadro)
                    achou = verm >= core.FRACAO_VERMELHO
                    cont_verm = cont_verm + 1 if achou else 0
                    fase = piloto.passo(mov, (cx, verm) if cont_verm >= 2 else None)
                    if inicio - ultimo_status > 0.25:
                        ultimo_status = inicio
                        m = "-" if mov is None else f"{mov:.2f}"
                        self.on_status(
                            f"{fase.upper()}  |  movimento: {m}  (parado < {(core.LIMIAR_MINIMO if piloto.base is None else max(core.LIMIAR_MINIMO, piloto.base*core.FRACAO_PARADO)):.2f})\n"
                            f"vermelho: {verm*100:.2f}% (E quando >= {core.FRACAO_VERMELHO*100:.2f}%)"
                            f"{'  -> APERTANDO E' if cont_verm >= 2 else ''}\n"
                            f"processando em {modo} · captura {captura.nome()}")
                    resto = intervalo - (time.monotonic() - inicio)
                    if resto > 0:
                        time.sleep(resto)
        finally:
            piloto.soltar_tudo()  # nunca deixa tecla presa


class ServicoJogadores:
    """Função separada: captura a tela (GPU) e detecta jogadores o mais rápido que der.
    O desenho é feito pela interface a ~60 quadros/s com suavização e previsão de
    movimento (Rastreador), então não pisca nem "corta" entre uma detecção e outra."""

    def __init__(self, ao_detectar=None):
        self._parar = threading.Event()
        self.hz = DET_HZ_PADRAO
        self.ao_detectar = ao_detectar   # chamado a cada detecção nova: (deteccoes, largura_px, altura_px)
        self.rastreador = jogadores.Rastreador()
        self.modo = "carregando..."
        self.erro = None          # motivo de não estar funcionando (mostrado na tela)
        self.fps = 0.0

    def iniciar(self):
        self._parar.clear()
        threading.Thread(target=self._loop, daemon=True).start()

    def parar(self):
        self._parar.set()

    def pessoas(self):
        return self.rastreador.instantaneo()

    def _loop(self):
        try:
            det = jogadores.criar_detector()
        except Exception as e:  # noqa: BLE001
            self.erro = str(e)
            self.modo = "SEM MODELO"
            return
        self.modo = det.modo
        while not self._parar.is_set():
            inicio = time.monotonic()
            try:
                frame = captura.capturar()
                dets = det.detectar(frame)
                self.rastreador.atualizar(dets)
                self.erro = None
                if self.ao_detectar:
                    try:
                        self.ao_detectar(dets, frame.shape[1], frame.shape[0])
                    except Exception as e:  # noqa: BLE001
                        self.erro = f"falha no puxe: {e}"
                
            except Exception as e:  # noqa: BLE001
                self.erro = f"falha na detecção: {e}"
                self.rastreador.atualizar([])
                time.sleep(0.2)
            gasto = time.monotonic() - inicio
            self.fps = 0.8 * self.fps + 0.2 * (1.0 / max(gasto, 1e-3))
            time.sleep(max(0.0, 1.0 / max(1.0, self.hz) - gasto))
        self.rastreador.atualizar([])


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.overrideredirect(True)
        self.geometry(f"{W}x{H}+300+20")
        self.configure(bg=KEY)
        self.attributes("-transparentcolor", KEY)
        self.attributes("-topmost", True)
        self.c = tk.Canvas(self, width=W, height=H, bg=KEY, highlightthickness=0)
        self.c.pack()

        self.ativo = False
        self.auto = None
        self.jog = None
        self.jog_ativo = False
        self.puxe = puxe.Puxe()
        self.puxe_ativo = False
        self.det_hz = DET_HZ_PADRAO
        self.gpu_ov = None
        self.estilo = "esqueleto"   # ou "caixa"
        self._status = "Parado."
        self._f8_antes = False
        self._f9_antes = False

        self.frame = tk.Frame(self.c, bg=BG)
        self.build_conteudo(self.frame)
        self.win = self.c.create_window(14, 60, anchor="nw", window=self.frame,
                                        width=W-28, height=H-74)
        self.draw()
        self.c.tag_bind("drag", "<ButtonPress-1>", self.start)
        self.c.tag_bind("drag", "<B1-Motion>", self.move)
        self.c.tag_bind("close", "<Button-1>", lambda e: self.fechar())
        self.protocol("WM_DELETE_WINDOW", self.fechar)
        self.overlay = None
        self.after(100, self.tick)
        self.after(100, self._loop_overlay)

    # ---------- camada transparente com as caixas dos jogadores ----------
    def _criar_overlay(self):
        ov = tk.Toplevel(self)
        ov.overrideredirect(True)
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        ov.geometry(f"{sw}x{sh}+0+0")
        ov.configure(bg=KEY_OVERLAY)
        ov.attributes("-topmost", True)
        ov.attributes("-transparentcolor", KEY_OVERLAY)
        cv = tk.Canvas(ov, width=sw, height=sh, bg=KEY_OVERLAY, highlightthickness=0)
        cv.pack()
        ov.update_idletasks()
        try:  # clique passa direto pelo overlay (não atrapalha o jogo)
            u = ctypes.windll.user32
            hwnd = u.GetParent(ov.winfo_id()) or ov.winfo_id()
            estilo = u.GetWindowLongW(hwnd, -20)
            u.SetWindowLongW(hwnd, -20, estilo | 0x80000 | 0x20)  # LAYERED | TRANSPARENT
        except Exception:  # noqa: BLE001
            pass
        self.overlay, self.overlay_cv = ov, cv

    def _desenhar_caixas(self):
        # o círculo normalmente é da GPU (gpu_overlay); o tkinter só desenha se a GPU falhar
        circulo_tk = self.puxe_ativo and not (self.gpu_ov and self.gpu_ov.ok)
        caixas = bool(self.jog_ativo and self.jog)
        if not (caixas or circulo_tk):
            if self.overlay:
                self.overlay_cv.delete("cx")
            return
        if self.overlay is None:
            self._criar_overlay()
        cv = self.overlay_cv
        cv.delete("cx")
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        if circulo_tk:
            cx, cy, r = sw / 2 + puxe.OFFSET_X, sh / 2 + puxe.OFFSET_Y, self.puxe.raio
            cv.create_oval(cx - r, cy - r, cx + r, cy + r, outline=COR_CAIXA, width=3, tags="cx")
            al = self.puxe.alvo_recente()
            if al:
                cv.create_rectangle(al[0], al[1], al[2], al[3], outline=COR_CAIXA, width=3, tags="cx")
                cv.create_oval(al[4] - 8, al[5] - 8, al[4] + 8, al[5] + 8, outline=COR_CAIXA, width=3, tags="cx")
        if not caixas:
            return
        for caixa, kps in self.jog.pessoas():
            x1, y1, x2, y2 = caixa[0] * sw, caixa[1] * sh, caixa[2] * sw, caixa[3] * sh
            if self.estilo == "esqueleto" and kps is not None:
                ok = kps[:, 2] >= jogadores.KP_CONF_MIN
                for p, q in jogadores.OSSOS:
                    if ok[p] and ok[q]:
                        cv.create_line(kps[p, 0] * sw, kps[p, 1] * sh, kps[q, 0] * sw, kps[q, 1] * sh,
                                       fill=COR_CAIXA, width=3, capstyle="round", tags="cx")
                for i in range(17):
                    if ok[i]:
                        x, y = kps[i, 0] * sw, kps[i, 1] * sh
                        cv.create_oval(x - 3, y - 3, x + 3, y + 3, fill=COR_CAIXA, outline="", tags="cx")
                if ok[0]:  # cabeça
                    r = max(6, (y2 - y1) * 0.07)
                    x, y = kps[0, 0] * sw, kps[0, 1] * sh
                    cv.create_oval(x - r, y - r, x + r, y + r, outline=COR_CAIXA, width=3, tags="cx")
            else:
                cv.create_rectangle(x1, y1, x2, y2, outline=COR_CAIXA, width=2, tags="cx")
                cv.create_text(x1 + 2, max(10, y1 - 8), anchor="w", fill=COR_CAIXA,
                               text="JOGADOR", font=("Segoe UI", 9, "bold"), tags="cx")

    def _loop_overlay(self):
        self._desenhar_caixas()
        self.after(33, self._loop_overlay)   # ~30 quadros por segundo (a detecção também é ~30/s)

    def draw(self):
        c = self.c
        c.delete("chrome")
        rrect(c, 0, 0, W, H, R, fill=BG, outline=PURPLE, width=2, tags="chrome")
        rrect(c, 0, 0, W, 44, R, fill=PURPLE, outline=PURPLE, tags=("chrome", "drag"))
        c.create_rectangle(0, 24, W, 44, fill=PURPLE, outline=PURPLE, tags=("chrome", "drag"))
        c.create_text(W//2, 22, text="RP Auto", fill="white",
                      font=("Segoe UI", 12, "bold"), tags=("chrome", "drag"))
        c.create_text(W-24, 22, text="✕", fill="white",
                      font=("Segoe UI", 12, "bold"), tags=("chrome", "close"))
        c.tag_raise(self.win)

    def build_conteudo(self, f):
        f.columnconfigure(0, weight=1)
        lbl(f, "Corrida contínua — 100% local", 13, True, PURPLE).grid(row=0, column=0, sticky="w")
        lbl(f, f"Pula a cada {core.INTERVALO_PULO:g}s · desvia de parede · E no vermelho · F8",
            9, color="#9a9aa5").grid(row=1, column=0, sticky="w", pady=(2, 0))

        self.fn, self.lbl_estado = self._card(f, 2, "IA PRISÃO RP", self.alternar)
        self.fn_j, self.lbl_estado_j = self._card(f, 3, "VER PLAYERS", self.alternar_jogadores)

        self.fn_p, self.lbl_estado_p = self._card(f, 4, "PUXE TESTE", self.alternar_puxe)

        sl = tk.Frame(f, bg=BG)
        sl.grid(row=5, column=0, sticky="ew", pady=(6, 0))
        sl.columnconfigure(1, weight=1)
        self.esc_raio = self._slider(sl, 0, "Círculo (px)", puxe.RAIO_MIN, puxe.RAIO_MAX, 1,
                                     self.puxe.raio, lambda v: self.puxe.definir_raio(float(v)))
        self.esc_forca = self._slider(sl, 1, "Força", puxe.FORCA_MIN, puxe.FORCA_MAX, 0.05,
                                      self.puxe.forca, lambda v: setattr(self.puxe, "forca", float(v)))
        self.esc_hz = self._slider(sl, 2, "Detecção (/s)", 10, 60, 5, self.det_hz, self._mudar_hz)
        lbl(f, "F9 liga/desliga · PgUp/PgDn muda o círculo", 8, color="#6f6f7a").grid(
            row=6, column=0, sticky="w")

        self.lbl_estilo = tk.Label(f, text="", bg=BG, fg=PURPLE, anchor="w", cursor="hand2",
                                   font=("Segoe UI", 9, "bold"))
        self.lbl_estilo.grid(row=7, column=0, sticky="w", pady=(6, 0))
        self.lbl_estilo.bind("<Button-1>", lambda e: self.trocar_estilo())
        self._atualiza_estilo()

        lbl(f, "Status:").grid(row=8, column=0, sticky="w", pady=(8, 0))
        self.status = tk.Text(f, height=5, wrap="word", bg=PANEL, fg=FG, relief="flat", bd=0,
                              highlightthickness=1, highlightbackground="#2a2a33",
                              font=("Consolas", 9), padx=6, pady=4)
        self.status.grid(row=9, column=0, sticky="nsew")
        self.status.configure(state="disabled")
        f.rowconfigure(9, weight=1)

    def _mudar_hz(self, v):
        self.det_hz = float(v)
        if self.jog:
            self.jog.hz = self.det_hz

    def _slider(self, parent, linha, titulo, de, ate, passo, inicial, comando):
        lbl(parent, titulo, 9, color="#9a9aa5").grid(row=linha, column=0, sticky="w")
        s = tk.Scale(parent, from_=de, to=ate, resolution=passo, orient="horizontal", showvalue=True,
                     bg=BG, fg=FG, troughcolor=PANEL, highlightthickness=0, bd=0,
                     activebackground=PURPLE, length=200, command=comando)
        s.set(inicial)
        s.grid(row=linha, column=1, sticky="ew", padx=(8, 0))
        return s

    def _card(self, f, linha, titulo, comando):
        card = tk.Frame(f, bg=PANEL, highlightthickness=2, highlightbackground="#2a2a33")
        card.grid(row=linha, column=0, sticky="ew", pady=(10, 0))
        inner = tk.Frame(card, bg=PANEL)
        inner.pack(fill="x", padx=16, pady=8)
        t = lbl(inner, titulo, 13, True, "white")
        t.pack(anchor="w")
        est = lbl(inner, "DESATIVADA", 9, True, "#80808c")
        est.pack(anchor="w")
        for w_ in (card, inner, t, est):
            w_.configure(bg=PANEL)
            w_.bind("<Button-1>", lambda e, c=comando: c())
        return card, est

    def _atualiza_estilo(self):
        nome = "ESQUELETO (palitos)" if self.estilo == "esqueleto" else "CAIXA"
        self.lbl_estilo.configure(text=f"Estilo dos players: {nome}  — clique para trocar")

    def trocar_estilo(self):
        self.estilo = "caixa" if self.estilo == "esqueleto" else "esqueleto"
        self._atualiza_estilo()

    def _atualiza_servico(self):
        """A detecção roda enquanto VER PLAYERS ou PUXE TESTE estiverem ligados."""
        precisa = self.jog_ativo or self.puxe_ativo
        if precisa and self.jog is None:
            self.jog = ServicoJogadores(self.puxe.processar)
            self.jog.hz = self.det_hz
            self.jog.iniciar()
        elif not precisa and self.jog is not None:
            self.jog.parar()
            self.jog = None

    def alternar_jogadores(self):
        if not self.jog_ativo:
            self.jog_ativo = True
            self.fn_j.configure(highlightbackground=PURPLE)
            self.lbl_estado_j.configure(text="ATIVADA", fg=PURPLE)
        else:
            self.jog_ativo = False
            self.fn_j.configure(highlightbackground="#2a2a33")
            self.lbl_estado_j.configure(text="DESATIVADA", fg="#80808c")
        self._atualiza_servico()

    def alternar_puxe(self):
        if not self.puxe_ativo:
            self.puxe_ativo = True
            self.puxe.ativo = True
            self.fn_p.configure(highlightbackground=PURPLE)
            self.lbl_estado_p.configure(text="ATIVADA", fg=PURPLE)
            self.gpu_ov = gpu_overlay.OverlayGPU(self.puxe)
            self.gpu_ov.iniciar()
        else:
            self.puxe_ativo = False
            self.puxe.desligar()
            self.fn_p.configure(highlightbackground="#2a2a33")
            self.lbl_estado_p.configure(text="DESATIVADA", fg="#80808c")
            if self.gpu_ov:
                self.gpu_ov.parar()
                self.gpu_ov = None
        self._atualiza_servico()

    # a thread só escreve a string; a UI lê no tick (tkinter não é thread-safe)
    def set_status(self, texto):
        self._status = texto

    def tick(self):
        self.status.configure(state="normal")
        self.status.delete("1.0", "end")
        self.status.insert("1.0", self._status)
        self.status.configure(state="disabled")
        # F8 global
        try:
            f8 = bool(ctypes.windll.user32.GetAsyncKeyState(VK_F8) & 0x8000)
        except Exception:  # noqa: BLE001
            f8 = False
        if f8 and not self._f8_antes:
            self.alternar()
        self._f8_antes = f8
        try:
            u = ctypes.windll.user32
            f9 = bool(u.GetAsyncKeyState(VK_F9) & 0x8000)
            if f9 and not self._f9_antes:
                self.alternar_puxe()
            self._f9_antes = f9
            if self.puxe_ativo:   # segurar PgUp/PgDn muda o círculo
                if u.GetAsyncKeyState(VK_PGUP) & 0x8000:
                    self.puxe.definir_raio(self.puxe.raio + PASSO_TECLA_RAIO)
                if u.GetAsyncKeyState(VK_PGDN) & 0x8000:
                    self.puxe.definir_raio(self.puxe.raio - PASSO_TECLA_RAIO)
                if abs(self.esc_raio.get() - self.puxe.raio) >= 1:
                    self.esc_raio.set(self.puxe.raio)
        except Exception:  # noqa: BLE001
            pass
        if self.puxe_ativo:
            ov = self.gpu_ov
            if ov is None or ov.ok is None:
                render = "iniciando..."
            elif ov.ok:
                render = "GPU" + (f" ({ov.placa})" if ov.placa else "")
            else:
                render = "CPU (GPU falhou)"
            alvo = "TRAVADO" if self.puxe.tem_alvo else "sem alvo"
            self.lbl_estado_p.configure(
                text=f"ATIVADA — círculo {self.puxe.raio:.0f}px · {alvo} · {render}"[:90], fg=PURPLE)
            if ov is not None and ov.ok is False and ov.erro and not self.ativo:
                self.set_status(f"overlay GPU indisponível (usando CPU): {ov.erro[:160]}")
        if self.jog_ativo and self.jog:
            if self.jog.erro:
                self.lbl_estado_j.configure(text=f"ERRO — {self.jog.erro[:90]}", fg="#ff5c5c")
            else:
                self.lbl_estado_j.configure(
                    text=f"ATIVADA — {len(self.jog.pessoas())} jogador(es) · {self.jog.fps:.0f} det/s · {self.jog.modo}",
                    fg=PURPLE)
        self.after(70, self.tick)

    def alternar(self):
        if not self.ativo:
            self.ativo = True
            self.fn.configure(highlightbackground=PURPLE)
            self.lbl_estado.configure(text="ATIVADA", fg=PURPLE)
            self.auto = Automacao(self.set_status)
            self.auto.iniciar()
        else:
            self.ativo = False
            self.fn.configure(highlightbackground="#2a2a33")
            self.lbl_estado.configure(text="DESATIVADA", fg="#80808c")
            if self.auto:
                self.auto.parar()
            self.set_status("Parado.")

    def fechar(self):
        self.puxe.desligar()
        if self.gpu_ov:
            self.gpu_ov.parar()
        if self.jog:
            self.jog.parar()
        if self.auto:
            self.auto.parar()
            time.sleep(0.2)  # dá tempo da thread soltar as teclas
        self.destroy()

    def start(self, e):
        self._dx, self._dy = e.x, e.y

    def move(self, e):
        self.geometry(f"+{self.winfo_x()+e.x-self._dx}+{self.winfo_y()+e.y-self._dy}")


if __name__ == "__main__":
    App().mainloop()
