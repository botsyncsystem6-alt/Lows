"""
RP Auto — versão local: sem servidor, sem chave de API, sem token.

Corre sem parar (W + Shift), pula a cada 3 s e desvia de parede olhando o
movimento da tela localmente (veja core.py). Tudo roda na sua máquina.

Atalho: F8 liga/desliga (funciona mesmo com o jogo em foco).
"""
import ctypes
import threading
import time
import tkinter as tk

import pydirectinput as pdi
from mss import mss

import core

pdi.PAUSE = 0
pdi.FAILSAFE = False

BG, PANEL, PURPLE, FG, KEY = "#0d0d0f", "#1a1a20", "#c800ff", "#e8e8e8", "#010101"
W, H, R = 420, 330, 18
VK_F8 = 0x77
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
        piloto = core.Piloto(pdi.keyDown, pdi.keyUp,
                             lambda dx: pdi.moveRel(dx, 0, relative=True) if dx else None)
        intervalo = 1.0 / core.LOOP_HZ
        modo = "GPU (OpenCL)" if visao.gpu else "CPU"
        ultimo_status = 0.0
        try:
            # contagem pra dar tempo de focar a janela do jogo
            for i in range(CONTAGEM, 0, -1):
                if self._parar.is_set():
                    return
                self.on_status(f"Clique no jogo... começando em {i}s")
                time.sleep(1)
            piloto.reiniciar()
            with mss() as sct:
                monitor = sct.monitors[1]
                while not self._parar.is_set():
                    inicio = time.monotonic()
                    try:
                        shot = sct.grab(monitor)
                        bgra = core.np.frombuffer(shot.bgra, dtype=core.np.uint8).reshape(
                            shot.height, shot.width, 4)
                        mov = visao.movimento(bgra)
                    except Exception as e:  # noqa: BLE001
                        self.on_status(f"erro na captura: {e}")
                        time.sleep(0.2)
                        continue
                    fase = piloto.passo(mov)
                    if inicio - ultimo_status > 0.25:
                        ultimo_status = inicio
                        m = "-" if mov is None else f"{mov:.2f}"
                        self.on_status(
                            f"{fase.upper()}  |  movimento: {m}  (parado < {(core.LIMIAR_MINIMO if piloto.base is None else max(core.LIMIAR_MINIMO, piloto.base*core.FRACAO_PARADO)):.2f})\n"
                            f"processando em {modo}")
                    resto = intervalo - (time.monotonic() - inicio)
                    if resto > 0:
                        time.sleep(resto)
        finally:
            piloto.soltar_tudo()  # nunca deixa tecla presa


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.overrideredirect(True)
        self.geometry(f"{W}x{H}+300+200")
        self.configure(bg=KEY)
        self.attributes("-transparentcolor", KEY)
        self.attributes("-topmost", True)
        self.c = tk.Canvas(self, width=W, height=H, bg=KEY, highlightthickness=0)
        self.c.pack()

        self.ativo = False
        self.auto = None
        self._status = "Parado."
        self._f8_antes = False

        self.frame = tk.Frame(self.c, bg=BG)
        self.build_conteudo(self.frame)
        self.win = self.c.create_window(14, 60, anchor="nw", window=self.frame,
                                        width=W-28, height=H-74)
        self.draw()
        self.c.tag_bind("drag", "<ButtonPress-1>", self.start)
        self.c.tag_bind("drag", "<B1-Motion>", self.move)
        self.c.tag_bind("close", "<Button-1>", lambda e: self.fechar())
        self.protocol("WM_DELETE_WINDOW", self.fechar)
        self.after(100, self.tick)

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
        lbl(f, f"Pula a cada {core.INTERVALO_PULO:g}s · desvia de parede · F8 liga/desliga",
            9, color="#9a9aa5").grid(row=1, column=0, sticky="w", pady=(2, 0))

        self.fn = tk.Frame(f, bg=PANEL, highlightthickness=2, highlightbackground="#2a2a33")
        self.fn.grid(row=2, column=0, sticky="ew", pady=(12, 0))
        self.fn.bind("<Button-1>", lambda e: self.alternar())
        inner = tk.Frame(self.fn, bg=PANEL)
        inner.pack(fill="x", padx=16, pady=10)
        inner.bind("<Button-1>", lambda e: self.alternar())
        self.lbl_titulo = lbl(inner, "IA PRISÃO RP", 13, True, "white")
        self.lbl_titulo.pack(anchor="w")
        self.lbl_titulo.bind("<Button-1>", lambda e: self.alternar())
        self.lbl_estado = lbl(inner, "DESATIVADA", 9, True, "#80808c")
        self.lbl_estado.pack(anchor="w")
        self.lbl_estado.bind("<Button-1>", lambda e: self.alternar())
        for w_ in (self.lbl_titulo, self.lbl_estado):
            w_.configure(bg=PANEL)

        lbl(f, "Status:").grid(row=3, column=0, sticky="w", pady=(12, 0))
        self.status = tk.Text(f, height=4, wrap="word", bg=PANEL, fg=FG, relief="flat", bd=0,
                              highlightthickness=1, highlightbackground="#2a2a33",
                              font=("Consolas", 9), padx=6, pady=4)
        self.status.grid(row=4, column=0, sticky="nsew")
        self.status.configure(state="disabled")
        f.rowconfigure(4, weight=1)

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
        self.after(100, self.tick)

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
