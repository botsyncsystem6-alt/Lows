"""
App de automação (captura de tela -> servidor -> IA -> teclas).
Pede o link do servidor e a chave de API ao abrir; nada fica fixo no código.

Arquitetura pra tempo real com estabilidade:
- Uma thread SÓ captura tela, sem parar, e guarda o frame mais novo.
- Outra thread SÓ cuida da rede: pega o frame mais novo disponível, manda,
  espera a resposta (com timeout) e aplica as teclas. Assim a captura nunca
  fica esperando a rede, e a rede nunca manda frame velho.
- Conexão com heartbeat (ping/pong) e reconexão automática com backoff
  (1s, 2s, 4s... até 10s) se cair.
"""
import io
import json
import threading
import time
import tkinter as tk
from tkinter import messagebox

import pydirectinput as pdi
from mss import mss
from PIL import Image
from websocket import (
    create_connection,
    WebSocketConnectionClosedException,
    WebSocketTimeoutException,
)

BG, PANEL, PURPLE, FG, KEY = "#0d0d0f", "#1a1a20", "#c800ff", "#e8e8e8", "#010101"
W, H, R = 460, 460, 18

SERVIDOR_PADRAO = "wss://testerpgame.squareweb.app"
CAPTURA_FPS_MAX = 15     # teto de capturas por segundo (a tela não precisa de mais que isso)
QUALIDADE_JPEG = 55
ESCALA = 0.5
RECV_TIMEOUT = 6         # segundos esperando resposta antes de considerar a conexão travada
PING_INTERVALO = 15
PING_TIMEOUT = 5
BACKOFF_MAX = 10
TECLA_FRENTE, TECLA_CORRER = "w", "shiftleft"
TECLA_ESQUERDA, TECLA_DIREITA = "a", "d"
TECLA_PULAR = "space"
DURACAO_PULO = 0.15   # segundos que o espaço fica pressionado por pulo
DURACAO_VIRADA = 0.35 # segundos virando antes de voltar a checar

pdi.PAUSE = 0


def rrect(c, x1, y1, x2, y2, r, **kw):
    pts = [x1+r, y1, x2-r, y1, x2, y1, x2, y1+r, x2, y2-r, x2, y2,
           x2-r, y2, x1+r, y2, x1, y2, x1, y2-r, x1, y1+r, x1, y1]
    return c.create_polygon(pts, smooth=True, **kw)


def entry(parent, var, show=None):
    return tk.Entry(parent, textvariable=var, show=show, bg=PANEL, fg=FG,
                    insertbackground=FG, relief="flat", bd=0,
                    highlightthickness=1, highlightbackground="#2a2a33",
                    highlightcolor=PURPLE, font=("Segoe UI", 10))


def lbl(parent, text, size=10, bold=False, color=FG):
    return tk.Label(parent, text=text, bg=BG, fg=color, anchor="w",
                    font=("Segoe UI", size, "bold" if bold else "normal"))


class Automacao:
    """Captura e rede em threads separadas pra não perder tempo real nem frame."""

    def __init__(self, servidor_ws, api_key, on_status):
        self.servidor_ws = servidor_ws
        self.api_key = api_key
        self.on_status = on_status
        self._parar = threading.Event()
        self._seguradas = set()
        self._lock_frame = threading.Lock()
        self._ultimo_frame = None
        self._frame_id = 0

    def iniciar(self):
        self._parar.clear()
        threading.Thread(target=self._loop_captura, daemon=True).start()
        threading.Thread(target=self._loop_rede, daemon=True).start()

    def parar(self):
        self._parar.set()
        self._soltar_tudo()

    def _soltar_tudo(self):
        for t in list(self._seguradas):
            pdi.keyUp(t)
        self._seguradas.clear()

    def _manter(self, desejadas):
        """Segura só as teclas de 'desejadas', soltando o resto, sem piscar
        a tecla que já estava segurada (mantém o correr contínuo)."""
        for t in list(self._seguradas - desejadas):
            pdi.keyUp(t)
            self._seguradas.discard(t)
        for t in desejadas - self._seguradas:
            pdi.keyDown(t)
            self._seguradas.add(t)

    def _pular_sem_parar(self):
        """Pulo rápido (toque de espaço) sem soltar W/Shift, pra não quebrar a corrida."""
        def _toque():
            pdi.keyDown(TECLA_PULAR)
            time.sleep(DURACAO_PULO)
            pdi.keyUp(TECLA_PULAR)
        threading.Thread(target=_toque, daemon=True).start()

    def _aplicar_acao(self, acao):
        if acao == "frente":
            self._manter({TECLA_FRENTE, TECLA_CORRER})
        elif acao == "pular":
            # continua correndo pra frente e dá um pulo por cima do obstáculo
            self._manter({TECLA_FRENTE, TECLA_CORRER})
            self._pular_sem_parar()
        elif acao == "esquerda":
            self._manter({TECLA_ESQUERDA})
        elif acao == "direita":
            self._manter({TECLA_DIREITA})
        else:  # "parar" — só em último caso
            self._manter(set())

    # ---------- thread de captura ----------
    def _loop_captura(self):
        intervalo_min = 1.0 / CAPTURA_FPS_MAX
        with mss() as sct:
            monitor = sct.monitors[1]
            while not self._parar.is_set():
                inicio = time.time()
                try:
                    shot = sct.grab(monitor)
                    img = Image.frombytes("RGB", shot.size, shot.rgb)
                    if ESCALA != 1:
                        img = img.resize(
                            (int(img.width * ESCALA), int(img.height * ESCALA)), Image.BILINEAR
                        )
                    buf = io.BytesIO()
                    img.save(buf, format="JPEG", quality=QUALIDADE_JPEG)
                    with self._lock_frame:
                        self._ultimo_frame = buf.getvalue()
                        self._frame_id += 1
                except Exception as e:  # noqa: BLE001
                    self.on_status(f"erro na captura: {e}", False)
                espera = intervalo_min - (time.time() - inicio)
                if espera > 0:
                    time.sleep(espera)

    def _pegar_frame(self):
        with self._lock_frame:
            return self._ultimo_frame, self._frame_id

    # ---------- thread de rede ----------
    def _loop_rede(self):
        backoff = 1
        while not self._parar.is_set():
            try:
                ws = create_connection(
                    f"{self.servidor_ws}?key={self.api_key}",
                    header=[f"x-api-key: {self.api_key}"],
                    timeout=10,
                    ping_interval=PING_INTERVALO,
                    ping_timeout=PING_TIMEOUT,
                )
                ws.settimeout(RECV_TIMEOUT)
                self.on_status("Conectado.", True)
                backoff = 1
                ultimo_id_enviado = -1

                while not self._parar.is_set():
                    frame, fid = self._pegar_frame()
                    if frame is None or fid == ultimo_id_enviado:
                        time.sleep(0.01)
                        continue
                    ultimo_id_enviado = fid
                    ws.send_binary(frame)
                    resposta = json.loads(ws.recv())
                    if resposta.get("ok"):
                        acao = resposta.get("acao", "frente")
                        self._aplicar_acao(acao)
                        self.on_status(f"{acao} — {resposta.get('motivo', '')}", True)
                    else:
                        self.on_status(f"erro do servidor: {resposta.get('erro')}", True)
                        self._soltar_tudo()
                ws.close()

            except WebSocketTimeoutException:
                if self._parar.is_set():
                    break
                self.on_status("sem resposta do servidor, reconectando...", False)
                self._soltar_tudo()
                time.sleep(backoff)
                backoff = min(backoff * 2, BACKOFF_MAX)
            except (WebSocketConnectionClosedException, ConnectionResetError, OSError) as e:
                if self._parar.is_set():
                    break
                self.on_status(f"conexão caiu ({e}), reconectando...", False)
                self._soltar_tudo()
                time.sleep(backoff)
                backoff = min(backoff * 2, BACKOFF_MAX)
            except Exception as e:  # noqa: BLE001
                if self._parar.is_set():
                    break
                self.on_status(f"erro: {e}", False)
                self._soltar_tudo()
                time.sleep(backoff)
                backoff = min(backoff * 2, BACKOFF_MAX)

        self._soltar_tudo()


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.overrideredirect(True)
        self.geometry(f"{W}x{H}+300+200")
        self.configure(bg=KEY)
        self.attributes("-transparentcolor", KEY)
        self.c = tk.Canvas(self, width=W, height=H, bg=KEY, highlightthickness=0)
        self.c.pack()

        self.v_servidor = tk.StringVar(value=SERVIDOR_PADRAO)
        self.v_key = tk.StringVar()
        self.ativo = False
        self.auto = None

        self.frame = tk.Frame(self.c, bg=BG)
        self.build_conteudo(self.frame)
        self.win = self.c.create_window(14, 108, anchor="nw", window=self.frame,
                                        width=W-28, height=H-122)

        self.draw()
        self.c.tag_bind("drag", "<ButtonPress-1>", self.start)
        self.c.tag_bind("drag", "<B1-Motion>", self.move)
        self.c.tag_bind("close", "<Button-1>", lambda e: self.fechar())
        self.protocol("WM_DELETE_WINDOW", self.fechar)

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
        c.create_line(14, 98, W-14, 98, fill=PURPLE, width=2, tags="chrome")
        c.tag_raise(self.win)

    def build_conteudo(self, f):
        f.columnconfigure(0, weight=1)
        lbl(f, "IA PRISÃO RP — Automação", 14, True, PURPLE).grid(row=0, column=0, sticky="w")

        lbl(f, "Link do servidor (wss://...)").grid(row=1, column=0, sticky="w", pady=(10, 0))
        entry(f, self.v_servidor).grid(row=2, column=0, sticky="ew", ipady=4)

        lbl(f, "Chave de API").grid(row=3, column=0, sticky="w", pady=(10, 0))
        entry(f, self.v_key, show="•").grid(row=4, column=0, sticky="ew", ipady=4)
        lbl(f, "Pedida sempre que o app abre — não fica salva em arquivo.",
            9, color="#9a9aa5").grid(row=5, column=0, sticky="w", pady=(2, 0))

        self.fn = tk.Frame(f, bg=PANEL, highlightthickness=2,
                          highlightbackground="#2a2a33")
        self.fn.grid(row=6, column=0, sticky="ew", pady=(14, 0))
        self.fn.bind("<Button-1>", lambda e: self.alternar())
        inner = tk.Frame(self.fn, bg=PANEL)
        inner.pack(fill="x", padx=16, pady=12)
        inner.bind("<Button-1>", lambda e: self.alternar())
        self.lbl_titulo = lbl(inner, "IA PRISÃO RP", 13, True, "white")
        self.lbl_titulo.pack(anchor="w")
        self.lbl_titulo.bind("<Button-1>", lambda e: self.alternar())
        self.lbl_estado = lbl(inner, "DESATIVADA", 9, True, "#80808c")
        self.lbl_estado.pack(anchor="w")
        self.lbl_estado.bind("<Button-1>", lambda e: self.alternar())

        lbl(f, "Status:").grid(row=7, column=0, sticky="w", pady=(14, 0))
        self.status = tk.Text(f, height=5, wrap="word", bg=PANEL, fg=FG,
                             relief="flat", bd=0, highlightthickness=1,
                             highlightbackground="#2a2a33", font=("Consolas", 9), padx=6, pady=4)
        self.status.grid(row=8, column=0, sticky="nsew")
        self.status.configure(state="disabled")
        f.rowconfigure(8, weight=1)

    def set_status(self, texto, conectado=None):
        def _atualiza():
            self.status.configure(state="normal")
            self.status.delete("1.0", "end")
            self.status.insert("1.0", texto)
            self.status.configure(state="disabled")
        self.after(0, _atualiza)

    def alternar(self):
        if not self.ativo:
            servidor = self.v_servidor.get().strip()
            chave = self.v_key.get().strip()
            if not servidor or not chave:
                messagebox.showwarning("Faltou algo", "Preencha o link do servidor e a chave de API.")
                return
            self.ativo = True
            self.fn.configure(highlightbackground=PURPLE)
            self.lbl_estado.configure(text="ATIVADA", fg=PURPLE)
            self.auto = Automacao(servidor, chave, self.set_status)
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
        self.destroy()

    def start(self, e):
        self._dx, self._dy = e.x, e.y

    def move(self, e):
        self.geometry(f"+{self.winfo_x()+e.x-self._dx}+{self.winfo_y()+e.y-self._dy}")


if __name__ == "__main__":
    App().mainloop()
