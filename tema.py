"""
Tema roxo do RP Auto: widgets arredondados feitos no Canvas (sem depender de imagem/SVG).

Cartao  : cartão arredondado com cabeçalho (ícone, título, interruptor) e corpo com linhas
Chave   : interruptor em pílula · Marca: caixa de marcar · Slider: barra grossa · Menu: lista suspensa
Botao   : botão pequeno arredondado
"""
import tkinter as tk

BG, CD, LN, DV = "#0f1010", "#111212", "#212222", "#1b1c1c"
FG, ROXO, ROXO_OFF, ROXO_GLOW = "#e9e9e9", "#a21cff", "#4a2a66", "#3a0f5c"
TXT_ON, TXT_OFF, DICA = "#a6a9a9", "#555959", "#666a6a"
FONTE = "Segoe UI"


def rrect(c, x1, y1, x2, y2, r, **kw):
    pts = [x1+r, y1, x2-r, y1, x2, y1, x2, y1+r, x2, y2-r, x2, y2,
           x2-r, y2, x1+r, y2, x1, y2, x1, y2-r, x1, y1+r, x1, y1]
    return c.create_polygon(pts, smooth=True, **kw)


def _pilula(c, x1, y1, x2, y2, **kw):
    r = (y2 - y1) / 2
    c.create_oval(x1, y1, x1 + 2*r, y2, outline="", **kw)
    c.create_oval(x2 - 2*r, y1, x2, y2, outline="", **kw)
    c.create_rectangle(x1 + r, y1, x2 - r, y2, outline="", **kw)


class Chave(tk.Canvas):
    """Interruptor em pílula com brilho roxo quando ligado."""

    def __init__(self, pai, bg, comando=None):
        super().__init__(pai, width=44, height=22, bg=bg, highlightthickness=0, cursor="hand2")
        self.on = False
        if comando:
            self.bind("<Button-1>", lambda e: comando())
        self.set(False)

    def set(self, on):
        self.on = bool(on)
        self.delete("all")
        if self.on:
            _pilula(self, 1, 1, 43, 21, fill=ROXO_GLOW)
            _pilula(self, 4, 4, 40, 18, fill=ROXO)
            self.create_oval(25, 5, 37, 17, fill="white", outline="")
        else:
            _pilula(self, 4, 4, 40, 18, fill="#262828")
            self.create_oval(7, 5, 19, 17, fill="#7d8080", outline="")


class Marca(tk.Canvas):
    """Caixa de marcar."""

    def __init__(self, pai, bg):
        super().__init__(pai, width=18, height=18, bg=bg, highlightthickness=0, cursor="hand2")
        self.on, self.dim = False, False
        self.set(False)

    def set(self, on=None, dim=None):
        self.on = self.on if on is None else bool(on)
        self.dim = self.dim if dim is None else dim
        self.delete("all")
        cor = (ROXO_OFF if self.dim else ROXO) if self.on else "#111212"
        rrect(self, 1, 1, 17, 17, 4, fill=cor, outline=cor if self.on else "#3a3d3d")
        if self.on:
            self.create_line(5, 9, 8, 12, 13, 6, fill="white", width=2, capstyle="round", joinstyle="round")


class Botao(tk.Canvas):
    def __init__(self, pai, texto, comando, bg, larg=88):
        super().__init__(pai, width=larg, height=24, bg=bg, highlightthickness=0, cursor="hand2")
        self.larg, self.texto = larg, texto
        self._pintar(DV, "#9a9d9d")
        self.bind("<Enter>", lambda e: self._pintar("#2a1342", "white"))
        self.bind("<Leave>", lambda e: self._pintar(DV, "#9a9d9d"))
        self.bind("<Button-1>", lambda e: comando())

    def _pintar(self, fundo, letra):
        self.delete("all")
        rrect(self, 0, 0, self.larg, 24, 8, fill=fundo)
        self.create_text(self.larg / 2, 12, text=self.texto, fill=letra, font=(FONTE, 8))


class Slider(tk.Canvas):
    """Barra grossa e arredondada. comando(valor) só é chamado quando a PESSOA mexe."""

    def __init__(self, pai, de, ate, passo, valor, comando, bg, saida=None, fmt=str):
        super().__init__(pai, height=22, bg=bg, highlightthickness=0, cursor="hand2")
        self.de, self.ate, self.passo, self.comando = de, ate, passo, comando
        self.saida, self.fmt, self.dim = saida, fmt, False
        self.v = self._ajusta(valor)
        self.bind("<Configure>", lambda e: self._desenha())
        self.bind("<Button-1>", self._mouse)
        self.bind("<B1-Motion>", self._mouse)
        self._texto()

    def _ajusta(self, v):
        v = min(self.ate, max(self.de, float(v)))
        return round(self.de + round((v - self.de) / self.passo) * self.passo, 6)

    def _texto(self):
        if self.saida is not None:
            self.saida.configure(text=self.fmt(self.v))

    def _desenha(self):
        self.delete("all")
        w = max(self.winfo_width(), 40)
        x0, x1 = 7, w - 7
        xv = x0 + (x1 - x0) * (self.v - self.de) / (self.ate - self.de)
        self.create_line(x0, 11, x1, 11, width=9, capstyle="round", fill="#3a3d3d")
        self.create_line(x0, 11, x1, 11, width=7, capstyle="round", fill="#0b0c0c")
        self.create_line(x0, 11, max(xv, x0 + 0.1), 11, width=7, capstyle="round",
                         fill=ROXO_OFF if self.dim else ROXO)

    def _mouse(self, e):
        w = max(self.winfo_width(), 40)
        novo = self._ajusta(self.de + (e.x - 7) / (w - 14) * (self.ate - self.de))
        if novo != self.v:
            self.v = novo
            self._desenha()
            self._texto()
            self.comando(novo)

    def get(self):
        return self.v

    def set(self, v):
        self.v = self._ajusta(v)
        self._desenha()
        self._texto()

    def pintar_dim(self, dim):
        self.dim = dim
        self._desenha()


class Menu(tk.Canvas):
    """Lista suspensa: botão arredondado + popup com as opções. comando(indice)."""
    popup = None

    def __init__(self, pai, opcoes, indice, comando, bg, larg=150):
        super().__init__(pai, width=larg, height=24, bg=bg, highlightthickness=0, cursor="hand2")
        self.opcoes, self.i, self.comando, self.larg = opcoes, indice, comando, larg
        self.bind("<Button-1>", self._abrir)
        self._desenha()

    def _desenha(self):
        self.delete("all")
        rrect(self, 0, 0, self.larg, 24, 8, fill=DV)
        self.create_text(11, 12, text=self.opcoes[self.i], anchor="w", fill="#9a9d9d", font=(FONTE, 8))
        self.create_line(self.larg - 20, 10, self.larg - 15, 15, self.larg - 10, 10,
                         fill="#7d8080", width=2, capstyle="round", joinstyle="round")

    def set(self, i):
        self.i = i
        self._desenha()

    @classmethod
    def fechar_todos(cls, evento=None):
        if evento is not None and isinstance(evento.widget, Menu):
            return
        if cls.popup is not None:
            try:
                cls.popup.destroy()
            except tk.TclError:
                pass
            cls.popup = None

    def _abrir(self, _e):
        era_meu = Menu.popup is not None and getattr(Menu.popup, "dono", None) is self
        Menu.fechar_todos()
        if era_meu:
            return
        top = tk.Toplevel(self)
        top.dono = self
        top.overrideredirect(True)
        top.attributes("-topmost", True)
        top.configure(bg="#2e3030")
        corpo = tk.Frame(top, bg="#161717")
        corpo.pack(padx=1, pady=1)
        for k, t in enumerate(self.opcoes):
            sel = k == self.i
            lb = tk.Label(corpo, text=t, anchor="w", padx=12, pady=5, cursor="hand2",
                          bg="#2a1342" if sel else "#161717", fg="white" if sel else "#8a8d8d",
                          font=(FONTE, 8))
            lb.pack(fill="x")
            lb.bind("<Enter>", lambda e, w=lb: w.configure(bg="#1f2020", fg="white"))
            lb.bind("<Leave>", lambda e, w=lb, s=sel: w.configure(bg="#2a1342" if s else "#161717",
                                                                 fg="white" if s else "#8a8d8d"))
            lb.bind("<Button-1>", lambda e, k=k: self._escolher(k))
        top.update_idletasks()
        larg = max(top.winfo_reqwidth(), self.winfo_width())
        x = self.winfo_rootx() + self.winfo_width() - larg
        y = self.winfo_rooty() + self.winfo_height() + 3
        top.geometry(f"{larg}x{top.winfo_reqheight()}+{x}+{y}")
        Menu.popup = top

    def _escolher(self, k):
        Menu.fechar_todos()
        self.set(k)
        self.comando(k)


class Cartao(tk.Canvas):
    """Cartão arredondado: cabeçalho (ícone · título · interruptor) + corpo com linhas."""
    TOPO = 36

    def __init__(self, pai, titulo, icone=None, ao_ligar=None, ativo=True):
        super().__init__(pai, bg=BG, highlightthickness=0, height=90)
        self.corpo = tk.Frame(self, bg=CD, pady=6)
        self._jan = self.create_window(3, self.TOPO, window=self.corpo, anchor="nw")
        if icone is not None:
            self.create_image(18, 18, image=icone)
        self.create_text(34 if icone is not None else 14, 18, text=titulo, anchor="w",
                         fill="white", font=(FONTE, 10, "bold"))
        self.chave = Chave(self, CD, ao_ligar) if ao_ligar else None
        self._jch = self.create_window(0, 18, window=self.chave, anchor="e") if self.chave else None
        self._txts, self._sls, self._marcas = [], [], []
        self._borda = LN
        self.bind("<Configure>", self._ajusta)
        self.corpo.bind("<Configure>", self._ajusta_corpo)
        self.definir(ativo)

    # ---- geometria ----
    def _ajusta(self, e):
        w, h = e.width, e.height
        self.delete("fundo")
        rrect(self, 1, 1, w - 1, h - 1, 10, fill=CD, outline=self._borda, width=1, tags=("fundo", "borda"))
        self.create_line(8, self.TOPO - 1, w - 8, self.TOPO - 1, fill="#1c1d1d", tags="fundo")
        self.tag_lower("fundo")
        self.itemconfigure(self._jan, width=w - 6)
        if self._jch is not None:
            self.coords(self._jch, w - 10, 18)

    def _ajusta_corpo(self, _e):
        self.configure(height=self.corpo.winfo_reqheight() + self.TOPO + 10)

    # ---- estado ligado/desligado ----
    def definir(self, ativo):
        self.ativo = ativo
        self._borda = "#4a2a7a" if (ativo and self.chave) else LN
        self.itemconfigure("borda", outline=self._borda)   # só o polígono tem "outline" (a linha do cabeçalho não)
        if self.chave:
            self.chave.set(ativo)
        for lb in self._txts:
            lb.configure(fg=TXT_ON if ativo else TXT_OFF)
        for s in self._sls:
            s.pintar_dim(not ativo)
        for m in self._marcas:
            m.set(dim=not ativo)

    # ---- linhas ----
    def _linha(self, rotulo):
        f = tk.Frame(self.corpo, bg=CD)
        f.pack(fill="x", padx=12, pady=3)
        lb = tk.Label(f, text=rotulo, bg=CD, fg=TXT_ON, font=(FONTE, 9), anchor="w")
        lb.pack(side="left")
        self._txts.append(lb)
        return f, lb

    def valor(self, rotulo, texto):
        f, _ = self._linha(rotulo)
        v = tk.Label(f, text=texto, bg=CD, fg=TXT_ON, font=(FONTE, 9))
        v.pack(side="right")
        self._txts.append(v)
        return v

    def marcar(self, rotulo, comando):
        f, lb = self._linha(rotulo)
        m = Marca(f, CD)
        m.pack(side="right")
        for w in (f, lb, m):
            w.bind("<Button-1>", lambda e: comando())
            w.configure(cursor="hand2")
        self._marcas.append(m)
        return m

    def deslizar(self, rotulo, de, ate, passo, valor, comando, fmt):
        f, lb = self._linha(rotulo)
        lb.configure(width=10)
        saida = tk.Label(f, bg=CD, fg=TXT_ON, font=("Consolas", 8), width=8, anchor="e")
        saida.pack(side="right")
        self._txts.append(saida)
        s = Slider(f, de, ate, passo, valor, comando, CD, saida, fmt)
        s.pack(side="left", fill="x", expand=True, padx=(4, 4))
        self._sls.append(s)
        return s

    def menu(self, rotulo, opcoes, indice, comando):
        f, _ = self._linha(rotulo)
        m = Menu(f, opcoes, indice, comando, CD)
        m.pack(side="right")
        return m

    def botao(self, rotulo, texto, comando):
        f, _ = self._linha(rotulo)
        Botao(f, texto, comando, CD).pack(side="right")

    def dica(self, texto=""):
        lb = tk.Label(self.corpo, text=texto, bg=CD, fg=DICA, font=(FONTE, 8), anchor="w",
                      justify="left", wraplength=235)
        lb.pack(fill="x", padx=12, pady=(4, 2))
        return lb

    def estado(self, texto="Desativada"):
        lb = tk.Label(self.corpo, text=texto, bg=CD, fg=TXT_OFF, font=(FONTE, 8), anchor="w",
                      justify="left", wraplength=235)
        lb.pack(fill="x", padx=12, pady=(8, 2))
        return lb
