"""
ZONAS (pincel): boxes móveis na tela onde NADA é puxado e NENHUM esqueleto/caixa aparece.

Serve pra tapar o seu próprio personagem (e o "fantasma" colado nele que o puxe arrasta pra baixo),
HUD, NPC parado, ou qualquer lugar que atrapalhe. Você põe quantas boxes quiser:

  - Zonas        : modelo (frações 0-1 da tela) + filtro. Usado pelo PUXE e pelo VER PLAYERS.
  - EditorZonas  : as boxes na tela (janelas do tkinter). Em modo EDITAR você arrasta pra mover, puxa o
                   canto de baixo-direita (ou usa a rodinha do mouse) pra mudar o tamanho e clica com o botão
                   direito pra apagar. Fora do modo editar a box vira só um contorno verde que deixa o clique
                   passar (e que o detector apaga do quadro, igual ao resto do overlay).

As zonas ficam salvas em zonas.json (ao lado do programa) e voltam na próxima vez.
"""
import ctypes
import json
import os
import sys

import numpy as np

import jogadores
import streammode

KP_MIN = 0.25            # ponto do corpo que conta pra saber se a pessoa está dentro da zona
COBERTURA = 0.35         # 35%+ da caixa da pessoa dentro da zona = dentro
PONTOS_DENTRO = 0.50     # 50%+ dos pontos do corpo dentro da zona = dentro
ALTURA_MIRA = 0.30       # ponto de mira (cabeça/peito) também não pode estar dentro
NOVA_ZONA = (0.40, 0.55, 0.52, 0.92)   # onde a box nova aparece (frações): parte baixa do meio, onde costuma ficar o seu boneco
MIN_PX = 40              # menor lado de uma box, em pixels
GRIP = 22                # canto de redimensionar (px)
KEY = "#010102"          # cor transparente da janela (fora do modo editar)
COR_EDICAO = "#8c18e6"
COR_CONTORNO = "#%02x%02x%02x" % jogadores.COR_OVERLAY_RGB


def _pasta():
    if getattr(sys, "frozen", False):
        return os.path.dirname(sys.executable)
    return os.path.dirname(os.path.abspath(__file__))


ARQUIVO = os.path.join(_pasta(), "zonas.json")


# =====================================================================
#  Modelo + filtro (sem tkinter: roda em qualquer thread)
# =====================================================================
class Zonas:
    def __init__(self, arquivo=ARQUIVO, carregar=True):
        self.arquivo = arquivo
        self.ativo = True
        self.mostrar = True
        self._z = ()            # tupla de (x1, y1, x2, y2) em frações da tela; trocada de uma vez (thread-safe)
        if carregar:
            self.carregar()

    def lista(self):
        return self._z

    def definir(self, lista):
        self._z = tuple(tuple(float(v) for v in z) for z in lista)

    # ---- quem está dentro? ----
    def _dentro(self, caixa, kps):
        zs = self._z
        x1, y1, x2, y2 = (float(v) for v in caixa[:4])
        w, h = x2 - x1, y2 - y1
        if w <= 0 or h <= 0:
            return False
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        ax, ay = cx, y1 + ALTURA_MIRA * h
        area = w * h
        k = ok = None
        if kps is not None:
            k = np.asarray(kps)
            ok = k[:, 2] >= KP_MIN
            if int(ok.sum()) < 3:
                ok = None
        for zx1, zy1, zx2, zy2 in zs:
            if zx1 <= cx <= zx2 and zy1 <= cy <= zy2:
                return True
            if zx1 <= ax <= zx2 and zy1 <= ay <= zy2:
                return True
            iw, ih = min(x2, zx2) - max(x1, zx1), min(y2, zy2) - max(y1, zy1)
            if iw > 0 and ih > 0 and iw * ih / area >= COBERTURA:
                return True
            if ok is not None:
                px, py = k[ok, 0], k[ok, 1]
                em = (px >= zx1) & (px <= zx2) & (py >= zy1) & (py <= zy2)
                if float(em.mean()) >= PONTOS_DENTRO:
                    return True
        return False

    def filtrar(self, dets):
        """dets = [(x1,y1,x2,y2,conf,kps)] -> sem o que está dentro de alguma zona."""
        if not (self.ativo and self._z):
            return dets
        return [d for d in dets if not self._dentro(d[:4], d[5] if len(d) > 5 else None)]

    def filtrar_pessoas(self, pessoas):
        """pessoas = [(caixa, kps)] (o que o rastreador entrega pro desenho)."""
        if not (self.ativo and self._z):
            return pessoas
        return [p for p in pessoas if not self._dentro(p[0], p[1])]

    # ---- salvar / carregar ----
    def salvar(self):
        try:
            with open(self.arquivo, "w", encoding="utf-8") as f:
                json.dump({"zonas": [list(z) for z in self._z], "ativo": self.ativo, "mostrar": self.mostrar}, f)
        except OSError:
            pass

    def carregar(self):
        try:
            with open(self.arquivo, encoding="utf-8") as f:
                d = json.load(f)
            self.definir(d.get("zonas", []))
            self.ativo = bool(d.get("ativo", True))
            self.mostrar = bool(d.get("mostrar", True))
        except (OSError, ValueError, TypeError):
            pass


# =====================================================================
#  As boxes na tela
# =====================================================================
def _estilo_janela(hwnd, atravessa):
    """atravessa=True: o clique passa direto pela box (modo normal). False: a box recebe o mouse (editar)."""
    try:
        u = ctypes.windll.user32
        est = u.GetWindowLongW(hwnd, -20)
        base = 0x80000 | 0x80 | 0x8000000          # LAYERED | TOOLWINDOW | NOACTIVATE
        est = (est | base | 0x20) if atravessa else ((est | base) & ~0x20)
        u.SetWindowLongW(hwnd, -20, est)
    except Exception:  # noqa: BLE001
        pass


class _Box:
    """Uma zona: uma janelinha topmost que você arrasta."""

    def __init__(self, ed, frac):
        self.ed = ed
        sw, sh = ed.sw, ed.sh
        x1, y1, x2, y2 = frac
        self.x, self.y = int(x1 * sw), int(y1 * sh)
        self.w, self.h = max(MIN_PX, int((x2 - x1) * sw)), max(MIN_PX, int((y2 - y1) * sh))
        import tkinter as tk
        self.top = tk.Toplevel(ed.raiz)
        self.top.overrideredirect(True)
        self.top.attributes("-topmost", True)
        self.cv = tk.Canvas(self.top, highlightthickness=0, bd=0)
        self.cv.pack(fill="both", expand=True)
        self.cv.bind("<ButtonPress-1>", self._apertou)
        self.cv.bind("<B1-Motion>", self._arrastou)
        self.cv.bind("<ButtonRelease-1>", self._soltou)
        self.cv.bind("<Button-3>", lambda e: ed.remover(self))
        self.cv.bind("<MouseWheel>", self._roda)
        self.cv.bind("<Configure>", lambda e: self._desenhar())
        self._modo = None
        self._geometria()
        self.top.update_idletasks()
        self.hwnd = streammode.hwnd_tk(self.top)
        self.aplicar()

    def frac(self):
        sw, sh = self.ed.sw, self.ed.sh
        return (self.x / sw, self.y / sh, (self.x + self.w) / sw, (self.y + self.h) / sh)

    def _geometria(self):
        self.top.geometry(f"{self.w}x{self.h}+{self.x}+{self.y}")

    def _limitar(self):
        sw, sh = self.ed.sw, self.ed.sh
        self.w, self.h = max(MIN_PX, min(sw, self.w)), max(MIN_PX, min(sh, self.h))
        self.x, self.y = max(0, min(sw - self.w, self.x)), max(0, min(sh - self.h, self.y))

    def aplicar(self):
        """Ajusta a janela ao modo atual: editar (roxa, recebe o mouse) ou normal (só contorno, clique passa)."""
        ed = self.ed
        if ed.editando:
            self.top.attributes("-transparentcolor", "")
            self.top.attributes("-alpha", 0.38)
            self.cv.configure(bg=COR_EDICAO)
            self.top.deiconify()
        else:
            self.top.attributes("-alpha", 1.0)
            self.top.attributes("-transparentcolor", KEY)
            self.cv.configure(bg=KEY)
            if ed.mostrar and ed.zonas.ativo:
                self.top.deiconify()
            else:
                self.top.withdraw()
        self.top.attributes("-topmost", True)
        _estilo_janela(self.hwnd, not ed.editando)
        streammode.aplicar(self.hwnd, ed.stream)
        self._desenhar()

    def _desenhar(self):
        cv = self.cv
        cv.delete("all")
        w, h = max(self.w, 2), max(self.h, 2)
        if self.ed.editando:
            cv.create_rectangle(1, 1, w - 1, h - 1, outline="white", width=2)
            cv.create_text(w / 2, h / 2, text="ZONA\narraste · canto = tamanho\nbotão direito = apagar",
                           fill="white", font=("Segoe UI", 9, "bold"), justify="center", width=max(40, w - 12))
            cv.create_rectangle(w - GRIP, h - GRIP, w - 1, h - 1, fill="white", outline="")
        else:
            cv.create_rectangle(2, 2, w - 2, h - 2, outline=COR_CONTORNO, width=3)   # 3 px: o detector apaga essa cor do quadro

    # ---- mouse (só no modo editar) ----
    def _apertou(self, e):
        self._modo = "tamanho" if (e.x >= self.w - GRIP and e.y >= self.h - GRIP) else "mover"
        self._dx, self._dy = e.x_root - self.x, e.y_root - self.y
        self._w0, self._h0, self._ex, self._ey = self.w, self.h, e.x_root, e.y_root

    def _arrastou(self, e):
        if self._modo == "mover":
            self.x, self.y = e.x_root - self._dx, e.y_root - self._dy
        elif self._modo == "tamanho":
            self.w = self._w0 + (e.x_root - self._ex)
            self.h = self._h0 + (e.y_root - self._ey)
        else:
            return
        self._limitar()
        self._geometria()

    def _soltou(self, _e):
        if self._modo:
            self._modo = None
            self.ed.mudou()

    def _roda(self, e):
        f = 1.08 if e.delta > 0 else 1 / 1.08
        cx, cy = self.x + self.w / 2, self.y + self.h / 2
        self.w, self.h = int(self.w * f), int(self.h * f)
        self.x, self.y = int(cx - self.w / 2), int(cy - self.h / 2)
        self._limitar()
        self._geometria()
        self.ed.mudou()

    def fechar(self):
        try:
            self.top.destroy()
        except Exception:  # noqa: BLE001
            pass


class EditorZonas:
    """Cuida das boxes na tela. Tudo aqui roda na thread da interface (tkinter)."""

    def __init__(self, raiz, zonas):
        self.raiz, self.zonas = raiz, zonas
        self.sw, self.sh = raiz.winfo_screenwidth(), raiz.winfo_screenheight()
        self.editando = False
        self.stream = False
        self.boxes = []
        self.ao_mudar = None            # callback opcional (a interface atualiza os textos)
        for z in zonas.lista():
            self.boxes.append(_Box(self, z))

    @property
    def mostrar(self):
        return self.zonas.mostrar

    # ---- ações ----
    def adicionar(self):
        self.boxes.append(_Box(self, NOVA_ZONA))
        self.zonas.ativo = True
        self.definir_edicao(True)       # já deixa pronta pra mover
        self.mudou()

    def remover(self, box):
        if box in self.boxes:
            self.boxes.remove(box)
            box.fechar()
            self.mudou()

    def remover_ultima(self):
        if self.boxes:
            self.remover(self.boxes[-1])

    def limpar(self):
        for b in self.boxes:
            b.fechar()
        self.boxes = []
        self.mudou()

    def definir_edicao(self, on):
        self.editando = bool(on)
        self._reaplicar()
        if self.ao_mudar:
            self.ao_mudar()

    def definir_mostrar(self, on):
        self.zonas.mostrar = bool(on)
        self._reaplicar()
        self.zonas.salvar()

    def definir_ativo(self, on):
        self.zonas.ativo = bool(on)
        self._reaplicar()
        self.zonas.salvar()

    def definir_stream(self, on):
        self.stream = bool(on)
        self._reaplicar()

    def _reaplicar(self):
        for b in self.boxes:
            b.aplicar()

    def mudou(self):
        """Box mexida/criada/apagada: o filtro passa a usar as posições novas e tudo é salvo."""
        self.zonas.definir([b.frac() for b in self.boxes])
        self.zonas.salvar()
        if self.ao_mudar:
            self.ao_mudar()

    def fechar(self):
        for b in self.boxes:
            b.fechar()
        self.boxes = []
