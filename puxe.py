"""
PUXE TESTE: círculo fixo no centro da tela (tamanho ajustável). Se a box de um
jogador estiver dentro do círculo, a câmera é puxada e fica cravada nela.

- O círculo é desenhado na PLACA DE VÍDEO (veja gpu_overlay.py).
- A decisão roda a cada detecção nova (chamada pelo ServicoJogadores), então
  cada correção usa um quadro fresco: sem tremedeira por atraso.
- A câmera é movida com mouse RELATIVO (SendInput), como o jogo espera.
"""
import ctypes
import math
import os
import time
from ctypes import wintypes

# ---------------- ajustes ----------------
RAIO_MIN, RAIO_MAX, RAIO_INICIAL = 40, 700, 220   # raio do círculo em pixels
FORCA_MIN, FORCA_MAX, FORCA_INICIAL = 0.10, 1.50, 0.55   # 1.0 = corrige o erro todo de uma vez
ALTURA_MIRA = 0.30          # onde mirar dentro da box (0 = topo, 0.5 = meio, 1 = pé)
ZONA_MORTA_PX = 2           # erro menor que isso = já está cravado, não mexe
PASSO_MAX_PX = 120          # maior movimento de mouse por correção
ESPERA_APOS_MOVER = 0.02    # s: espera o quadro refletir o movimento antes de corrigir de novo
IDADE_ALVO_MAX = 0.25       # s: alvo mais velho que isso some do overlay
CONFIRMAR_QUADROS = 2       # só puxa depois de ver o MESMO alvo em N detecções seguidas (mata fantasma de 1 quadro)
TOLERANCIA_ALVO = 0.6       # mesma pessoa = ponto de mira se mexeu menos que isso x altura da box
OFFSET_X, OFFSET_Y = 0, 0   # se a sua mira não for no centro exato da tela, ajuste aqui (px)

# só mexe a câmera com o cursor OCULTO (jogo em modo câmera) e o jogo em foco.
# Evita o mouse "pular" no desktop/menus. Ponha False se o jogo não esconder o cursor.
REQUER_CURSOR_OCULTO = True

MOUSEEVENTF_MOVE = 0x0001
INPUT_MOUSE = 0


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [("dx", wintypes.LONG), ("dy", wintypes.LONG), ("mouseData", wintypes.DWORD),
                ("dwFlags", wintypes.DWORD), ("time", wintypes.DWORD),
                ("dwExtraInfo", ctypes.c_size_t)]


class _INPUT(ctypes.Structure):
    class _U(ctypes.Union):
        _fields_ = [("mi", _MOUSEINPUT)]
    _anonymous_ = ("u",)
    _fields_ = [("type", wintypes.DWORD), ("u", _U)]


class _CURSORINFO(ctypes.Structure):
    _fields_ = [("cbSize", wintypes.DWORD), ("flags", wintypes.DWORD),
                ("hCursor", wintypes.HANDLE), ("ptScreenPos", wintypes.POINT)]


def mover_relativo(dx, dy):
    """Move o mouse (e a câmera do jogo) dx, dy pixels, de forma relativa."""
    inp = _INPUT(type=INPUT_MOUSE)
    inp.mi = _MOUSEINPUT(int(dx), int(dy), 0, MOUSEEVENTF_MOVE, 0, 0)
    ctypes.windll.user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(inp))


def cursor_visivel():
    ci = _CURSORINFO()
    ci.cbSize = ctypes.sizeof(_CURSORINFO)
    if not ctypes.windll.user32.GetCursorInfo(ctypes.byref(ci)):
        return True
    return bool(ci.flags & 0x1)   # CURSOR_SHOWING


def janela_propria_em_foco():
    u = ctypes.windll.user32
    pid = wintypes.DWORD(0)
    u.GetWindowThreadProcessId(u.GetForegroundWindow(), ctypes.byref(pid))
    return pid.value == os.getpid()


def pode_mover():
    try:
        if janela_propria_em_foco():       # você está mexendo no painel do app
            return False
        if REQUER_CURSOR_OCULTO and cursor_visivel():
            return False
        return True
    except Exception:  # noqa: BLE001
        return False


class Puxe:
    """Estado compartilhado (UI, thread de detecção e overlay da GPU)."""

    def __init__(self, mover=mover_relativo, liberado=pode_mover, agora=time.monotonic):
        self.ativo = False
        self.raio = float(RAIO_INICIAL)
        self.forca = float(FORCA_INICIAL)
        self.alvo = None          # (x1, y1, x2, y2, ax, ay) em pixels, ou None
        self.t_alvo = 0.0
        self.tem_alvo = False
        self.centro = (0.0, 0.0)  # centro do círculo em pixels (atualizado a cada quadro)
        self._mover, self._liberado, self._agora = mover, liberado, agora
        self._t_mov = 0.0
        self._res = [0.0, 0.0]    # resto fracionário do movimento (não perde correção pequena)
        self._ult = None          # (ax, ay, t) do último candidato, pra confirmar
        self._hits = 0

    def definir_raio(self, v):
        self.raio = float(min(RAIO_MAX, max(RAIO_MIN, v)))

    def desligar(self):
        self.ativo = False
        self.alvo = None
        self.tem_alvo = False

    def _escolher(self, deteccoes, w, h):
        """Box cujo ponto de mira está dentro do círculo (a mais perto do centro)."""
        cx, cy = w / 2.0 + OFFSET_X, h / 2.0 + OFFSET_Y
        melhor = None
        for x1, y1, x2, y2, _conf, _kps in deteccoes:
            ax = (x1 + x2) / 2.0 * w
            ay = (y1 + ALTURA_MIRA * (y2 - y1)) * h
            d = math.hypot(ax - cx, ay - cy)
            if d <= self.raio and (melhor is None or d < melhor[0]):
                melhor = (d, (x1 * w, y1 * h, x2 * w, y2 * h, ax, ay))
        return melhor[1] if melhor else None

    def processar(self, deteccoes, w, h):
        """Chamado a cada detecção nova. deteccoes em frações 0-1; w, h em pixels."""
        self.centro = (w / 2.0 + OFFSET_X, h / 2.0 + OFFSET_Y)
        if not self.ativo:
            self.alvo = None
            self.tem_alvo = False
            return
        alvo = self._escolher(deteccoes, w, h)
        t = self._agora()
        if alvo is None:
            self.alvo, self.tem_alvo = None, False
            self._res = [0.0, 0.0]
            self._ult, self._hits = None, 0
            return
        # confirma: o mesmo alvo precisa aparecer em detecções seguidas antes de a câmera sair do lugar
        if self._ult and t - self._ult[2] < 0.3 and \
                math.hypot(alvo[4] - self._ult[0], alvo[5] - self._ult[1]) <= TOLERANCIA_ALVO * (alvo[3] - alvo[1]):
            self._hits += 1
        else:
            self._hits = 1
        self._ult = (alvo[4], alvo[5], t)
        if self._hits < CONFIRMAR_QUADROS:
            self.alvo, self.tem_alvo = None, False
            return
        self.alvo, self.t_alvo, self.tem_alvo = alvo, t, True
        if t - self._t_mov < ESPERA_APOS_MOVER or not self._liberado():
            return
        ex, ey = alvo[4] - self.centro[0], alvo[5] - self.centro[1]
        if math.hypot(ex, ey) <= ZONA_MORTA_PX:
            return
        passo = []
        for i, e in enumerate((ex, ey)):
            v = max(-PASSO_MAX_PX, min(PASSO_MAX_PX, e * self.forca)) + self._res[i]
            inteiro = int(v)             # trunca em direção ao zero
            self._res[i] = v - inteiro
            passo.append(inteiro)
        if passo[0] or passo[1]:
            self._mover(passo[0], passo[1])
            self._t_mov = t

    def alvo_recente(self):
        """Alvo pro overlay desenhar (some se o dado estiver velho)."""
        a = self.alvo
        if a is None or self._agora() - self.t_alvo > IDADE_ALVO_MAX:
            return None
        return a
