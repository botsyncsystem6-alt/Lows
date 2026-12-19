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
import threading
import time
from ctypes import wintypes

import captura
import jogadores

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
REGIAO_FATOR = 1.5          # recorte analisado = diâmetro do círculo x isso (folga pra cabeça/pés de quem está na borda)
REGIAO_MIN = 256            # menor recorte, em pixels
PUXE_HZ_PADRAO = 60         # ciclos por segundo do loop do puxe (só roda quando há quadro novo)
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

    def __init__(self, mover=mover_relativo, liberado=pode_mover, agora=time.monotonic, zonas=None):
        self.zonas = zonas        # zonas.Zonas: boxes onde NÃO puxa (pincel)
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
        self.lat_ms = 0.0         # latência medida: do quadro capturado até a câmera mexer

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

    def regiao(self, W, H):
        """Recorte da tela que cobre o círculo: ((esq, topo, dir, base), lado)."""
        lado = int(max(REGIAO_MIN, min(2 * self.raio * REGIAO_FATOR, min(W, H))))
        lado -= lado % 2
        cx, cy = W / 2.0 + OFFSET_X, H / 2.0 + OFFSET_Y
        l = int(min(max(0, cx - lado / 2), W - lado))
        t = int(min(max(0, cy - lado / 2), H - lado))
        return (l, t, l + lado, t + lado), lado

    def processar(self, deteccoes, w, h, t_captura=None):
        """Chamado a cada detecção nova. deteccoes em frações 0-1 da tela; w, h em pixels.
        t_captura = instante (monotonic) em que o quadro foi capturado, pra medir a latência."""
        try:
            self._processar(deteccoes, w, h)
        finally:
            if t_captura is not None:
                ms = (self._agora() - t_captura) * 1000.0
                self.lat_ms = ms if self.lat_ms == 0.0 else 0.8 * self.lat_ms + 0.2 * ms

    def _processar(self, deteccoes, w, h):
        self.centro = (w / 2.0 + OFFSET_X, h / 2.0 + OFFSET_Y)
        if not self.ativo:
            self.alvo = None
            self.tem_alvo = False
            return
        if self.zonas is not None:                    # o que estiver dentro de uma zona nunca vira alvo
            deteccoes = self.zonas.filtrar(deteccoes)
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


# =====================================================================
#  Loop próprio do PUXE (separado do VER PLAYERS, pra ter a menor latência)
# =====================================================================
def _timer_fino(ligar):
    """Relógio do Windows em 1 ms e prioridade acima do normal nessa thread."""
    try:
        m = ctypes.windll.winmm
        (m.timeBeginPeriod if ligar else m.timeEndPeriod)(1)
        if ligar:
            k = ctypes.windll.kernel32
            k.GetCurrentThread.restype = ctypes.c_void_p
            k.SetThreadPriority.argtypes = [ctypes.c_void_p, ctypes.c_int]
            k.SetThreadPriority(k.GetCurrentThread(), 1)   # ABOVE_NORMAL
    except Exception:  # noqa: BLE001
        pass


class ServicoPuxe:
    """Captura SÓ a área do círculo, roda o modelo pequeno (320) e puxa a câmera.
    Só processa quando existe quadro novo na tela (não gasta GPU à toa)."""

    def __init__(self, puxe, criar_detector=jogadores.criar_detector):
        self.puxe = puxe
        self._criar = criar_detector
        self._parar = threading.Event()
        self.hz = PUXE_HZ_PADRAO
        self.hz_real = 0.0
        self.erro = None
        self.modo = "carregando..."

    def iniciar(self):
        self._parar.clear()
        threading.Thread(target=self._loop, daemon=True).start()

    def parar(self):
        self._parar.set()

    def _loop(self):
        try:
            det = self._criar((jogadores.NOME_MODELO_PEQUENO, jogadores.NOME_MODELO))
        except Exception as e:  # noqa: BLE001
            self.erro, self.modo = str(e), "SEM MODELO"
            return
        self.modo = det.modo
        _timer_fino(True)
        try:
            W, H = captura.tamanho()
            serial, ult = -1, time.monotonic()
            while not self._parar.is_set():
                inicio = time.monotonic()
                try:
                    reg, lado = self.puxe.regiao(W, H)
                    rec, serial = captura.capturar_regiao(reg, serial)
                    if rec is None:                    # nenhum quadro novo: não gasta GPU
                        time.sleep(0.001)
                        continue
                    t_cap = time.monotonic()
                    dets = det.detectar(rec, regiao=(reg[0], reg[1], lado, lado), tela=(W, H))
                    self.puxe.processar(dets, W, H, t_cap)
                    self.erro = None
                except Exception as e:  # noqa: BLE001
                    self.erro = f"falha no puxe: {e}"
                    time.sleep(0.1)
                    continue
                fim = time.monotonic()
                self.hz_real = 0.9 * self.hz_real + 0.1 * (1.0 / max(fim - ult, 1e-3))
                ult = fim
                resto = 1.0 / max(1.0, self.hz) - (fim - inicio)
                if resto > 0:
                    time.sleep(resto)
        finally:
            _timer_fino(False)
