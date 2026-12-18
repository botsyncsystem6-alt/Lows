"""
Núcleo 100% local (sem rede, sem IA paga, sem token).

Ideia: o personagem corre pra frente o tempo todo (W + Shift). Em vez de mandar
a imagem pra um servidor, olhamos o MOVIMENTO da tela localmente:

- Captura a tela inteira, reduz pra 128x72 em tons de cinza (barato).
- Mede quanto a imagem mudou entre um frame e outro, ignorando o miolo da tela
  (onde fica o boneco, que anima mesmo parado).
- Correndo livre  -> o cenário passa -> mudança alta.
- Encostou numa parede -> o cenário congela -> mudança ~0 por uns 0,2s -> vira.

Tudo roda num único loop de ~30 Hz, então o pulo a cada 3s e a virada não
dependem de resposta de ninguém.
"""
import random
import time

import cv2
import numpy as np

# ---------------- ajustes ----------------
LOOP_HZ = 30
LARGURA_PEQ, ALTURA_PEQ = 128, 72

INTERVALO_PULO = 3.0       # pula a cada 3 s
DURACAO_PULO = 0.12        # tempo do espaço pressionado

LIMIAR_PARADO = 1.0        # limiar inicial (antes de aprender a velocidade normal da corrida)
FRACAO_PARADO = 0.30       # parado = movimento < 30% do movimento normal de corrida
LIMIAR_MINIMO = 0.35
QUADROS_PARADO = 4         # ~0,13 s seguidos parado = encostou -> vira
GRACA_APOS_VIRAR = 0.35    # depois de virar, espera um pouco antes de julgar de novo

# Só W, Shift e Espaço são teclas. Virar é MOUSE (nenhuma seta/tecla extra,
# que em servidor RP costuma abrir emote/menu).
VIRADA_MIN, VIRADA_MAX = 0.22, 0.45   # duração da virada (s)
MOUSE_PX_POR_SEG = 1400               # velocidade do mouse na virada (ajuste a sensibilidade aqui)
JANELA_REPETIDA = 3.0                 # bateu de novo dentro disso = vira mais

TECLA_FRENTE, TECLA_CORRER = "w", "shiftleft"
TECLA_PULAR = "space"

USAR_GPU = True            # usa OpenCL (GPU) no redimensionamento quando existir


class Visao:
    """Captura -> frame pequeno cinza -> medida de movimento fora do miolo."""

    def __init__(self):
        self.gpu = False
        if USAR_GPU:
            try:
                cv2.ocl.setUseOpenCL(True)
                self.gpu = bool(cv2.ocl.haveOpenCL() and cv2.ocl.useOpenCL())
            except Exception:  # noqa: BLE001
                self.gpu = False
        self._anterior = None
        # máscara: 1 na periferia, 0 no miolo (boneco)
        m = np.ones((ALTURA_PEQ, LARGURA_PEQ), dtype=bool)
        x1, x2 = int(LARGURA_PEQ * 0.30), int(LARGURA_PEQ * 0.70)
        y1, y2 = int(ALTURA_PEQ * 0.20), int(ALTURA_PEQ * 0.95)
        m[y1:y2, x1:x2] = False
        self._mascara = m

    def reduzir(self, bgra):
        """bgra: array (h, w, 4) uint8 -> cinza 72x128."""
        if self.gpu:
            try:
                u = cv2.UMat(bgra)
                u = cv2.resize(u, (LARGURA_PEQ, ALTURA_PEQ), interpolation=cv2.INTER_AREA)
                u = cv2.cvtColor(u, cv2.COLOR_BGRA2GRAY)
                return cv2.GaussianBlur(u, (3, 3), 0).get()
            except Exception:  # noqa: BLE001
                self.gpu = False
        p = cv2.resize(bgra, (LARGURA_PEQ, ALTURA_PEQ), interpolation=cv2.INTER_AREA)
        g = cv2.cvtColor(p, cv2.COLOR_BGRA2GRAY)
        return cv2.GaussianBlur(g, (3, 3), 0)

    def movimento(self, bgra):
        """Mudança média na periferia entre este frame e o anterior (0 = congelado)."""
        g = self.reduzir(bgra)
        if self._anterior is None:
            self._anterior = g
            return None
        d = cv2.absdiff(g, self._anterior)
        self._anterior = g
        return float(d[self._mascara].mean())

    def reiniciar(self):
        self._anterior = None


class Piloto:
    """Máquina de estados: corre sempre, pula a cada 3 s, desvia quando o cenário congela."""

    def __init__(self, key_down, key_up, mouse_dx, agora=time.monotonic):
        self._down, self._up, self._mouse, self._agora = key_down, key_up, mouse_dx, agora
        self.base = None  # movimento normal de corrida (aprendido)
        self._seguradas = set()
        self.reiniciar()

    # ---- teclas ----
    def _segurar(self, tecla):
        if tecla not in self._seguradas:
            self._down(tecla)
            self._seguradas.add(tecla)

    def _soltar(self, tecla):
        if tecla in self._seguradas:
            self._up(tecla)
            self._seguradas.discard(tecla)

    def soltar_tudo(self):
        for t in list(self._seguradas):
            self._soltar(t)

    # ---- estado ----
    def reiniciar(self):
        t = self._agora()
        self.soltar_tudo()
        self.proximo_pulo = t + INTERVALO_PULO
        self.fim_pulo = 0.0
        self.fim_manobra = 0.0
        self.ate_julgar = t + GRACA_APOS_VIRAR
        self.parado = 0
        self.lado = random.choice((-1, 1))   # -1 esquerda, +1 direita
        self.ultimas_batidas = []
        self.ultimo_passo = t
        self.fase = "correndo"

    def passo(self, movimento):
        """Chamado a cada quadro. movimento = mudança média da tela (ou None no 1º quadro)."""
        t = self._agora()

        # 1) corre sempre
        self._segurar(TECLA_FRENTE)
        self._segurar(TECLA_CORRER)

        # 2) pulo a cada 3 s (toque curto, sem soltar W/Shift)
        if t >= self.proximo_pulo:
            self._segurar(TECLA_PULAR)
            self.fim_pulo = t + DURACAO_PULO
            self.proximo_pulo += INTERVALO_PULO
            if self.proximo_pulo < t:  # se atrasou muito, não acumula pulos
                self.proximo_pulo = t + INTERVALO_PULO
        if TECLA_PULAR in self._seguradas and t >= self.fim_pulo:
            self._soltar(TECLA_PULAR)

        dt = min(t - self.ultimo_passo, 0.1)
        self.ultimo_passo = t

        # 3) virada em andamento (só mouse; W/Shift continuam apertados)
        if self.fase != "correndo":
            if t >= self.fim_manobra:
                self.fase = "correndo"
                self.parado = 0
                self.ate_julgar = t + GRACA_APOS_VIRAR
            else:
                self._mouse(int(self.lado * MOUSE_PX_POR_SEG * dt))
            return self.fase

        # 4) detecção de parede (limiar adaptativo à velocidade normal da corrida)
        if movimento is None or t < self.ate_julgar:
            return self.fase
        limiar = LIMIAR_PARADO if self.base is None else max(LIMIAR_MINIMO, self.base * FRACAO_PARADO)
        if movimento >= limiar:
            self.base = movimento if self.base is None else 0.95 * self.base + 0.05 * movimento
            self.parado = 0
            return self.fase
        self.parado += 1
        if self.parado >= QUADROS_PARADO:
            self.ultimas_batidas = [x for x in self.ultimas_batidas if t - x < JANELA_REPETIDA]
            self.ultimas_batidas.append(t)
            self._iniciar_virada(t, nivel=len(self.ultimas_batidas))
        return self.fase

    def _iniciar_virada(self, t, nivel):
        # alterna o lado a cada batida; batida repetida = vira mais (até ~180° em canto)
        self.lado = -self.lado
        dur = random.uniform(VIRADA_MIN, VIRADA_MAX)
        if nivel == 2:
            dur = VIRADA_MAX * 1.6
        elif nivel >= 3:
            dur = VIRADA_MAX * 3.0
            self.ultimas_batidas.clear()
        self.fase = "virando"
        self.fim_manobra = t + dur
        self.parado = 0
