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

import jogadores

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

# Teclas: só W, Shift, Espaço e A/D (pra desviar). Nada de mouse (mexe na câmera)
# nem setas (abrem emote/menu no servidor RP).
VIRADA_MIN, VIRADA_MAX = 0.30, 0.50   # quanto tempo segura A ou D junto com o W
JANELA_REPETIDA = 3.0                 # bateu de novo dentro disso = vira mais

TECLA_FRENTE, TECLA_CORRER = "w", "shiftleft"
TECLA_ESQ, TECLA_DIR = "a", "d"
TECLA_PULAR = "space"

# --- tecla E quando aparece vermelho ---
TECLA_E = "e"
INTERVALO_E = 0.20          # aperta E a cada 0,2 s enquanto tiver vermelho
DURACAO_E = 0.05
FRACAO_VERMELHO = 0.0015    # % da área analisada que precisa ser vermelha (0.0015 = 0,15%)
# área da tela analisada (fração da largura/altura): evita HUD nos cantos/bordas
ROI_VERMELHO = (0.10, 0.10, 0.80, 0.85)   # x1, y1, x2, y2
# o que conta como "vermelho" (HSV do OpenCV: matiz 0-179)
VERMELHO_MATIZ_MAX, VERMELHO_SAT_MIN, VERMELHO_VAL_MIN = 6, 170, 130

# --- ir em direção ao vermelho ---
ZONA_MORTA = 0.06           # vermelho dentro de ±6% do centro da tela = "de frente", só anda reto
FRACAO_CHEGOU = 0.02        # vermelho ocupa >= 2% da área analisada e centralizado = chegou: para e só aperta E
MEMORIA_ALVO = 0.35         # segundos lembrando do vermelho depois que some (evita tremedeira)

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
        self.pequeno = None   # último frame reduzido em cor (BGRA), usado na detecção de vermelho
        # máscara: 1 na periferia, 0 no miolo (boneco)
        m = np.ones((ALTURA_PEQ, LARGURA_PEQ), dtype=bool)
        x1, x2 = int(LARGURA_PEQ * 0.30), int(LARGURA_PEQ * 0.70)
        y1, y2 = int(ALTURA_PEQ * 0.20), int(ALTURA_PEQ * 0.95)
        m[y1:y2, x1:x2] = False
        self._mascara = m

    def reduzir(self, bgra):
        """bgra: array (h, w, 4) uint8 -> cinza 72x128 (e guarda a versão colorida)."""
        if self.gpu:
            try:
                u = cv2.resize(cv2.UMat(bgra), (LARGURA_PEQ, ALTURA_PEQ), interpolation=cv2.INTER_AREA)
                self.pequeno = u.get()
                g = cv2.cvtColor(u, cv2.COLOR_BGRA2GRAY)
                return cv2.GaussianBlur(g, (3, 3), 0).get()
            except Exception:  # noqa: BLE001
                self.gpu = False
        p = cv2.resize(bgra, (LARGURA_PEQ, ALTURA_PEQ), interpolation=cv2.INTER_AREA)
        self.pequeno = p
        g = cv2.cvtColor(p, cv2.COLOR_BGRA2GRAY)
        return cv2.GaussianBlur(g, (3, 3), 0)

    def proprio(self, margem=0.04):
        """Caixa (frações) do SEU personagem laranja, ou None. Usada pra não confundir o cabelo ruivo com vermelho."""
        if self.pequeno is None:
            return None
        p, _ = jogadores.separar_proprio(jogadores.blobs_laranja(self.pequeno))
        if p is None:
            return None
        return (max(0, p[0] - margem), max(0, p[1] - margem), min(1, p[2] + margem), min(1, p[3] + margem))

    def vermelho(self, excluir=None):
        """(fração 0-1 da área analisada que é vermelha, x do centro do vermelho 0-1 ou None)."""
        if self.pequeno is None:
            return 0.0, None
        h, w = self.pequeno.shape[:2]
        hsv = cv2.cvtColor(np.ascontiguousarray(self.pequeno[..., :3]), cv2.COLOR_BGR2HSV)
        hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        verm = ((hue <= VERMELHO_MATIZ_MAX) | (hue >= 179 - VERMELHO_MATIZ_MAX)) \
            & (sat >= VERMELHO_SAT_MIN) & (val >= VERMELHO_VAL_MIN)
        x1, y1, x2, y2 = ROI_VERMELHO
        roi = np.zeros((h, w), dtype=bool)
        roi[int(h * y1):int(h * y2), int(w * x1):int(w * x2)] = True
        area_roi = roi.sum()
        valido = roi.copy()
        for ex1, ey1, ex2, ey2 in (excluir or []):
            valido[int(h * ey1):int(np.ceil(h * ey2)), int(w * ex1):int(np.ceil(w * ex2))] = False
        verm &= valido
        n = int(verm.sum())
        if n == 0:
            return 0.0, None
        xs = np.nonzero(verm)[1]
        return n / float(area_roi), float(xs.mean()) / w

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

    def __init__(self, key_down, key_up, agora=time.monotonic):
        self._down, self._up, self._agora = key_down, key_up, agora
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
        self.proximo_e = 0.0
        self.fim_e = 0.0
        self.lado = random.choice((TECLA_ESQ, TECLA_DIR))
        self.ultimas_batidas = []
        self.ultimo_passo = t
        self.fase = "correndo"
        self.alvo_vis = None
        self.t_alvo = 0.0

    def passo(self, movimento, alvo=None):
        """Chamado a cada quadro.
        movimento = mudança média da tela (ou None no 1º quadro).
        alvo = (x_do_vermelho 0-1, fração de vermelho) quando há vermelho, senão None."""
        t = self._agora()

        # 0) vermelho: lembra um instante pra não tremer quando some por 1 quadro
        if alvo is not None:
            self.alvo_vis, self.t_alvo = alvo, t
        elif self.alvo_vis is not None and t - self.t_alvo < MEMORIA_ALVO:
            alvo = self.alvo_vis
        else:
            self.alvo_vis = None
        vermelho = alvo is not None
        chegou = False
        quer = None
        if vermelho:
            erro = alvo[0] - 0.5
            quer = TECLA_ESQ if erro < -ZONA_MORTA else TECLA_DIR if erro > ZONA_MORTA else None
            chegou = quer is None and alvo[1] >= FRACAO_CHEGOU

        # 1) corre sempre (menos quando já chegou no vermelho)
        if chegou:
            self._soltar(TECLA_FRENTE)
            self._soltar(TECLA_CORRER)
        else:
            self._segurar(TECLA_FRENTE)
            self._segurar(TECLA_CORRER)

        # 2) pulo a cada 3 s (toque curto, sem soltar W/Shift)
        if t >= self.proximo_pulo and not chegou:
            self._segurar(TECLA_PULAR)
            self.fim_pulo = t + DURACAO_PULO
            self.proximo_pulo += INTERVALO_PULO
            if self.proximo_pulo < t:  # se atrasou muito, não acumula pulos
                self.proximo_pulo = t + INTERVALO_PULO
        if TECLA_PULAR in self._seguradas and t >= self.fim_pulo:
            self._soltar(TECLA_PULAR)

        # 2b) tecla E em toques repetidos enquanto tem vermelho na tela
        if vermelho and t >= self.proximo_e:
            self._segurar(TECLA_E)
            self.fim_e = t + DURACAO_E
            self.proximo_e = t + INTERVALO_E
        if TECLA_E in self._seguradas and (t >= self.fim_e or not vermelho):
            self._soltar(TECLA_E)

        # 2c) em direção ao vermelho: tem prioridade sobre desviar de parede
        if vermelho:
            if self.fase != "correndo":
                self.fase = "correndo"
            for k in (TECLA_ESQ, TECLA_DIR):
                if k != quer:
                    self._soltar(k)
            if quer:
                self._segurar(quer)
            self.parado = 0
            self.ate_julgar = t + GRACA_APOS_VIRAR
            return "chegou: só E" if chegou else "indo ao vermelho"
        elif self.fase == "correndo":
            self._soltar(TECLA_ESQ)   # sem alvo e sem manobra: solta o volante
            self._soltar(TECLA_DIR)

        # 3) virada em andamento (A ou D junto com W/Shift, que continuam apertados)
        if self.fase != "correndo":
            if t >= self.fim_manobra:
                self._soltar(self.lado)
                self.fase = "correndo"
                self.parado = 0
                self.ate_julgar = t + GRACA_APOS_VIRAR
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
        self.lado = TECLA_DIR if self.lado == TECLA_ESQ else TECLA_ESQ
        dur = random.uniform(VIRADA_MIN, VIRADA_MAX)
        if nivel == 2:
            dur = VIRADA_MAX * 1.6
        elif nivel >= 3:
            dur = VIRADA_MAX * 3.0
            self.ultimas_batidas.clear()
        self._segurar(self.lado)
        self.fase = "virando"
        self.fim_manobra = t + dur
        self.parado = 0
