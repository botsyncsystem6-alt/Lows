"""
Rastreador com FILTRO DE KALMAN (VER PLAYERS).

Cada jogador vira uma "trilha". Cada coordenada da trilha (4 da caixa + 17 pontos do
corpo x 2) tem um filtro de Kalman de velocidade constante (posição + velocidade):

- prever: entre uma detecção e outra o filtro anda sozinho (a velocidade vai
  sumindo aos poucos, pra não "fugir" quando a detecção falha);
- corrigir: cada detecção nova corrige a posição e a velocidade. O ruído da medida
  de cada ponto depende da CONFIANÇA dele: ponto incerto quase não puxa o esqueleto,
  ponto fraco demais (abaixo de KP_CONF_MIN) é ignorado.

Resultado: o esqueleto fica firme (sem tremer) e acompanha o movimento mesmo entre
detecções, sem o atraso de uma média simples. É a mesma interface do Rastreador
antigo: atualizar(dets) e instantaneo(t).
"""
import math
import threading
import time

import numpy as np

KP_CONF_MIN = 0.25        # ponto do corpo usado (longe o modelo tem menos certeza de cada ponto)

# --- ajustes do filtro (unidades: fração da tela) ---
RUIDO_CAIXA = 0.004        # desvio da medida da caixa
RUIDO_PONTO = 0.005        # desvio da medida de um ponto do corpo (com confiança 1.0)
ACELERACAO = 6.0           # quanto o alvo pode mudar de velocidade (tela/s²): maior = mais ágil, menor = mais liso
VEL_INICIAL = 1.0          # incerteza inicial da velocidade
TAU_VELOCIDADE = 0.6       # s: a velocidade estimada some com essa constante quando não há detecção
IOU_MIN = 0.15
PERSISTENCIA = 0.45        # s mantendo a trilha sem detecção (player longe falha mais: não pisca)
MAX_EXTRAPOLAR = 0.15      # s máximos de previsão pro desenho
DIST_FATOR = 0.8           # sem IoU (caixa pequena andando): vale se o centro andou menos que isso x altura
ASPECTO = 1.78             # largura/altura da tela, pra distância em frações ficar em escala real
SEM_MEDIDA = 1e9           # "ruído infinito": coordenada ignorada na correção


class FiltroCV:
    """n filtros de Kalman independentes (posição, velocidade), vetorizados."""

    def __init__(self, z0, r0):
        z0 = np.asarray(z0, np.float64)
        n = z0.size
        self.x = z0.copy()
        self.v = np.zeros(n)
        self.p00 = np.asarray(r0, np.float64) * np.ones(n)
        self.p01 = np.zeros(n)
        self.p11 = np.full(n, VEL_INICIAL)

    def prever(self, dt, q=ACELERACAO ** 2, tau=TAU_VELOCIDADE):
        if dt <= 0:
            return
        d = np.exp(-dt / tau)
        g = tau * (1 - d)                       # quanto a velocidade (que vai decaindo) rende de posição
        p00 = self.p00 + 2 * g * self.p01 + g * g * self.p11
        p01 = d * (self.p01 + g * self.p11)
        p11 = d * d * self.p11
        self.p00 = p00 + q * dt ** 4 / 4
        self.p01 = p01 + q * dt ** 3 / 2
        self.p11 = p11 + q * dt ** 2
        self.x = self.x + self.v * g
        self.v = self.v * d

    def corrigir(self, z, r):
        s = self.p00 + r
        k0, k1 = self.p00 / s, self.p01 / s
        y = np.asarray(z, np.float64) - self.x
        self.x += k0 * y
        self.v += k1 * y
        self.p11 = self.p11 - k1 * self.p01
        self.p00 = self.p00 - k0 * self.p00
        self.p01 = self.p01 - k0 * self.p01

    def projetar(self, dt, tau=TAU_VELOCIDADE):
        """Posição daqui a dt segundos, sem alterar o filtro (usado só pra desenhar)."""
        return self.x + self.v * (tau * (1 - np.exp(-dt / tau)))


def _iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    uni = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / uni if uni > 0 else 0.0


def _medida(det):
    """(z, r, confs) de uma detecção (x1,y1,x2,y2,conf,kps|None)."""
    caixa = np.array(det[:4], np.float64)
    kps = det[5]
    if kps is None:
        return caixa, np.full(4, RUIDO_CAIXA ** 2), None
    kps = np.asarray(kps, np.float64)
    z = np.concatenate([caixa, kps[:, :2].reshape(-1)])
    conf = np.clip(kps[:, 2], 0.0, 1.0)
    r_pt = np.where(conf >= KP_CONF_MIN, (RUIDO_PONTO / np.maximum(conf, 0.3)) ** 2, SEM_MEDIDA)
    r = np.concatenate([np.full(4, RUIDO_CAIXA ** 2), np.repeat(r_pt, 2)])
    return z, r, conf


class _Trilha:
    def __init__(self, det, t):
        z, r, conf = _medida(det)
        if conf is not None:   # ponto fraco na criação: começa na caixa, não em lixo
            fraco = np.repeat(conf < KP_CONF_MIN, 2)
            cx, cy = (z[0] + z[2]) / 2, (z[1] + z[3]) / 2
            z = z.copy()
            z[4:][fraco] = np.tile([cx, cy], 17)[fraco]
        self.f = FiltroCV(z, np.minimum(r, 1.0))
        self.conf_pontos = conf
        self.conf = det[4]
        self.t_estado = t
        self.t_visto = t
        self.hits = 1


class RastreadorKalman:
    def __init__(self):
        self.trilhas = []
        self._lock = threading.Lock()

    def atualizar(self, deteccoes, t=None, contar=True):
        """t = instante em que o QUADRO foi capturado (não o fim da inferência): o filtro corrige a posição
        naquele instante e o desenho já sai projetado pro agora, compensando o tempo da IA.
        contar=False: reaproveita a mesma imagem (2ª etapa dos recortes), não conta como nova confirmação."""
        t = time.monotonic() if t is None else t
        with self._lock:
            for tr in self.trilhas:                 # 1) prever todas até agora
                tr.f.prever(t - tr.t_estado)
                tr.t_estado = t
            livres = list(range(len(deteccoes)))
            for tr in self.trilhas:                 # 2) associar por IoU (caixa prevista x detecção)
                melhor, iou_m = None, IOU_MIN
                for i in livres:
                    v = _iou(tr.f.x[:4], deteccoes[i][:4])
                    if v > iou_m:
                        melhor, iou_m = i, v
                if melhor is None:                  # caixa pequena (longe) quase não tem IoU: tenta pela distância
                    bx = tr.f.x[:4]
                    alt = max(1e-3, bx[3] - bx[1])
                    c0 = ((bx[0] + bx[2]) / 2 * ASPECTO, (bx[1] + bx[3]) / 2)
                    dmin = DIST_FATOR * alt
                    for i in livres:
                        d = deteccoes[i]
                        dist = math.hypot((d[0] + d[2]) / 2 * ASPECTO - c0[0], (d[1] + d[3]) / 2 - c0[1])
                        if dist < dmin:
                            melhor, dmin = i, dist
                if melhor is None:
                    continue
                livres.remove(melhor)
                d = deteccoes[melhor]
                z, r, conf = _medida(d)
                n = tr.f.x.size
                if z.size < n:        # detecção só com caixa numa trilha com pontos: mantém os pontos
                    z = np.concatenate([z, tr.f.x[z.size:]])
                    r = np.concatenate([r, np.full(n - r.size, SEM_MEDIDA)])
                elif z.size > n:      # trilha só de caixa recebendo pontos: usa só a caixa
                    z, r, conf = z[:n], r[:n], None
                if conf is not None:
                    tr.conf_pontos = conf
                tr.f.corrigir(z, r)
                tr.conf, tr.t_visto, tr.hits = d[4], t, tr.hits + (1 if contar else 0)
            for i in livres:                        # 3) detecção sem trilha = trilha nova
                self.trilhas.append(_Trilha(deteccoes[i], t))
            self.trilhas = [tr for tr in self.trilhas if t - tr.t_visto <= PERSISTENCIA]

    def instantaneo(self, t=None):
        """[(caixa(4), kps(17,3) ou None)] já projetados pro instante t (suave, sem piscar)."""
        t = time.monotonic() if t is None else t
        saida = []
        with self._lock:
            for tr in self.trilhas:
                if tr.hits < 2 and tr.conf < 0.7:   # ainda não confirmado
                    continue
                dt = min(max(0.0, t - tr.t_estado), MAX_EXTRAPOLAR)
                x = tr.f.projetar(dt)
                caixa = x[:4].astype(np.float32)
                kps = None
                if tr.conf_pontos is not None and x.size == 38:
                    kps = np.empty((17, 3), np.float32)
                    kps[:, :2] = x[4:].reshape(17, 2)
                    kps[:, 2] = tr.conf_pontos
                saida.append((caixa, kps))
        return saida
