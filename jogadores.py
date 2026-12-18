"""
Detecção local dos jogadores por COR: os players usam uniforme laranja.

Acha manchas laranja (camisa + calça + cabelo ficam juntos), filtra pelo
tamanho/formato de uma pessoa e descarta o SEU personagem (a mancha grande que
encosta na parte de baixo da tela). Só enxerga o que aparece na tela; não vê
através de parede.
"""
import cv2
import numpy as np

# o que conta como "laranja do uniforme" (HSV do OpenCV: matiz 0-179)
LARANJA_MATIZ_MIN, LARANJA_MATIZ_MAX = 7, 24
LARANJA_SAT_MIN, LARANJA_VAL_MIN = 140, 90

ALTURA_MIN = 0.045      # pessoa precisa ter pelo menos 4,5% da altura da tela
PROPORCAO_MIN, PROPORCAO_MAX = 0.6, 6.0   # altura/largura aceitas
PREENCHIMENTO_MIN = 0.22                  # quanto da caixa é laranja de fato

# seu personagem: mancha grande que chega na parte de baixo da tela
PROPRIO_BASE_MIN = 0.82
PROPRIO_X = (0.10, 0.72)


def mascara_laranja(img):
    bgr = np.ascontiguousarray(img[..., :3])
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    return ((hue >= LARANJA_MATIZ_MIN) & (hue <= LARANJA_MATIZ_MAX)
            & (sat >= LARANJA_SAT_MIN) & (val >= LARANJA_VAL_MIN))


def blobs_laranja(img):
    """img BGR/BGRA -> [(x1,y1,x2,y2,preenchimento)] em frações 0-1 (todas as manchas de pessoa)."""
    h, w = img.shape[:2]
    m = mascara_laranja(img).astype(np.uint8) * 255
    # fecha buracos na vertical: junta cabeça, camisa e calça numa mancha só
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (max(3, w // 80), max(5, h // 14)))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    n, _, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    saida = []
    for i in range(1, n):
        x, y, bw, bh, area = (int(v) for v in st[i])
        if bw < 2 or bh / h < ALTURA_MIN:
            continue
        prop = bh / bw
        if not (PROPORCAO_MIN <= prop <= PROPORCAO_MAX):
            continue
        preench = area / float(bw * bh)
        if preench < PREENCHIMENTO_MIN:
            continue
        saida.append((x / w, y / h, (x + bw) / w, (y + bh) / h, min(1.0, preench)))
    return saida


def separar_proprio(blobs):
    """Devolve (proprio_ou_None, outros). O próprio = maior mancha colada na base da tela."""
    cand = [b for b in blobs if b[3] >= PROPRIO_BASE_MIN
            and PROPRIO_X[0] <= (b[0] + b[2]) / 2 <= PROPRIO_X[1]]
    if not cand:
        return None, list(blobs)
    proprio = max(cand, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
    return proprio, [b for b in blobs if b is not proprio]


class DetectorJogadores:
    """Mesma interface de antes: detectar(bgra) -> [(x1,y1,x2,y2,conf)]."""

    modo = "cor laranja"
    LARGURA, ALTURA = 480, 270

    def detectar(self, bgra):
        peq = cv2.resize(bgra, (self.LARGURA, self.ALTURA), interpolation=cv2.INTER_AREA)
        _, outros = separar_proprio(blobs_laranja(peq))
        return outros
