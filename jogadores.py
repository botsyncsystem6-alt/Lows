"""
Detecção local de jogadores.

MODO POSE (preferido): usa o modelo YOLOv8-pose (arquivo yolov8n-pose.onnx), que
reconhece o FORMATO do corpo, então acha jogador de qualquer roupa (azul escuro,
preto, verde...) e não confunde com grama, parede etc. Dá também os 17 pontos do
corpo, usados pra desenhar o esqueleto de palitos.
O modelo é gerado e embutido no .exe pelo GitHub Actions (veja build.yml). Também
pode ficar ao lado do .exe.

MODO COR (reserva, se não houver modelo): acha manchas do uniforme laranja.

Só enxerga o que aparece na tela; não vê através de parede.
"""
import os
import sys
import threading
import time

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


# =====================================================================
#  MODO POSE (YOLOv8-pose via OpenCV DNN, GPU/OpenCL quando existir)
# =====================================================================
NOME_MODELO = "yolov8n-pose.onnx"
TAM_ENTRADA = 480            # precisa ser o mesmo imgsz usado na exportação
CONFIANCA_MIN = 0.45
NMS_LIMIAR = 0.45
KP_CONF_MIN = 0.30

# pares de pontos COCO que formam os "palitos"
OSSOS = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12),
         (11, 13), (13, 15), (12, 14), (14, 16), (0, 1), (0, 2), (1, 3), (2, 4)]


def achar_modelo():
    pastas = []
    if getattr(sys, "_MEIPASS", None):
        pastas.append(sys._MEIPASS)
    if getattr(sys, "frozen", False):
        pastas.append(os.path.dirname(sys.executable))
    pastas += [os.getcwd(), os.path.dirname(os.path.abspath(__file__))]
    for p in pastas:
        f = os.path.join(p, NOME_MODELO)
        if os.path.isfile(f):
            return f
    return None


def interpretar_pose(saida, largura, altura, tam=TAM_ENTRADA, conf_min=CONFIANCA_MIN):
    """Saída YOLOv8-pose (1, 56, N) -> [(x1,y1,x2,y2,conf,kps(17,3))] em frações da imagem original."""
    a = np.squeeze(saida)
    if a.ndim != 2:
        return []
    if a.shape[0] == 56 and a.shape[1] != 56:
        a = a.T                                   # (N, 56)
    a = a[a[:, 4] >= conf_min]
    if len(a) == 0:
        return []
    esc = min(tam / largura, tam / altura)
    nw, nh = largura * esc, altura * esc
    px, py = (tam - nw) / 2.0, (tam - nh) / 2.0   # margem do letterbox
    boxes = [[float(r[0] - r[2] / 2), float(r[1] - r[3] / 2), float(r[2]), float(r[3])] for r in a]
    idx = cv2.dnn.NMSBoxes(boxes, [float(c) for c in a[:, 4]], conf_min, NMS_LIMIAR)
    saida_l = []
    for i in np.array(idx).flatten():
        x, y, w, h = boxes[i]
        kps = a[i, 5:5 + 51].reshape(17, 3).astype(np.float32).copy()
        kps[:, 0] = (kps[:, 0] - px) / nw
        kps[:, 1] = (kps[:, 1] - py) / nh
        saida_l.append((float(np.clip((x - px) / nw, 0, 1)), float(np.clip((y - py) / nh, 0, 1)),
                        float(np.clip((x + w - px) / nw, 0, 1)), float(np.clip((y + h - py) / nh, 0, 1)),
                        float(a[i, 4]), kps))
    return saida_l


class DetectorPose:
    def __init__(self, caminho):
        self.net = cv2.dnn.readNetFromONNX(caminho)
        self.gpu = False
        try:
            cv2.ocl.setUseOpenCL(True)
            if cv2.ocl.haveOpenCL():
                self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
                self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_OPENCL)
                self.gpu = True
        except Exception:  # noqa: BLE001
            self.gpu = False
        self.modo = "esqueleto/pose (" + ("GPU" if self.gpu else "CPU") + ")"
        self._testar()

    def _testar(self):
        try:
            self.detectar(np.zeros((90, 160, 4), np.uint8))
        except Exception:  # noqa: BLE001
            if self.gpu:   # GPU falhou: volta pra CPU
                self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
                self.gpu = False
                self.modo = "esqueleto/pose (CPU)"
                self.detectar(np.zeros((90, 160, 4), np.uint8))
            else:
                raise

    def detectar(self, bgra):
        h, w = bgra.shape[:2]
        esc = min(TAM_ENTRADA / w, TAM_ENTRADA / h)
        nw, nh = max(1, round(w * esc)), max(1, round(h * esc))
        px, py = (TAM_ENTRADA - nw) // 2, (TAM_ENTRADA - nh) // 2
        bgr = cv2.cvtColor(cv2.resize(bgra, (nw, nh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGRA2BGR)
        tela = np.full((TAM_ENTRADA, TAM_ENTRADA, 3), 114, np.uint8)
        tela[py:py + nh, px:px + nw] = bgr
        self.net.setInput(cv2.dnn.blobFromImage(tela, 1 / 255.0, (TAM_ENTRADA, TAM_ENTRADA), swapRB=True))
        pessoas = interpretar_pose(self.net.forward(), w, h)
        _, outras = separar_proprio(pessoas)       # tira o seu personagem
        return outras


class DetectorCor:
    """Reserva: sem modelo, marca manchas laranja (caixa, sem esqueleto)."""
    modo = "cor laranja (sem modelo)"
    LARGURA, ALTURA = 480, 270

    def detectar(self, bgra):
        peq = cv2.resize(bgra, (self.LARGURA, self.ALTURA), interpolation=cv2.INTER_AREA)
        _, outros = separar_proprio(blobs_laranja(peq))
        return [(b[0], b[1], b[2], b[3], b[4], None) for b in outros]


def criar_detector():
    caminho = achar_modelo()
    if caminho:
        try:
            return DetectorPose(caminho)
        except Exception:  # noqa: BLE001
            pass
    return DetectorCor()


# =====================================================================
#  Rastreador: suaviza, não deixa piscar e prevê o movimento entre detecções
# =====================================================================
PERSISTENCIA = 0.30      # segundos mantendo o jogador depois que a detecção some
SUAVIZAR = 0.65          # 0-1: quanto da detecção nova entra (maior = mais ágil, menor = mais suave)
MAX_EXTRAPOLAR = 0.15    # segundos máximos de previsão de movimento


def _iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    uni = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / uni if uni > 0 else 0.0


class _Trilha:
    def __init__(self, det, t):
        self.caixa = np.array(det[:4], np.float32)
        self.kps = None if det[5] is None else det[5].copy()
        self.conf = det[4]
        self.t = t
        self.hits = 1
        self.vel = np.zeros(2, np.float32)


class Rastreador:
    def __init__(self):
        self.trilhas = []
        self._lock = threading.Lock()

    def atualizar(self, deteccoes, t=None):
        t = time.monotonic() if t is None else t
        with self._lock:
            livres = list(range(len(deteccoes)))
            for tr in self.trilhas:
                melhor, iou_m = None, 0.15
                for i in livres:
                    v = _iou(tr.caixa, deteccoes[i][:4])
                    if v > iou_m:
                        melhor, iou_m = i, v
                if melhor is None:
                    continue
                livres.remove(melhor)
                d = deteccoes[melhor]
                dt = max(1e-3, t - tr.t)
                novo = np.array(d[:4], np.float32)
                c_ant = (tr.caixa[:2] + tr.caixa[2:]) / 2
                tr.caixa = SUAVIZAR * novo + (1 - SUAVIZAR) * tr.caixa
                c_nov = (tr.caixa[:2] + tr.caixa[2:]) / 2
                tr.vel = 0.5 * tr.vel + 0.5 * (c_nov - c_ant) / dt
                if d[5] is not None:
                    if tr.kps is None:
                        tr.kps = d[5].copy()
                    else:
                        bom = d[5][:, 2] >= KP_CONF_MIN
                        tr.kps[bom, :2] = SUAVIZAR * d[5][bom, :2] + (1 - SUAVIZAR) * tr.kps[bom, :2]
                        tr.kps[:, 2] = d[5][:, 2]
                tr.conf, tr.t, tr.hits = d[4], t, tr.hits + 1
            for i in livres:
                self.trilhas.append(_Trilha(deteccoes[i], t))
            self.trilhas = [tr for tr in self.trilhas if t - tr.t <= PERSISTENCIA]

    def instantaneo(self, t=None):
        """Lista de (caixa(4), kps ou None) já com a previsão de movimento aplicada."""
        t = time.monotonic() if t is None else t
        saida = []
        with self._lock:
            for tr in self.trilhas:
                if tr.hits < 2 and tr.conf < 0.7:      # ainda não confirmado
                    continue
                dt = min(max(0.0, t - tr.t), MAX_EXTRAPOLAR)
                desloc = tr.vel * dt
                caixa = tr.caixa + np.array([desloc[0], desloc[1], desloc[0], desloc[1]], np.float32)
                kps = None
                if tr.kps is not None:
                    kps = tr.kps.copy()
                    kps[:, 0] += desloc[0]
                    kps[:, 1] += desloc[1]
                saida.append((caixa, kps))
        return saida
