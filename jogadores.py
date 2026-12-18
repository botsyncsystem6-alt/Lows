"""
Detecção local de jogadores (esqueleto / caixa), tudo na placa de vídeo.

Usa o modelo YOLOv8-pose (arquivo yolov8n-pose.onnx), que reconhece o FORMATO do
corpo: acha jogador de qualquer roupa/cor e dá os 17 pontos do corpo pro esqueleto.
Roda via ONNX Runtime + DirectML (GPU NVIDIA, AMD ou Intel). Se isso não existir,
tenta OpenCV com OpenCL, e só em último caso a CPU.

Só o MODELO decide o que é jogador (formato do corpo). Não há detecção por cor: placas,
cartazes e roupas coloridas não viram caixa. Seu próprio personagem é filtrado pela posição
na tela (câmera em 3ª pessoa). Sem o modelo, o app avisa o motivo em vez de chutar.

O desenho do overlay (verde) é apagado do quadro antes da detecção, pra IA não
"ver" o próprio esqueleto e prender um fantasma na tela.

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
#  POSE (YOLOv8-pose) na GPU: ONNX Runtime + DirectML -> OpenCV OpenCL -> CPU
# =====================================================================
NOME_MODELO = "yolov8n-pose.onnx"
TAM_ENTRADA = 640            # só vale se o modelo não informar o tamanho dele
CONFIANCA_MIN = 0.55
NMS_LIMIAR = 0.45
KP_CONF_MIN = 0.35
PONTOS_MIN = 8               # a pessoa precisa ter pelo menos 8 pontos do corpo visíveis (filtra falso positivo)
ALTURA_MIN_POSE = 0.04       # altura mínima da caixa (fração da tela)
PROP_MIN_POSE = 0.55         # altura/largura mínima da caixa

# cor do desenho do overlay (a mesma do app) -> apagada do quadro antes de detectar
COR_OVERLAY_RGB = (0, 255, 85)
_TOL = 18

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


def plausivel(det):
    """Descarta o que não parece gente: poucos pontos do corpo, muito pequeno ou muito 'achatado'."""
    x1, y1, x2, y2, _, kps = det
    bh, bw = y2 - y1, x2 - x1
    if bh < ALTURA_MIN_POSE or bw <= 0 or bh / bw < PROP_MIN_POSE:
        return False
    if kps is not None:
        ok = kps[:, 2] >= KP_CONF_MIN
        if int(ok.sum()) < PONTOS_MIN:
            return False
        if not ok[0:5].any() or not ok[5:7].any():      # precisa de cabeça E ombro
            return False
        # esqueleto "solto" (pontos muito fora da caixa) = detecção torta/fantasma
        mx, my = 0.15 * bw + 0.01, 0.15 * bh + 0.01
        px, py = kps[ok, 0], kps[ok, 1]
        if (px < x1 - mx).any() or (px > x2 + mx).any() or (py < y1 - my).any() or (py > y2 + my).any():
            return False
    return True


def apagar_overlay(bgra, bgr_pequeno):
    """Remove do quadro reduzido o desenho verde do nosso overlay (inpaint), pra IA não detectá-lo.
    Procura o verde só em 1 a cada 2 pixels (os traços do overlay têm 3 px, então aparecem): 4x mais leve."""
    r, g, b = COR_OVERLAY_RGB
    lo = (max(0, b - _TOL), max(0, g - _TOL), max(0, r - _TOL), 0)
    hi = (min(255, b + _TOL), min(255, g + _TOL), min(255, r + _TOL), 255)
    m = cv2.inRange(bgra[::2, ::2], lo, hi)
    if cv2.countNonZero(m) == 0:
        return bgr_pequeno
    h, w = bgr_pequeno.shape[:2]
    m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
    m = cv2.dilate(m, np.ones((5, 5), np.uint8))
    return cv2.inpaint(bgr_pequeno, m, 2, cv2.INPAINT_NS)


# =====================================================================
#  Filtro do SEU personagem (câmera em 3ª pessoa: ele fica embaixo, no meio-esquerda)
# =====================================================================
PROPRIO_BASE_POSE = 0.80          # caixa que encosta embaixo da tela = é você
PROPRIO_X_POSE = (0.08, 0.75)
PROPRIO_ALTURA_MIN = 0.18
PROPRIO_ZONA = (0.12, 0.62, 0.75, 1.0)   # centro de caixa aqui dentro = seu corpo/arma, nunca é alvo
PROPRIO_MARGEM = (0.08, 0.10, 0.04)   # quanto aumentar a caixa do seu boneco: laterais, topo, base (braço/arma)
PROPRIO_COBERTURA = 0.60          # detecção com 60%+ da área dentro do seu corpo = fantasma


def filtrar_proprio(dets):
    """Tira o seu personagem e qualquer 'fantasma' colado nele. dets = [(x1,y1,x2,y2,conf,kps)].
    Inimigo logo atrás de você na linha da mira continua valendo (só cai o que está DENTRO do seu corpo)."""
    donos = []
    for d in dets:
        cx = (d[0] + d[2]) / 2
        if d[3] >= PROPRIO_BASE_POSE and PROPRIO_X_POSE[0] <= cx <= PROPRIO_X_POSE[1] \
                and (d[3] - d[1]) >= PROPRIO_ALTURA_MIN:
            donos.append(d)
    zonas = []
    ml, mt, mb = PROPRIO_MARGEM
    for o in donos:
        w, h = o[2] - o[0], o[3] - o[1]
        zonas.append((o[0] - ml * w, o[1] - mt * h, o[2] + ml * w, o[3] + mb * h))
    zx1, zy1, zx2, zy2 = PROPRIO_ZONA
    saida = []
    for d in dets:
        if any(d is o for o in donos):
            continue
        cx, cy = (d[0] + d[2]) / 2, (d[1] + d[3]) / 2
        if zx1 <= cx <= zx2 and zy1 <= cy <= zy2:
            continue
        area = max(1e-9, (d[2] - d[0]) * (d[3] - d[1]))
        dentro = False
        for z in zonas:
            if z[0] <= cx <= z[2] and z[1] <= cy <= z[3]:
                dentro = True
                break
            iw, ih = min(d[2], z[2]) - max(d[0], z[0]), min(d[3], z[3]) - max(d[1], z[1])
            if iw > 0 and ih > 0 and iw * ih / area >= PROPRIO_COBERTURA:
                dentro = True
                break
        if not dentro:
            saida.append(d)
    return saida


class DetectorPose:
    def __init__(self, caminho):
        self.tam = TAM_ENTRADA
        self.sess = self.net = None
        self.gpu = False
        self.rotulo = ""
        erros = []
        try:
            self._abrir_ort(caminho)
        except Exception as e:  # noqa: BLE001
            erros.append(f"onnxruntime: {e}")
            try:
                self._abrir_opencv(caminho)
            except Exception as e2:  # noqa: BLE001
                erros.append(f"opencv: {e2}")
                raise RuntimeError(" | ".join(erros))
        self.modo = f"esqueleto/pose ({self.rotulo})"

    # ---- ONNX Runtime (DirectML = GPU de qualquer marca no Windows) ----
    def _abrir_ort(self, caminho):
        import onnxruntime as ort
        disp = ort.get_available_providers()
        pref = [p for p in ("DmlExecutionProvider", "CUDAExecutionProvider") if p in disp]
        tentativas = ([pref + ["CPUExecutionProvider"]] if pref else []) + [["CPUExecutionProvider"]]
        ultimo = None
        for provs in tentativas:
            try:
                so = ort.SessionOptions()
                so.enable_mem_pattern = False                 # exigência do DirectML
                so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
                sess = ort.InferenceSession(caminho, so, providers=provs)
                ent = sess.get_inputs()[0]
                dims = [d for d in ent.shape[-2:] if isinstance(d, int)]
                self.tam = dims[0] if len(dims) == 2 and dims[0] == dims[1] else TAM_ENTRADA
                self.sess, self.entrada = sess, ent.name
                self.usa_ort = True
                self._testar()
                prov = sess.get_providers()[0]
                self.gpu = prov != "CPUExecutionProvider"
                nomes = {"DmlExecutionProvider": "GPU DirectML", "CUDAExecutionProvider": "GPU CUDA"}
                self.rotulo = nomes.get(prov, "CPU")
                return
            except Exception as e:  # noqa: BLE001
                ultimo, self.sess = e, None
        raise ultimo

    # ---- reserva: OpenCV DNN (OpenCL) ----
    def _abrir_opencv(self, caminho):
        self.usa_ort = False
        self.net = cv2.dnn.readNetFromONNX(caminho)
        self.tam = TAM_ENTRADA
        self.gpu = False
        try:
            cv2.ocl.setUseOpenCL(True)
            if cv2.ocl.haveOpenCL():
                self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
                self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_OPENCL)
                self.gpu = True
        except Exception:  # noqa: BLE001
            self.gpu = False
        try:
            self._testar()
        except Exception:  # noqa: BLE001
            if not self.gpu:
                raise
            self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
            self.gpu = False
            self._testar()
        self.rotulo = "GPU OpenCL" if self.gpu else "CPU"

    def _testar(self):
        self.detectar(np.zeros((90, 160, 4), np.uint8))

    def _inferir(self, blob):
        if self.usa_ort:
            return self.sess.run(None, {self.entrada: blob})[0]
        self.net.setInput(blob)
        return self.net.forward()

    def detectar(self, bgra):
        h, w = bgra.shape[:2]
        t = self.tam
        esc = min(t / w, t / h)
        nw, nh = max(1, round(w * esc)), max(1, round(h * esc))
        px, py = (t - nw) // 2, (t - nh) // 2
        pequeno = cv2.resize(bgra, (nw, nh), interpolation=cv2.INTER_AREA)
        bgr = cv2.cvtColor(pequeno, cv2.COLOR_BGRA2BGR)
        bgr = apagar_overlay(bgra, bgr)
        tela = np.full((t, t, 3), 114, np.uint8)
        tela[py:py + nh, px:px + nw] = bgr
        blob = cv2.dnn.blobFromImage(tela, 1 / 255.0, (t, t), swapRB=True)
        pessoas = [d for d in interpretar_pose(self._inferir(blob), w, h, tam=t) if plausivel(d)]
        return filtrar_proprio(pessoas)


def criar_detector():
    """Devolve o detector de pose. Se não der, levanta erro com o MOTIVO (não desenha chute)."""
    caminho = achar_modelo()
    if not caminho:
        raise RuntimeError(f"arquivo {NOME_MODELO} não encontrado (o build do GitHub não gerou o modelo)")
    return DetectorPose(caminho)


# =====================================================================
#  Rastreador: suaviza, não deixa piscar e prevê o movimento entre detecções
# =====================================================================
PERSISTENCIA = 0.20      # segundos mantendo o jogador depois que a detecção some
SUAVIZAR = 0.65          # 0-1: quanto da detecção nova entra (maior = mais ágil, menor = mais suave)
MAX_EXTRAPOLAR = 0.10    # segundos máximos de previsão de movimento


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
