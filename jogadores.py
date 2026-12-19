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
NOME_MODELO = "yolov8n-pose.onnx"            # 640: tela inteira (VER PLAYERS)
NOME_MODELO_PEQUENO = "yolov8n-pose-320.onnx"   # 320: recorte do círculo (PUXE TESTE, bem mais rápido)
TAM_ENTRADA = 640            # só vale se o modelo não informar o tamanho dele
CONFIANCA_MIN = 0.55
NMS_LIMIAR = 0.45
KP_CONF_MIN = 0.35
PONTOS_MIN = 8               # a pessoa precisa ter pelo menos 8 pontos do corpo visíveis (filtra falso positivo)
ALTURA_MIN_POSE = 0.04       # altura mínima da caixa (fração da tela)
PROP_MIN_POSE = 0.55         # altura/largura mínima da caixa

# --- modo VER PLAYERS (player longe / baixa qualidade): exigências por tamanho da pessoa ---
CONFIANCA_LONGE = 0.28       # piso de confiança lido do modelo (o filtro por tamanho decide depois)
KP_CONF_LONGE = 0.25         # ponto do corpo aceito (longe, o modelo tem menos certeza de cada ponto)
ALTURA_MIN_LONGE = 0.012     # 1,2% da altura da tela (antes 4%)

# cor do desenho do overlay (a mesma do app) -> apagada do quadro antes de detectar
COR_OVERLAY_RGB = (0, 255, 85)
_TOL = 18

# pares de pontos COCO que formam os "palitos"
OSSOS = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12),
         (11, 13), (13, 15), (12, 14), (14, 16), (0, 1), (0, 2), (1, 3), (2, 4)]


def achar_modelo(nome=NOME_MODELO):
    pastas = []
    if getattr(sys, "_MEIPASS", None):
        pastas.append(sys._MEIPASS)
    if getattr(sys, "frozen", False):
        pastas.append(os.path.dirname(sys.executable))
    pastas += [os.getcwd(), os.path.dirname(os.path.abspath(__file__))]
    for p in pastas:
        f = os.path.join(p, nome)
        if os.path.isfile(f):
            return f
    return None


def interpretar_pose(saida, largura, altura, tam=TAM_ENTRADA, conf_min=CONFIANCA_MIN):
    """Saída YOLOv8-pose (1, 56, N) -> [(x1,y1,x2,y2,conf,kps(17,3))] em frações da imagem original."""
    a = np.asarray(saida)
    if a.ndim < 2:
        return []
    a = a.reshape(a.shape[-2], a.shape[-1])       # (56, N) ou (N, 56), mesmo com N = 1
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


def exigencias_por_tamanho(bh):
    """(confiança mínima, pontos mínimos, pequeno?) conforme a altura da pessoa (fração da tela).
    Perto: rígido (evita fantasma). Longe: aceita menos pontos e menos confiança."""
    if bh >= 0.16:
        return 0.50, 8, False
    if bh >= 0.08:
        return 0.38, 6, False
    return 0.30, 4, True


def plausivel(det, relax=False):
    """Descarta o que não parece gente. relax=True (VER PLAYERS) afrouxa conforme o tamanho."""
    x1, y1, x2, y2, conf, kps = det
    bh, bw = y2 - y1, x2 - x1
    if relax:
        if bh < ALTURA_MIN_LONGE or bw <= 0 or bh / bw < PROP_MIN_POSE:
            return False
        c_min, n_min, pequeno = exigencias_por_tamanho(bh)
        if conf < c_min:
            return False
        kmin = KP_CONF_LONGE
    else:
        if bh < ALTURA_MIN_POSE or bw <= 0 or bh / bw < PROP_MIN_POSE:
            return False
        n_min, pequeno, kmin = PONTOS_MIN, False, KP_CONF_MIN
    if kps is not None:
        ok = kps[:, 2] >= kmin
        if int(ok.sum()) < n_min:
            return False
        cab, omb = ok[0:5].any(), ok[5:7].any()
        if not (cab or omb) if pequeno else not (cab and omb):   # perto: cabeça E ombro; longe: um dos dois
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
#
#  Antes: só excluía o boneco no quadro em que ele aparecia "perfeito" (encostado na base).
#  Agora o filtro TEM MEMÓRIA: aprende onde você fica na tela (média móvel) e continua
#  excluindo mesmo quando a detecção do seu boneco vem torta (agachado, pulando, cortada).
#  E dá pra CALIBRAR (botão/F7): fica parado sem ninguém por perto e a posição vira fixa.
# =====================================================================
PROPRIO_BASE_POSE = 0.74          # caixa que chega perto da base da tela = é você
PROPRIO_X_POSE = (0.05, 0.80)
PROPRIO_ALTURA_MIN = 0.16
PROPRIO_ZONA = (0.12, 0.62, 0.75, 1.0)   # sem aprendizado/calibração: centro de caixa aqui = seu corpo, nunca é alvo
PROPRIO_MARGEM = (0.08, 0.10, 0.04)      # aumento da caixa aprendida: laterais, topo, base (braço/arma)
PROPRIO_MARGEM_CALIB = (0.16, 0.14, 0.08)
PROPRIO_COBERTURA = 0.55          # detecção com 55%+ da área dentro do seu corpo = fantasma
PROPRIO_PONTOS_DENTRO = 0.60      # ...ou 60%+ dos pontos do esqueleto dentro dele
AUTO_VALIDADE = 5.0               # s: quanto tempo a posição aprendida vale sem ver você de novo
CALIB_SEGUNDOS = 2.0
CALIB_AMOSTRAS_MIN = 6


def _expandir(b, m):
    w, h = b[2] - b[0], b[3] - b[1]
    return (b[0] - m[0] * w, b[1] - m[1] * h, b[2] + m[0] * w, b[3] + m[2] * h)


class Proprio:
    """Estado compartilhado (VER PLAYERS e PUXE usam o mesmo, é o mesmo personagem)."""

    def __init__(self):
        self._lock = threading.Lock()
        self.auto = None            # caixa aprendida (média móvel)
        self.t_auto = 0.0
        self.manual = None          # caixa da calibração (fixa)
        self._calib_ate = 0.0
        self._amostras = []
        self.calib_msg = ""

    @staticmethod
    def _forte(d):
        cx = (d[0] + d[2]) / 2
        return (d[3] >= PROPRIO_BASE_POSE and PROPRIO_X_POSE[0] <= cx <= PROPRIO_X_POSE[1]
                and (d[3] - d[1]) >= PROPRIO_ALTURA_MIN)

    @property
    def calibrando(self):
        return time.monotonic() < self._calib_ate

    def calibrar(self, segundos=CALIB_SEGUNDOS):
        with self._lock:
            self._amostras = []
            self._calib_ate = time.monotonic() + segundos
            self.calib_msg = "calibrando..."

    def limpar_calibracao(self):
        with self._lock:
            self.manual, self.auto, self.calib_msg = None, None, ""

    @property
    def calibrado(self):
        return self.manual is not None

    def _fim_calibracao(self):
        if len(self._amostras) >= CALIB_AMOSTRAS_MIN:
            self.manual = tuple(float(v) for v in np.median(np.array(self._amostras), axis=0))
            self.calib_msg = "calibrado"
        else:
            self.calib_msg = "falhou: não vi seu personagem (fique parado, sem ninguém por perto)"
        self._amostras = []
        self._calib_ate = 0.0

    def filtrar(self, dets, t=None):
        """dets = [(x1,y1,x2,y2,conf,kps)] em frações da tela -> sem você e sem fantasmas colados em você."""
        t = time.monotonic() if t is None else t
        with self._lock:
            donos = [d for d in dets if self._forte(d)]
            if self._calib_ate:
                if t < self._calib_ate:
                    cand = [d for d in dets if 0.05 <= (d[0] + d[2]) / 2 <= 0.85 and (d[1] + d[3]) / 2 >= 0.40]
                    if cand:
                        m = max(cand, key=lambda d: (d[2] - d[0]) * (d[3] - d[1]))
                        self._amostras.append(m[:4])
                        if not any(m is o for o in donos):
                            donos.append(m)
                else:
                    self._fim_calibracao()
            if donos:
                m = max(donos, key=lambda d: (d[2] - d[0]) * (d[3] - d[1]))
                caixa = np.array(m[:4], np.float64)
                if self.auto is None or t - self.t_auto > AUTO_VALIDADE:
                    self.auto = tuple(caixa)
                else:
                    self.auto = tuple(0.7 * np.array(self.auto) + 0.3 * caixa)
                self.t_auto = t
            zonas = [_expandir(tuple(d[:4]), PROPRIO_MARGEM) for d in donos]
            if self.manual is not None:
                zonas.append(_expandir(self.manual, PROPRIO_MARGEM_CALIB))
            elif self.auto is not None and t - self.t_auto <= AUTO_VALIDADE:
                zonas.append(_expandir(self.auto, PROPRIO_MARGEM))
            usar_zona_fixa = self.manual is None
        zx1, zy1, zx2, zy2 = PROPRIO_ZONA
        saida = []
        for d in dets:
            if any(d is o for o in donos):
                continue
            cx, cy = (d[0] + d[2]) / 2, (d[1] + d[3]) / 2
            if usar_zona_fixa and zx1 <= cx <= zx2 and zy1 <= cy <= zy2:
                continue
            area = max(1e-9, (d[2] - d[0]) * (d[3] - d[1]))
            kps = d[5]
            ok = None if kps is None else kps[:, 2] >= KP_CONF_LONGE
            dentro = False
            for z in zonas:
                if z[0] <= cx <= z[2] and z[1] <= cy <= z[3]:
                    dentro = True
                    break
                iw, ih = min(d[2], z[2]) - max(d[0], z[0]), min(d[3], z[3]) - max(d[1], z[1])
                if iw > 0 and ih > 0 and iw * ih / area >= PROPRIO_COBERTURA:
                    dentro = True
                    break
                if ok is not None and ok.sum() >= 4:
                    px, py = kps[ok, 0], kps[ok, 1]
                    em = (px >= z[0]) & (px <= z[2]) & (py >= z[1]) & (py <= z[3])
                    if em.mean() >= PROPRIO_PONTOS_DENTRO:
                        dentro = True
                        break
            if not dentro:
                saida.append(d)
        return saida


PROPRIO = Proprio()


def filtrar_proprio(dets):
    """Tira o seu personagem e qualquer 'fantasma' colado nele (mantém inimigo fora do seu corpo)."""
    return PROPRIO.filtrar(dets)


class DetectorPose:
    relax = False                # True (VER PLAYERS): filtro por tamanho, aceita player longe
    conf_min = CONFIANCA_MIN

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
        self.modo = f"esqueleto/pose {self.tam}px ({self.rotulo})"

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

    def detectar_bruto(self, bgra, conf_min=None, realce=False):
        """Roda o modelo numa imagem BGRA e devolve as detecções SEM filtro, em frações DELA.
        realce=True: afia um pouco a imagem (recortes ampliados de player longe/borrado)."""
        conf_min = self.conf_min if conf_min is None else conf_min
        h, w = bgra.shape[:2]
        t = self.tam
        esc = min(t / w, t / h)
        nw, nh = max(1, round(w * esc)), max(1, round(h * esc))
        px, py = (t - nw) // 2, (t - nh) // 2
        pequeno = cv2.resize(bgra, (nw, nh), interpolation=cv2.INTER_AREA if esc < 1 else cv2.INTER_CUBIC)
        bgr = cv2.cvtColor(pequeno, cv2.COLOR_BGRA2BGR)
        if realce:
            bgr = cv2.addWeighted(bgr, 1.5, cv2.GaussianBlur(bgr, (0, 0), 1.2), -0.5, 0)
        bgr = apagar_overlay(bgra, bgr)
        tela = np.full((t, t, 3), 114, np.uint8)
        tela[py:py + nh, px:px + nw] = bgr
        blob = cv2.dnn.blobFromImage(tela, 1 / 255.0, (t, t), swapRB=True)
        return interpretar_pose(self._inferir(blob), w, h, tam=t, conf_min=conf_min)

    def detectar(self, bgra, regiao=None, tela=None):
        """regiao=(esq, topo, larg, alt) em pixels + tela=(W, H): `bgra` é só um recorte da tela;
        o resultado volta em frações da TELA INTEIRA (o filtro do seu personagem precisa disso)."""
        dets = self.detectar_bruto(bgra)
        if regiao is not None:
            dets = [para_tela(d, regiao, tela) for d in dets]
        return filtrar_proprio([d for d in dets if plausivel(d, self.relax)])


def para_tela(det, regiao, tela):
    """Detecção em frações do recorte -> frações da tela inteira."""
    l, t, cw, ch = regiao
    W, H = tela
    x1, y1, x2, y2, conf, kps = det
    if kps is not None:
        kps = kps.copy()
        kps[:, 0] = (l + kps[:, 0] * cw) / W
        kps[:, 1] = (t + kps[:, 1] * ch) / H
    return ((l + x1 * cw) / W, (t + y1 * ch) / H, (l + x2 * cw) / W, (t + y2 * ch) / H, conf, kps)


def criar_detector(nomes=(NOME_MODELO,)):
    """Devolve o detector de pose do primeiro modelo que existir. Sem nenhum, levanta erro com o MOTIVO."""
    for nome in nomes:
        caminho = achar_modelo(nome)
        if caminho:
            return DetectorPose(caminho)
    raise RuntimeError(f"arquivo {nomes[0]} não encontrado (o build do GitHub não gerou o modelo)")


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
