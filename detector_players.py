"""
Detector do VER PLAYERS: ONNX Runtime na GPU + modelo em FP16.

É uma subclasse do DetectorPose (jogadores.py), só pra tela inteira do VER PLAYERS.
Nada daqui muda o detector usado por outras funções.

GPU (ONNX Runtime), em ordem de preferência:
  1. CUDA      (placa NVIDIA, se o app foi gerado com onnxruntime-gpu)
  2. DirectML  (qualquer placa no Windows: NVIDIA, AMD, Intel)
  3. CPU       (último recurso)

FP16 (meia precisão): o modelo yolov8n-pose-fp16.onnx (gerado no build) usa metade da
memória e roda mais rápido em GPU. Regras de segurança:
  - só é usado se a GPU realmente assumir o modelo (nunca FP16 na CPU, que é mais lento);
  - na abertura ele é comparado com o FP32 numa imagem de teste. Se a saída vier
    com NaN/inf ou diferente demais, descarta o FP16 e usa FP32;
  - qualquer erro ao abrir cai pro próximo candidato (FP16 -> FP32 -> outra GPU -> CPU).
"""
import math
import time

import numpy as np

import jogadores
from jogadores import CONFIANCA_LONGE, DetectorPose, achar_modelo, filtrar_proprio, para_tela, plausivel

NOME_MODELO_FP16 = "yolov8n-pose-fp16.onnx"
USAR_FP16 = True
GPU_ID = None            # None = placa padrão do Windows; 0, 1... escolhe outra
TOL_CONF = 0.05          # diferença máxima de confiança aceita entre FP16 e FP32
TOL_COORD = 0.012        # diferença média de coordenada aceita (fração do tamanho de entrada)


# =====================================================================
#  ALCANCE: player longe / baixa qualidade
#  A tela inteira é reduzida pra 640 px (1920x1080 vira 640x360: um player de 40 px de altura vira
#  13 px e some). Aqui, além da tela inteira, o detector olha RECORTES da tela em tamanho real (ou
#  ampliados), onde o player longe fica grande o bastante pro modelo ver. Os recortes giram: a cada
#  ciclo analisa alguns; os que tiveram player longe há pouco ("quentes") são analisados todo ciclo.
# =====================================================================
# (nome, lado do recorte em px, sobreposição em px, recortes por ciclo)   lado 0 = só tela inteira
ALCANCES = [("NORMAL", 0, 0, 0),
            ("LONGE", 640, 96, 2),
            ("MÁXIMO", 448, 80, 3)]
ALTURA_LONGE = 0.14          # caixa menor que 14% da tela = player longe (esquenta o recorte)
LADO_AUTO, SOBRE_AUTO = 640, 96   # recortes do modo automático (tamanho real)
MAX_PASSES = 6               # teto de recortes por ciclo
ZOOM_PX, MAX_ZOOM = 288, 2   # recorte ampliado 2x (288 -> 640) em volta de player minúsculo
ZOOM_ALTURA = 0.06           # menor que 6% da tela = minúsculo
TEMPO_QUENTE = 1.5           # s que um recorte continua "quente" depois de ver player longe


def grade_recortes(largura, altura, lado, sobre):
    """[(x, y, w, h)] em pixels, cobrindo a tela toda com `sobre` px de sobreposição (ou mais)."""
    if lado <= 0 or (largura <= lado and altura <= lado):
        return []
    passo = max(1, lado - sobre)

    def pos(total):
        if total <= lado:
            return [0]
        n = math.ceil((total - lado) / passo) + 1
        return [round(i * (total - lado) / (n - 1)) for i in range(n)]
    return [(x, y, min(lado, largura - x), min(lado, altura - y)) for y in pos(altura) for x in pos(largura)]


class Agenda:
    """Escolhe quais recortes analisar neste ciclo: quentes primeiro, o resto em rodízio."""

    def __init__(self):
        self.ponteiro = 0
        self.quente = {}          # índice do recorte -> instante em que viu player longe
        self.ultimo = {}          # índice do recorte -> última vez que foi analisado

    def proximos(self, n_recortes, por_ciclo, t):
        if n_recortes == 0 or por_ciclo <= 0:
            return []
        quentes = [i for i, tt in self.quente.items() if t - tt <= TEMPO_QUENTE and i < n_recortes]
        quentes.sort(key=lambda i: self.ultimo.get(i, 0.0))      # o que ficou mais tempo sem ser olhado vai primeiro
        escolhidos = quentes[:por_ciclo]
        tentativas = 0
        while len(escolhidos) < min(por_ciclo, n_recortes) and tentativas < 2 * n_recortes:
            i = self.ponteiro % n_recortes
            self.ponteiro += 1
            tentativas += 1
            if i not in escolhidos:
                escolhidos.append(i)
        for i in escolhidos:
            self.ultimo[i] = t
        return escolhidos

    def esquentar(self, recortes, dets, largura, altura, t):
        for d in dets:
            if d[3] - d[1] >= ALTURA_LONGE:
                continue
            cx, cy = (d[0] + d[2]) / 2 * largura, (d[1] + d[3]) / 2 * altura
            for i, (x, y, w, h) in enumerate(recortes):
                if x <= cx <= x + w and y <= cy <= y + h:
                    self.quente[i] = t


def _inter(a, b):
    iw, ih = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    return max(0.0, iw) * max(0.0, ih)


def fundir(dets, iou_min=0.45, cont_min=0.75):
    """Junta detecções repetidas (tela inteira + recortes). Fica a de maior confiança; uma caixa
    cortada na borda do recorte cede lugar à caixa inteira (da outra detecção)."""
    kept = []
    for d in sorted(dets, key=lambda d: -d[4]):
        a_d = max(1e-9, (d[2] - d[0]) * (d[3] - d[1]))
        trocou = False
        descartar = False
        for k, kd in enumerate(kept):
            a_k = max(1e-9, (kd[2] - kd[0]) * (kd[3] - kd[1]))
            i = _inter(d, kd)
            if i / (a_d + a_k - i) >= iou_min or i / min(a_d, a_k) >= cont_min and i / a_d >= cont_min:
                descartar = True
                break
            if i / a_k >= cont_min:                  # a já guardada está dentro desta (era cortada)
                if d[4] >= 0.8 * kd[4]:
                    kept[k] = d
                    trocou = True
                else:
                    descartar = True
                break
        if not descartar and not trocou:
            kept.append(d)
    return kept


def provedores_gpu(disponiveis, gpu_id=GPU_ID):
    """[(nome do provider, opções, rótulo)] das GPUs disponíveis, melhor primeiro."""
    saida = []
    if "CUDAExecutionProvider" in disponiveis:
        op = {"arena_extend_strategy": "kSameAsRequested", "cudnn_conv_algo_search": "HEURISTIC"}
        if gpu_id is not None:
            op["device_id"] = int(gpu_id)
        saida.append(("CUDAExecutionProvider", op, "GPU CUDA"))
    if "DmlExecutionProvider" in disponiveis:
        op = {} if gpu_id is None else {"device_id": int(gpu_id)}
        saida.append(("DmlExecutionProvider", op, "GPU DirectML"))
    return saida


def opcoes_sessao(ort):
    so = ort.SessionOptions()
    so.enable_mem_pattern = False                       # exigência do DirectML
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.log_severity_level = 3                           # só erros
    return so


def saidas_equivalentes(ref, teste, tam, tol_conf=TOL_CONF, tol_coord=TOL_COORD):
    """FP16 (teste) bate com FP32 (ref)? Falso se tiver NaN/inf ou diferença grande."""
    ref, teste = np.asarray(ref, np.float32), np.asarray(teste, np.float32)
    if ref.shape != teste.shape or not np.isfinite(teste).all():
        return False
    if np.abs(ref[:, 4] - teste[:, 4]).max() > tol_conf:
        return False
    coords = np.abs(ref[:, :4] - teste[:, :4]).mean() / float(tam)
    return bool(coords <= tol_coord)


def entrada_de_teste(tam):
    """Imagem fixa (gradiente + ruído com semente) pra comparar FP16 e FP32."""
    rng = np.random.default_rng(0)
    g = np.linspace(0, 1, tam, dtype=np.float32)
    base = np.stack([np.tile(g, (tam, 1)), np.tile(g[:, None], (1, tam)), np.full((tam, tam), 0.5, np.float32)])
    return np.clip(base[None] * 0.8 + rng.random((1, 3, tam, tam), dtype=np.float32) * 0.2, 0, 1).astype(np.float32)


class DetectorPlayers(DetectorPose):
    relax = True                  # filtro por tamanho: aceita player longe
    conf_min = CONFIANCA_LONGE
    new_players = True            # modo automático (liga/desliga ao vivo pela interface)
    orcamento_ms = 28.0           # tempo de GPU que um ciclo pode gastar (o serviço ajusta pela taxa escolhida)

    def __init__(self, caminho_fp32, caminho_fp16=None, ort_modulo=None):
        self.agenda = Agenda()
        self.ms_inf = 12.0            # tempo médio de 1 passada do modelo (medido)
        self._minusculos = []
        self._ciclo = 0
        self.recortes_n = 0
        self._cache_grade = None
        self.caminho_fp16 = caminho_fp16
        self._ort = ort_modulo
        self.precisao = "FP32"
        self.motivos = []          # por que um candidato foi descartado (aparece no status se tudo falhar)
        super().__init__(caminho_fp32)

    def _abrir_ort(self, caminho):
        ort = self._ort
        if ort is None:
            import onnxruntime as ort
        gpus = provedores_gpu(ort.get_available_providers())
        candidatos = []                                   # (modelo, provider|None, opções, rótulo, fp16?)
        for nome, op, rot in gpus:
            if self.caminho_fp16:
                candidatos.append((self.caminho_fp16, nome, op, rot, True))
            candidatos.append((caminho, nome, op, rot, False))
        candidatos.append((caminho, None, {}, "CPU", False))

        ultimo = None
        for modelo, prov, op, rot, fp16 in candidatos:
            try:
                provs = [(prov, op), "CPUExecutionProvider"] if prov else ["CPUExecutionProvider"]
                sess = ort.InferenceSession(modelo, opcoes_sessao(ort), providers=provs)
                if prov and sess.get_providers()[0] != prov:
                    raise RuntimeError(f"{rot} não assumiu o modelo")
                ent = sess.get_inputs()[0]
                dims = [d for d in ent.shape[-2:] if isinstance(d, int)]
                tam = dims[0] if len(dims) == 2 and dims[0] == dims[1] else jogadores.TAM_ENTRADA
                if fp16:
                    self._validar_fp16(ort, sess, ent.name, caminho, tam)
                self.sess, self.entrada, self.tam, self.usa_ort = sess, ent.name, tam, True
                self._testar()
                self.gpu = prov is not None
                self.precisao = "FP16" if fp16 else "FP32"
                self.rotulo = f"{rot} · {self.precisao}"
                return
            except Exception as e:  # noqa: BLE001
                ultimo = e
                self.sess = None
                self.motivos.append(f"{rot}/{'FP16' if fp16 else 'FP32'}: {e}")
        raise ultimo

    def _recortes(self, w, h, lado, sobre):
        chave = (w, h, lado, sobre)
        if self._cache_grade is None or self._cache_grade[0] != chave:
            self._cache_grade = (chave, grade_recortes(w, h, lado, sobre))
        return self._cache_grade[1]

    def _inferir_medindo(self, rec, realce):
        t0 = time.perf_counter()
        r = self.detectar_bruto(rec, realce=realce)
        ms = (time.perf_counter() - t0) * 1000.0
        self.ms_inf = 0.8 * self.ms_inf + 0.2 * ms
        return r

    def etapas(self, bgra):
        """Gerador em DUAS etapas, pra o desenho não esperar os recortes:
          1ª) só a tela inteira (1 passada do modelo): sai na hora;
          2ª) o que os recortes/zoom acharam a mais (player longe), com o tempo que sobrar do ciclo.
        Cada etapa devolve uma lista de detecções já sem o seu personagem. A 2ª só traz o que é novo
        (ou uma versão melhor de algo da 1ª)."""
        h, w = bgra.shape[:2]
        t = time.monotonic()
        t0 = time.perf_counter()
        gasto = lambda: (time.perf_counter() - t0) * 1000.0
        base = [d for d in self._inferir_medindo(bgra, False) if plausivel(d, True)]
        yield filtrar_proprio(list(base))                         # ---- etapa 1: visão geral, imediata
        if not self.new_players:
            self._minusculos = [((d[0] + d[2]) / 2, (d[1] + d[3]) / 2) for d in base if d[3] - d[1] < ZOOM_ALTURA]
            return
        recortes = self._recortes(w, h, LADO_AUTO, SOBRE_AUTO)
        self.recortes_n = len(recortes)
        livre = max(0.0, self.orcamento_ms - gasto())
        n = min(MAX_PASSES, int(livre / max(self.ms_inf, 1.0)))
        if n < 1:                          # ciclo curto (taxa alta): um recorte a cada 2 ciclos, sem frear a tela inteira
            self._ciclo += 1
            n = 1 if self._ciclo % 2 == 0 else 0
        achados = []
        for i in self.agenda.proximos(len(recortes), n, t):
            x, y, cw, ch = recortes[i]
            for d in self._inferir_medindo(bgra[y:y + ch, x:x + cw], True):
                achados.append(para_tela(d, (x, y, cw, ch), (w, h)))
        for cx, cy in self._minusculos[:MAX_ZOOM]:                # zoom 2x em volta de quem estava minúsculo
            if n < 1 or gasto() + self.ms_inf > self.orcamento_ms:
                break
            x = int(max(0, min(w - ZOOM_PX, cx * w - ZOOM_PX / 2)))
            y = int(max(0, min(h - ZOOM_PX, cy * h - ZOOM_PX / 2)))
            cw, ch = min(ZOOM_PX, w), min(ZOOM_PX, h)
            for d in self._inferir_medindo(bgra[y:y + ch, x:x + cw], True):
                achados.append(para_tela(d, (x, y, cw, ch), (w, h)))
        achados = [d for d in achados if plausivel(d, True)]
        self.agenda.esquentar(recortes, achados, w, h, t)
        fundidos = fundir(base + achados)
        novos = [d for d in fundidos if any(d is a for a in achados)]
        self._minusculos = [((d[0] + d[2]) / 2, (d[1] + d[3]) / 2) for d in fundidos if d[3] - d[1] < ZOOM_ALTURA]
        if novos:
            yield filtrar_proprio(novos)                          # ---- etapa 2: só o que os recortes acrescentaram

    def detectar(self, bgra, regiao=None, tela=None):
        """Versão de uma resposta só (usada pelo PUXE e por quem não precisa das etapas)."""
        if regiao is not None or not self.new_players:
            return super().detectar(bgra, regiao, tela)
        saida = []
        for parte in self.etapas(bgra):
            saida += parte
        return saida

    @staticmethod
    def _validar_fp16(ort, sess16, nome_entrada, caminho_fp32, tam):
        x = entrada_de_teste(tam)
        saida16 = sess16.run(None, {nome_entrada: x})[0]
        ref = ort.InferenceSession(caminho_fp32, opcoes_sessao(ort), providers=["CPUExecutionProvider"])
        saida32 = ref.run(None, {ref.get_inputs()[0].name: x})[0]
        if not saidas_equivalentes(saida32, saida16, tam):
            raise RuntimeError("saída do FP16 diferente do FP32")


def criar_detector_players():
    """Detector do VER PLAYERS: FP16 + GPU quando possível. Erro com o MOTIVO se não houver modelo."""
    c32 = achar_modelo(jogadores.NOME_MODELO)
    c16 = achar_modelo(NOME_MODELO_FP16) if USAR_FP16 else None
    if not c32 and not c16:
        raise RuntimeError(f"arquivo {jogadores.NOME_MODELO} não encontrado (o build do GitHub não gerou o modelo)")
    return DetectorPlayers(c32 or c16, c16)
