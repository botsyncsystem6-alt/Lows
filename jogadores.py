"""
Detecção local de jogadores (pessoas) na tela. Só enxerga o que já aparece na
imagem: não vê através de parede.

Dois modos, escolhidos sozinhos:
1) MODELO (recomendado): se existir um arquivo `yolov8n.onnx` na pasta do .exe
   (ou na pasta atual), usa YOLOv8 via OpenCV (GPU/OpenCL se houver). É bem mais
   preciso com personagens de jogo.
2) HOG (padrão embutido no OpenCV, sem arquivo extra): funciona, mas erra mais
   com personagens de jogo vistos de costas/de cima.

Como gerar o yolov8n.onnx (uma vez, num PC com Python e internet):
    pip install ultralytics
    yolo export model=yolov8n.pt format=onnx imgsz=640
e colocar o yolov8n.onnx ao lado do RPAuto.exe.
"""
import os
import sys

import cv2
import numpy as np

NOME_MODELO = "yolov8n.onnx"
TAM_ENTRADA = 640
CONFIANCA_MIN = 0.40
NMS_LIMIAR = 0.45
# ignora o seu próprio personagem (região inferior central da tela), em frações
REGIAO_PROPRIA = (0.33, 0.45, 0.67, 1.00)   # x1, y1, x2, y2


def _achar_modelo():
    pastas = []
    if getattr(sys, "frozen", False):
        pastas.append(os.path.dirname(sys.executable))
    pastas += [os.getcwd(), os.path.dirname(os.path.abspath(__file__))]
    for p in pastas:
        f = os.path.join(p, NOME_MODELO)
        if os.path.isfile(f):
            return f
    return None


class DetectorJogadores:
    def __init__(self):
        self.net = None
        self.hog = None
        caminho = _achar_modelo()
        if caminho:
            try:
                self.net = cv2.dnn.readNetFromONNX(caminho)
                try:
                    cv2.ocl.setUseOpenCL(True)
                    if cv2.ocl.haveOpenCL():
                        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_OPENCL)
                except Exception:  # noqa: BLE001
                    pass
            except Exception:  # noqa: BLE001
                self.net = None
        if self.net is None:
            self.hog = cv2.HOGDescriptor()
            self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        self.modo = "YOLO" if self.net is not None else "HOG (sem modelo)"

    # ---------- público ----------
    def detectar(self, bgra):
        """bgra (h,w,4) -> lista de (x1,y1,x2,y2,conf) em frações 0-1."""
        bgr = cv2.cvtColor(bgra, cv2.COLOR_BGRA2BGR)
        caixas = self._yolo(bgr) if self.net is not None else self._hog(bgr)
        return [c for c in caixas if not self._eh_proprio(c)]

    # ---------- internos ----------
    @staticmethod
    def _eh_proprio(c):
        cx, cy = (c[0] + c[2]) / 2, (c[1] + c[3]) / 2
        x1, y1, x2, y2 = REGIAO_PROPRIA
        return x1 <= cx <= x2 and y1 <= cy <= y2

    def _yolo(self, bgr):
        blob = cv2.dnn.blobFromImage(bgr, 1 / 255.0, (TAM_ENTRADA, TAM_ENTRADA),
                                     swapRB=True, crop=False)
        self.net.setInput(blob)
        saida = self.net.forward()
        return interpretar_yolov8(saida)

    def _hog(self, bgr):
        peq = cv2.resize(bgr, (640, 360), interpolation=cv2.INTER_AREA)
        rects, pesos = self.hog.detectMultiScale(peq, winStride=(8, 8), padding=(8, 8), scale=1.05)
        out = []
        for (x, y, w, h), p in zip(rects, np.ravel(pesos)):
            if p >= 0.7:
                out.append((x / 640, y / 360, (x + w) / 640, (y + h) / 360, float(p)))
        return out


def interpretar_yolov8(saida):
    """saida YOLOv8: (1, 84, N) -> caixas da classe 'pessoa' (COCO id 0) em frações."""
    a = np.squeeze(saida)
    if a.ndim != 2:
        return []
    if a.shape[0] < a.shape[1]:
        a = a.T                      # (N, 84)
    boxes, confs = [], []
    for linha in a:
        conf = float(linha[4])       # coluna 4 = classe 0 (person)
        if conf < CONFIANCA_MIN:
            continue
        cx, cy, w, h = linha[:4]
        boxes.append([float(cx - w / 2), float(cy - h / 2), float(w), float(h)])
        confs.append(conf)
    if not boxes:
        return []
    idx = cv2.dnn.NMSBoxes(boxes, confs, CONFIANCA_MIN, NMS_LIMIAR)
    out = []
    for i in np.array(idx).flatten():
        x, y, w, h = boxes[i]
        out.append((max(0.0, x / TAM_ENTRADA), max(0.0, y / TAM_ENTRADA),
                    min(1.0, (x + w) / TAM_ENTRADA), min(1.0, (y + h) / TAM_ENTRADA), confs[i]))
    return out
