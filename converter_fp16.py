"""Converte o modelo ONNX FP32 para FP16 (usado pelo VER PLAYERS na GPU).

Uso: python converter_fp16.py yolov8n-pose.onnx yolov8n-pose-fp16.onnx

keep_io_types=True: a entrada e a saída continuam FP32, então o app não muda nada na
hora de alimentar o modelo; só os cálculos internos viram FP16. O app ainda confere o
FP16 contra o FP32 na abertura e descarta se a saída estiver errada.
"""
import sys

import onnx
from onnxconverter_common import float16

origem, destino = sys.argv[1], sys.argv[2]
modelo = onnx.load(origem)
modelo16 = float16.convert_float_to_float16(modelo, keep_io_types=True)
onnx.checker.check_model(modelo16)
onnx.save(modelo16, destino)
print("FP16 gerado:", destino)
