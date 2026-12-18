"""
Captura de tela pela PLACA DE VÍDEO.

Tenta o DXGI Desktop Duplication (biblioteca dxcam): o quadro sai direto da GPU,
bem mais leve que a captura por GDI do mss. Se não der (driver, jogo em tela
cheia exclusiva etc.), cai pro mss sem avisar ninguém.

Um único capturador é compartilhado pelas duas threads (automação e jogadores),
com trava, porque o dxcam não aceita duas capturas ao mesmo tempo.
"""
import threading

import numpy as np

_lock = threading.Lock()
_inst = None


class _Dx:
    nome = "GPU (DXGI)"

    def __init__(self):
        import dxcam
        self.cam = dxcam.create(output_idx=0, output_color="BGRA")
        if self.cam is None:
            raise RuntimeError("dxcam não criou a captura")
        self.ultimo = None
        f = self.cam.grab()          # 1º quadro: confirma que funciona
        if f is None:
            f = self.cam.grab()
        if f is None:
            raise RuntimeError("dxcam sem quadro")
        self.ultimo = f

    def grab(self):
        f = self.cam.grab()          # devolve None se a tela não mudou desde o último
        if f is not None:
            self.ultimo = f
        return self.ultimo


class _Mss:
    nome = "CPU (mss)"

    def __init__(self):
        from mss import mss
        self.sct = mss()
        self.mon = self.sct.monitors[1]

    def grab(self):
        s = self.sct.grab(self.mon)
        return np.frombuffer(s.bgra, dtype=np.uint8).reshape(s.height, s.width, 4)


def _criar():
    try:
        return _Dx()
    except Exception:  # noqa: BLE001
        return _Mss()


def capturar():
    """Devolve um quadro BGRA (h, w, 4) uint8. Seguro pra chamar de várias threads."""
    global _inst
    with _lock:
        if _inst is None:
            _inst = _criar()
        try:
            return _inst.grab()
        except Exception:  # noqa: BLE001
            if isinstance(_inst, _Dx):      # GPU falhou no meio do caminho: volta pro mss
                _inst = _Mss()
                return _inst.grab()
            raise


def nome():
    return _inst.nome if _inst else "-"
