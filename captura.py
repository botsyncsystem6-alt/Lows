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
        self.serial = 1                       # cresce a cada quadro NOVO da tela
        self.tam = (f.shape[1], f.shape[0])   # (largura, altura)

    def grab(self):
        f = self.cam.grab()          # devolve None se a tela não mudou desde o último
        if f is not None:
            self.ultimo = f
            self.serial += 1
        return self.ultimo


class _Mss:
    nome = "CPU (mss)"

    def __init__(self):
        from mss import mss
        self.sct = mss()
        self.mon = self.sct.monitors[1]
        self.serial = 0
        self.tam = (self.mon["width"], self.mon["height"])

    def grab(self):
        self.serial += 1
        s = self.sct.grab(self.mon)
        return np.frombuffer(s.bgra, dtype=np.uint8).reshape(s.height, s.width, 4)


def _criar():
    try:
        return _Dx()
    except Exception:  # noqa: BLE001
        return _Mss()


def _pegar():
    """Pega o quadro atual (chamar com _lock). Se a GPU falhar no meio, cai pro mss."""
    global _inst
    if _inst is None:
        _inst = _criar()
    try:
        return _inst.grab()
    except Exception:  # noqa: BLE001
        if isinstance(_inst, _Dx):
            _inst = _Mss()
            return _inst.grab()
        raise


def capturar():
    """Devolve um quadro BGRA (h, w, 4) uint8. Seguro pra chamar de várias threads."""
    with _lock:
        return _pegar()


def tamanho():
    """(largura, altura) da tela capturada."""
    global _inst
    with _lock:
        if _inst is None:
            _inst = _criar()
        return _inst.tam


def capturar_regiao(regiao, serial_visto):
    """Recorte (esq, topo, dir, base) do quadro mais novo.
    Devolve (recorte BGRA, serial). Se não houve quadro novo desde `serial_visto`, recorte = None.
    O número de quadro é compartilhado: se a outra thread já pegou o quadro novo, aqui também conta."""
    with _lock:
        f = _pegar()
        if _inst.serial == serial_visto:
            return None, serial_visto
        h, w = f.shape[:2]
        l, t, r, b = regiao
        l, t = max(0, min(w - 1, int(l))), max(0, min(h - 1, int(t)))
        r, b = max(l + 1, min(w, int(r))), max(t + 1, min(h, int(b)))
        return np.ascontiguousarray(f[t:b, l:r]), _inst.serial


def capturar_novo(serial_visto):
    """Quadro INTEIRO mais novo, sem cópia extra. (None, serial) se a tela não mudou desde `serial_visto`:
    o detector não perde tempo refazendo o mesmo quadro e responde assim que a tela muda."""
    with _lock:
        f = _pegar()
        if _inst.serial == serial_visto:
            return None, serial_visto
        return f, _inst.serial


def nome():
    return _inst.nome if _inst else "-"
