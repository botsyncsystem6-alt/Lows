"""
STREAM MODE: o app e os overlays continuam visíveis pra você, mas somem de live, gravação e print.

Usa SetWindowDisplayAffinity(WDA_EXCLUDEFROMCAPTURE): quem monta a imagem final é o compositor do Windows (DWM),
na placa de vídeo, então não gasta processador nem FPS. Precisa do Windows 10 versão 2004 ou mais novo.
Só afeta captura de tela (OBS, Discord, Game Bar, prints...). Não esconde o processo do computador.
"""
import ctypes
from ctypes import wintypes

WDA_NONE, WDA_EXCLUDEFROMCAPTURE = 0x0, 0x11
ATIVO = False   # estado no processo principal (a thread do overlay do puxe lê daqui)


def aplicar(hwnd, ligado):
    """Liga/desliga o 'invisível na captura' numa janela. Devolve True se o Windows aceitou."""
    if not hwnd:
        return False
    try:
        f = ctypes.windll.user32.SetWindowDisplayAffinity
        f.argtypes, f.restype = [wintypes.HWND, wintypes.DWORD], wintypes.BOOL
        return bool(f(hwnd, WDA_EXCLUDEFROMCAPTURE if ligado else WDA_NONE))
    except Exception:  # noqa: BLE001
        return False


def hwnd_tk(janela):
    """HWND real de uma janela do tkinter (a de fora, não o painel interno)."""
    try:
        u = ctypes.windll.user32
        return u.GetParent(janela.winfo_id()) or janela.winfo_id()
    except Exception:  # noqa: BLE001
        return None
