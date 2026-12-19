"""
RP Auto — versão local: sem servidor, sem chave de API, sem token.

Corre sem parar (W + Shift), pula a cada 3 s e desvia de parede olhando o
movimento da tela localmente (veja core.py). Tudo roda na sua máquina.

Atalho: F8 liga/desliga (funciona mesmo com o jogo em foco).
"""
import contextlib
import ctypes
import multiprocessing
import threading
import time
import tkinter as tk

import pydirectinput as pdi

import captura
import core
import detector_players
import gpu_overlay
import icones
import jogadores
import overlay_players
import puxe
import rastreio
import streammode
import zonas
from tema import (BG, CD, DV, LN, ROXO, TXT_OFF, DICA, FONTE, Cartao, Menu, rrect)

try:  # coordenadas reais da tela (overlay alinhado com a captura)
    ctypes.windll.user32.SetProcessDPIAware()
except Exception:  # noqa: BLE001
    pass

pdi.PAUSE = 0
pdi.FAILSAFE = False

KEY, FG, PURPLE = "#010101", "#e6e9ee", ROXO          # KEY = cor que vira transparente (cantos arredondados)
MUTED, OK, ERRO = "#7d8794", "#3ecf8e", "#ef5b5b"
KEY_OVERLAY = "#010102"
COR_CAIXA = "#%02x%02x%02x" % jogadores.COR_OVERLAY_RGB   # verde (não confunde com o vermelho; o detector apaga essa cor do quadro)
W, H, R = 800, 540, 14
SIDE, TOP, FOOT = 200, 60, 24      # largura do menu lateral · altura do topo · altura do rodapé
VK_F8 = 0x77
VK_F9, VK_PGUP, VK_PGDN = 0x78, 0x21, 0x22
VK_Y = 0x59    # Y liga/desliga o STREAM MODE (some da live/gravação)
VK_PAINEL = 0x4D   # M esconde/mostra o painel (os módulos continuam rodando). Outra tecla: troque aqui (código VK)
VK_F6 = 0x75   # F6: liga/desliga o modo EDITAR das zonas (mover/redimensionar as boxes)
VK_F7 = 0x76   # F7: marca o seu personagem (calibração do filtro "não me ver")   # F9 liga/desliga o puxe · PgUp/PgDn aumenta/diminui o círculo
PASSO_TECLA_RAIO = 6
DET_HZ_PADRAO = 144  # teto de detecções por segundo do VER PLAYERS (ele já só roda quando a tela muda; menos = placa mais folgada)
DET_HZ_MAX = 240     # no máximo do controle não há teto nenhum
CONTAGEM = 3  # segundos pra você clicar no jogo antes de começar


def lbl(parent, text, size=10, bold=False, color=FG, bg=BG):
    return tk.Label(parent, text=text, bg=bg, fg=color, anchor="w",
                    font=("Segoe UI", size, "bold" if bold else "normal"))


def mistura(a, b, t):
    """Cor intermediária entre dois #rrggbb (t de 0 a 1), pro degradê do cabeçalho."""
    ca = [int(a[i:i + 2], 16) for i in (1, 3, 5)]
    cb = [int(b[i:i + 2], 16) for i in (1, 3, 5)]
    return "#%02x%02x%02x" % tuple(round(x + (y - x) * t) for x, y in zip(ca, cb))


class Automacao:
    """Um único loop (~30 Hz): captura -> mede movimento -> decide teclas."""

    def __init__(self, on_status):
        self.on_status = on_status
        self._parar = threading.Event()

    def iniciar(self):
        self._parar.clear()
        threading.Thread(target=self._loop, daemon=True).start()

    def parar(self):
        self._parar.set()

    def _loop(self):
        visao = core.Visao()
        piloto = core.Piloto(pdi.keyDown, pdi.keyUp)
        intervalo = 1.0 / core.LOOP_HZ
        modo = "GPU (OpenCL)" if visao.gpu else "CPU"
        ultimo_status = 0.0
        cont_verm = 0
        try:
            # contagem pra dar tempo de focar a janela do jogo
            for i in range(CONTAGEM, 0, -1):
                if self._parar.is_set():
                    return
                self.on_status(f"Clique no jogo... começando em {i}s")
                time.sleep(1)
            piloto.reiniciar()
            with contextlib.nullcontext():
                while not self._parar.is_set():
                    inicio = time.monotonic()
                    try:
                        bgra = captura.capturar()
                        mov = visao.movimento(bgra)
                    except Exception as e:  # noqa: BLE001
                        self.on_status(f"erro na captura: {e}")
                        time.sleep(0.2)
                        continue
                    prop = visao.proprio()   # tira o seu personagem (cabelo ruivo) da conta
                    verm, cx = visao.vermelho([prop] if prop else None)
                    # exige 2 quadros seguidos com vermelho (ignora piscadas de 1 quadro)
                    achou = verm >= core.FRACAO_VERMELHO
                    cont_verm = cont_verm + 1 if achou else 0
                    fase = piloto.passo(mov, (cx, verm) if cont_verm >= 2 else None)
                    if inicio - ultimo_status > 0.25:
                        ultimo_status = inicio
                        m = "-" if mov is None else f"{mov:.2f}"
                        self.on_status(
                            f"{fase.upper()}  |  movimento: {m}  (parado < {(core.LIMIAR_MINIMO if piloto.base is None else max(core.LIMIAR_MINIMO, piloto.base*core.FRACAO_PARADO)):.2f})\n"
                            f"vermelho: {verm*100:.2f}% (E quando >= {core.FRACAO_VERMELHO*100:.2f}%)"
                            f"{'  -> APERTANDO E' if cont_verm >= 2 else ''}\n"
                            f"processando em {modo} · captura {captura.nome()}")
                    resto = intervalo - (time.monotonic() - inicio)
                    if resto > 0:
                        time.sleep(resto)
        finally:
            piloto.soltar_tudo()  # nunca deixa tecla presa


class ServicoJogadores:
    """Função separada: captura a tela (GPU) e detecta jogadores o mais rápido que der.

    Latência mínima:
      - só processa quadro NOVO da tela (não refaz o mesmo quadro) e responde assim que ele chega;
      - a tela inteira sai primeiro (etapa 1) e os recortes de player longe completam depois (etapa 2),
        então o desenho não espera os recortes;
      - o rastreador recebe o instante em que o quadro foi CAPTURADO: a posição já sai compensada
        pelo tempo que a IA levou;
      - zonas (pincel) tiram do desenho e do puxe tudo que estiver dentro delas.
    """

    def __init__(self, ao_detectar=None, zonas_=None):
        self._parar = threading.Event()
        self.hz = DET_HZ_PADRAO
        self.ao_detectar = ao_detectar   # chamado a cada detecção nova: (deteccoes, largura_px, altura_px)
        self.zonas = zonas_
        self.new_players = True   # modo automático de alcance (liga/desliga ao vivo pela interface)
        self.rastreador = rastreio.RastreadorKalman()   # Kalman: firme e sem atraso entre detecções
        self.modo = "carregando..."
        self.erro = None          # motivo de não estar funcionando (mostrado na tela)
        self.fps = 0.0
        self.lat_ms = 0.0         # do quadro capturado até a 1ª posição ir pro desenho

    def iniciar(self):
        self._parar.clear()
        threading.Thread(target=self._loop, daemon=True).start()

    def parar(self):
        self._parar.set()

    def pessoas(self):
        p = self.rastreador.instantaneo()
        return self.zonas.filtrar_pessoas(p) if self.zonas is not None else p

    def _loop(self):
        try:
            det = detector_players.criar_detector_players()   # ONNX Runtime GPU + FP16 (com fallback)
        except Exception as e:  # noqa: BLE001
            self.erro = str(e)
            self.modo = "SEM MODELO"
            return
        self.modo = det.modo
        puxe._timer_fino(True)       # relógio de 1 ms: o sleep não arredonda pra 15 ms
        serial, ultima_det = -1, 0.0
        try:
            while not self._parar.is_set():
                inicio = time.monotonic()
                try:
                    frame, serial = captura.capturar_novo(serial)
                    if frame is None:                      # tela igual: nada novo pra detectar
                        if inicio - ultima_det < 0.25:
                            time.sleep(0.0005)
                            continue
                        frame = captura.capturar()         # tela parada há um tempo (pausa/menu): confirma de vez em quando
                    ultima_det = t_cap = time.monotonic()
                    det.new_players = self.new_players
                    det.orcamento_ms = max(8.0, 1000.0 / max(1.0, self.hz) * 0.85)
                    primeira = True
                    for dets in det.etapas(frame):
                        if self.zonas is not None:
                            dets = self.zonas.filtrar(dets)
                        self.rastreador.atualizar(dets, t_cap, contar=primeira)
                        if primeira:
                            ms = (time.monotonic() - t_cap) * 1000.0
                            self.lat_ms = ms if self.lat_ms == 0.0 else 0.8 * self.lat_ms + 0.2 * ms
                        primeira = False
                        self.erro = None
                        if self.ao_detectar:
                            try:
                                self.ao_detectar(dets, frame.shape[1], frame.shape[0])
                            except Exception as e:  # noqa: BLE001
                                self.erro = f"falha no puxe: {e}"
                except Exception as e:  # noqa: BLE001
                    self.erro = f"falha na detecção: {e}"
                    self.rastreador.atualizar([])
                    time.sleep(0.2)
                gasto = time.monotonic() - inicio
                self.fps = 0.8 * self.fps + 0.2 * (1.0 / max(gasto, 1e-3))
                if self.hz < DET_HZ_MAX:                   # no máximo: sem teto, só o ritmo da tela
                    resto = 1.0 / max(1.0, self.hz) - gasto
                    if resto > 0:
                        time.sleep(resto)
        finally:
            puxe._timer_fino(False)
            self.rastreador.atualizar([])


class App(tk.Tk):
    GRUPOS = [("Informação", [("Stream mode", "olho")]),
              ("Módulos", [("IA Prisão", "chip"), ("Puxe", "alvo")]),
              ("Visuais", [("Players", "players"), ("Zonas", "caixa")]),
              ("Sistema", [("Status", "status")])]
    ESTILOS = ["esqueleto", "caixa"]
    SINCRONIAS = ["1x do monitor", "1/2 do monitor", "Adaptativo", "Livre"]   # mesma ordem de overlay_players.MODOS_VSYNC

    def __init__(self):
        super().__init__()
        self.ic = icones.Icones()      # ícones SVG (sem tksvg o app abre igual, só sem ícones)
        self.overrideredirect(True)
        self.geometry(f"{W}x{H}+300+20")
        self.configure(bg=KEY)
        self.attributes("-transparentcolor", KEY)
        self.attributes("-topmost", True)
        self.c = tk.Canvas(self, width=W, height=H, bg=KEY, highlightthickness=0)
        self.c.pack()
        self.bgimg = self._fundo()

        self.ativo = False
        self.auto = None
        self.jog = None
        self.jog_ativo = False
        self.zonas = zonas.Zonas()
        self.editor_zonas = zonas.EditorZonas(self, self.zonas)   # as boxes (pincel) na tela
        self.puxe = puxe.Puxe(zonas=self.zonas)
        self.puxe_ativo = False
        self.det_hz = DET_HZ_PADRAO
        self.puxe_hz = puxe.PUXE_HZ_PADRAO
        self.gpu_ov = None
        self.svc_puxe = None
        self.estilo = "esqueleto"   # ou "caixa"
        self.ov_players = None       # overlay OpenGL dos players (processo separado)
        self.vsync_i = 3             # índice em overlay_players.MODOS_VSYNC (3 = Livre: desenha na hora, sem esperar o monitor)
        self.new_players = True      # NEW PLAYERS: detecção automática de player longe
        self._f7_antes = False
        self._f6_antes = False
        self._status = "Parado."
        self._f8_antes = False
        self._f9_antes = False
        self.pg = 0
        self.stream_ativo = False
        self._y_antes = False
        self._m_antes = False
        self.painel_visivel = True

        self.frame = tk.Frame(self.c, bg=BG)
        self.build_conteudo(self.frame)
        self.win = self.c.create_window(SIDE + 1, TOP + 1, anchor="nw", window=self.frame,
                                        width=W - SIDE - 2, height=H - TOP - FOOT - 1)
        self.draw()
        self._sidebar()
        self.c.tag_bind("drag", "<ButtonPress-1>", self.start)
        self.c.tag_bind("drag", "<B1-Motion>", self.move)
        self.c.tag_bind("close", "<Button-1>", lambda e: self.fechar())
        self.c.bind("<Button-1>", self._clique_lateral, add="+")
        self.c.bind("<Motion>", self._mover_lateral)
        self.bind("<Button-1>", Menu.fechar_todos, add="+")   # clicar fora fecha a lista suspensa
        self.protocol("WM_DELETE_WINDOW", self.fechar)
        self.overlay = None
        self.ir(1)
        self.after(100, self.tick)
        self.after(100, self._loop_overlay)

    # ---------- fundo: quase preto com brilho roxo nos cantos e cantos arredondados ----------
    def _fundo(self):
        try:
            import base64
            import cv2
            import numpy as np
            yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
            xx += 0.5
            yy += 0.5
            img = np.empty((H, W, 3), np.float32)
            img[:] = (15, 16, 16)
            roxo = np.array((140, 24, 230), np.float32)
            for cx, cy, rx, ry, forca in ((0, 0, .45 * W, .40 * H, .30), (W, H, .40 * W, .45 * H, .24)):
                d = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
                a = (forca * np.clip(1 - d / .7, 0, 1))[..., None]
                img = img * (1 - a) + roxo * a
            qx, qy = np.abs(xx - W / 2) - (W / 2 - R), np.abs(yy - H / 2) - (H / 2 - R)
            sd = np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - R
            m = np.clip(0.5 - sd, 0, 1)[..., None]
            img = img * m + 1.0 * (1 - m)                      # fora do canto = cor-chave (transparente)
            ok, png = cv2.imencode(".png", np.clip(img, 0, 255).astype(np.uint8)[..., ::-1])
            return tk.PhotoImage(data=base64.b64encode(png.tobytes())) if ok else None
        except Exception:  # noqa: BLE001
            return None

    # ---------- camada transparente com as caixas dos jogadores ----------
    def _criar_overlay(self):
        ov = tk.Toplevel(self)
        ov.overrideredirect(True)
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        ov.geometry(f"{sw}x{sh}+0+0")
        ov.configure(bg=KEY_OVERLAY)
        ov.attributes("-topmost", True)
        ov.attributes("-transparentcolor", KEY_OVERLAY)
        cv = tk.Canvas(ov, width=sw, height=sh, bg=KEY_OVERLAY, highlightthickness=0)
        cv.pack()
        ov.update_idletasks()
        try:  # clique passa direto pelo overlay (não atrapalha o jogo)
            u = ctypes.windll.user32
            hwnd = u.GetParent(ov.winfo_id()) or ov.winfo_id()
            estilo = u.GetWindowLongW(hwnd, -20)
            u.SetWindowLongW(hwnd, -20, estilo | 0x80000 | 0x20)  # LAYERED | TRANSPARENT
        except Exception:  # noqa: BLE001
            pass
        self.overlay, self.overlay_cv = ov, cv
        if self.stream_ativo:
            streammode.aplicar(streammode.hwnd_tk(ov), True)

    def _desenhar_caixas(self):
        # o círculo normalmente é da GPU (gpu_overlay); o tkinter só desenha se a GPU falhar
        circulo_tk = self.puxe_ativo and not (self.gpu_ov and self.gpu_ov.ok)
        gl_ok = bool(self.ov_players and self.ov_players.ok)
        caixas = bool(self.jog_ativo and self.jog) and not gl_ok   # com o overlay OpenGL ok, a GPU desenha
        if not (caixas or circulo_tk):
            if self.overlay:
                self.overlay_cv.delete("cx")
            return
        if self.overlay is None:
            self._criar_overlay()
        cv = self.overlay_cv
        cv.delete("cx")
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        if circulo_tk:
            cx, cy, r = sw / 2 + puxe.OFFSET_X, sh / 2 + puxe.OFFSET_Y, self.puxe.raio
            cv.create_oval(cx - r, cy - r, cx + r, cy + r, outline=COR_CAIXA, width=3, tags="cx")
            al = self.puxe.alvo_recente()
            if al:
                cv.create_rectangle(al[0], al[1], al[2], al[3], outline=COR_CAIXA, width=3, tags="cx")
                cv.create_oval(al[4] - 8, al[5] - 8, al[4] + 8, al[5] + 8, outline=COR_CAIXA, width=3, tags="cx")
        if not caixas:
            return
        for caixa, kps in self.jog.pessoas():
            x1, y1, x2, y2 = caixa[0] * sw, caixa[1] * sh, caixa[2] * sw, caixa[3] * sh
            if self.estilo == "esqueleto" and kps is not None:
                ok = kps[:, 2] >= jogadores.KP_CONF_MIN
                for p, q in jogadores.OSSOS:
                    if ok[p] and ok[q]:
                        cv.create_line(kps[p, 0] * sw, kps[p, 1] * sh, kps[q, 0] * sw, kps[q, 1] * sh,
                                       fill=COR_CAIXA, width=3, capstyle="round", tags="cx")
                for i in range(17):
                    if ok[i]:
                        x, y = kps[i, 0] * sw, kps[i, 1] * sh
                        cv.create_oval(x - 3, y - 3, x + 3, y + 3, fill=COR_CAIXA, outline="", tags="cx")
                if ok[0]:  # cabeça
                    r = max(6, (y2 - y1) * 0.07)
                    x, y = kps[0, 0] * sw, kps[0, 1] * sh
                    cv.create_oval(x - r, y - r, x + r, y + r, outline=COR_CAIXA, width=3, tags="cx")
            else:
                cv.create_rectangle(x1, y1, x2, y2, outline=COR_CAIXA, width=2, tags="cx")
                cv.create_text(x1 + 2, max(10, y1 - 8), anchor="w", fill=COR_CAIXA,
                               text="JOGADOR", font=("Segoe UI", 9, "bold"), tags="cx")

    def _loop_overlay(self):
        self._desenhar_caixas()
        self.after(33, self._loop_overlay)   # ~30 quadros por segundo (a detecção também é ~30/s)

    def draw(self):
        c = self.c
        c.delete("chrome")
        if self.bgimg is not None:
            c.create_image(0, 0, image=self.bgimg, anchor="nw", tags=("chrome", "drag"))
        else:
            rrect(c, 0, 0, W, H, R, fill=BG, outline=BG, tags=("chrome", "drag"))
        # o contorno (polígono sem preenchimento) fica POR CIMA do fundo e engole o clique: precisa ser "drag" também
        rrect(c, 0, 0, W, H, R, fill="", outline="#262828", tags=("chrome", "drag"))
        # rodapé (cantos de baixo arredondados)
        c.create_rectangle(1, H - FOOT, W - 1, H - R, fill="#141616", outline="", tags=("chrome", "drag"))
        rrect(c, 1, H - 2 * R, W - 1, H - 1, R, fill="#141616", outline="", tags=("chrome", "drag"))
        c.create_text(W / 2, H - FOOT / 2 - 1, text="RP Auto [local] para Windows", fill="#4d5050",
                      font=(FONTE, 8), tags=("chrome", "drag"))
        # linhas de divisão
        c.create_line(1, TOP, W - 1, TOP, fill=DV, tags=("chrome", "drag"))
        c.create_line(SIDE, TOP, SIDE, H - FOOT, fill=DV, tags=("chrome", "drag"))
        # logo: texto escuro com brilho roxo + lâminas
        txt = "\u2009".join("RP AUTO")
        for raio, cor in ((3, "#2a0e45"), (2, "#4a1580"), (1, "#7a22c8")):
            for dx in (-raio, 0, raio):
                for dy in (-raio, 0, raio):
                    if dx or dy:
                        c.create_text(22 + dx, 31 + dy, text=txt, anchor="w", fill=cor,
                                      font=(FONTE, 15, "bold"), tags=("chrome", "drag"))
        c.create_text(22, 31, text=txt, anchor="w", fill="#1c0b2c", font=(FONTE, 15, "bold"), tags=("chrome", "drag"))
        c.create_image(70, 8, image=self.ic.marca(100, 39), anchor="nw", tags=("chrome", "drag"))
        # topo: título da página, estado e fechar
        self.titulo = c.create_text(SIDE + 24, TOP / 2, text="", anchor="w", fill="#6a6e6e", font=(FONTE, 11), tags="drag")
        self.chip = c.create_text(W - 56, TOP / 2, text="Parado", anchor="e", fill="#4d5050", font=(FONTE, 9), tags="drag")
        if self.ic.disponivel:
            c.create_image(W - 28, TOP / 2, image=self.ic.icone("fechar", MUTED, 18), tags=("chrome", "close"))
        else:
            c.create_text(W - 28, TOP / 2, text="\u2715", fill=MUTED, font=(FONTE, 11), tags=("chrome", "close"))
        c.tag_raise(self.win)
        c.tag_raise(self.titulo)
        c.tag_raise(self.chip)

    # ---------- menu lateral (coluna) ----------
    def _sidebar(self):
        c = self.c
        self._itens, y = [], TOP + 14
        for grupo, itens in self.GRUPOS:
            c.create_text(26, y + 10, text=grupo, anchor="w", fill="#3b3e3e", font=(FONTE, 10, "bold"))
            y += 32
            for rotulo, icone in itens:
                fundo = rrect(c, 14, y, SIDE - 14, y + 38, 10, fill="#141414", outline="", state="hidden")
                brilho = c.create_line(15, y + 9, 15, y + 29, width=7, capstyle="round", fill="#3a0f5c", state="hidden")
                barra = c.create_line(15, y + 9, 15, y + 29, width=3, capstyle="round", fill=ROXO, state="hidden")
                ico = c.create_image(37, y + 19, image=self.ic.icone(icone, "#5d6161", 20))
                txt = c.create_text(58, y + 19, text=rotulo, anchor="w", fill="#6a6e6e", font=(FONTE, 10))
                self._itens.append(dict(y=y, fundo=fundo, barra=barra, brilho=brilho, ico=ico, txt=txt, icone=icone))
                y += 44
            y += 8

    def _item_em(self, e):
        if not (0 <= e.x < SIDE and TOP < e.y < H - FOOT):
            return None
        for i, it in enumerate(self._itens):
            if it["y"] <= e.y <= it["y"] + 38:
                return i
        return None

    def _clique_lateral(self, e):
        i = self._item_em(e)
        if i is not None:
            self.ir(i)

    def _mover_lateral(self, e):
        self.c.configure(cursor="hand2" if self._item_em(e) is not None else "")

    def ir(self, i):
        """Mostra a página i e marca o item do menu."""
        self.pg = i
        self.paginas[i].tkraise()
        for k, it in enumerate(self._itens):
            sel = k == i
            for chave in ("fundo", "barra", "brilho"):
                self.c.itemconfigure(it[chave], state="normal" if sel else "hidden")
            self.c.itemconfigure(it["txt"], fill="#e4e4e4" if sel else "#6a6e6e")
            self.c.itemconfigure(it["ico"], image=self.ic.icone(it["icone"], ROXO if sel else "#5d6161", 20))
        nomes = [r for _, its in self.GRUPOS for r, _ in its]
        self.c.itemconfigure(self.titulo, text=nomes[i])

    # ---------- páginas ----------
    def _pagina(self, f):
        p = tk.Frame(f, bg=BG, padx=14, pady=16)
        p.place(x=0, y=0, relwidth=1, relheight=1)
        p.columnconfigure((0, 1), weight=1, uniform="col")
        self.paginas.append(p)
        return p

    @staticmethod
    def _grade(card, linha, col, span=1, baixo=12):
        card.grid(row=linha, column=col, rowspan=span, sticky="new" if span == 1 else "nsew",
                  padx=(0, 7) if col == 0 else (7, 0), pady=(0, baixo))

    def build_conteudo(self, f):
        self.paginas = []
        ic = lambda nome: self.ic.icone(nome, ROXO, 18)   # noqa: E731

        # --- 0 · Informação: Stream mode ---
        p = self._pagina(f)
        self.fn_s = Cartao(p, "Stream mode", ic("olho"), self.alternar_stream, ativo=False)
        self.sw_s = self.fn_s.chave
        self.fn_s.valor("Atalho", "Y")
        self.fn_s.valor("Pra você", "visível")
        self.fn_s.valor("Na live / vídeo", "invisível")
        self.lbl_estado_s = self.fn_s.estado()
        self._grade(self.fn_s, 0, 0)

        # --- 1 · IA Prisão ---
        p = self._pagina(f)
        self.fn = Cartao(p, "IA Prisão RP", ic("chip"), self.alternar, ativo=False)
        self.sw_ia = self.fn.chave
        self.fn.valor("Atalho", "F8")
        self.fn.valor("Pulo automático", f"{core.INTERVALO_PULO:g} s")
        self.fn.valor("Desvio de parede", "automático")
        self.lbl_estado = self.fn.estado()
        self._grade(self.fn, 0, 0)

        # --- 1 · Puxe ---
        p = self._pagina(f)
        self.fn_p = Cartao(p, "Puxe teste", ic("alvo"), self.alternar_puxe, ativo=False)
        self.sw_p = self.fn_p.chave
        self.fn_p.valor("Atalho", "F9")
        self.esc_raio = self.fn_p.deslizar("Círculo", puxe.RAIO_MIN, puxe.RAIO_MAX, 1, self.puxe.raio,
                                           lambda v: self.puxe.definir_raio(float(v)), lambda v: f"{v:.0f} px")
        self.esc_forca = self.fn_p.deslizar("Força", puxe.FORCA_MIN, puxe.FORCA_MAX, 0.05, self.puxe.forca,
                                            lambda v: setattr(self.puxe, "forca", float(v)),
                                            lambda v: f"{v:.2f}".replace(".", ","))
        self.esc_phz = self.fn_p.deslizar("Frequência", 30, 144, 2, self.puxe_hz, self._mudar_phz,
                                          lambda v: f"{v:.0f}/s")
        self.fn_p.valor("Tamanho do círculo", "PgUp / PgDn")
        self.lbl_estado_p = self.fn_p.estado()
        self._grade(self.fn_p, 0, 0)

        # --- 2 · Players ---
        p = self._pagina(f)
        self.fn_j = Cartao(p, "Ver players", ic("players"), self.alternar_jogadores, ativo=False)
        self.sw_j = self.fn_j.chave
        self.chk_new = self.fn_j.marcar("New players", self.alternar_new)
        self.lbl_alcance = self.fn_j.dica()
        self.esc_hz = self.fn_j.deslizar("Detecções", 10, DET_HZ_MAX, 10, self.det_hz, self._mudar_hz,
                                         lambda v: "sem teto" if v >= DET_HZ_MAX else f"{v:.0f}/s")
        self.fn_j.menu("Estilo", ["Esqueleto", "Caixa"], 0, self._set_estilo)
        self.fn_j.menu("Sincronia", self.SINCRONIAS, self.vsync_i, self._set_vsync)
        self.lbl_estado_j = self.fn_j.estado()
        self._grade(self.fn_j, 0, 0, span=2)
        m = Cartao(p, "Meu personagem", ic("calibrar"))
        m.valor("Atalho", "F7")
        m.botao("Calibrar", "Calibrar", self.calibrar_proprio)
        m.botao("Limpar calibração", "Limpar", self.limpar_proprio)
        self.lbl_calib = m.dica()
        self._grade(m, 0, 1)
        self._atualiza_new()
        self._atualiza_calib()

        # --- 2b · Zonas (pincel) ---
        p = self._pagina(f)
        self.fn_z = Cartao(p, "Zonas sem puxe", ic("caixa"), self.alternar_zonas, ativo=self.zonas.ativo)
        self.sw_z = self.fn_z.chave
        self.fn_z.valor("Atalho (editar)", "F6")
        self.fn_z.botao("Nova box", "Adicionar", self.zona_nova)
        self.fn_z.botao("Última box", "Remover", self.zona_remover)
        self.fn_z.botao("Todas as boxes", "Limpar", self.zona_limpar)
        self.chk_edit = self.fn_z.marcar("Mover / redimensionar", self.alternar_edicao_zonas)
        self.chk_mostrar = self.fn_z.marcar("Mostrar contorno", self.alternar_mostrar_zonas)
        self.chk_mostrar.set(self.zonas.mostrar)
        self.lbl_estado_z = self.fn_z.estado()
        self._grade(self.fn_z, 0, 0)
        como = Cartao(p, "Como usar", ic("olho"))
        como.dica("Clique em Adicionar: aparece uma box roxa. Arraste pra cima do seu boneco (ou de onde "
                  "estiver puxando errado). O canto de baixo-direita e a rodinha do mouse mudam o tamanho; "
                  "botão direito apaga.")
        como.dica("Tudo que estiver dentro de uma box não puxa e não aparece esqueleto/caixa. "
                  "Desmarque 'Mover / redimensionar' (ou F6) pra travar: a box vira só um contorno e o clique passa.")
        self._grade(como, 0, 1)
        self.editor_zonas.ao_mudar = self._atualiza_zonas
        self._atualiza_zonas()

        # --- 3 · Status ---
        p = self._pagina(f)
        s = Cartao(p, "Sistema", ic("status"))
        self.v_estado = s.valor("Estado", "Parado")
        self.v_mod = s.valor("Módulos ligados", "0 de 3")
        self.v_inf = s.valor("Inferência", "-")
        self.v_det = s.valor("Detecção", "-")
        s.valor("Esconder / mostrar painel", "M")
        self._grade(s, 0, 0)
        lg = Cartao(p, "Log", ic("status"))
        self.status = tk.Text(lg.corpo, height=12, width=10, wrap="word", bg="#0b0c0c", fg="#b9bcbc",
                              relief="flat", bd=0, highlightthickness=1, highlightbackground=LN,
                              font=("Consolas", 9), padx=8, pady=6)
        self.status.pack(fill="both", expand=True, padx=10, pady=(2, 4))
        self.status.configure(state="disabled")
        self._grade(lg, 0, 1)

    def _atualiza_painel(self):
        """Chip do topo e página Status."""
        n = int(self.ativo) + int(self.jog_ativo) + int(self.puxe_ativo)
        self.c.itemconfigure(self.chip, text=(f"{n} ativo" + ("s" if n > 1 else "")) if n else "Parado",
                             fill=ROXO if n else "#4d5050")
        self.v_estado.configure(text="Ativo" if n else "Parado")
        self.v_mod.configure(text=f"{n} de 3")
        self.v_inf.configure(text=self.jog.modo if self.jog else "-")
        self.v_det.configure(text=f"{self.jog.fps:.0f}/s" if self.jog else "-")

    # ---------- zonas (pincel) ----------
    def _atualiza_zonas(self):
        ed, z = self.editor_zonas, self.zonas
        n = len(z.lista())
        self.chk_edit.set(ed.editando)
        self.chk_mostrar.set(z.mostrar)
        self.fn_z.definir(z.ativo)
        if not z.ativo:
            txt = "Desativada · as boxes não filtram nada"
        elif ed.editando:
            txt = f"Editando · {n} box(es) · arraste pra mover, canto = tamanho, botão direito = apagar"
        else:
            txt = f"Ativada · {n} box(es) · puxe e esqueleto ignoram o que estiver dentro" if n else \
                "Ativada · nenhuma box ainda (clique em Adicionar)"
        self.lbl_estado_z.configure(text=txt, fg=PURPLE if z.ativo else TXT_OFF)

    def alternar_zonas(self):
        self.editor_zonas.definir_ativo(not self.zonas.ativo)
        self._atualiza_zonas()

    def zona_nova(self):
        self.editor_zonas.adicionar()

    def zona_remover(self):
        self.editor_zonas.remover_ultima()

    def zona_limpar(self):
        self.editor_zonas.limpar()

    def alternar_edicao_zonas(self):
        self.editor_zonas.definir_edicao(not self.editor_zonas.editando)

    def alternar_mostrar_zonas(self):
        self.editor_zonas.definir_mostrar(not self.zonas.mostrar)
        self._atualiza_zonas()

    def _mudar_phz(self, v):
        self.puxe_hz = float(v)
        if self.svc_puxe:
            self.svc_puxe.hz = self.puxe_hz

    def _mudar_hz(self, v):
        self.det_hz = float(v)
        if self.jog:
            self.jog.hz = self.det_hz

    def _pintar(self, card, est, sw, ativo, texto=None):
        card.definir(ativo)
        est.configure(text=texto or ("Ativada" if ativo else "Desativada"), fg=PURPLE if ativo else TXT_OFF)

    def _atualiza_new(self):
        self.chk_new.set(self.new_players)
        self.lbl_alcance.configure(text="Automático: tela inteira, recortes e zoom" if self.new_players
                                   else "Desligado: só a tela inteira")

    def _atualiza_calib(self):
        p = jogadores.PROPRIO
        if p.calibrando:
            est = "Calibrando... fique parado, sem ninguém por perto."
        elif p.calib_msg.startswith("falhou"):
            est = p.calib_msg
        elif p.calibrado:
            est = "Calibrado. Limpar volta ao automático."
        else:
            est = "Automático. Clique em Calibrar ou aperte F7."
        self.lbl_calib.configure(text=est[:92])

    def calibrar_proprio(self):
        jogadores.PROPRIO.calibrar()
        self._atualiza_calib()

    def limpar_proprio(self):
        jogadores.PROPRIO.limpar_calibracao()
        self._atualiza_calib()

    def alternar_new(self):
        self.new_players = not self.new_players
        self._atualiza_new()
        if self.jog:
            self.jog.new_players = self.new_players

    def alternar_stream(self):
        self.stream_ativo = not self.stream_ativo
        on = self.stream_ativo
        streammode.ATIVO = on
        ok = streammode.aplicar(streammode.hwnd_tk(self), on)
        if self.overlay is not None:
            ok = streammode.aplicar(streammode.hwnd_tk(self.overlay), on) and ok
        if on and not ok:   # Windows antigo: não deixa o app achar que está escondido
            self.stream_ativo = streammode.ATIVO = False
            streammode.aplicar(streammode.hwnd_tk(self), False)
            self._pintar(self.fn_s, self.lbl_estado_s, self.sw_s, False,
                         "Não suportado: precisa do Windows 10 versão 2004 ou mais novo")
            self.lbl_estado_s.configure(fg=ERRO)
            return
        if self.ov_players:
            self.ov_players.definir_stream(on)
        self.editor_zonas.definir_stream(on)
        self._pintar(self.fn_s, self.lbl_estado_s, self.sw_s, on,
                     "Ativado · app e overlays escondidos da live e da gravação" if on else None)

    def _set_estilo(self, i):
        self.estilo = self.ESTILOS[i]

    def _set_vsync(self, i):
        self.vsync_i = i
        if self.ov_players:
            self.ov_players.definir_vsync(overlay_players.MODOS_VSYNC[i][0])

    def _atualiza_servico(self):
        """A detecção de tela inteira roda só com VER PLAYERS ligado (o puxe tem loop próprio)."""
        if self.jog_ativo and self.jog is None:
            self.jog = ServicoJogadores(zonas_=self.zonas)
            self.jog.hz = self.det_hz
            self.jog.new_players = self.new_players
            self.jog.iniciar()
            self.ov_players = overlay_players.OverlayPlayers(
                self.jog, lambda: self.estilo, overlay_players.MODOS_VSYNC[self.vsync_i][0])
            self.ov_players.definir_stream(self.stream_ativo)
            self.ov_players.iniciar()
        elif not self.jog_ativo and self.jog is not None:
            if self.ov_players:
                self.ov_players.parar()
                self.ov_players = None
            self.jog.parar()
            self.jog = None

    def alternar_jogadores(self):
        self.jog_ativo = not self.jog_ativo
        self._pintar(self.fn_j, self.lbl_estado_j, self.sw_j, self.jog_ativo)
        self._atualiza_servico()

    def alternar_puxe(self):
        if not self.puxe_ativo:
            self.puxe_ativo = True
            self.puxe.ativo = True
            self._pintar(self.fn_p, self.lbl_estado_p, self.sw_p, True)
            self.gpu_ov = gpu_overlay.OverlayGPU(self.puxe)
            self.gpu_ov.iniciar()
            self.svc_puxe = puxe.ServicoPuxe(self.puxe)
            self.svc_puxe.hz = self.puxe_hz
            self.svc_puxe.iniciar()
        else:
            self.puxe_ativo = False
            self.puxe.desligar()
            self._pintar(self.fn_p, self.lbl_estado_p, self.sw_p, False)
            if self.gpu_ov:
                self.gpu_ov.parar()
                self.gpu_ov = None
            if self.svc_puxe:
                self.svc_puxe.parar()
                self.svc_puxe = None
        self._atualiza_servico()

    # a thread só escreve a string; a UI lê no tick (tkinter não é thread-safe)
    def set_status(self, texto):
        self._status = texto

    def tick(self):
        self.status.configure(state="normal")
        self.status.delete("1.0", "end")
        self.status.insert("1.0", self._status)
        self.status.configure(state="disabled")
        # F8 global
        try:
            f8 = bool(ctypes.windll.user32.GetAsyncKeyState(VK_F8) & 0x8000)
        except Exception:  # noqa: BLE001
            f8 = False
        if f8 and not self._f8_antes:
            self.alternar()
        self._f8_antes = f8
        try:
            u = ctypes.windll.user32
            f9 = bool(u.GetAsyncKeyState(VK_F9) & 0x8000)
            if f9 and not self._f9_antes:
                self.alternar_puxe()
            self._f9_antes = f9
            f6 = bool(u.GetAsyncKeyState(VK_F6) & 0x8000)
            if f6 and not self._f6_antes:
                self.alternar_edicao_zonas()
            self._f6_antes = f6
            f7 = bool(u.GetAsyncKeyState(VK_F7) & 0x8000)
            if f7 and not self._f7_antes:
                self.calibrar_proprio()
            self._f7_antes = f7
            ms = u.GetAsyncKeyState(VK_PAINEL)
            m_baixo, m_toque = bool(ms & 0x8000), bool(ms & 0x0001)   # toque rápido entre dois ticks também vale
            if (m_baixo and not self._m_antes) or (m_toque and not m_baixo):
                self.alternar_painel()
            self._m_antes = m_baixo
            y = bool(u.GetAsyncKeyState(VK_Y) & 0x8000)
            if y and not self._y_antes:
                self.alternar_stream()
            self._y_antes = y
            if self.puxe_ativo:   # segurar PgUp/PgDn muda o círculo
                if u.GetAsyncKeyState(VK_PGUP) & 0x8000:
                    self.puxe.definir_raio(self.puxe.raio + PASSO_TECLA_RAIO)
                if u.GetAsyncKeyState(VK_PGDN) & 0x8000:
                    self.puxe.definir_raio(self.puxe.raio - PASSO_TECLA_RAIO)
                if abs(self.esc_raio.get() - self.puxe.raio) >= 1:
                    self.esc_raio.set(self.puxe.raio)
        except Exception:  # noqa: BLE001
            pass
        if self.puxe_ativo:
            ov, sv = self.gpu_ov, self.svc_puxe
            if ov is None or ov.ok is None:
                render = "iniciando..."
            elif ov.ok:
                render = "GPU" + (f" ({ov.placa})" if ov.placa else "")
            else:
                render = "CPU (GPU falhou)"
            if sv is not None and sv.erro:
                self.lbl_estado_p.configure(text=f"Erro · {sv.erro[:85]}", fg=ERRO)
            else:
                alvo = "TRAVADO" if self.puxe.tem_alvo else "sem alvo"
                lat = f"{self.puxe.lat_ms:.0f}ms · {sv.hz_real:.0f}/s" if sv else ""
                self.lbl_estado_p.configure(
                    text=f"Ativada · {self.puxe.raio:.0f}px · {alvo} · {lat} · {render}"[:100], fg=PURPLE)
            if ov is not None and ov.ok is False and ov.erro and not self.ativo:
                self.set_status(f"overlay GPU indisponível (usando CPU): {ov.erro[:160]}")
        if self.jog_ativo and self.jog:
            if self.jog.erro:
                self.lbl_estado_j.configure(text=f"Erro · {self.jog.erro[:90]}", fg=ERRO)
            else:
                ov = self.ov_players
                if ov is None or ov.ok is None:
                    desenho = "overlay: iniciando..."
                elif ov.ok:
                    desenho = f"overlay GPU (OpenGL) {ov.fps:.0f}/s no monitor de {ov.hz_monitor} Hz"
                else:
                    desenho = "overlay: CPU (OpenGL falhou)"
                self.lbl_estado_j.configure(
                    text=f"Ativada · {len(self.jog.pessoas())} jogador(es) · {self.jog.fps:.0f} det/s · "
                         f"new players {'ON' if self.new_players else 'OFF'}\n"
                         f"{self.jog.modo} · {desenho} · atraso {self.jog.lat_ms:.0f} ms"[:200],
                    justify="left", fg=PURPLE)
        self._atualiza_calib()
        self._atualiza_painel()
        self.after(70, self.tick)

    def alternar(self):
        if not self.ativo:
            self.ativo = True
            self._pintar(self.fn, self.lbl_estado, self.sw_ia, True)
            self.auto = Automacao(self.set_status)
            self.auto.iniciar()
        else:
            self.ativo = False
            self._pintar(self.fn, self.lbl_estado, self.sw_ia, False)
            if self.auto:
                self.auto.parar()
            self.set_status("Parado.")

    def fechar(self):
        self.editor_zonas.fechar()
        self.puxe.desligar()
        if self.svc_puxe:
            self.svc_puxe.parar()
        if self.gpu_ov:
            self.gpu_ov.parar()
        if self.ov_players:
            self.ov_players.parar()
        if self.jog:
            self.jog.parar()
        if self.auto:
            self.auto.parar()
            time.sleep(0.2)  # dá tempo da thread soltar as teclas
        self.destroy()

    def start(self, e):
        self._dx, self._dy = e.x_root - self.winfo_x(), e.y_root - self.winfo_y()

    def move(self, e):
        self.geometry(f"+{e.x_root - self._dx}+{e.y_root - self._dy}")

    def alternar_painel(self):
        """M: esconde/mostra o painel. Os módulos (puxe, players, IA) continuam rodando escondidos."""
        Menu.fechar_todos()
        if self.painel_visivel:
            self.painel_visivel = False
            self.withdraw()
        else:
            self.painel_visivel = True
            self.deiconify()
            self.attributes("-topmost", True)
            self.lift()


if __name__ == "__main__":
    multiprocessing.freeze_support()   # o overlay OpenGL dos players roda em outro processo (necessário no .exe)
    App().mainloop()
