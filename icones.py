"""
Ícones SVG do RP Auto (vetor, nada de emoji de teclado).

Os desenhos ficam aqui em texto SVG e são pintados na cor pedida na hora de usar. A interface
(tkinter) mostra SVG pela biblioteca `tksvg`; se ela não existir, o app abre normalmente, só sem
ícones (nunca quebra). O mesmo texto SVG alimenta o preview em HTML.
"""

# corpo de cada ícone, grade 24x24, traço arredondado
CORPOS = {
    "escudo": '<path d="M12 2.5 4.5 5.5v6c0 4.6 3.1 8.2 7.5 10 4.4-1.8 7.5-5.4 7.5-10v-6z"/>'
              '<circle cx="12" cy="11.5" r="3.2"/><path d="M12 6.8v2M12 14.2v2M7.3 11.5h2M14.7 11.5h2"/>',
    "chip": '<rect x="6" y="6" width="12" height="12" rx="2.5"/><rect x="9.5" y="9.5" width="5" height="5" rx="1"/>'
            '<path d="M9 2.5v3M15 2.5v3M9 18.5v3M15 18.5v3M2.5 9h3M2.5 15h3M18.5 9h3M18.5 15h3"/>',
    "players": '<path d="M3 8V5.5A2.5 2.5 0 0 1 5.5 3H8M16 3h2.5A2.5 2.5 0 0 1 21 5.5V8M21 16v2.5a2.5 2.5 0 0 1-2.5 2.5H16'
               'M8 21H5.5A2.5 2.5 0 0 1 3 18.5V16"/><circle cx="12" cy="9.5" r="2.5"/>'
               '<path d="M7.5 17c.5-2.6 2.3-4 4.5-4s4 1.4 4.5 4"/>',
    "alvo": '<circle cx="12" cy="12" r="8.5"/><circle cx="12" cy="12" r="3.5"/><path d="M12 1.5v4M12 18.5v4M1.5 12h4M18.5 12h4"/>',
    "fechar": '<path d="M6 6l12 12M18 6 6 18"/>',
    "esqueleto": '<circle cx="12" cy="4.5" r="2"/><path d="M12 7v7M7 9.5l5-1.5 5 1.5M12 14l-4 7M12 14l4 7"/>',
    "caixa": '<rect x="5" y="3.5" width="14" height="17" rx="2"/>',
    "monitor": '<rect x="2.5" y="4" width="19" height="12.5" rx="2"/><path d="M8.5 20.5h7M12 16.5v4"/>',
    "radar": '<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="4.5"/><path d="M12 12 18.4 5.6"/>',
    "olho": '<path d="M2 12s3.6-6.5 10-6.5S22 12 22 12s-3.6 6.5-10 6.5S2 12 2 12Z"/><circle cx="12" cy="12" r="3"/>',
    "status": '<path d="M5 20v-8M12 20V5M19 20v-11"/>',
    "calibrar": '<circle cx="9.5" cy="8" r="3.5"/><path d="M3 20c.6-3.7 3.1-5.8 6.5-5.8 1.4 0 2.6.3 3.6.9M15.5 17.5l2.2 2.2 4-4.3"/>',
}


def svg(nome, cor="#ffffff", tam=24, largura=1.6):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{tam}" height="{tam}" viewBox="0 0 24 24" '
            f'fill="none" stroke="{cor}" stroke-width="{largura}" stroke-linecap="round" stroke-linejoin="round">'
            f'{CORPOS[nome]}</svg>')


def logo(tam=30, cor="#4c9aff"):
    """Escudo de traço fino dentro de um quadrado escuro com borda (sóbrio, sem degradê)."""
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{tam}" height="{tam}" viewBox="0 0 32 32">'
            '<rect x="0.5" y="0.5" width="31" height="31" rx="7" fill="#12151b" stroke="#222831"/>'
            f'<g transform="translate(5 5)" fill="none" stroke="{cor}" stroke-width="1.6" stroke-linecap="round" '
            f'stroke-linejoin="round">{CORPOS["escudo"]}</g></svg>')


def marca(larg=110, alto=43):
    """Marca do cabeçalho: duas lâminas roxas (o brilho é desenhado pela interface)."""
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{larg}" height="{alto}" viewBox="0 0 150 58">'
            '<path d="M4 16C30 2 62 0 92 9 64 8 34 9 4 16Z" fill="#a21cff"/>'
            '<path d="M56 5 108 54 60 9Z" fill="#a21cff"/></svg>')


def chave(ligada, cor="#4c9aff"):
    """Interruptor fino 36x20 (liga/desliga)."""
    fundo, bola, x = (cor, "#0b0d11", 26) if ligada else ("#222831", "#7d8794", 10)
    return ('<svg xmlns="http://www.w3.org/2000/svg" width="36" height="20" viewBox="0 0 36 20">'
            f'<rect x="1" y="1" width="34" height="18" rx="9" fill="{fundo}"/>'
            f'<circle cx="{x}" cy="10" r="6" fill="{bola}"/></svg>')


class Icones:
    """Cache de imagens do tkinter feitas a partir do SVG. Sem tksvg devolve imagem vazia."""

    def __init__(self):
        self._cache = {}
        try:
            import tksvg
            self._tksvg = tksvg
        except Exception:  # noqa: BLE001
            self._tksvg = None

    @property
    def disponivel(self):
        return self._tksvg is not None

    def _imagem(self, chave_cache, texto, vazio=(1, 1)):
        import tkinter as tk
        if chave_cache not in self._cache:
            img = None
            if self._tksvg is not None:
                try:
                    img = self._tksvg.SvgImage(data=texto)
                except Exception:  # noqa: BLE001
                    img = None
            self._cache[chave_cache] = img or tk.PhotoImage(width=vazio[0], height=vazio[1])
        return self._cache[chave_cache]

    def icone(self, nome, cor="#ffffff", tam=20):
        return self._imagem((nome, cor, tam), svg(nome, cor, tam), (tam, tam))

    def logo(self, tam=30):
        return self._imagem(("logo", tam), logo(tam), (tam, tam))

    def marca(self, larg=110, alto=43):
        return self._imagem(("marca", larg), marca(larg, alto), (larg, alto))

    def chave(self, ligada, cor="#4c9aff"):
        return self._imagem(("chave", ligada, cor), chave(ligada, cor), (36, 20))
