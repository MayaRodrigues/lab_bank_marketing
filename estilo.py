"""
Camada de apresentação do app: tokens de cor, CSS e componentes de layout.

A paleta categórica e as cores de status ficam em .streamlit/config.toml, que o
Streamlit aplica sozinho aos gráficos Plotly (em tema claro e escuro). Aqui ficam
só as peças que o tema não cobre: o CSS dos componentes próprios e o ajuste
estrutural das figuras (margens, legenda, eixos).

As superfícies usam color-mix sobre currentColor, então todo componente se adapta
ao tema claro ou escuro sem duplicar paleta.
"""
from __future__ import annotations

import streamlit as st

# ---------------------------------------------------------------------------
# Cores de status (fixas, nunca tematizadas) — sempre acompanhadas de rótulo
# ---------------------------------------------------------------------------
STATUS = {
    "estável": "#0ca30c",
    "atenção": "#fab219",
    "mudança significativa": "#d03b3b",
}
BOM, ALERTA, CRITICO = "#0ca30c", "#fab219", "#d03b3b"

# Pares divergentes para ΔF1 (polaridade: ajuda × não ajuda)
DIVERGENTE = ["#1c5cab", "#3987e5", "#86b6ef", "#f0efec", "#f0a9a8", "#e34948", "#a32625"]

# Paleta categórica, nas duas versões (as mesmas oito matizes, com o passo
# ajustado à superfície). É a mesma ordem declarada em .streamlit/config.toml.
SERIES_CLARO = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100",
                "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
SERIES_ESCURO = ["#3987e5", "#d95926", "#199e70", "#c98500",
                 "#d55181", "#008300", "#9085e9", "#e66767"]
NEUTRA = "#898781"  # "não se aplica" / linhas de referência


def paleta() -> list[str]:
    """A paleta da superfície atual."""
    try:
        escuro = st.context.theme.type == "dark"
    except Exception:
        escuro = False
    return SERIES_ESCURO if escuro else SERIES_CLARO


def mapa_cores(chaves) -> dict:
    """Prende cada entidade a uma cor fixa pela posição no catálogo completo, não
    pela ordem do filtro — assim tirar um modelo da seleção não repinta os outros."""
    p = paleta()
    return {k: p[i % len(p)] for i, k in enumerate(chaves)}

CSS = """
<style>
/* ------------------------------- base ---------------------------------- */
.block-container { padding-top: 2.2rem; padding-bottom: 4rem; max-width: 1320px; }
#MainMenu, footer { visibility: hidden; }

/* ----------------------------- cabeçalho -------------------------------- */
.lab-head { margin: 0 0 1.35rem; }
.lab-head h1 { margin: 0 0 .2rem; font-size: 1.55rem; font-weight: 640;
               letter-spacing: -.022em; line-height: 1.2; }
.lab-head .sub { font-size: .93rem; opacity: .6; line-height: 1.45; }
.lab-meta { display: flex; flex-wrap: wrap; gap: .35rem 1.1rem; margin-top: .95rem;
            padding-top: .8rem; font-size: .775rem; line-height: 1.5;
            border-top: 1px solid color-mix(in srgb, currentColor 13%, transparent); }
.lab-meta div { opacity: .55; }
.lab-meta b { font-weight: 560; opacity: .92; }

/* ------------------------------ seções ---------------------------------- */
.sec { margin: 1.85rem 0 .7rem; }
.sec.topo { margin-top: .5rem; }
.sec h4 { margin: 0; font-size: 1rem; font-weight: 620; letter-spacing: -.012em; }
.sec p { margin: .22rem 0 0; font-size: .83rem; opacity: .57;
         max-width: 82ch; line-height: 1.5; }

/* ------------------------------- KPIs ----------------------------------- */
.kpi-row { display: grid; gap: .6rem; margin: .15rem 0 .35rem;
           grid-template-columns: repeat(auto-fit, minmax(148px, 1fr)); }
.kpi { border: 1px solid color-mix(in srgb, currentColor 13%, transparent);
       background: color-mix(in srgb, currentColor 2.5%, transparent);
       border-radius: .6rem; padding: .7rem .85rem .78rem; }
.kpi .rot { font-size: .69rem; text-transform: uppercase; letter-spacing: .055em;
            opacity: .52; font-weight: 600; }
.kpi .val { font-size: 1.5rem; font-weight: 620; letter-spacing: -.025em;
            line-height: 1.15; margin-top: .22rem; }
.kpi .nota { font-size: .735rem; opacity: .5; margin-top: .18rem; line-height: 1.4; }

/* nota discreta, no lugar de st.caption solto */
.nota { font-size: .8rem; opacity: .56; line-height: 1.55; max-width: 86ch; }
.nota code { font-size: .92em; }

/* ------------------------------- abas ----------------------------------- */
.stTabs [data-baseweb="tab-list"] { gap: .1rem;
    border-bottom: 1px solid color-mix(in srgb, currentColor 13%, transparent); }
.stTabs [data-baseweb="tab"] { height: auto; padding: .5rem .78rem;
    font-size: .875rem; font-weight: 550; letter-spacing: -.005em; }
.stTabs [data-baseweb="tab-panel"] { padding-top: .35rem; }

/* ------------------------------ sidebar --------------------------------- */
section[data-testid="stSidebar"] h2 { font-size: .97rem; font-weight: 620; }
section[data-testid="stSidebar"] h3 { font-size: .72rem; font-weight: 640;
    text-transform: uppercase; letter-spacing: .06em; opacity: .5;
    margin: 1.35rem 0 .1rem; }
section[data-testid="stSidebar"] .block-container { padding-top: 1.6rem; }

/* ----------------------------- st.metric -------------------------------- */
div[data-testid="stMetric"] {
    border: 1px solid color-mix(in srgb, currentColor 13%, transparent);
    background: color-mix(in srgb, currentColor 2.5%, transparent);
    border-radius: .6rem; padding: .7rem .85rem .75rem; }
div[data-testid="stMetricLabel"] p { font-size: .69rem !important; font-weight: 600;
    text-transform: uppercase; letter-spacing: .055em; opacity: .55; }
div[data-testid="stMetricValue"] { font-size: 1.5rem; font-weight: 620;
    letter-spacing: -.025em; }

/* --------------------------- tabelas e botões ---------------------------- */
div[data-testid="stDataFrame"] { border-radius: .55rem; overflow: hidden; }
div[data-testid="stExpander"] details { border-radius: .55rem; }
.stDownloadButton button, .stButton button { font-weight: 550; font-size: .85rem; }

/* diagrama de linhagem respira melhor centralizado */
div[data-testid="stGraphVizChart"] { padding: .4rem 0; }

/* ---------------------------- trilha de linhagem ------------------------- */
.fluxo { list-style: none; margin: .3rem 0 .2rem; padding: 0; position: relative; }
.fluxo::before { content: ""; position: absolute; left: .78rem; top: .9rem; bottom: .9rem;
    width: 1px; background: color-mix(in srgb, currentColor 16%, transparent); }
.fluxo li { position: relative; display: flex; gap: .7rem; align-items: baseline;
    padding: .33rem 0; }
.fluxo .n { position: relative; z-index: 1; flex: none; width: 1.56rem; height: 1.56rem;
    border-radius: 50%; display: inline-flex; align-items: center; justify-content: center;
    font-size: .7rem; font-weight: 620; font-variant-numeric: tabular-nums;
    border: 1px solid color-mix(in srgb, currentColor 16%, transparent);
    background: color-mix(in srgb, currentColor 5%, transparent); opacity: .78; }
.fluxo .txt { display: flex; flex-wrap: wrap; gap: .1rem .6rem; align-items: baseline;
    padding-top: .18rem; }
.fluxo .txt b { font-size: .875rem; font-weight: 600; }
.fluxo .txt span { font-size: .8rem; opacity: .55; }
</style>
"""


def aplicar() -> None:
    """Injeta o CSS. Chamar uma vez, logo após st.set_page_config."""
    st.markdown(CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Componentes
# ---------------------------------------------------------------------------

def cabecalho(titulo: str, subtitulo: str, metas: list[tuple[str, str]]) -> None:
    """Título, linha de apoio e a tira de proveniência (fonte, licença, versão)."""
    tira = "".join(f"<div>{r} <b>{v}</b></div>" for r, v in metas if v)
    st.markdown(
        f"<div class='lab-head'><h1>{titulo}</h1>"
        f"<div class='sub'>{subtitulo}</div>"
        f"<div class='lab-meta'>{tira}</div></div>",
        unsafe_allow_html=True)


def secao(titulo: str, nota: str | None = None, topo: bool = False) -> None:
    """Cabeçalho de seção. Substitui st.subheader + st.caption."""
    p = f"<p>{nota}</p>" if nota else ""
    st.markdown(f"<div class='sec{' topo' if topo else ''}'><h4>{titulo}</h4>{p}</div>",
                unsafe_allow_html=True)


def kpis(itens: list[tuple]) -> None:
    """Linha de indicadores. Cada item: (rótulo, valor[, nota[, cor]])."""
    cartoes = []
    for it in itens:
        rot, val = it[0], it[1]
        nota = it[2] if len(it) > 2 else None
        cor = it[3] if len(it) > 3 else None
        estilo = f" style='color:{cor}'" if cor else ""
        cartoes.append(
            f"<div class='kpi'><div class='rot'>{rot}</div>"
            f"<div class='val'{estilo}>{val}</div>"
            + (f"<div class='nota'>{nota}</div>" if nota else "")
            + "</div>")
    st.markdown(f"<div class='kpi-row'>{''.join(cartoes)}</div>", unsafe_allow_html=True)


def nota(texto: str) -> None:
    st.markdown(f"<div class='nota'>{texto}</div>", unsafe_allow_html=True)


def fluxo(etapas: list[dict]) -> None:
    """Linhagem como trilha numerada: fonte → ... → registro, com a
    transformação de cada passo. Lê melhor que a corrente vertical do Graphviz."""
    passos = []
    for i, e in enumerate(etapas, 1):
        passos.append(
            f"<li><span class='n'>{i}</span>"
            f"<div class='txt'><b>{e['etapa']}</b>"
            f"<span>{e.get('detalhe', '')}</span></div></li>")
    st.markdown(f"<ol class='fluxo'>{''.join(passos)}</ol>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Gráficos: só a estrutura. Cor e tipografia vêm do tema do Streamlit.
# ---------------------------------------------------------------------------

def grafico(fig, altura: int = 330, legenda: bool = True, topo_legenda: bool = True):
    """Margens enxutas, legenda horizontal acima, eixos discretos, sem título
    interno (o título da figura é o cabeçalho da seção)."""
    fig.update_layout(
        title=None,
        height=altura,
        showlegend=legenda,
        margin=dict(l=4, r=10, t=34 if (legenda and topo_legenda) else 8, b=4),
        bargap=0.28,
        bargroupgap=0.12,
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0,
                    title_text="", font=dict(size=11)),
        hoverlabel=dict(font_size=12),
    )
    eixo = dict(showline=False, ticks="outside", ticklen=4, title_font=dict(size=11),
                tickfont=dict(size=11))
    fig.update_xaxes(**eixo)
    fig.update_yaxes(**eixo)
    return fig
