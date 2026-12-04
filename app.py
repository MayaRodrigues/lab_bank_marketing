"""
App Streamlit — Laboratório: Modelos de ML, Streamlit e Governança de Dados
Dataset: Bank Marketing (UCI, Portugal) — alvo: aderiu ao depósito a prazo
Rodar:  streamlit run app.py
"""
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import f1_score

import estilo as e
import governanca as g

st.set_page_config(page_title="Governança de Dados · Bank Marketing",
                   page_icon="🏦", layout="wide")
e.aplicar()

# ============================== Carga ==============================


@st.cache_data(show_spinner="Carregando dataset…")
def carregar(usar_openml: bool):
    return g.carregar_bank(usar_openml)


@st.cache_data(show_spinner=False)
def ler_csv(arquivo):
    return g.normalizar(pd.read_csv(arquivo, sep=None, engine="python"))


# ============================== Barra lateral ==============================
st.sidebar.header("Configuração")

st.sidebar.subheader("Dados")
fonte = st.sidebar.radio("Dataset", ["Bank Marketing (UCI / OpenML 1461)", "Enviar CSV"],
                         label_visibility="collapsed")
if fonte == "Enviar CSV":
    up = st.sidebar.file_uploader("CSV com as colunas do Bank Marketing", type="csv")
    if up is None:
        st.info("Envie um CSV na barra lateral (mesmas colunas do bank-full.csv).")
        st.stop()
    df_full, info = ler_csv(up), {"origem_carga": f"Upload: {up.name}", "sha256_arquivo": None}
else:
    usar_openml = st.sidebar.toggle("Tentar baixar do OpenML", value=False,
                                    help="Se desligado ou sem rede, usa a cópia versionada data/bank-full.csv")
    df_full, info = carregar(usar_openml)

n_max = len(df_full)
n = st.sidebar.slider("Tamanho da amostra", 2_000, n_max, min(n_max, 45_211), step=1_000)
df = df_full.sample(n=n, random_state=g.SEED).sort_index() if n < n_max else df_full

st.sidebar.subheader("Minimização")
bloq = st.sidebar.toggle("Bloquear 'Pessoal sensível' e 'Identificador'", value=True)
bloq_prot = st.sidebar.toggle("Bloquear também atributos protegidos (idade, estado civil)", value=True)
candidatas = [c for c in df.columns if c != g.ALVO]
manual = st.sidebar.multiselect("Remover colunas manualmente", candidatas,
                                default=[c for c in ["duration", "balance", "default", "housing", "loan"]
                                         if c in candidatas])

st.sidebar.subheader("Modelos")
todos = list(g.catalogo_modelos().keys())
escolhidos = st.sidebar.multiselect("Modelos", todos, default=todos[:4],
                                    label_visibility="collapsed")
balancear = st.sidebar.toggle("class_weight='balanced'", value=True)
test_size = st.sidebar.slider("Proporção de teste", 0.1, 0.5, 0.30, 0.05)
usar_cv = st.sidebar.toggle("Validação cruzada (5 folds, F1)", value=True)

# ============================== Estado do dicionário ==============================
if "dic" not in st.session_state:
    st.session_state.dic = g.dicionario_df()
dic = st.session_state.dic

# ============================== Topo ==============================
e.cabecalho(
    "Bank Marketing — modelos de ML e governança de dados",
    "Priorização de clientes para a oferta de depósito a prazo, com catálogo, "
    "qualidade medida, linhagem rastreável e uso conforme à LGPD.",
    [("Fonte", "UCI 222 · OpenML 1461"),
     ("Licença", "CC BY 4.0"),
     ("Versão", "bank-full · 45.211 linhas"),
     ("Carga", info.get("origem_carga", "—")),
     ("Amostra", f"{len(df):,}".replace(",", ".") + " linhas")])
if info.get("aviso_openml"):
    e.nota(info["aviso_openml"])

abas = st.tabs(["Catálogo", "Qualidade", "Linhagem", "Modelos", "Monitoramento", "Model Card"])

# ============================== 1. Catálogo ==============================
with abas[0]:
    e.secao("Papéis", "Quem decide a finalidade, quem mantém o catálogo e quem "
                      "responde aos titulares.", topo=True)
    a, b, c = st.columns(3)
    prop = a.text_input("Proprietário dos dados", g.METADADOS["proprietario"])
    cur = b.text_input("Curador dos dados", g.METADADOS["curador"])
    c.text_input("Encarregado (DPO)", g.METADADOS["encarregado"])

    e.secao("Ficha de proveniência", "De onde vêm os dados, sob que licença e com "
                                     "quais transformações prévias.")
    ficha = pd.DataFrame([
        ("Origem", g.METADADOS["origem"]), ("Período", g.METADADOS["periodo"]),
        ("Finalidade original", g.METADADOS["finalidade_original"]),
        ("Finalidade neste projeto", g.METADADOS["finalidade_lab"]),
        ("Licença", g.METADADOS["licenca"]), ("Citação", g.METADADOS["citacao"]),
        ("DOI", g.METADADOS["doi"]), ("Transformações prévias", g.METADADOS["transformacoes_previas"]),
        ("Alvo", g.METADADOS["alvo"]),
    ], columns=["item", "valor"])
    st.dataframe(ficha, hide_index=True, width="stretch")

    e.secao("Dicionário de dados",
            "Editável. A coluna <b>classificação</b> é o que a política de bloqueio "
            "lê para decidir o que sai do modelo.")
    dic_ed = st.data_editor(
        dic, hide_index=True, width="stretch", key="editor_dic",
        column_config={
            "classificacao": st.column_config.SelectboxColumn(options=g.CLASSES, required=True),
            "classificacao_sugerida": st.column_config.TextColumn(disabled=True),
            "atributo_protegido": st.column_config.CheckboxColumn(),
            "justificativa_lgpd": st.column_config.TextColumn(width="large"),
        })
    st.session_state.dic = dic = dic_ed
    mud = dic[dic["classificacao"] != dic["classificacao_sugerida"]]
    e.nota(f"<b>{len(mud)}</b> colunas tiveram a classificação sugerida alterada pela curadoria: "
           + ", ".join(f"<code>{r.coluna}</code> {r.classificacao_sugerida} → {r.classificacao}"
                       for r in mud.itertuples()))
    st.download_button("Exportar dicionário (.csv)", dic.to_csv(index=False).encode("utf-8"),
                       "dicionario_dados_bank_marketing.csv", "text/csv")

    e.secao("Glossário de negócio", "Termos do domínio, para que catálogo e campanha "
                                    "falem a mesma língua.")
    st.dataframe(g.GLOSSARIO, hide_index=True, width="stretch")

    e.secao("Matriz de acesso", "Quem pode ler, escrever e excluir cada nível de classificação.")
    st.dataframe(g.MATRIZ_ACESSO, hide_index=True, width="stretch")

    e.secao("Risco de reidentificação",
            "Nenhuma coluna identifica sozinha. Combinadas, os quase-identificadores "
            "(idade, profissão, estado civil, escolaridade) singularizam clientes.")
    qi = df.groupby(["age", "job", "marital", "education"]).size()
    pct_unicas = (df.groupby(["age", "job", "marital", "education", "balance"]).size() == 1).sum() / len(df)
    e.kpis([
        ("Combinações únicas (k = 1)", f"{(qi == 1).sum():,}".replace(",", "."),
         "4 quase-identificadores"),
        ("Linhas em grupos k < 5", f"{qi[qi < 5].sum():,}".replace(",", "."),
         "risco alto de singularização"),
        ("Linhas únicas somando saldo", f"{pct_unicas:.0%}",
         "por isso a base é dado pessoal, não anonimizado", e.CRITICO),
    ])

# ============================== 2. Qualidade ==============================
with abas[1]:
    q = g.indice_qualidade(df)
    e.secao("Dimensões de qualidade (DAMA-DMBOK)",
            "Índice geral = média simples das quatro dimensões. O <code>unknown</code> "
            "estrutural de <code>poutcome</code> (cliente nunca contatado) fica fora da completude.",
            topo=True)
    e.kpis([
        ("Completude", f"{q['completude']:.1%}", "'unknown' conta como ausente"),
        ("Unicidade", f"{q['unicidade']:.1%}", f"{int(df.duplicated().sum())} duplicatas"),
        ("Validade", f"{q['validade']:.3%}", f"{len(g.REGRAS)} regras"),
        ("Consistência", f"{q['consistencia']:.1%}", f"{len(g.consistencia(df))} variantes de escrita"),
        ("Índice geral", f"{q['indice']:.1%}", "suficiente para o uso pretendido", e.BOM),
    ])

    c1, c2 = st.columns(2)
    with c1:
        e.secao("Completude por coluna", "Em cinza, a ausência estrutural: a informação "
                                         "não se aplica, não é falha de coleta.")
        comp = g.completude_por_coluna(df).reset_index(names="coluna")
        comp["tipo"] = np.where(comp["estrutural"], "estrutural (não se aplica)",
                                "ausência de preenchimento")
        fig = px.bar(comp.sort_values("pct_ausentes"), x="pct_ausentes", y="coluna",
                     orientation="h", color="tipo",
                     color_discrete_map={"ausência de preenchimento": e.paleta()[0],
                                         "estrutural (não se aplica)": e.NEUTRA},
                     labels={"pct_ausentes": "% de ausentes", "coluna": ""})
        fig.update_xaxes(tickformat=".0%")
        st.plotly_chart(e.grafico(fig, altura=420), width="stretch")
    with c2:
        e.secao("Regras de validade", "Dicionário <code>REGRAS</code> de governanca.py. "
                                      "Nove são próprias do Bank Marketing.")
        val = g.validade(df)
        st.dataframe(val.style.format({"pct_valido": "{:.3%}"}), hide_index=True,
                     width="stretch", height=420)

    e.secao("Qualidade por coluna")
    st.dataframe(g.qualidade_por_coluna(df).style.format(
        {"completude": "{:.1%}", "validade (pior regra)": "{:.2%}"}), width="stretch")

    e.secao("Linhas que violam uma regra", "Para inspecionar cada violação antes de decidir "
                                           "o tratamento.")
    regra = st.selectbox("Regra", list(g.REGRAS), label_visibility="collapsed")
    col_r, f_r = g.REGRAS[regra]
    violadas = df[~f_r(df)]
    if len(violadas):
        st.dataframe(violadas.head(50), width="stretch")
    else:
        e.nota("Nenhuma violação para esta regra.")

    e.secao("Log de incidentes de qualidade",
            "Cada problema encontrado, a decisão tomada e quem respondeu por ela.")
    arq_log = g.DIR_LOGS / "incidentes_qualidade.csv"
    log = pd.read_csv(arq_log) if arq_log.exists() else pd.DataFrame(
        columns=["data", "coluna", "problema", "linhas", "decisao", "responsavel", "status"])
    log_ed = st.data_editor(log, num_rows="dynamic", hide_index=True, width="stretch")
    if st.button("Salvar log de incidentes"):
        g.DIR_LOGS.mkdir(exist_ok=True)
        log_ed.to_csv(arq_log, index=False)
        st.success(f"Salvo em {arq_log.relative_to(g.BASE)}")

# ============================== Treino (compartilhado) ==============================
feats, removidas = g.features_permitidas(dic, bloq, bloq_prot, manual)
feats = [f for f in feats if f in df.columns]


@st.cache_resource(show_spinner="Treinando modelos…")
def treinar(_df, chave, feats, modelos, balancear, test_size, usar_cv):
    import governanca as gg
    import sklearn.model_selection as ms
    feats = list(feats)
    X, y = _df[feats], (_df[gg.ALVO] == "yes").astype(int)
    X_tr, X_te, y_tr, y_te = ms.train_test_split(X, y, test_size=test_size, stratify=y, random_state=gg.SEED)
    num = [c for c in feats if pd.api.types.is_numeric_dtype(_df[c])]
    d = gg.Divisao(X_tr, X_te, y_tr, y_te, num, [c for c in feats if c not in num])
    import hashlib
    d.hash_treino = hashlib.sha256(np.sort(X_tr.index.values).tobytes()).hexdigest()[:16]
    d.hash_teste = hashlib.sha256(np.sort(X_te.index.values).tobytes()).hexdigest()[:16]
    cat = gg.catalogo_modelos(balancear)
    res = {nome: gg.avaliar(gg.montar_pipeline(cat[nome], d.num, d.cat), d, cv=usar_cv) for nome in modelos}
    return d, res


hash_dados = g.sha256_df(df)
if feats and escolhidos:
    d, res = treinar(df, hash_dados, tuple(feats), tuple(escolhidos), balancear, test_size, usar_cv)
else:
    d, res = None, {}

# ============================== 3. Linhagem ==============================
with abas[2]:
    etapas = [
        {"etapa": "Fonte", "detalhe": "UCI 222 / OpenML 1461"},
        {"etapa": "Carga", "detalhe": info.get("origem_carga", "")[:60]},
        {"etapa": "Normalização", "detalhe": "V1..V16 → nomes UCI; Class/deposit → y"},
        {"etapa": "Amostra", "detalhe": f"n = {len(df)} (seed 42)"},
        {"etapa": "Qualidade", "detalhe": f"índice {g.indice_qualidade(df)['indice']:.1%}; 'unknown' mantido como categoria"},
        {"etapa": "Minimização", "detalhe": f"{len(feats)} features; {len(removidas)} removidas"},
        {"etapa": "Divisão", "detalhe": f"{1-test_size:.0%}/{test_size:.0%} estratificada, random_state=42"},
        {"etapa": "Pipeline", "detalhe": "StandardScaler + OneHotEncoder"},
        {"etapa": "Modelos", "detalhe": ", ".join(escolhidos) or "—"},
        {"etapa": "Métricas e registro", "detalhe": "experimentos/registro.jsonl"},
    ]
    e.secao("Caminho dos dados, da fonte ao modelo",
            "Cada passo com a transformação que aplicou. É o que permite refazer "
            "exatamente este resultado.", topo=True)
    e.fluxo(etapas)
    with st.expander("Ver como grafo"):
        st.graphviz_chart(g.linhagem_dot(etapas), width="content")

    e.secao("Identificadores desta execução",
            "Hashes que provam quais dados e qual divisão geraram as métricas.")
    st.json({"sha256_arquivo_origem": info.get("sha256_arquivo"), "sha256_dados_amostra": hash_dados,
             "hash_indices_treino": d.hash_treino if d else None, "hash_indices_teste": d.hash_teste if d else None,
             "random_state": g.SEED, "test_size": test_size, "features": feats, "removidas": removidas},
            expanded=False)

    e.secao("Registro de experimentos")
    if res and st.button("Registrar experimentos desta execução"):
        for nome, r in res.items():
            g.registrar_experimento({
                "cenario": "app", "modelo": nome,
                "parametros": g.catalogo_modelos(balancear)[nome].get_params(),
                "dados_sha256": hash_dados, "n_linhas": len(df), "test_size": test_size,
                "hash_treino": d.hash_treino, "hash_teste": d.hash_teste,
                "features": feats, "removidas": removidas,
                "metricas": {k: round(float(v), 4) for k, v in r.items() if not k.startswith("_")}})
        st.success(f"{len(res)} experimentos registrados.")
    reg = g.ler_registro()
    e.nota(f"<b>{len(reg)}</b> execuções registradas em <code>experimentos/registro.jsonl</code>.")
    if len(reg):
        cols = [c for c in ["run_id", "timestamp_utc", "cenario", "modelo", "n_linhas", "metricas.f1",
                            "metricas.roc_auc", "hash_treino"] if c in reg.columns]
        st.dataframe(reg[cols].tail(30), hide_index=True, width="stretch")
        if st.button("Exportar registro para CSV/Parquet (pasta versionada)"):
            st.success(f"Exportado em {g.exportar_registro().relative_to(g.BASE)}")

# ============================== 4. Comparação ==============================
with abas[3]:
    if not res:
        st.warning("Selecione pelo menos um modelo e uma feature.")
    else:
        tab = pd.DataFrame({k: {m: v for m, v in r.items() if not m.startswith("_")} for k, r in res.items()}).T
        base = g.baseline_maioria(d)
        tab.loc["Baseline: sempre 'não'"] = pd.Series(base)

        melhor = max(res, key=lambda k: res[k]["f1"])
        e.secao("Desempenho no teste",
                f"Taxa de adesão no teste: <b>{d.y_te.mean():.1%}</b>. A baseline que responde "
                f"sempre “não” acerta <b>{base['acuracia']:.1%}</b> sem encontrar um único cliente — "
                "é por isso que a acurácia engana com classes desbalanceadas.", topo=True)
        e.kpis([
            ("Melhor F1", f"{res[melhor]['f1']:.3f}", melhor, "#2a78d6"),
            ("ROC-AUC", f"{res[melhor]['roc_auc']:.3f}", "qualidade da ordenação"),
            ("Recall", f"{res[melhor]['recall']:.1%}", "de quem adere, quanto encontra"),
            ("Features usadas", f"{len(feats)}", f"{len(removidas)} removidas por política"),
        ])
        st.dataframe(
            tab.style.format("{:.3f}", na_rep="–").highlight_max(
                subset=["f1", "roc_auc"], props="background-color:#e3eefb;color:#0b0b0b;"),
            width="stretch")

        # cor presa ao modelo pela posição no catálogo completo: mudar a seleção
        # na barra lateral não repinta os modelos que continuam na tela
        cores = e.mapa_cores(g.catalogo_modelos().keys())

        c1, c2 = st.columns(2)
        with c1:
            e.secao("Métricas por modelo")
            longo = tab.drop(index="Baseline: sempre 'não'")[["acuracia", "precisao", "recall", "f1", "roc_auc"]] \
                .reset_index(names="modelo").melt("modelo", var_name="métrica", value_name="valor")
            fig = px.bar(longo, x="métrica", y="valor", color="modelo", barmode="group",
                         color_discrete_map=cores, labels={"valor": "", "métrica": ""})
            st.plotly_chart(e.grafico(fig), width="stretch")
        with c2:
            e.secao("Curvas ROC")
            fig = go.Figure()
            for nome, r in res.items():
                fpr, tpr = r["_roc"]
                fig.add_trace(go.Scatter(x=fpr, y=tpr, name=f"{nome} · AUC {r['roc_auc']:.3f}",
                                         line=dict(width=2, color=cores.get(nome))))
            fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], name="aleatório", hoverinfo="skip",
                                     line=dict(dash="dash", color=e.NEUTRA, width=1)))
            fig.update_layout(xaxis_title="Falsos positivos", yaxis_title="Verdadeiros positivos")
            st.plotly_chart(e.grafico(fig), width="stretch")

        c1, c2 = st.columns(2)
        with c1:
            e.secao("Features usadas")
            e.nota(", ".join(f"<code>{f}</code>" for f in feats))
        with c2:
            e.secao("Features removidas")
            e.nota("<br>".join(f"<code>{k}</code> — {v}" for k, v in removidas.items()) or "nenhuma")

        e.secao("Minimização × utilidade",
                "Retira uma coluna por vez e mede a variação de F1. Variação menor que o "
                "desvio da validação cruzada (~0,01) é ruído: a coluna não justifica o risco "
                "de tratá-la (LGPD art. 6, III).")
        ref = st.selectbox("Modelo de referência", list(res), index=list(res).index("Random Forest")
                           if "Random Forest" in res else 0)
        if st.button("Rodar ablação por coluna"):
            linhas = []
            barra = st.progress(0.0)
            for i, col in enumerate(feats):
                f2 = [f for f in feats if f != col]
                _, r2 = treinar(df, hash_dados, tuple(f2), (ref,), balancear, test_size, False)
                linhas.append({"coluna removida": col, "F1": r2[ref]["f1"], "ΔF1": r2[ref]["f1"] - res[ref]["f1"]})
                barra.progress((i + 1) / len(feats))
            barra.empty()
            abl = pd.DataFrame(linhas).sort_values("ΔF1")
            fig = px.bar(abl, x="ΔF1", y="coluna removida", orientation="h",
                         color="ΔF1", color_continuous_scale=e.DIVERGENTE,
                         color_continuous_midpoint=0, labels={"coluna removida": ""})
            fig.update_layout(coloraxis_showscale=False)
            fig.add_vline(x=0, line_width=1, line_color=e.NEUTRA)
            st.plotly_chart(e.grafico(fig, altura=28 * len(abl) + 90, legenda=False),
                            width="stretch")
            e.nota("Negativo = remover a coluna piorou o modelo, ou seja, a coluna ajuda. "
                   "Positivo = o modelo fica igual ou melhor sem ela.")
            st.dataframe(abl.style.format({"F1": "{:.4f}", "ΔF1": "{:+.4f}"}),
                         hide_index=True, width="stretch")

# ============================== 5. Monitoramento ==============================
with abas[4]:
    if not res:
        st.warning("Treine pelo menos um modelo.")
    else:
        e.secao("Simulação de drift",
                "Desloque uma variável e observe o PSI e a queda de F1 em “produção”. "
                "Referência de mercado: abaixo de 0,10 estável, 0,10–0,25 atenção, "
                "acima de 0,25 mudança significativa.", topo=True)
        ref = st.selectbox("Modelo em produção", list(res), index=list(res).index("Random Forest")
                           if "Random Forest" in res else 0, key="mon_ref")
        c1, c2 = st.columns(2)
        col_d = c1.selectbox("Variável deslocada", feats, index=feats.index("poutcome") if "poutcome" in feats else 0)
        num = pd.api.types.is_numeric_dtype(d.X_te[col_d])
        intens = c2.slider("Intensidade (desvios-padrão)" if num else "Fração migrada para a categoria mais rara",
                           -2.0 if num else 0.0, 2.0 if num else 1.0, 0.3 if num else 0.2, 0.05)
        Xp = g.deslocar(d.X_te, col_d, intens)
        psis = pd.DataFrame([{"feature": c, "PSI": g.psi(d.X_tr[c], Xp[c])} for c in feats])
        psis["status"] = psis["PSI"].map(g.status_psi)
        f1_p = f1_score(d.y_te, res[ref]["_pipe"].predict(Xp))
        v = psis.set_index("feature").loc[col_d, "PSI"]
        queda = (res[ref]["f1"] - f1_p) / res[ref]["f1"]

        k1, k2, k3 = st.columns(3)
        k1.metric(f"PSI de {col_d}", f"{v:.3f}", g.status_psi(v), delta_color="off")
        k2.metric("F1 no teste (treino)", f"{res[ref]['f1']:.3f}")
        k3.metric("F1 em 'produção'", f"{f1_p:.3f}", f"{-queda:+.1%}")

        e.secao("PSI por feature")
        fig = px.bar(psis, x="feature", y="PSI", color="status",
                     color_discrete_map=e.STATUS,
                     category_orders={"status": list(e.STATUS)}, labels={"feature": ""})
        fig.add_hline(y=0.10, line_dash="dot", line_width=1, line_color=e.NEUTRA,
                      annotation_text="0,10 atenção", annotation_position="top left",
                      annotation_font_size=10)
        fig.add_hline(y=0.25, line_dash="dot", line_width=1, line_color=e.NEUTRA,
                      annotation_text="0,25 significativa", annotation_position="top left",
                      annotation_font_size=10)
        st.plotly_chart(e.grafico(fig), width="stretch")

        alertas = psis[psis["PSI"] > 0.10].sort_values("PSI", ascending=False)
        for r in alertas.itertuples():
            (st.error if r.PSI > 0.25 else st.warning)(
                f"{r.feature}: PSI {r.PSI:.3f} — {r.status}")
        if queda > 0.10:
            st.error("Queda de F1 acima de 10%: acionar proprietário e DPO, avaliar retreino ou suspensão.")
        if alertas.empty and queda <= 0.10:
            st.success("Nenhum alerta: todas as features estáveis e F1 preservado.")

        e.secao("Política de monitoramento proposta")
        st.markdown("""
| Item | Política |
|---|---|
| Frequência | PSI de todas as features **mensal** e a cada nova campanha; F1/precisão com os resultados reais da campanha ao final de cada uma |
| Limiares | PSI < 0,10 estável · 0,10–0,25 atenção · > 0,25 mudança significativa · queda de F1 > 10% |
| Quem é avisado | Atenção → curadora (Mayara) · Significativa ou queda de F1 → proprietário (Marketing de Varejo) + DPO + comitê |
| O que acontece | Atenção: investigar causa em 15 dias · Significativa: retreino com dados recentes e nova aprovação; se F1 cair > 20%, **suspender** o modelo e voltar à fila padrão |
| Ponto cego | PSI por variável não pega mudança na relação X→y (concept drift): por isso o F1 real de cada campanha também é monitorado |
""")

# ============================== 6. Model Card & Políticas ==============================
with abas[5]:
    e.secao("Base legal e finalidade", "Sem base legal definida, não há tratamento lícito "
                                       "(LGPD art. 7).", topo=True)
    base_legal = st.selectbox("Base legal (LGPD art. 7)", [
        "Legítimo interesse (art. 7, IX + art. 10) com LIA e opt-out",
        "Consentimento (art. 7, I) específico para ofertas",
        "Estudos por órgão de pesquisa (art. 7, IV) — uso acadêmico"])
    retencao = st.text_area("Política de retenção", (
        "Dados de contato/campanha: enquanto houver relacionamento e por até 24 meses após a última campanha; "
        "depois, anonimizar ou eliminar (art. 15 e 16). Lista de opt-out: mantida enquanto durar o relacionamento, "
        "só com o mínimo para não ligar de novo. Neste laboratório: base excluída do ambiente ao fim da disciplina; "
        "registro de experimentos e Model Card mantidos 5 anos para prestação de contas (art. 6, X)."))

    e.secao("Acesso")
    st.dataframe(g.MATRIZ_ACESSO, hide_index=True, width="stretch")

    e.secao("Parecer do comitê")
    parecer = st.radio("Parecer do comitê", ["Aprovar", "Aprovar com condições", "Reprovar"],
                       index=1, horizontal=True, label_visibility="collapsed")
    cond = st.text_area("Condições", (
        "1) usar só para ordenar a fila de ligações, nunca para crédito ou preço; 2) sem duration, idade, "
        "estado civil e dados financeiros; 3) respeitar opt-out antes do score; 4) monitoramento mensal de PSI "
        "e F1 por campanha; 5) RIPD e LIA aprovados pelo DPO antes de usar dados reais; 6) retreino com dados "
        "atuais e brasileiros antes de produção; 7) revisão em 6 meses."))

    e.secao("Checklist de governança", "Os quinze pontos que o comitê verifica antes de aprovar.")
    itens = ["Proprietário e curador definidos", "Ficha de proveniência e licença verificadas",
             "Dicionário com classificação justificada (art. 5)", "Regras de validade e índice de qualidade",
             "Problemas de qualidade registrados com decisão", "Linhagem e hash de dados/divisão registrados",
             "Experimentos reprodutíveis (seed 42, registro .json)", "Minimização testada (art. 6, III)",
             "Atributos protegidos avaliados (art. 6, IX)", "Base legal e finalidade definidas (art. 6, I e art. 7)",
             "Política de retenção (art. 15/16)", "Matriz de acesso (art. 6, VII e art. 46)",
             "Monitoramento com limiares e responsáveis", "RIPD/LIA previstos (art. 10 §3 e art. 38)",
             "Canal para direitos dos titulares (art. 18)"]
    cols = st.columns(2)
    marcados = sum(cols[i % 2].checkbox(it, value=True, key=f"chk{it}")
                   for i, it in enumerate(itens))
    st.progress(marcados / len(itens), text=f"{marcados}/{len(itens)} itens atendidos")

    if res:
        ref = max(res, key=lambda k: res[k]["f1"])
        card = g.model_card({
            "run_id": hash_dados[:8], "data": datetime.now().strftime("%d/%m/%Y"), "metricas": res[ref],
            "modelo": ref, "n_linhas": len(df), "hash_dados": hash_dados, "hash_treino": d.hash_treino,
            "hash_teste": d.hash_teste, "features": feats, "removidas": removidas, "retencao": retencao,
            "parecer": f"{parecer}. Condições: {cond}"}).replace(
            "legítimo interesse do controlador (art. 7, IX e art. 10)", base_legal)
        e.secao("Model Card", "Gerado a partir desta execução. Acompanha o modelo em produção.")
        st.download_button("Baixar Model Card (.md)", card.encode("utf-8"), "MODEL_CARD.md", "text/markdown")
        with st.container(border=True):
            st.markdown(card)
