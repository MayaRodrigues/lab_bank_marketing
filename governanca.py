"""
Núcleo do laboratório: metadados, classificação, qualidade, linhagem,
treino reprodutível, PSI e Model Card para o dataset Bank Marketing (UCI).

É usado pelo app Streamlit (app.py) e pelo script de linha de comando (treinar.py),
assim os números do relatório e os do app saem do mesmo código.
"""
from __future__ import annotations

import hashlib
import json
import platform
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

BASE = Path(__file__).resolve().parent
DATA_LOCAL = BASE / "data" / "bank-full.csv"
DIR_EXP = BASE / "experimentos"
DIR_LOGS = BASE / "logs"
SEED = 42
ALVO = "y"

# --------------------------------------------------------------------------
# 1. Metadados do catálogo (ficha de proveniência)
# --------------------------------------------------------------------------
METADADOS = {
    "nome": "Bank Marketing (bank-full)",
    "fonte": "UCI Machine Learning Repository, id 222; espelhado no OpenML como 'bank-marketing' (id 1461, versão 1)",
    "como_carregar": 'fetch_openml("bank-marketing", version=1)  — cópia local: data/bank-full.csv',
    "doi": "10.24432/C5K306",
    "licenca": "CC BY 4.0 (Creative Commons Atribuição 4.0): permite uso educacional e comercial, com citação",
    "citacao": "Moro, S., Cortez, P. & Rita, P. (2014). A Data-Driven Approach to Predict the Success of Bank "
               "Telemarketing. Decision Support Systems, 62, 22-31.",
    "versao": "bank-full.csv (45.211 linhas, 16 atributos + alvo), doado à UCI em 14/02/2012",
    "origem": "Banco de varejo português (não identificado). Ligações de telemarketing de 17 campanhas, "
              "registradas no sistema interno do banco e no CRM.",
    "periodo": "Maio/2008 a Novembro/2010 (linhas ordenadas por data; o ano NÃO está na base)",
    "finalidade_original": "Oferta de depósito a prazo por telefone; publicação para pesquisa sobre previsão de sucesso "
                           "de campanhas.",
    "finalidade_lab": "Apoiar a priorização de clientes para ligação em campanhas de depósito a prazo (uso educacional).",
    "transformacoes_previas": "Base anonimizada pelo banco antes da publicação (sem nome, CPF/NIF, telefone ou id). "
                              "Ausentes codificados como 'unknown'; pdays = -1 significa 'nunca contatado'. "
                              "Os autores também publicaram bank.csv (amostra de 10%) e bank-additional "
                              "(41.188 linhas, com 5 indicadores macroeconômicos). O OpenML renomeia as colunas para "
                              "V1..V16 e o alvo para Class (1 = não, 2 = sim).",
    "alvo": "y: o cliente aderiu ao depósito a prazo? (yes/no)",
    "proprietario": "Diretoria de Marketing de Varejo (dona do negócio e da finalidade)",
    "curador": "Mayara (curadora de dados do projeto, responde por catálogo e qualidade)",
    "encarregado": "Encarregado(a) pelo tratamento de dados pessoais (DPO) do banco — canal de titulares",
}

# Mapeamento das colunas genéricas do OpenML (V1..V16, Class) para os nomes da UCI
MAPA_OPENML = {
    "V1": "age", "V2": "job", "V3": "marital", "V4": "education", "V5": "default",
    "V6": "balance", "V7": "housing", "V8": "loan", "V9": "contact", "V10": "day",
    "V11": "month", "V12": "duration", "V13": "campaign", "V14": "pdays",
    "V15": "previous", "V16": "poutcome", "Class": "y", "deposit": "y",
}

CLASSES = ["Público", "Interno", "Pessoal", "Pessoal sensível", "Identificador"]

# --------------------------------------------------------------------------
# 2. Dicionário de dados com classificação e justificativa (LGPD, art. 5)
#    sugerida = heurística automática (por palavra-chave, como faria um app genérico)
#    final    = decisão da curadoria, justificada
# --------------------------------------------------------------------------
DICIONARIO = [
    # coluna, tipo, descrição, domínio, sugerida, final, protegido, justificativa
    ("age", "numérico", "Idade do cliente em anos", "18 a 95",
     "Pessoal sensível", "Pessoal", True,
     "Informação relacionada a pessoa natural identificável (art. 5, I). Idade não está no rol taxativo de dado "
     "sensível do art. 5, II, por isso foi rebaixada de 'Pessoal sensível'. Marcada como atributo protegido: "
     "pode gerar discriminação etária (art. 6, IX), então é monitorada no Model Card."),
    ("job", "categórico", "Profissão (12 categorias)", "admin., blue-collar, ..., unknown",
     "Pessoal", "Pessoal", False,
     "Dado pessoal (art. 5, I). Combinada com idade, estado civil e escolaridade permite singularizar clientes "
     "(998 combinações únicas), ou seja, contribui para reidentificação."),
    ("marital", "categórico", "Estado civil", "married, single, divorced (viúvo conta como divorced)",
     "Pessoal sensível", "Pessoal", True,
     "Estado civil é dado pessoal (art. 5, I) mas não é sensível pelo art. 5, II. Diferente do German Credit, aqui não "
     "mistura sexo. Mantida como atributo protegido (art. 6, IX)."),
    ("education", "categórico", "Escolaridade", "primary, secondary, tertiary, unknown",
     "Pessoal", "Pessoal", False, "Dado pessoal (art. 5, I); quase-identificador."),
    ("default", "binário", "Possui crédito em inadimplência?", "yes/no",
     "Pessoal", "Pessoal", False,
     "Dado pessoal financeiro (art. 5, I), protegido também por sigilo bancário (LC 105/2001). Não é sensível na "
     "LGPD, mas exige acesso restrito."),
    ("balance", "numérico", "Saldo médio anual em euros", "-8.019 a 102.127",
     "Pessoal", "Pessoal", False,
     "Dado pessoal financeiro (art. 5, I) sob sigilo bancário. Valor quase contínuo: com idade e profissão "
     "torna 81% das linhas únicas, alto risco de reidentificação."),
    ("housing", "binário", "Possui financiamento imobiliário?", "yes/no",
     "Pessoal", "Pessoal", False, "Dado pessoal financeiro (art. 5, I), sigilo bancário."),
    ("loan", "binário", "Possui empréstimo pessoal?", "yes/no",
     "Pessoal", "Pessoal", False, "Dado pessoal financeiro (art. 5, I), sigilo bancário."),
    ("contact", "categórico", "Canal do último contato", "cellular, telephone, unknown",
     "Identificador", "Pessoal", False,
     "A heurística marcou 'contact' como Identificador pelo nome, mas a coluna guarda só o TIPO de canal, "
     "não o número de telefone. Não identifica ninguém sozinha: é dado pessoal comum (art. 5, I). O número real "
     "existe no CRM e é Identificador, fora desta base."),
    ("day", "numérico", "Dia do mês do último contato", "1 a 31",
     "Interno", "Pessoal", False,
     "Registro de interação com o titular (art. 5, I). Sem o ano, não é possível reconstruir a data completa."),
    ("month", "categórico", "Mês do último contato", "jan a dec",
     "Interno", "Pessoal", False,
     "Registro de interação com o titular (art. 5, I). Também captura sazonalidade e mudanças de estratégia."),
    ("duration", "numérico", "Duração da última ligação em segundos", "0 a 4.918",
     "Interno", "Pessoal", False,
     "Dado de interação (art. 5, I). VAZAMENTO DE ALVO: só é conhecido depois da ligação, quando o resultado "
     "já existe. Não deve ser usado no modelo de priorização (os autores da base alertam para isso)."),
    ("campaign", "numérico", "Nº de contatos nesta campanha (inclui o último)", ">= 1",
     "Interno", "Pessoal", False, "Histórico de contato com o titular (art. 5, I)."),
    ("pdays", "numérico", "Dias desde o contato da campanha anterior (-1 = nunca contatado)", "-1 ou >= 1",
     "Interno", "Pessoal", False, "Histórico de contato (art. 5, I). -1 é valor sentinela, não um número de dias."),
    ("previous", "numérico", "Nº de contatos antes desta campanha", ">= 0",
     "Interno", "Pessoal", False, "Histórico de contato (art. 5, I)."),
    ("poutcome", "categórico", "Resultado da campanha anterior", "success, failure, other, unknown",
     "Interno", "Pessoal", False, "Histórico de contato (art. 5, I). 'unknown' é estrutural quando pdays = -1."),
    ("y", "binário (alvo)", "Aderiu ao depósito a prazo?", "yes/no",
     "Pessoal", "Pessoal", False,
     "Decisão do titular sobre um produto financeiro (art. 5, I). É o alvo, não entra como feature."),
]

COLS_DIC = ["coluna", "tipo", "descricao", "dominio", "classificacao_sugerida",
            "classificacao", "atributo_protegido", "justificativa_lgpd"]


def dicionario_df() -> pd.DataFrame:
    return pd.DataFrame(DICIONARIO, columns=COLS_DIC)


GLOSSARIO = pd.DataFrame([
    ("Depósito a prazo", "Aplicação com valor e prazo fixos; o cliente só resgata no vencimento. É o produto ofertado."),
    ("Adesão (conversão)", "Cliente que contratou o depósito após a campanha (y = yes). Taxa base: 11,7%."),
    ("Campanha", "Conjunto de ligações de telemarketing com a mesma oferta e período."),
    ("Contato", "Uma ligação ao cliente. 'campaign' conta os contatos da campanha atual."),
    ("Cliente novo na campanha", "Nunca contatado antes: pdays = -1, previous = 0, poutcome = unknown."),
    ("Inadimplência (default)", "Crédito com pagamento em atraso registrado no banco."),
    ("Saldo médio (balance)", "Média anual do saldo em conta, em euros; negativo = cheque especial."),
    ("Lista de priorização", "Saída do modelo: ranking de clientes por probabilidade de adesão para a equipe ligar."),
    ("Opt-out", "Pedido do titular para não receber ofertas; o cliente sai da lista independentemente do score."),
    ("Vazamento de alvo", "Variável que só existe depois do resultado (ex.: duration); infla métricas e não pode ser usada."),
], columns=["termo", "definicao"])

MATRIZ_ACESSO = pd.DataFrame([
    ("Público",          "Todos",                                     "Curador",                    "Curador"),
    ("Interno",          "Colaboradores do banco",                    "Curador, Engenharia de dados", "Curador"),
    ("Pessoal",          "Cientista de dados do projeto, Marketing (agregado)", "Engenharia de dados",   "DPO + Proprietário"),
    ("Pessoal sensível", "Somente com justificativa aprovada pelo DPO", "Engenharia de dados",       "DPO"),
    ("Identificador",    "CRM operacional (nunca no ambiente de ML)", "Sistema de origem (CRM)",    "DPO"),
], columns=["classificacao", "ler", "escrever", "excluir"])

# --------------------------------------------------------------------------
# 3. Regras de validade (dicionário REGRAS)
#    cada regra recebe o DataFrame e devolve uma Series booleana (True = válido)
# --------------------------------------------------------------------------
_DIAS_MES = {"feb": 29, "apr": 30, "jun": 30, "sep": 30, "nov": 30}
_MESES = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]

REGRAS = {
    "idade entre 18 e 100": ("age", lambda d: d["age"].between(18, 100)),
    "dia do contato entre 1 e 31": ("day", lambda d: d["day"].between(1, 31)),
    "mês pertence ao domínio jan..dec": ("month", lambda d: d["month"].isin(_MESES)),
    # --- regras novas, próprias do Bank Marketing ---
    "data de contato existe (ex.: não há 31/abr)": (
        "day", lambda d: d["day"] <= d["month"].map(_DIAS_MES).fillna(31)),
    "campaign >= 1 (o último contato conta)": ("campaign", lambda d: d["campaign"] >= 1),
    "duration >= 0 segundos": ("duration", lambda d: d["duration"] >= 0),
    "pdays = -1 ou pdays >= 1": ("pdays", lambda d: (d["pdays"] == -1) | (d["pdays"] >= 1)),
    "pdays = -1 se e somente se previous = 0": (
        "pdays", lambda d: (d["pdays"] == -1) == (d["previous"] == 0)),
    "poutcome = unknown se e somente se nunca contatado": (
        "poutcome", lambda d: (d["poutcome"] == "unknown") == (d["pdays"] == -1)),
    "saldo entre -10.000 e 150.000 euros": ("balance", lambda d: d["balance"].between(-10_000, 150_000)),
    "previous <= 100 (plausibilidade)": ("previous", lambda d: d["previous"] <= 100),
    "alvo y em {yes, no}": ("y", lambda d: d["y"].isin(["yes", "no"])),
}

AUSENTE = "unknown"
AUSENTE_ESTRUTURAL = {"poutcome"}  # 'unknown' quando não houve campanha anterior não é falha de coleta

# --------------------------------------------------------------------------
# 4. Carga e linhagem
# --------------------------------------------------------------------------


def sha256_df(df: pd.DataFrame) -> str:
    h = hashlib.sha256(pd.util.hash_pandas_object(df, index=True).values.tobytes())
    return h.hexdigest()


def sha256_arquivo(caminho: Path) -> str:
    return hashlib.sha256(Path(caminho).read_bytes()).hexdigest()


def normalizar(df: pd.DataFrame) -> pd.DataFrame:
    """Renomeia colunas do OpenML/PyCaret para os nomes UCI e padroniza o alvo como yes/no."""
    df = df.rename(columns={c: MAPA_OPENML[c] for c in df.columns if c in MAPA_OPENML}).copy()
    if ALVO in df.columns:
        y = df[ALVO].astype(str).str.strip().str.lower()
        df[ALVO] = y.replace({"1": "no", "2": "yes"})
    for c in df.select_dtypes(include=["object", "string", "category"]).columns:
        df[c] = df[c].astype(str)
    return df


def carregar_bank(usar_openml: bool = True) -> tuple[pd.DataFrame, dict]:
    """Tenta o OpenML (como pede o enunciado) e cai para a cópia local versionada."""
    info = {}
    if usar_openml:
        try:
            from sklearn.datasets import fetch_openml
            b = fetch_openml("bank-marketing", version=1, as_frame=True, parser="auto")
            df = normalizar(b.frame)
            info = {"origem_carga": "OpenML id 1461 (fetch_openml)", "sha256_arquivo": None}
            return df, info
        except Exception as e:  # sem rede, proxy etc.
            info["aviso_openml"] = f"OpenML indisponível ({type(e).__name__}); usando cópia local."
    df = normalizar(pd.read_csv(DATA_LOCAL))
    info.update({"origem_carga": f"Arquivo local {DATA_LOCAL.relative_to(BASE)}",
                 "sha256_arquivo": sha256_arquivo(DATA_LOCAL)})
    return df, info


# --------------------------------------------------------------------------
# 5. Qualidade de dados (DAMA-DMBOK)
# --------------------------------------------------------------------------

def _ausentes(df: pd.DataFrame) -> pd.DataFrame:
    m = df.isna()
    for c in df.columns:
        if df[c].dtype == object or pd.api.types.is_string_dtype(df[c]):
            m[c] = m[c] | (df[c].str.strip().str.lower() == AUSENTE)
    return m


def completude_por_coluna(df: pd.DataFrame) -> pd.DataFrame:
    m = _ausentes(df)
    out = pd.DataFrame({"ausentes": m.sum(), "pct_ausentes": m.mean()})
    out["estrutural"] = out.index.isin(AUSENTE_ESTRUTURAL)
    return out


def consistencia(df: pd.DataFrame) -> pd.DataFrame:
    """Variantes que só diferem por maiúsculas/espaços."""
    linhas = []
    for c in df.columns:
        if df[c].dtype == object or pd.api.types.is_string_dtype(df[c]):
            vals = pd.Series(df[c].dropna().unique())
            norm = vals.str.strip().str.lower()
            grupos = vals.groupby(norm).apply(list)
            for chave, variantes in grupos.items():
                if len(variantes) > 1:
                    linhas.append({"coluna": c, "valor_normalizado": chave, "variantes": variantes})
    return pd.DataFrame(linhas, columns=["coluna", "valor_normalizado", "variantes"])


def validade(df: pd.DataFrame, regras: dict = REGRAS) -> pd.DataFrame:
    linhas = []
    for nome, (col, f) in regras.items():
        if col not in df.columns:
            continue
        try:
            ok = f(df)
        except KeyError:
            continue
        linhas.append({"regra": nome, "coluna": col, "pct_valido": float(ok.mean()),
                       "violacoes": int((~ok).sum())})
    return pd.DataFrame(linhas)


def indice_qualidade(df: pd.DataFrame, regras: dict = REGRAS, contar_estrutural: bool = False) -> dict:
    comp = completude_por_coluna(df)
    if not contar_estrutural:
        comp = comp[~comp["estrutural"]]
    completude = 1 - float(comp["pct_ausentes"].mean())
    unicidade = 1 - float(df.duplicated().mean())
    val = validade(df, regras)
    validade_m = float(val["pct_valido"].mean()) if len(val) else 1.0
    cons = consistencia(df)
    n_cat = sum(1 for c in df.columns if df[c].dtype == object or pd.api.types.is_string_dtype(df[c]))
    cols_inc = cons["coluna"].nunique() if len(cons) else 0
    consist = 1 - cols_inc / max(n_cat, 1)
    indice = np.mean([completude, unicidade, validade_m, consist])
    return {"completude": completude, "unicidade": unicidade, "validade": validade_m,
            "consistencia": consist, "indice": float(indice)}


def qualidade_por_coluna(df: pd.DataFrame, regras: dict = REGRAS) -> pd.DataFrame:
    comp = completude_por_coluna(df)
    val = validade(df, regras)
    vmin = val.groupby("coluna")["pct_valido"].min() if len(val) else pd.Series(dtype=float)
    out = pd.DataFrame({
        "completude": 1 - comp["pct_ausentes"],
        "validade (pior regra)": vmin.reindex(comp.index),
        "valores distintos": df.nunique(),
    })
    return out


# --------------------------------------------------------------------------
# 6. Minimização: quais colunas entram no modelo
# --------------------------------------------------------------------------

def features_permitidas(dic: pd.DataFrame, bloquear_politica: bool, bloquear_protegidos: bool,
                        remover_manual: list[str]) -> tuple[list[str], dict]:
    removidas = {}
    feats = []
    for _, r in dic.iterrows():
        c = r["coluna"]
        if c == ALVO:
            continue
        if bloquear_politica and r["classificacao"] in ("Pessoal sensível", "Identificador"):
            removidas[c] = f"política de bloqueio ({r['classificacao']})"
        elif bloquear_protegidos and bool(r["atributo_protegido"]):
            removidas[c] = "atributo protegido (art. 6, IX)"
        elif c in remover_manual:
            removidas[c] = "remoção manual (minimização)"
        else:
            feats.append(c)
    return feats, removidas


# --------------------------------------------------------------------------
# 7. Modelos e treino reprodutível
# --------------------------------------------------------------------------

def catalogo_modelos(balancear: bool = True) -> dict:
    cw = "balanced" if balancear else None
    return {
        "Regressão Logística": LogisticRegression(max_iter=2000, class_weight=cw, random_state=SEED),
        "Árvore de Decisão": DecisionTreeClassifier(max_depth=6, min_samples_leaf=50, class_weight=cw,
                                                    random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=12, min_samples_leaf=5,
                                                class_weight=cw, n_jobs=-1, random_state=SEED),
        "k-NN": KNeighborsClassifier(n_neighbors=15, weights="distance"),
        "Gradient Boosting": GradientBoostingClassifier(random_state=SEED),
    }


def montar_pipeline(modelo, num: list[str], cat: list[str]) -> Pipeline:
    pre = ColumnTransformer([
        ("num", StandardScaler(), num),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat),
    ])
    return Pipeline([("pre", pre), ("modelo", modelo)])


@dataclass
class Divisao:
    X_tr: pd.DataFrame
    X_te: pd.DataFrame
    y_tr: pd.Series
    y_te: pd.Series
    num: list[str]
    cat: list[str]
    hash_treino: str = ""
    hash_teste: str = ""


def dividir(df: pd.DataFrame, feats: list[str], test_size: float = 0.30) -> Divisao:
    X = df[feats]
    y = (df[ALVO] == "yes").astype(int)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size, stratify=y, random_state=SEED)
    num = [c for c in feats if pd.api.types.is_numeric_dtype(df[c])]
    cat = [c for c in feats if c not in num]
    d = Divisao(X_tr, X_te, y_tr, y_te, num, cat)
    d.hash_treino = hashlib.sha256(np.sort(X_tr.index.values).tobytes()).hexdigest()[:16]
    d.hash_teste = hashlib.sha256(np.sort(X_te.index.values).tobytes()).hexdigest()[:16]
    return d


def avaliar(pipe: Pipeline, d: Divisao, cv: bool = True) -> dict:
    pipe.fit(d.X_tr, d.y_tr)
    proba = pipe.predict_proba(d.X_te)[:, 1]
    pred = (proba >= 0.5).astype(int)
    res = {
        "acuracia": accuracy_score(d.y_te, pred),
        "precisao": precision_score(d.y_te, pred, zero_division=0),
        "recall": recall_score(d.y_te, pred),
        "f1": f1_score(d.y_te, pred),
        "roc_auc": roc_auc_score(d.y_te, proba),
    }
    if cv:
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        s = cross_val_score(pipe, d.X_tr, d.y_tr, cv=skf, scoring="f1", n_jobs=-1)
        res["f1_cv_media"], res["f1_cv_dp"] = float(s.mean()), float(s.std())
    fpr, tpr, _ = roc_curve(d.y_te, proba)
    res["_roc"] = (fpr, tpr)
    res["_pipe"] = pipe
    return res


def baseline_maioria(d: Divisao) -> dict:
    pred = np.zeros(len(d.y_te), dtype=int)
    return {"acuracia": accuracy_score(d.y_te, pred), "precisao": 0.0, "recall": 0.0,
            "f1": 0.0, "roc_auc": 0.5}


# --------------------------------------------------------------------------
# 8. Registro de experimentos (versionamento / reprodutibilidade)
# --------------------------------------------------------------------------

def registrar_experimento(registro: dict, pasta: Path = DIR_EXP) -> dict:
    pasta.mkdir(parents=True, exist_ok=True)
    registro = {"run_id": uuid.uuid4().hex[:12],
                "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "seed": SEED,
                "ambiente": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                             "pandas": pd.__version__, "numpy": np.__version__},
                **registro}
    (pasta / "runs").mkdir(exist_ok=True)
    (pasta / "runs" / f"{registro['run_id']}.json").write_text(
        json.dumps(registro, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    with open(pasta / "registro.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(registro, ensure_ascii=False, default=str) + "\n")
    return registro


def ler_registro(pasta: Path = DIR_EXP) -> pd.DataFrame:
    arq = pasta / "registro.jsonl"
    if not arq.exists():
        return pd.DataFrame()
    linhas = [json.loads(l) for l in arq.read_text(encoding="utf-8").splitlines() if l.strip()]
    return pd.json_normalize(linhas)


def exportar_registro(pasta: Path = DIR_EXP) -> Path:
    """Exporta o registro para CSV e Parquet numa pasta versionada (v<AAAAMMDD-HHMMSS>)."""
    df = ler_registro(pasta)
    destino = pasta / "export" / f"v{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    destino.mkdir(parents=True, exist_ok=True)
    df = df.map(lambda v: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v)
    df.to_csv(destino / "registro_experimentos.csv", index=False)
    try:
        df.to_parquet(destino / "registro_experimentos.parquet", index=False)
    except Exception:
        pass
    return destino


# --------------------------------------------------------------------------
# 9. Monitoramento: PSI e deslocamento simulado
# --------------------------------------------------------------------------

def psi(esperado: pd.Series, atual: pd.Series, faixas: int = 10, eps: float = 1e-4) -> float:
    """PSI = soma_i (a_i - e_i) * ln(a_i / e_i). Faixas por quantis do treino (numérico) ou categorias."""
    if pd.api.types.is_numeric_dtype(esperado):
        q = np.quantile(esperado.dropna(), np.linspace(0, 1, faixas + 1))
        # mantém o mínimo como corte (protege valores sentinela como pdays = -1) e abre as pontas
        cortes = np.unique(np.concatenate([[-np.inf], q[:-1], [np.inf]]))
        e = pd.cut(esperado, cortes).value_counts(normalize=True, sort=False)
        a = pd.cut(atual, cortes).value_counts(normalize=True, sort=False)
    else:
        cats = sorted(set(esperado.unique()) | set(atual.unique()))
        e = esperado.value_counts(normalize=True).reindex(cats, fill_value=0)
        a = atual.value_counts(normalize=True).reindex(cats, fill_value=0)
    e, a = e.values + eps, a.values + eps
    return float(np.sum((a - e) * np.log(a / e)))


def status_psi(v: float) -> str:
    if v < 0.10:
        return "estável"
    if v <= 0.25:
        return "atenção"
    return "mudança significativa"


def deslocar(X: pd.DataFrame, coluna: str, intensidade: float, seed: int = SEED) -> pd.DataFrame:
    """Simula produção: numérico soma intensidade x desvio-padrão; categórico migra uma fração
    'intensidade' (0..1) das linhas para a categoria mais rara."""
    Xp = X.copy()
    if pd.api.types.is_numeric_dtype(Xp[coluna]):
        inteiro = pd.api.types.is_integer_dtype(Xp[coluna])
        Xp[coluna] = Xp[coluna] + intensidade * Xp[coluna].std()
        if inteiro:  # idade, contatos, dias: continuam inteiros em produção
            Xp[coluna] = Xp[coluna].round().astype(int)
    else:
        rng = np.random.default_rng(seed)
        alvo_cat = Xp[coluna].value_counts().idxmin()
        mask = rng.random(len(Xp)) < min(abs(intensidade), 1.0)
        Xp.loc[mask, coluna] = alvo_cat
    return Xp


# --------------------------------------------------------------------------
# 10. Linhagem e Model Card
# --------------------------------------------------------------------------

def linhagem_dot(etapas: list[dict]) -> str:
    linhas = [
        'digraph G {',
        '  rankdir=TB; bgcolor="transparent"; nodesep=0.22; ranksep=0.30;',
        '  node [shape=box, style="rounded,filled", fillcolor="#f3f6fb", color="#d4ddea",',
        '        fontname="Helvetica", fontsize=10, fontcolor="#0b0b0b", margin="0.18,0.10"];',
        '  edge [color="#b9c4d4", arrowsize=0.6, penwidth=1.0];',
    ]
    esc = lambda s: (str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))
    for i, e in enumerate(etapas):
        detalhe = esc(e.get("detalhe", ""))
        rotulo = f"<<b>{esc(e['etapa'])}</b>" + (f'<br/><font point-size="9" color="#52514e">{detalhe}</font>'
                                                 if detalhe else "") + ">"
        linhas.append(f"  n{i} [label={rotulo}];")
        if i:
            linhas.append(f"  n{i-1} -> n{i};")
    linhas.append("}")
    return "\n".join(linhas)


def model_card(ctx: dict) -> str:
    m = ctx["metricas"]
    return f"""# Model Card — Priorização de clientes para depósito a prazo

**Versão:** {ctx['run_id']} · **Data:** {ctx['data']} · **Responsável técnica:** Mayara (curadora)

## 1. Finalidade e uso pretendido
- **Uso:** ordenar clientes por probabilidade de adesão ao depósito a prazo, para a equipe de telemarketing ligar primeiro para quem tem mais chance.
- **Usuários:** Marketing de Varejo (gestores de campanha). **Não** usar para concessão de crédito, preço, limite ou qualquer decisão que negue serviço.
- **Decisão humana:** o modelo só ordena a fila; o operador decide e o cliente pode recusar ou pedir opt-out.
- **Base legal (LGPD):** legítimo interesse do controlador (art. 7, IX e art. 10), com teste de balanceamento (LIA), transparência e opt-out. Para clientes que já fizeram opt-out ou se opuseram (art. 18, §2), o tratamento cessa. No laboratório: dado público sob CC BY 4.0, uso acadêmico.

## 2. Dados
- **Fonte:** {METADADOS['fonte']}. Licença {METADADOS['licenca']}.
- **Período:** {METADADOS['periodo']}. **Linhas usadas:** {ctx['n_linhas']} · **SHA-256 dos dados:** `{ctx['hash_dados'][:16]}…`
- **Divisão:** 70/30 estratificada, random_state=42 (hash treino `{ctx['hash_treino']}`, teste `{ctx['hash_teste']}`).
- **Features usadas ({len(ctx['features'])}):** {', '.join(ctx['features'])}
- **Removidas:** {'; '.join(f'{k} ({v})' for k, v in ctx['removidas'].items()) or 'nenhuma'}

## 3. Modelo escolhido e desempenho (teste)
- **Modelo:** {ctx['modelo']}
- Acurácia {m['acuracia']:.3f} · Precisão {m['precisao']:.3f} · Recall {m['recall']:.3f} · **F1 {m['f1']:.3f}** · ROC-AUC {m['roc_auc']:.3f} · F1 CV(5) {m.get('f1_cv_media', float('nan')):.3f} ± {m.get('f1_cv_dp', float('nan')):.3f}
- Taxa base de adesão: 11,7%. Um modelo que responde sempre "não" acerta 88,3% e tem F1 = 0: por isso a métrica principal é F1/ROC-AUC, não acurácia.

## 4. Limitações e riscos
- Dados de 2008–2010, Portugal, período de crise financeira: baixa representatividade para hoje e para o Brasil.
- `duration` causa vazamento de alvo e foi excluída.
- Idade e estado civil são atributos protegidos (art. 6, IX): acompanhar taxa de seleção por faixa etária e estado civil.
- Quase-identificadores (idade, profissão, estado civil, escolaridade, saldo) permitem singularizar clientes: o ambiente de ML não recebe identificadores diretos.

## 5. Políticas
- **Retenção:** {ctx['retencao']}
- **Acesso:** conforme matriz de acesso do catálogo (Pessoal: equipe do projeto; Identificador: só CRM).
- **Monitoramento:** PSI mensal por feature; < 0,10 estável; 0,10–0,25 atenção (alerta à curadora); > 0,25 alerta ao proprietário e ao DPO e retreino/suspensão. Queda de F1 > 10% em relação a este card também dispara revisão.
- **Parecer do comitê:** {ctx['parecer']}
"""
