"""
Roda todos os experimentos do relatório de forma reprodutível:
qualidade, 5 modelos, minimização x utilidade, ablação por coluna e drift (PSI).

Uso:  python treinar.py            (gera experimentos/ e resultados/)
"""
import json
import time
from pathlib import Path

import pandas as pd

import governanca as g

OUT = g.BASE / "resultados"
OUT.mkdir(exist_ok=True)
METRICAS = ["acuracia", "precisao", "recall", "f1", "roc_auc", "f1_cv_media", "f1_cv_dp"]


def limpar(res):
    return {k: round(float(v), 4) for k, v in res.items() if not k.startswith("_")}


def rodar(df, dic, nome_cenario, modelos, bloq=True, prot=False, manual=(), cv=True, registrar=True):
    feats, rem = g.features_permitidas(dic, bloq, prot, list(manual))
    d = g.dividir(df, feats)
    linhas = []
    for nome, est in modelos.items():
        t = time.time()
        r = g.avaliar(g.montar_pipeline(est, d.num, d.cat), d, cv=cv)
        r = limpar(r)
        r["tempo_s"] = round(time.time() - t, 1)
        linhas.append({"cenario": nome_cenario, "modelo": nome, **r})
        if registrar:
            g.registrar_experimento({
                "cenario": nome_cenario, "modelo": nome, "parametros": est.get_params(),
                "dados_sha256": g.sha256_df(df), "n_linhas": len(df), "test_size": 0.30,
                "hash_treino": d.hash_treino, "hash_teste": d.hash_teste,
                "features": feats, "removidas": rem, "metricas": r})
    return pd.DataFrame(linhas), d, feats, rem


def main():
    df, info = g.carregar_bank(usar_openml=True)
    dic = g.dicionario_df()
    R = {"carga": info, "n_linhas": len(df), "dados_sha256": g.sha256_df(df),
         "distribuicao_alvo": df[g.ALVO].value_counts().to_dict()}

    # ---------------- Qualidade ----------------
    R["qualidade"] = g.indice_qualidade(df)
    R["qualidade_com_estrutural"] = g.indice_qualidade(df, contar_estrutural=True)
    R["completude"] = g.completude_por_coluna(df).query("ausentes > 0").reset_index(names="coluna").to_dict("records")
    R["validade"] = g.validade(df).to_dict("records")
    R["consistencia_variantes"] = len(g.consistencia(df))
    R["duplicatas"] = int(df.duplicated().sum())
    qi = df.groupby(["age", "job", "marital", "education"]).size()
    R["reidentificacao"] = {"combinacoes_k1_4QI": int((qi == 1).sum()),
                            "linhas_k_menor_5": int(qi[qi < 5].sum()),
                            "pct_unicas_com_saldo": float(
                                (df.groupby(["age", "job", "marital", "education", "balance"]).size() == 1).sum() / len(df))}

    # ---------------- Comparação principal ----------------
    modelos = g.catalogo_modelos(balancear=True)
    tab, d, feats, rem = rodar(df, dic, "principal (bloqueio + sem duration)", modelos,
                               bloq=True, prot=False, manual=["duration"])
    base = g.baseline_maioria(d)
    R["baseline_maioria"] = {k: round(v, 4) for k, v in base.items()}
    R["principal"] = tab.to_dict("records")
    R["features_principal"], R["removidas_principal"] = feats, rem
    print(tab[["modelo"] + METRICAS].to_string(index=False))

    # sem balanceamento de classes (para discutir acurácia x F1)
    tab_nb, *_ = rodar(df, dic, "principal sem class_weight", g.catalogo_modelos(balancear=False),
                       bloq=True, manual=["duration"], cv=False)
    R["sem_balanceamento"] = tab_nb.to_dict("records")

    # ---------------- Minimização x utilidade ----------------
    escolhido = tab.sort_values("f1", ascending=False).iloc[0]["modelo"]
    R["modelo_escolhido"] = escolhido
    m1 = {escolhido: g.catalogo_modelos(True)[escolhido], "Regressão Logística": g.catalogo_modelos(True)["Regressão Logística"]}
    cenarios = [
        ("A. sem política, todas as colunas (com duration)", dict(bloq=False, prot=False, manual=[])),
        ("B. política de bloqueio ligada", dict(bloq=True, prot=False, manual=[])),
        ("C. B + remove duration (vazamento)", dict(bloq=True, prot=False, manual=["duration"])),
        ("D. C + bloqueia protegidos (age, marital)", dict(bloq=True, prot=True, manual=["duration"])),
        ("E. D + remove financeiros (balance, default, housing, loan)",
         dict(bloq=True, prot=True, manual=["duration", "balance", "default", "housing", "loan"])),
        ("F. D + remove day (data parcial)", dict(bloq=True, prot=True, manual=["duration", "day"])),
    ]
    mins = []
    for nome, kw in cenarios:
        t, _, f, r = rodar(df, dic, nome, m1, cv=False, **kw)
        t["n_features"] = len(f)
        mins.append(t)
    R["minimizacao"] = pd.concat(mins).to_dict("records")

    # ablação: retirar uma coluna por vez do cenário C
    feats_c, _ = g.features_permitidas(dic, True, False, ["duration"])
    base_c = [r for r in R["minimizacao"] if r["cenario"].startswith("C.") and r["modelo"] == escolhido][0]["f1"]
    abl = []
    for col in feats_c:
        t, *_ = rodar(df, dic, f"ablação sem {col}", {escolhido: g.catalogo_modelos(True)[escolhido]},
                      manual=["duration", col], cv=False, registrar=False)
        abl.append({"coluna": col, "f1_sem_coluna": float(t.iloc[0]["f1"]),
                    "delta_f1": round(float(t.iloc[0]["f1"]) - base_c, 4)})
    R["ablacao"] = sorted(abl, key=lambda x: x["delta_f1"])
    print(pd.DataFrame(R["ablacao"]).to_string(index=False))

    # ---------------- Modelo final: conjunto mínimo (cenário E), 5 modelos com CV ----------------
    MANUAL_FINAL = ["duration", "balance", "default", "housing", "loan"]
    tab_f, d, feats, rem = rodar(df, dic, "final (conjunto mínimo)", g.catalogo_modelos(True),
                                 bloq=True, prot=True, manual=MANUAL_FINAL)
    R["final"] = tab_f.to_dict("records")
    R["features_final"], R["removidas_final"] = feats, rem
    print(tab_f[["modelo"] + METRICAS].to_string(index=False))

    # ---------------- Drift (PSI) com o modelo escolhido no conjunto final ----------------
    pipe = g.montar_pipeline(g.catalogo_modelos(True)[escolhido], d.num, d.cat)
    r0 = g.avaliar(pipe, d, cv=False)
    from sklearn.metrics import f1_score
    drift = []
    for col, intens in [("day", 0.1), ("day", 0.3), ("previous", 0.5), ("campaign", 0.35), ("campaign", 1.0),
                        ("pdays", 1.0), ("month", 0.05), ("month", 0.3), ("contact", 0.1), ("contact", 0.3),
                        ("poutcome", 0.1), ("poutcome", 0.3), ("job", 0.3), ("education", 0.3)]:
        Xp = g.deslocar(d.X_te, col, intens)
        p = g.psi(d.X_tr[col], Xp[col])
        f1p = f1_score(d.y_te, r0["_pipe"].predict(Xp))
        drift.append({"coluna": col, "intensidade": intens, "psi": round(p, 4), "status": g.status_psi(p),
                      "f1_treino_teste": round(r0["f1"], 4), "f1_producao": round(f1p, 4),
                      "queda_f1_pct": round(100 * (r0["f1"] - f1p) / r0["f1"], 1)})
    R["drift"] = drift
    R["psi_sem_deslocamento"] = {c: round(g.psi(d.X_tr[c], d.X_te[c]), 4) for c in feats}
    print(pd.DataFrame(drift).to_string(index=False))

    destino = g.exportar_registro()
    R["export_registro"] = str(destino.relative_to(g.BASE))
    (OUT / "resultados.json").write_text(json.dumps(R, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    g.dicionario_df().to_csv(OUT / "dicionario_dados.csv", index=False)
    print("OK ->", OUT / "resultados.json")


if __name__ == "__main__":
    main()
