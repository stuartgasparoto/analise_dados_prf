#!/usr/bin/env python3
"""Análise exploratória e modelagem da severidade de acidentes PRF 2025.

Uso:
    python 01_analise_modelagem.py --data /caminho/datatran2025.csv --output outputs

O script:
- valida e caracteriza a base;
- testa hipóteses descritivas/associativas;
- cria alvo multiclasses Baixo/Médio/Alto;
- usa validação temporal (jan-ago treino, set validação, out-dez teste);
- compara Dummy, Regressão Logística, Árvore, Random Forest e Extra Trees;
- salva métricas, previsões, modelo e figuras.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import re
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.stats import chi2_contingency
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

SEED = 42
CLASSES_REPORT = ["Alto", "Médio", "Baixo"]
TRACADO_TOKENS = [
    "Aclive", "Curva", "Declive", "Desvio Temporário", "Em Obras",
    "Interseção de Vias", "Ponte", "Reta", "Retorno Regulamentado",
    "Rotatória", "Túnel", "Viaduto",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * math.sqrt((p * (1 - p) / n) + z * z / (4 * n * n)) / den
    return center - half, center + half


def odds_ratio_ci(a: int, b: int, c: int, d: int, z: float = 1.959963984540054) -> tuple[float, float, float]:
    # a=exposto+evento, b=exposto-sem evento, c=controle+evento, d=controle-sem evento
    vals = [a, b, c, d]
    if any(v == 0 for v in vals):
        a, b, c, d = [v + 0.5 for v in vals]
    or_value = (a * d) / (b * c)
    se = math.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
    return or_value, math.exp(math.log(or_value) - z * se), math.exp(math.log(or_value) + z * se)


def slug(text: str) -> str:
    rep = str(text).lower()
    for a, b in [("á", "a"), ("à", "a"), ("ã", "a"), ("â", "a"), ("é", "e"), ("ê", "e"),
                 ("í", "i"), ("ó", "o"), ("ô", "o"), ("õ", "o"), ("ú", "u"), ("ç", "c")]:
        rep = rep.replace(a, b)
    return re.sub(r"[^a-z0-9]+", "_", rep).strip("_")


def prepare_data(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["data"] = pd.to_datetime(out["data_inversa"], errors="raise")
    time = pd.to_datetime(out["horario"], format="%H:%M:%S", errors="raise")
    out["hora_num"] = time.dt.hour + time.dt.minute / 60 + time.dt.second / 3600
    out["mes"] = out["data"].dt.month
    out["hora_sin"] = np.sin(2 * np.pi * out["hora_num"] / 24)
    out["hora_cos"] = np.cos(2 * np.pi * out["hora_num"] / 24)
    out["mes_sin"] = np.sin(2 * np.pi * out["mes"] / 12)
    out["mes_cos"] = np.cos(2 * np.pi * out["mes"] / 12)
    out["fim_de_semana"] = out["dia_semana"].isin(["sábado", "domingo"]).astype(int)
    out["br_cat"] = out["br"].astype(str)
    out["fatal"] = (out["mortos"] > 0).astype(int)
    out["risco"] = np.select(
        [out["mortos"] > 0, out["feridos_graves"] > 0],
        ["Alto", "Médio"],
        default="Baixo",
    )
    split_tracado = out["tracado_via"].fillna("").str.split(";")
    for token in TRACADO_TOKENS:
        out[f"tracado_{slug(token)}"] = split_tracado.apply(
            lambda xs, tok=token: int(tok in [x.strip() for x in xs])
        )
    return out


def feature_lists(enriched: bool = True) -> tuple[list[str], list[str]]:
    categorical = [
        "uf", "br_cat", "fase_dia", "sentido_via", "condicao_metereologica",
        "tipo_pista", "uso_solo", "dia_semana",
    ]
    numeric = [
        "hora_sin", "hora_cos", "mes_sin", "mes_cos", "fim_de_semana",
        "km", "latitude", "longitude",
    ] + [f"tracado_{slug(t)}" for t in TRACADO_TOKENS]
    if enriched:
        categorical += ["causa_acidente", "tipo_acidente"]
        numeric += ["veiculos"]
    return categorical, numeric


def make_preprocessor(cat: list[str], num: list[str]) -> ColumnTransformer:
    return ColumnTransformer(
        [
            (
                "cat",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    min_frequency=20,
                    sparse_output=True,
                ),
                cat,
            ),
            ("num", StandardScaler(with_mean=False), num),
        ],
        remainder="drop",
    )


def metric_record(name: str, y_true: pd.Series, pred: np.ndarray, proba: np.ndarray | None, classes: list[str]) -> dict:
    rec = {
        "modelo": name,
        "accuracy": accuracy_score(y_true, pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, pred),
        "precision_macro": precision_score(y_true, pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_true, pred, average="macro", zero_division=0),
    }
    report = classification_report(
        y_true, pred, labels=CLASSES_REPORT, output_dict=True, zero_division=0
    )
    for cl in CLASSES_REPORT:
        rec[f"precision_{cl}"] = report[cl]["precision"]
        rec[f"recall_{cl}"] = report[cl]["recall"]
        rec[f"f1_{cl}"] = report[cl]["f1-score"]
        rec[f"support_{cl}"] = int(report[cl]["support"])
    if proba is not None:
        rec["roc_auc_macro_ovr"] = roc_auc_score(
            y_true, proba, multi_class="ovr", average="macro", labels=classes
        )
        for i, cl in enumerate(classes):
            rec[f"pr_auc_{cl}"] = average_precision_score((y_true == cl).astype(int), proba[:, i])
    else:
        rec["roc_auc_macro_ovr"] = np.nan
        for cl in CLASSES_REPORT:
            rec[f"pr_auc_{cl}"] = np.nan
    return rec


def aggregate_feature_importance(pre: ColumnTransformer, model: RandomForestClassifier) -> pd.DataFrame:
    names = pre.get_feature_names_out()
    vals = model.feature_importances_

    def group_name(name: str) -> str:
        if name.startswith("cat__"):
            rest = name[5:]
            bases = [
                "condicao_metereologica", "causa_acidente", "tipo_acidente",
                "sentido_via", "tipo_pista", "dia_semana", "fase_dia",
                "uso_solo", "br_cat", "uf",
            ]
            for base in bases:
                if rest.startswith(base + "_"):
                    labels = {
                        "br_cat": "BR", "uf": "UF", "fase_dia": "Fase do dia",
                        "sentido_via": "Sentido da via", "condicao_metereologica": "Condição meteorológica",
                        "tipo_pista": "Tipo de pista", "uso_solo": "Uso do solo",
                        "dia_semana": "Dia da semana", "causa_acidente": "Causa do acidente",
                        "tipo_acidente": "Tipo de acidente",
                    }
                    return labels[base]
            return rest.split("_")[0]
        rest = name[5:] if name.startswith("num__") else name
        if rest.startswith("hora_"):
            return "Hora do dia"
        if rest.startswith("mes_"):
            return "Mês"
        if rest.startswith("tracado_"):
            return "Traçado da via"
        return {
            "fim_de_semana": "Fim de semana", "km": "Quilômetro",
            "latitude": "Latitude", "longitude": "Longitude", "veiculos": "Veículos",
        }.get(rest, rest)

    tmp = pd.DataFrame({"feature_encoded": names, "importance": vals})
    tmp["variavel"] = tmp["feature_encoded"].map(group_name)
    return tmp.groupby("variavel", as_index=False)["importance"].sum().sort_values("importance", ascending=False)


def save_bar(df: pd.DataFrame, x: str, y: str, title: str, xlabel: str, ylabel: str, path: Path, horizontal: bool = False, yerr=None):
    fig, ax = plt.subplots(figsize=(9, 5.5))
    if horizontal:
        order = np.arange(len(df))
        ax.barh(order, df[y].to_numpy(), xerr=yerr)
        ax.set_yticks(order, labels=df[x].astype(str))
        ax.set_xlabel(ylabel)
        ax.set_ylabel(xlabel)
    else:
        order = np.arange(len(df))
        ax.bar(order, df[y].to_numpy(), yerr=yerr)
        ax.set_xticks(order, labels=df[x].astype(str), rotation=45, ha="right")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", default=Path("outputs"), type=Path)
    args = parser.parse_args()
    outdir = args.output.resolve()
    figdir = outdir / "figures"
    outdir.mkdir(parents=True, exist_ok=True)
    figdir.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(args.data, sep=";", encoding="latin-1", decimal=",")
    df = prepare_data(raw)

    # Manifesto e qualidade
    sum_components = df[["mortos", "feridos_leves", "feridos_graves", "ilesos", "ignorados"]].sum(axis=1)
    manifest = {
        "arquivo": args.data.name,
        "sha256": sha256_file(args.data),
        "linhas": int(len(df)),
        "colunas": int(raw.shape[1]),
        "ids_unicos": int(df["id"].nunique()),
        "ids_duplicados": int(df["id"].duplicated().sum()),
        "data_min": str(df["data"].min().date()),
        "data_max": str(df["data"].max().date()),
        "missing_por_coluna": {k: int(v) for k, v in raw.isna().sum().items() if v > 0},
        "inconsistencia_pessoas_componentes": int((df["pessoas"] != sum_components).sum()),
        "ambiente": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
            "scipy": scipy.__version__,
            "joblib": joblib.__version__,
            "plataforma": platform.platform(),
            "seed": SEED,
        },
    }
    (outdir / "manifesto_dados.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    summary = {
        "n": int(len(df)),
        "acidentes_fatais": int(df["fatal"].sum()),
        "mortos": int(df["mortos"].sum()),
        "feridos": int(df["feridos"].sum()),
        "feridos_graves": int(df["feridos_graves"].sum()),
        "risco": {k: int(v) for k, v in df["risco"].value_counts().items()},
    }

    # H1 - taxa por dia de calendário
    n_weekend_days = int(df.loc[df["fim_de_semana"] == 1, "data"].dt.date.nunique())
    n_weekday_days = int(df.loc[df["fim_de_semana"] == 0, "data"].dt.date.nunique())
    c_weekend = int((df["fim_de_semana"] == 1).sum())
    c_weekday = int((df["fim_de_semana"] == 0).sum())
    rate_weekend = c_weekend / n_weekend_days
    rate_weekday = c_weekday / n_weekday_days
    rr = rate_weekend / rate_weekday
    se_rr = math.sqrt(1 / c_weekend + 1 / c_weekday)
    rr_ci = (math.exp(math.log(rr) - 1.959963984540054 * se_rr), math.exp(math.log(rr) + 1.959963984540054 * se_rr))

    # H2 - UF x fatal
    table_uf = pd.crosstab(df["uf"], df["fatal"])
    chi2_uf, p_uf, dof_uf, _ = chi2_contingency(table_uf)

    # H3 - contramão
    contra = df["causa_acidente"].eq("Transitar na contramão")
    a = int((contra & (df["fatal"] == 1)).sum())
    b = int((contra & (df["fatal"] == 0)).sum())
    c = int((~contra & (df["fatal"] == 1)).sum())
    d = int((~contra & (df["fatal"] == 0)).sum())
    or_contra = odds_ratio_ci(a, b, c, d)
    _, p_contra, _, _ = chi2_contingency([[a, b], [c, d]])

    # H4 - pista simples vs dupla
    simple = df["tipo_pista"].eq("Simples")
    double = df["tipo_pista"].eq("Dupla")
    sub_sd = df[simple | double]
    a2 = int(((sub_sd["tipo_pista"] == "Simples") & (sub_sd["fatal"] == 1)).sum())
    b2 = int(((sub_sd["tipo_pista"] == "Simples") & (sub_sd["fatal"] == 0)).sum())
    c2 = int(((sub_sd["tipo_pista"] == "Dupla") & (sub_sd["fatal"] == 1)).sum())
    d2 = int(((sub_sd["tipo_pista"] == "Dupla") & (sub_sd["fatal"] == 0)).sum())
    or_pista = odds_ratio_ci(a2, b2, c2, d2)
    _, p_pista, _, _ = chi2_contingency([[a2, b2], [c2, d2]])

    tests = {
        "H1_fim_de_semana": {
            "acidentes_fim_de_semana": c_weekend,
            "dias_fim_de_semana": n_weekend_days,
            "media_diaria_fim_de_semana": rate_weekend,
            "acidentes_dias_uteis": c_weekday,
            "dias_uteis": n_weekday_days,
            "media_diaria_dias_uteis": rate_weekday,
            "rate_ratio": rr,
            "ic95": rr_ci,
        },
        "H2_uf_fatalidade": {"chi2": chi2_uf, "gl": int(dof_uf), "p_value": p_uf},
        "H3_contramao": {
            "tabela_2x2": [[a, b], [c, d]],
            "odds_ratio": or_contra[0], "ic95": [or_contra[1], or_contra[2]], "p_value": p_contra,
        },
        "H4_pista_simples_vs_dupla": {
            "tabela_2x2": [[a2, b2], [c2, d2]],
            "odds_ratio": or_pista[0], "ic95": [or_pista[1], or_pista[2]], "p_value": p_pista,
        },
    }
    (outdir / "testes_hipoteses.json").write_text(json.dumps(tests, ensure_ascii=False, indent=2), encoding="utf-8")
    (outdir / "resumo_geral.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # Tabelas EDA
    target_dist = df["risco"].value_counts().reindex(["Baixo", "Médio", "Alto"]).rename_axis("risco").reset_index(name="n")
    target_dist["percentual"] = target_dist["n"] / len(df) * 100
    target_dist.to_csv(outdir / "distribuicao_alvo.csv", index=False)

    uf_stats = df.groupby("uf").agg(acidentes=("id", "count"), fatais=("fatal", "sum"), mortos=("mortos", "sum")).reset_index()
    uf_stats["taxa_fatal"] = uf_stats["fatais"] / uf_stats["acidentes"]
    cis = uf_stats.apply(lambda r: wilson_ci(int(r.fatais), int(r.acidentes)), axis=1)
    uf_stats["ci_low"] = [x[0] for x in cis]
    uf_stats["ci_high"] = [x[1] for x in cis]
    uf_stats.to_csv(outdir / "estatisticas_uf.csv", index=False)

    cause_stats = df.groupby("causa_acidente").agg(acidentes=("id", "count"), fatais=("fatal", "sum")).reset_index()
    cause_stats["taxa_fatal"] = cause_stats["fatais"] / cause_stats["acidentes"]
    cause_stats.to_csv(outdir / "estatisticas_causa.csv", index=False)

    road_stats = df.groupby("tipo_pista").agg(acidentes=("id", "count"), fatais=("fatal", "sum")).reset_index()
    road_stats["taxa_fatal"] = road_stats["fatais"] / road_stats["acidentes"]
    rcis = road_stats.apply(lambda r: wilson_ci(int(r.fatais), int(r.acidentes)), axis=1)
    road_stats["ci_low"] = [x[0] for x in rcis]
    road_stats["ci_high"] = [x[1] for x in rcis]
    road_stats.to_csv(outdir / "estatisticas_tipo_pista.csv", index=False)

    # Figuras EDA
    save_bar(target_dist, "risco", "percentual", "Distribuição da variável-alvo", "Classe", "% dos acidentes", figdir / "01_distribuicao_alvo.png")

    day_order = ["segunda-feira", "terça-feira", "quarta-feira", "quinta-feira", "sexta-feira", "sábado", "domingo"]
    heat = pd.crosstab(df["dia_semana"], np.floor(df["hora_num"]).astype(int)).reindex(day_order)
    fig, ax = plt.subplots(figsize=(10, 4.8))
    im = ax.imshow(heat.to_numpy(), aspect="auto")
    ax.set_yticks(np.arange(len(day_order)), labels=["Seg", "Ter", "Qua", "Qui", "Sex", "Sáb", "Dom"])
    ax.set_xticks(np.arange(24), labels=np.arange(24))
    ax.set_xlabel("Hora do dia")
    ax.set_ylabel("Dia da semana")
    ax.set_title("Número de acidentes por dia da semana e hora")
    fig.colorbar(im, ax=ax, label="Acidentes")
    fig.tight_layout()
    fig.savefig(figdir / "02_heatmap_dia_hora.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    monthly = df.groupby("mes").agg(acidentes=("id", "count"), fatais=("fatal", "sum")).reset_index()
    monthly["taxa_fatal_pct"] = monthly["fatais"] / monthly["acidentes"] * 100
    save_bar(monthly, "mes", "acidentes", "Acidentes por mês em 2025", "Mês", "Número de acidentes", figdir / "03_acidentes_mes.png")
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(monthly["mes"], monthly["taxa_fatal_pct"], marker="o")
    ax.set_xticks(range(1, 13))
    ax.set_xlabel("Mês")
    ax.set_ylabel("% de acidentes fatais")
    ax.set_title("Taxa de acidentes fatais por mês")
    fig.tight_layout(); fig.savefig(figdir / "04_taxa_fatal_mes.png", dpi=170, bbox_inches="tight"); plt.close(fig)

    uf_plot = uf_stats[uf_stats["acidentes"] >= 500].sort_values("taxa_fatal", ascending=False).head(12).sort_values("taxa_fatal")
    yerr_uf = np.vstack([(uf_plot["taxa_fatal"] - uf_plot["ci_low"]) * 100, (uf_plot["ci_high"] - uf_plot["taxa_fatal"]) * 100])
    tmp_uf = uf_plot.assign(taxa_pct=uf_plot["taxa_fatal"] * 100)
    save_bar(tmp_uf, "uf", "taxa_pct", "Taxa de acidentes fatais por UF (UFs com n ≥ 500)", "UF", "% de acidentes fatais", figdir / "05_fatalidade_uf.png", horizontal=True, yerr=yerr_uf)

    top_freq = cause_stats.nlargest(10, "acidentes").sort_values("acidentes")
    save_bar(top_freq, "causa_acidente", "acidentes", "Dez causas mais frequentes", "Causa", "Número de acidentes", figdir / "06_causas_frequentes.png", horizontal=True)
    top_freq_rate = top_freq.sort_values("taxa_fatal")
    tmp_cause = top_freq_rate.assign(taxa_pct=top_freq_rate["taxa_fatal"] * 100)
    save_bar(tmp_cause, "causa_acidente", "taxa_pct", "Fatalidade entre as dez causas mais frequentes", "Causa", "% de acidentes fatais", figdir / "07_fatalidade_causas.png", horizontal=True)

    tmp_road = road_stats.sort_values("taxa_fatal").assign(taxa_pct=road_stats.sort_values("taxa_fatal")["taxa_fatal"] * 100)
    yerr_road = np.vstack([(road_stats.sort_values("taxa_fatal")["taxa_fatal"] - road_stats.sort_values("taxa_fatal")["ci_low"]) * 100,
                           (road_stats.sort_values("taxa_fatal")["ci_high"] - road_stats.sort_values("taxa_fatal")["taxa_fatal"]) * 100])
    save_bar(tmp_road, "tipo_pista", "taxa_pct", "Taxa de acidentes fatais por tipo de pista", "Tipo de pista", "% de acidentes fatais", figdir / "08_fatalidade_pista.png", horizontal=True, yerr=yerr_road)

    # Modelagem - validação temporal
    train_tune = df[df["mes"] <= 8].copy()
    validation = df[df["mes"] == 9].copy()
    train_final = df[df["mes"] <= 9].copy()
    test = df[df["mes"] >= 10].copy()
    split_table = pd.DataFrame([
        {"particao": "Treinamento inicial", "periodo": "jan-ago/2025", "n": len(train_tune)},
        {"particao": "Validação", "periodo": "set/2025", "n": len(validation)},
        {"particao": "Treinamento final", "periodo": "jan-set/2025", "n": len(train_final)},
        {"particao": "Teste futuro", "periodo": "out-dez/2025", "n": len(test)},
    ])
    split_table.to_csv(outdir / "particoes_temporais.csv", index=False)

    cat, num = feature_lists(enriched=True)
    pre = make_preprocessor(cat, num)
    X_train = pre.fit_transform(train_final[cat + num])
    X_test = pre.transform(test[cat + num])
    y_train = train_final["risco"]
    y_test = test["risco"]

    models = {
        "Dummy (classe majoritária)": DummyClassifier(strategy="most_frequent"),
        "Regressão Logística": LogisticRegression(
            max_iter=250, solver="lbfgs", class_weight="balanced", C=0.5,
            tol=1e-3, random_state=SEED,
        ),
        "Árvore de Decisão": DecisionTreeClassifier(
            max_depth=14, min_samples_leaf=20, class_weight="balanced", random_state=SEED,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=60, max_depth=20, min_samples_leaf=5,
            class_weight="balanced_subsample", random_state=SEED,
            n_jobs=4, max_features="sqrt",
        ),
    }
    metric_rows = []
    fitted = {}
    predictions = {}
    probabilities = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(X_test)
            classes = list(model.classes_)
        else:
            proba = None
            classes = list(np.unique(y_train))
        metric_rows.append(metric_record(name, y_test, pred, proba, classes))
        fitted[name] = model
        predictions[name] = pred
        probabilities[name] = (proba, classes)

    metrics = pd.DataFrame(metric_rows).sort_values("f1_macro", ascending=False)
    metrics.to_csv(outdir / "metricas_modelos.csv", index=False)

    # Cenário contextual (sem causa, tipo e veículos) com RF para avaliar timing das variáveis
    cat_c, num_c = feature_lists(enriched=False)
    pre_c = make_preprocessor(cat_c, num_c)
    Xtr_c = pre_c.fit_transform(train_final[cat_c + num_c])
    Xte_c = pre_c.transform(test[cat_c + num_c])
    rf_context = RandomForestClassifier(
        n_estimators=60, max_depth=20, min_samples_leaf=5,
        class_weight="balanced_subsample", random_state=SEED,
        n_jobs=4, max_features="sqrt",
    )
    rf_context.fit(Xtr_c, y_train)
    pred_c = rf_context.predict(Xte_c)
    proba_c = rf_context.predict_proba(Xte_c)
    context_metric = metric_record("Random Forest - somente contexto", y_test, pred_c, proba_c, list(rf_context.classes_))
    scenario = pd.DataFrame([
        {"cenario": "Somente contexto", **{k: context_metric[k] for k in ["f1_macro", "recall_macro", "roc_auc_macro_ovr", "recall_Alto"]}},
        {"cenario": "Contexto + características da ocorrência", **{k: metrics.loc[metrics["modelo"] == "Random Forest", k].iloc[0] for k in ["f1_macro", "recall_macro", "roc_auc_macro_ovr", "recall_Alto"]}},
    ])
    scenario.to_csv(outdir / "comparacao_cenarios.csv", index=False)

    # Threshold de segurança escolhido no mês de validação: maior threshold com recall Alto >= 0,60
    pre_val = make_preprocessor(cat, num)
    X_tune = pre_val.fit_transform(train_tune[cat + num])
    X_val = pre_val.transform(validation[cat + num])
    rf_val = RandomForestClassifier(
        n_estimators=60, max_depth=20, min_samples_leaf=5,
        class_weight="balanced_subsample", random_state=SEED,
        n_jobs=4, max_features="sqrt",
    )
    rf_val.fit(X_tune, train_tune["risco"])
    p_val = rf_val.predict_proba(X_val)
    cls_val = list(rf_val.classes_)
    i_alto_val = cls_val.index("Alto")
    non_alto_val = [i for i, cl in enumerate(cls_val) if cl != "Alto"]
    threshold_rows = []
    for threshold in np.arange(0.10, 0.501, 0.025):
        pred_thr = np.array([
            "Alto" if row[i_alto_val] >= threshold else cls_val[non_alto_val[int(np.argmax(row[non_alto_val]))]]
            for row in p_val
        ])
        threshold_rows.append({
            "threshold": threshold,
            "recall_alto": recall_score(validation["risco"], pred_thr, labels=["Alto"], average=None, zero_division=0)[0],
            "precision_alto": precision_score(validation["risco"], pred_thr, labels=["Alto"], average=None, zero_division=0)[0],
            "f1_macro": f1_score(validation["risco"], pred_thr, average="macro", zero_division=0),
        })
    threshold_df = pd.DataFrame(threshold_rows)
    eligible = threshold_df[threshold_df["recall_alto"] >= 0.60]
    safety_threshold = float(eligible["threshold"].max()) if not eligible.empty else float(threshold_df.loc[threshold_df["recall_alto"].idxmax(), "threshold"])
    threshold_df.to_csv(outdir / "selecao_threshold.csv", index=False)

    rf = fitted["Random Forest"]
    p_rf, classes_rf = probabilities["Random Forest"]
    i_alto = classes_rf.index("Alto")
    non_alto = [i for i, cl in enumerate(classes_rf) if cl != "Alto"]
    pred_safety = np.array([
        "Alto" if row[i_alto] >= safety_threshold else classes_rf[non_alto[int(np.argmax(row[non_alto]))]]
        for row in p_rf
    ])
    safety_metric = metric_record("Random Forest - modo segurança", y_test, pred_safety, p_rf, classes_rf)
    pd.DataFrame([safety_metric]).to_csv(outdir / "metricas_modo_seguranca.csv", index=False)

    # Previsões e amostra
    pred_df = test[["id", "data_inversa", "horario", "uf", "br", "km", "municipio", "causa_acidente", "tipo_acidente", "risco"]].copy()
    pred_df = pred_df.rename(columns={"risco": "classe_real"})
    pred_df["predicao_padrao"] = predictions["Random Forest"]
    pred_df["predicao_modo_seguranca"] = pred_safety
    for i, cl in enumerate(classes_rf):
        pred_df[f"prob_{slug(cl)}"] = p_rf[:, i]
    pred_df.to_csv(outdir / "previsoes_teste.csv", index=False)
    sample = pd.concat([
        group.sample(min(4, len(group)), random_state=SEED)
        for _, group in pred_df.groupby("classe_real", sort=False)
    ], ignore_index=True)
    sample.to_csv(outdir / "amostra_previsoes.csv", index=False)

    # Modelo e importância
    bundle = {
        "preprocessor": pre,
        "model": rf,
        "safety_threshold": safety_threshold,
        "classes": classes_rf,
        "categorical_features": cat,
        "numeric_features": num,
        "target_definition": "Alto: mortos>0; Médio: mortos=0 e feridos_graves>0; Baixo: demais casos",
        "training_period": "2025-01-01 a 2025-09-30",
        "test_period": "2025-10-01 a 2025-12-31",
        "seed": SEED,
    }
    joblib.dump(bundle, outdir / "modelo_random_forest.joblib", compress=3)
    importance = aggregate_feature_importance(pre, rf)
    importance.to_csv(outdir / "importancia_variaveis.csv", index=False)

    # Figuras de modelagem
    plot_metrics = metrics[metrics["modelo"] != "Dummy (classe majoritária)"].copy()
    labels = plot_metrics["modelo"].tolist()
    x = np.arange(len(labels))
    width = 0.25
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.bar(x - width, plot_metrics["f1_macro"], width, label="F1 macro")
    ax.bar(x, plot_metrics["recall_macro"], width, label="Recall macro")
    ax.bar(x + width, plot_metrics["roc_auc_macro_ovr"], width, label="ROC-AUC macro")
    ax.set_xticks(x, labels=labels, rotation=20, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Métrica")
    ax.set_title("Desempenho no conjunto de teste temporal (out-dez/2025)")
    ax.legend()
    fig.tight_layout(); fig.savefig(figdir / "09_metricas_modelos.png", dpi=170, bbox_inches="tight"); plt.close(fig)

    cm = confusion_matrix(y_test, predictions["Random Forest"], labels=CLASSES_REPORT)
    fig, ax = plt.subplots(figsize=(6, 5.5))
    im = ax.imshow(cm)
    ax.set_xticks(np.arange(3), labels=CLASSES_REPORT)
    ax.set_yticks(np.arange(3), labels=CLASSES_REPORT)
    ax.set_xlabel("Predito"); ax.set_ylabel("Real")
    ax.set_title("Matriz de confusão - Random Forest (regra padrão)")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{cm[i, j]:,}".replace(",", "."), ha="center", va="center")
    fig.colorbar(im, ax=ax)
    fig.tight_layout(); fig.savefig(figdir / "10_matriz_confusao_rf.png", dpi=170, bbox_inches="tight"); plt.close(fig)

    cm_s = confusion_matrix(y_test, pred_safety, labels=CLASSES_REPORT)
    fig, ax = plt.subplots(figsize=(6, 5.5))
    im = ax.imshow(cm_s)
    ax.set_xticks(np.arange(3), labels=CLASSES_REPORT)
    ax.set_yticks(np.arange(3), labels=CLASSES_REPORT)
    ax.set_xlabel("Predito"); ax.set_ylabel("Real")
    ax.set_title(f"Matriz de confusão - modo segurança (limiar Alto={safety_threshold:.2f})")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{cm_s[i, j]:,}".replace(",", "."), ha="center", va="center")
    fig.colorbar(im, ax=ax)
    fig.tight_layout(); fig.savefig(figdir / "11_matriz_confusao_seguranca.png", dpi=170, bbox_inches="tight"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5.5))
    for name in ["Regressão Logística", "Random Forest"]:
        proba, cls = probabilities[name]
        idx = cls.index("Alto")
        precision, recall, _ = precision_recall_curve((y_test == "Alto").astype(int), proba[:, idx])
        ap = average_precision_score((y_test == "Alto").astype(int), proba[:, idx])
        ax.plot(recall, precision, label=f"{name} (AP={ap:.3f})")
    ax.set_xlabel("Recall da classe Alto")
    ax.set_ylabel("Precisão da classe Alto")
    ax.set_title("Curvas Precision-Recall para acidentes fatais")
    ax.legend()
    fig.tight_layout(); fig.savefig(figdir / "12_curva_pr_alto.png", dpi=170, bbox_inches="tight"); plt.close(fig)

    top_imp = importance.head(12).sort_values("importance")
    save_bar(top_imp, "variavel", "importance", "Importância agregada das variáveis - Random Forest", "Variável", "Importância", figdir / "13_importancia_variaveis.png", horizontal=True)

    scen_plot = scenario.copy()
    x = np.arange(len(scen_plot))
    width = 0.25
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - width, scen_plot["f1_macro"], width, label="F1 macro")
    ax.bar(x, scen_plot["roc_auc_macro_ovr"], width, label="ROC-AUC macro")
    ax.bar(x + width, scen_plot["recall_Alto"], width, label="Recall Alto")
    ax.set_xticks(x, labels=scen_plot["cenario"], rotation=10, ha="right")
    ax.set_ylim(0, 1); ax.set_ylabel("Métrica")
    ax.set_title("Comparação entre cenários de disponibilidade das variáveis")
    ax.legend()
    fig.tight_layout(); fig.savefig(figdir / "14_comparacao_cenarios.png", dpi=170, bbox_inches="tight"); plt.close(fig)

    # Resumo final consolidado
    final_summary = {
        **summary,
        "split": {"train_tune": len(train_tune), "validation": len(validation), "train_final": len(train_final), "test": len(test)},
        "safety_threshold": safety_threshold,
        "best_default_model": metrics.iloc[0]["modelo"],
        "best_default_f1_macro": float(metrics.iloc[0]["f1_macro"]),
        "rf_default": metrics[metrics["modelo"] == "Random Forest"].iloc[0].to_dict(),
        "rf_safety": safety_metric,
        "context_scenario": context_metric,
        "tests": tests,
    }
    (outdir / "resumo_final.json").write_text(json.dumps(final_summary, ensure_ascii=False, indent=2, default=lambda x: float(x) if isinstance(x, (np.floating,)) else int(x)), encoding="utf-8")
    print(json.dumps({"status": "ok", "output": str(outdir), "best": final_summary["best_default_model"], "threshold": safety_threshold}, ensure_ascii=False))


if __name__ == "__main__":
    main()
