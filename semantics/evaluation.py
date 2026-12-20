"""Metriche a livello di entità (match esatto di span + tipo) con seqeval."""
import pandas as pd
from seqeval.metrics import classification_report, f1_score

from semantics.labels import ENTITY_TYPES


def micro_f1(gold, pred) -> float:
    return float(f1_score(gold, pred, zero_division=0))


def evaluate(gold, pred) -> dict[str, float]:
    rep = classification_report(gold, pred, output_dict=True, zero_division=0)
    out = {
        "precision": rep["micro avg"]["precision"],
        "recall": rep["micro avg"]["recall"],
        "f1": rep["micro avg"]["f1-score"],
        "macro_f1": rep["macro avg"]["f1-score"],
    }
    for t in ENTITY_TYPES:
        if t in rep:
            out[f"f1_{t}"] = rep[t]["f1-score"]
    return out


def evaluate_df(df: pd.DataFrame, pred_col: str = "pred") -> dict[str, float]:
    """Metriche globali + F1 per lingua (chiavi `it_f1`, `en_f1`)."""
    metrics = evaluate(df["gold"].tolist(), df[pred_col].tolist())
    for lang, g in df.groupby("lang"):
        metrics[f"{lang}_f1"] = micro_f1(g["gold"].tolist(), g[pred_col].tolist())
    return metrics
