"""Esperimento 3: pipeline ibrida NER -> LLM sulle frasi a bassa confidenza.

1. Sweep della soglia (simulato con le predizioni già salvate di NER e LLM).
2. Soglia scelta SOLO sulla validation; metriche riportate sul test.
3. Verifica dell'ipotesi: l'LLM è davvero meglio del NER nei quartili a bassa confidenza?
4. (opzionale) --real-run: esecuzione end-to-end con tempi reali.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import typer
from loguru import logger

from semantics.config import FIGURES_DIR, REPORTS_DIR
from semantics.data import load_split
from semantics.evaluation import micro_f1
from semantics.modeling.runner import load_predictions
from semantics.settings import EVAL_PER_LANG, LANGS, LLM_MODEL, NER_MODEL_DIR, WARMUP_SENTENCES
from semantics.tracking import measure, set_seed, start_run

app = typer.Typer()


def align(ner: pd.DataFrame, llm: pd.DataFrame):
    """Riordina NER sullo stesso ordine di frasi dell'LLM (match su sent_id)."""
    ner = ner.set_index("sent_id")
    assert set(llm["sent_id"]) <= set(ner.index), "NER e LLM non sono stati valutati sulle stesse frasi"
    return ner.loc[llm["sent_id"]].reset_index(), llm.reset_index(drop=True)


def combine(ner: pd.DataFrame, llm: pd.DataFrame, mask: np.ndarray) -> list[list[str]]:
    return [l if m else n for n, l, m in zip(ner["pred"], llm["pred"], mask)]


def sweep(ner_val, llm_val, ner_test, llm_test, t_ner_test, t_llm_test, conf_col) -> pd.DataFrame:
    qs = np.unique(np.quantile(ner_val[conf_col], np.linspace(0.05, 0.95, 19)))
    rows = []
    for thr in [-np.inf, *qs, np.inf]:  # -inf = solo NER, +inf = tutto all'LLM
        row = {"threshold": thr}
        for name, ner, llm in (("val", ner_val, llm_val), ("test", ner_test, llm_test)):
            mask = (ner[conf_col] < thr).to_numpy()
            row[f"{name}_f1"] = micro_f1(ner["gold"].tolist(), combine(ner, llm, mask))
            row[f"{name}_frac"] = float(mask.mean())
        # NER gira sempre su tutto, l'LLM solo sulla frazione inoltrata
        row["test_est_seconds"] = t_ner_test + row["test_frac"] * t_llm_test
        rows.append(row)
    return pd.DataFrame(rows)


def choose_threshold(sw: pd.DataFrame, recovery: float) -> pd.Series:
    """Soglia minima (cioè meno frasi all'LLM) che recupera `recovery` del guadagno
    massimo ottenibile in validation. Se l'LLM non migliora mai, resta solo-NER."""
    base, best = sw["val_f1"].iloc[0], sw["val_f1"].max()
    if best <= base:
        logger.warning("In validation l'LLM non migliora mai il NER: ibrida = solo NER")
        return sw.iloc[0]
    return sw[sw["val_f1"] >= base + recovery * (best - base)].iloc[0]


def confidence_bins(ner_val, ner_test, llm_test, conf_col) -> pd.DataFrame:
    """F1 di NER e LLM per quartile di confidenza (bordi calcolati sulla validation)."""
    edges = np.quantile(ner_val[conf_col], [0.25, 0.5, 0.75])
    b = np.digitize(ner_test[conf_col], edges)  # 0 = quartile meno sicuro
    rows = []
    for q in range(4):
        m = b == q
        gold = [g for g, k in zip(ner_test["gold"], m) if k]
        rows.append({
            "quartile": q + 1, "n": int(m.sum()),
            "f1_ner": micro_f1(gold, [p for p, k in zip(ner_test["pred"], m) if k]),
            "f1_llm": micro_f1(gold, [p for p, k in zip(llm_test["pred"], m) if k]),
        })
    return pd.DataFrame(rows)


def plot_frontier(sw, chosen, ner_f1, llm_f1, path: Path) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for a, x, xlabel in ((ax[0], sw["test_frac"] * 100, "% frasi inoltrate all'LLM"),
                         (ax[1], sw["test_est_seconds"], "tempo stimato (s)")):
        a.plot(x, sw["test_f1"], marker="o", label="ibrida (test)")
        a.axhline(ner_f1, ls="--", c="gray", label="solo NER")
        a.axhline(llm_f1, ls=":", c="k", label="solo LLM")
        cx = chosen["test_frac"] * 100 if a is ax[0] else chosen["test_est_seconds"]
        a.scatter([cx], [chosen["test_f1"]], c="red", zorder=5, label="soglia scelta (val)")
        a.set_xlabel(xlabel)
        a.set_ylabel("F1 (micro, entity-level)")
        a.grid(alpha=0.3)
    ax[0].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


@app.command()
def main(
    ner_tag: str = "ner",
    llm_tag: str = "llm-fewshot",
    conf_col: str = typer.Option("conf_min", help="conf_min | conf_min_ent | conf_entropy"),
    recovery: float = typer.Option(0.9, help="quota del guadagno massimo in validation da recuperare"),
    real_run: bool = typer.Option(False, help="esegue davvero NER+LLM end-to-end per misurare i tempi"),
    llm_model: str = LLM_MODEL,
    llm_mode: str = "fewshot",
    ner_model_dir: Path = NER_MODEL_DIR,
):
    set_seed()
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    ner_val, _ = load_predictions(ner_tag, "validation")
    llm_val, _ = load_predictions(llm_tag, "validation")
    ner_test, t_ner = load_predictions(ner_tag, "test")
    llm_test, t_llm = load_predictions(llm_tag, "test")
    ner_val, llm_val = align(ner_val, llm_val)
    ner_test, llm_test = align(ner_test, llm_test)

    sw = sweep(ner_val, llm_val, ner_test, llm_test, t_ner["seconds"], t_llm["seconds"], conf_col)
    chosen = choose_threshold(sw, recovery)
    bins = confidence_bins(ner_val, ner_test, llm_test, conf_col)
    ner_f1, llm_f1 = sw["test_f1"].iloc[0], sw["test_f1"].iloc[-1]

    sw_path, bins_path = REPORTS_DIR / "hybrid_sweep.csv", REPORTS_DIR / "hybrid_confidence_bins.csv"
    fig_path = FIGURES_DIR / "hybrid_frontier.png"
    sw.to_csv(sw_path, index=False)
    bins.to_csv(bins_path, index=False)
    plot_frontier(sw, chosen, ner_f1, llm_f1, fig_path)

    params = {"ner_tag": ner_tag, "llm_tag": llm_tag, "conf_col": conf_col, "recovery": recovery,
              "threshold": float(chosen["threshold"])}
    with start_run("hybrid", approach="hybrid", params=params):
        mlflow.log_metrics({
            "test_f1_ner_only": ner_f1, "test_f1_llm_only": llm_f1,
            "test_f1": chosen["test_f1"], "test_routed_fraction": chosen["test_frac"],
            "test_est_seconds": chosen["test_est_seconds"],
            "val_f1": chosen["val_f1"], "val_routed_fraction": chosen["val_frac"],
        })
        for i, r in sw.iterrows():  # curva consultabile nella UI di MLflow
            mlflow.log_metric("sweep_test_f1", r["test_f1"], step=i)
            mlflow.log_metric("sweep_test_frac", r["test_frac"], step=i)
        for _, r in bins.iterrows():
            mlflow.log_metric("bin_f1_ner", r["f1_ner"], step=int(r["quartile"]))
            mlflow.log_metric("bin_f1_llm", r["f1_llm"], step=int(r["quartile"]))
        for p in (sw_path, bins_path, fig_path):
            mlflow.log_artifact(str(p))

        logger.info(f"\nF1 per quartile di confidenza (1 = meno sicuro):\n{bins.to_string(index=False)}")
        logger.info(f"Soglia={chosen['threshold']:.4f}: F1 test {chosen['test_f1']:.4f} "
                    f"(NER {ner_f1:.4f}, LLM {llm_f1:.4f}), {chosen['test_frac']:.1%} frasi all'LLM")

        if real_run:
            from semantics.modeling.llm_model import LlmPredictor
            from semantics.modeling.ner_model import NerPredictor

            df = load_split("test", LANGS, EVAL_PER_LANG)
            sents = df["tokens"].tolist()
            ner, llm = NerPredictor(ner_model_dir), LlmPredictor(llm_model, mode=llm_mode)
            ner.predict(sents[:WARMUP_SENTENCES])
            llm.predict(sents[:2])  # warm-up
            with measure() as m:
                out = ner.predict(sents)
                pred = list(out["pred"])
                idx = np.flatnonzero(np.asarray(out[conf_col]) < chosen["threshold"])
                if len(idx):
                    for i, p in zip(idx, llm.predict([sents[i] for i in idx])["pred"]):
                        pred[i] = p
            real_f1 = micro_f1(df["gold"].tolist(), pred)
            mlflow.log_metrics({"real_f1": real_f1, "real_seconds": m["seconds"],
                                "real_sent_per_sec": len(df) / m["seconds"],
                                "real_peak_gpu_mb": m["peak_gpu_mb"],
                                "real_routed_fraction": len(idx) / len(df)})
            logger.info(f"Real run: F1={real_f1:.4f}, {m['seconds']:.1f}s")


if __name__ == "__main__":
    app()
