"""Logica comune per valutare un predittore (NER, LLM): predizioni, metriche, tempi, scalabilità.

Un predittore espone `predict(sentences: list[list[str]]) -> dict[str, list]`
con almeno la chiave "pred" (lista di liste di tag BIO).
"""
import json

import mlflow
import pandas as pd
from loguru import logger

from semantics.config import REPORTS_DIR
from semantics.data import load_split
from semantics.evaluation import evaluate_df
from semantics.settings import EVAL_PER_LANG, LANGS, PRED_DIR, SEED, WARMUP_SENTENCES
from semantics.tracking import measure, set_seed, start_run


def _paths(tag: str, split: str):
    return PRED_DIR / f"{tag}_{split}.parquet", PRED_DIR / f"{tag}_{split}.json"


def load_predictions(tag: str, split: str) -> tuple[pd.DataFrame, dict]:
    pq, js = _paths(tag, split)
    df = pd.read_parquet(pq)
    for col in ("tokens", "gold", "pred"):
        df[col] = df[col].map(list)
    return df, json.loads(js.read_text())


def run_inference_experiment(
    predictor,
    tag: str,
    approach: str,
    params: dict,
    splits=("validation", "test"),
    n_per_lang: int = EVAL_PER_LANG,
    scaling_sizes: list[int] | None = None,
) -> None:
    set_seed()
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    run_params = {**params, "n_per_lang": n_per_lang, "langs": ",".join(LANGS), "seed": SEED}

    with start_run(run_name=tag, approach=approach, params=run_params):
        for split in splits:
            df = load_split(split, LANGS, n_per_lang)
            sentences = df["tokens"].tolist()
            predictor.predict(sentences[:WARMUP_SENTENCES])  # warm-up escluso dalla misura

            with measure() as m:
                out = predictor.predict(sentences)

            df = df.assign(**out)
            pq, js = _paths(tag, split)
            df.to_parquet(pq)
            timing = {"n": len(df), "seconds": m["seconds"], "sent_per_sec": len(df) / m["seconds"],
                      "peak_gpu_mb": m["peak_gpu_mb"], "rss_mb": m["rss_mb"]}
            js.write_text(json.dumps(timing, indent=2))

            metrics = evaluate_df(df)
            if "parse_ok" in df:
                metrics["parse_error_rate"] = 1.0 - float(df["parse_ok"].mean())
            mlflow.log_metrics({f"{split}_{k}": v for k, v in metrics.items()})
            mlflow.log_metrics({f"{split}_{k}": v for k, v in timing.items() if k != "n"})
            logger.info(f"[{tag}/{split}] F1={metrics['f1']:.4f}  {timing['sent_per_sec']:.1f} frasi/s")

        if scaling_sizes:
            _scaling(predictor, tag, scaling_sizes)


def _scaling(predictor, tag: str, sizes: list[int]) -> None:
    """Tempo e memoria al crescere del numero di frasi (campione fisso, mescolato con seed)."""
    pool = load_split("test", LANGS).sample(frac=1, random_state=SEED)["tokens"].tolist()
    rows = []
    for n in sorted(sizes):
        if n > len(pool):
            logger.warning(f"scaling: N={n} > {len(pool)} frasi disponibili, salto")
            continue
        with measure() as m:
            predictor.predict(pool[:n])
        row = {"n": n, "seconds": m["seconds"], "sent_per_sec": n / m["seconds"],
               "peak_gpu_mb": m["peak_gpu_mb"]}
        rows.append(row)
        mlflow.log_metrics({f"scaling_{k}": v for k, v in row.items() if k != "n"}, step=n)
        logger.info(f"[{tag}/scaling] {row}")
    path = REPORTS_DIR / f"scaling_{tag}.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    mlflow.log_artifact(str(path))
