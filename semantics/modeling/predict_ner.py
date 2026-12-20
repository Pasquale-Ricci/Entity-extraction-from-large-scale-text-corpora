"""Esperimento 1b: valutazione (qualità + tempi + scalabilità) del NER classico."""
from pathlib import Path

import typer

from semantics.modeling.ner_model import NerPredictor
from semantics.modeling.runner import run_inference_experiment
from semantics.settings import EVAL_PER_LANG, NER_MODEL_DIR

app = typer.Typer()


@app.command()
def main(
    model_dir: Path = NER_MODEL_DIR,
    batch_size: int = 64,
    n_per_lang: int = EVAL_PER_LANG,
    scaling_sizes: str = "1000,5000,10000",
    tag: str = "ner",
):
    predictor = NerPredictor(model_dir, batch_size=batch_size)
    run_inference_experiment(
        predictor, tag=tag, approach="classic",
        params={"model_dir": str(model_dir), "batch_size": batch_size},
        n_per_lang=n_per_lang,
        scaling_sizes=[int(s) for s in scaling_sizes.split(",") if s],
    )


if __name__ == "__main__":
    app()
