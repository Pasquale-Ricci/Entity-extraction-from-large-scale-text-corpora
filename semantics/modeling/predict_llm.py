"""Esperimento 2: valutazione (qualità + tempi + scalabilità) dell'LLM zero/few-shot."""
import typer

from semantics.modeling.llm_model import LlmPredictor
from semantics.modeling.runner import run_inference_experiment
from semantics.settings import EVAL_PER_LANG, LLM_MODEL

app = typer.Typer()


@app.command()
def main(
    model: str = LLM_MODEL,
    mode: str = typer.Option("fewshot", help="zeroshot | fewshot"),
    k: int = 8,
    batch_size: int = 8,
    n_per_lang: int = EVAL_PER_LANG,
    scaling_sizes: str = "100,250,500,1000",
):
    predictor = LlmPredictor(model, mode=mode, k=k, batch_size=batch_size)
    run_inference_experiment(
        predictor, tag=f"llm-{mode}", approach="llm",
        params={"model": model, "mode": mode, "k_shots": k if mode == "fewshot" else 0,
                "batch_size": batch_size, "decoding": "greedy"},
        n_per_lang=n_per_lang,
        scaling_sizes=[int(s) for s in scaling_sizes.split(",") if s],
    )


if __name__ == "__main__":
    app()
