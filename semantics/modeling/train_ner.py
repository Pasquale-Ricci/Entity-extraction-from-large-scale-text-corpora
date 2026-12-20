"""Esperimento 1a: fine-tuning di XLM-R su MultiNERD (IT+EN) con logging MLflow."""
from pathlib import Path

import torch
import typer
from datasets import Dataset
from loguru import logger
from seqeval.metrics import f1_score, precision_score, recall_score
from transformers import (AutoModelForTokenClassification, AutoTokenizer,
                          DataCollatorForTokenClassification, Trainer, TrainingArguments)

from semantics.config import MODELS_DIR
from semantics.data import load_split
from semantics.labels import ID2LABEL, LABEL2ID, LABELS
from semantics.settings import (LANGS, NER_BASE_MODEL, NER_MODEL_DIR, SEED,
                                TRAIN_PER_LANG, VAL_PER_LANG_TRAIN)
from semantics.tracking import set_seed, start_run

app = typer.Typer()


def tokenize_and_align(batch, tok, max_length=256):
    """Etichetta solo il primo subtoken di ogni parola, gli altri -100."""
    enc = tok(batch["tokens"], is_split_into_words=True, truncation=True, max_length=max_length)
    all_labels = []
    for i, tags in enumerate(batch["gold"]):
        prev, labels = None, []
        for w in enc.word_ids(i):
            labels.append(-100 if (w is None or w == prev) else LABEL2ID[tags[w]])
            prev = w
        all_labels.append(labels)
    enc["labels"] = all_labels
    return enc


def compute_metrics(p):
    logits, labels = p
    preds = logits.argmax(-1)
    gold, pred = [], []
    for pr, lb in zip(preds, labels):
        keep = lb != -100
        gold.append([LABELS[i] for i in lb[keep]])
        pred.append([LABELS[i] for i in pr[keep]])
    return {"precision": precision_score(gold, pred), "recall": recall_score(gold, pred),
            "f1": f1_score(gold, pred)}


@app.command()
def main(
    base_model: str = NER_BASE_MODEL,
    train_per_lang: int = TRAIN_PER_LANG,
    epochs: int = 2,
    batch_size: int = 32,
    lr: float = 3e-5,
    output_dir: Path = NER_MODEL_DIR,
):
    set_seed()
    tok = AutoTokenizer.from_pretrained(base_model)
    model = AutoModelForTokenClassification.from_pretrained(
        base_model, num_labels=len(LABELS), id2label=ID2LABEL, label2id=LABEL2ID)

    def to_ds(df):
        ds = Dataset.from_dict({"tokens": df["tokens"].tolist(), "gold": df["gold"].tolist()})
        return ds.map(lambda b: tokenize_and_align(b, tok), batched=True, remove_columns=["tokens", "gold"])

    train_ds = to_ds(load_split("train", LANGS, train_per_lang))
    val_ds = to_ds(load_split("validation", LANGS, VAL_PER_LANG_TRAIN))
    logger.info(f"train={len(train_ds)} frasi, validation={len(val_ds)} frasi")

    steps_per_epoch = -(-len(train_ds) // batch_size)  # divisione per eccesso
    warmup_steps = int(0.1 * steps_per_epoch * epochs)

    args = TrainingArguments(
        output_dir=str(MODELS_DIR / "checkpoints"),
        num_train_epochs=epochs, per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=64, learning_rate=lr, weight_decay=0.01,
        warmup_steps=warmup_steps,
        eval_strategy="epoch", save_strategy="epoch", save_total_limit=1,
        load_best_model_at_end=True, metric_for_best_model="f1",
        fp16=torch.cuda.is_available(), seed=SEED, data_seed=SEED,
        report_to="mlflow", logging_steps=100,
    )
    params = {"base_model": base_model, "train_per_lang": train_per_lang, "epochs": epochs,
              "batch_size": batch_size, "lr": lr, "seed": SEED}
    with start_run("train-ner", approach="classic-train", params=params):
        trainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds,
                          data_collator=DataCollatorForTokenClassification(tok),
                          processing_class=tok,  # nelle versioni vecchie di transformers: tokenizer=tok
                          compute_metrics=compute_metrics)
        trainer.train()
        trainer.save_model(str(output_dir))
        tok.save_pretrained(str(output_dir))
    logger.info(f"Modello salvato in {output_dir}")


if __name__ == "__main__":
    app()
