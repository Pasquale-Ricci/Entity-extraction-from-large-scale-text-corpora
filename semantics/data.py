"""Caricamento deterministico degli split MultiNERD (parquet scaricati da dataset.py)."""
import numpy as np
import pandas as pd
from loguru import logger

from semantics.config import RAW_DATA_DIR
from semantics.labels import LABELS
from semantics.settings import LANGS, SEED


def load_split(split: str, langs=LANGS, n_per_lang: int | None = None, seed: int = SEED) -> pd.DataFrame:
    """Ritorna un DataFrame con: sent_id, lang, tokens (list[str]), gold (list[str] BIO).

    Con lo stesso (split, n_per_lang, seed) si ottengono sempre le stesse frasi:
    è ciò che permette di confrontare NER, LLM e ibrido sullo stesso campione.
    """
    frames = []
    for lang in langs:
        path = RAW_DATA_DIR / f"{split}_{lang}.parquet"
        if not path.exists():
            raise FileNotFoundError(f"{path} non trovato: esegui prima `make data`.")
        df = pd.read_parquet(path)
        df["orig_idx"] = np.arange(len(df))
        df["lang"] = lang

        ok = (df["tokens"].map(len) == df["ner_tags"].map(len)) & (df["tokens"].map(len) > 0)
        if (~ok).sum():
            logger.warning(f"{split}/{lang}: scartate {(~ok).sum()} righe malformate su {len(df)}")
        df = df[ok]

        if n_per_lang is not None and n_per_lang < len(df):
            df = df.sample(n=n_per_lang, random_state=seed).sort_values("orig_idx")
        frames.append(df)

    out = pd.concat(frames, ignore_index=True)
    out["sent_id"] = out["lang"] + "-" + split + "-" + out["orig_idx"].astype(str)
    out["tokens"] = out["tokens"].map(list)
    out["gold"] = out["ner_tags"].map(lambda tags: [LABELS[i] for i in tags])
    return out[["sent_id", "lang", "tokens", "gold"]]
