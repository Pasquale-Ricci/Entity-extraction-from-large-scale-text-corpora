"""Predittore NER classico (token classification) con score di confidenza per frase."""
import math
from pathlib import Path

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

from semantics.settings import NER_MODEL_DIR


class NerPredictor:
    def __init__(self, model_dir: Path = NER_MODEL_DIR, batch_size: int = 64, max_length: int = 256):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(str(model_dir))
        self.model = AutoModelForTokenClassification.from_pretrained(str(model_dir)).to(self.device).eval()
        self.id2label = {int(k): v for k, v in self.model.config.id2label.items()}
        self.o_id = next(i for i, l in self.id2label.items() if l == "O")
        self.batch_size, self.max_length = batch_size, max_length

    @torch.inference_mode()
    def predict(self, sentences: list[list[str]]) -> dict[str, list]:
        """Ritorna pred (BIO) + 3 score di confidenza per frase (più alto = più sicuro):
        conf_min      = min sulle parole della prob. massima
        conf_min_ent  = come sopra ma solo sulle parole predette come entità
        conf_entropy  = 1 - entropia media normalizzata
        """
        n = len(sentences)
        pred = [None] * n
        conf = {k: [1.0] * n for k in ("conf_min", "conf_min_ent", "conf_entropy")}
        max_ent = math.log(len(self.id2label))
        order = sorted(range(n), key=lambda i: len(sentences[i]))  # batching per lunghezza

        for start in range(0, n, self.batch_size):
            idx = order[start : start + self.batch_size]
            enc = self.tok([sentences[i] for i in idx], is_split_into_words=True, truncation=True,
                           max_length=self.max_length, padding=True, return_tensors="pt")
            logits = self.model(**{k: v.to(self.device) for k, v in enc.items()}).logits.float()
            probs = logits.softmax(-1).cpu()

            for b, i in enumerate(idx):
                first = {}
                for pos, w in enumerate(enc.word_ids(b)):
                    if w is not None and w not in first:
                        first[w] = pos
                tags = ["O"] * len(sentences[i])
                if first:
                    words = sorted(first)
                    p = probs[b, torch.tensor([first[w] for w in words])]
                    maxp, arg = p.max(-1)
                    ent = -(p * p.clamp_min(1e-12).log()).sum(-1)
                    for w, a in zip(words, arg.tolist()):
                        tags[w] = self.id2label[a]
                    is_ent = arg != self.o_id
                    conf["conf_min"][i] = maxp.min().item()
                    conf["conf_min_ent"][i] = maxp[is_ent].min().item() if is_ent.any() else conf["conf_min"][i]
                    conf["conf_entropy"][i] = 1.0 - ent.mean().item() / max_ent
                pred[i] = tags
        return {"pred": pred, **conf}
