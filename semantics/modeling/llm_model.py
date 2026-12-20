"""Predittore NER basato su LLM open (locale, greedy decoding) con output JSON."""
import json
import random

import torch
from seqeval.metrics.sequence_labeling import get_entities
from transformers import AutoModelForCausalLM, AutoTokenizer

from semantics.alignment import entities_to_tags, parse_output, tags_to_entities
from semantics.data import load_split
from semantics.labels import TYPE_DESCRIPTIONS
from semantics.settings import LANGS, LLM_MODEL, SEED

SYSTEM_PROMPT = (
    "You are an expert annotator for Named Entity Recognition in English and Italian.\n"
    "Extract all named entities from the sentence and classify each into one of these types:\n"
    + "\n".join(f"- {t}: {d}" for t, d in TYPE_DESCRIPTIONS.items())
    + "\n\nRules:\n"
    "- Copy each entity EXACTLY as it appears in the sentence (same tokens, same spacing).\n"
    "- List each distinct entity once. Do not include months, weekdays or generic common nouns.\n"
    '- Answer ONLY with a JSON list like [{"text": "...", "type": "PER"}]. '
    "If there are no entities, answer []."
)


def select_examples(df, k: int, seed: int = SEED) -> list[dict]:
    """k frasi del train, scelte con seed fisso, che coprono il maggior numero di tipi."""
    rng = random.Random(seed)
    rows = [r for r in df.to_dict("records") if 6 <= len(r["tokens"]) <= 40]
    rng.shuffle(rows)
    chosen, seen = [], set()
    for r in rows:
        types = {t for t, _, _ in get_entities(r["gold"])}
        if types - seen:
            chosen.append(r)
            seen |= types
        if len(chosen) == k:
            return chosen
    for r in rows:  # completa fino a k con frasi che contengono entità
        if r not in chosen and get_entities(r["gold"]):
            chosen.append(r)
        if len(chosen) == k:
            break
    return chosen


class LlmPredictor:
    def __init__(self, model_id: str = LLM_MODEL, mode: str = "fewshot", k: int = 8,
                 batch_size: int = 8, max_new_tokens: int = 256):
        assert mode in ("zeroshot", "fewshot")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.tok.padding_side = "left"  # necessario per generazione batch
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        # `dtype`: transformers recenti; nelle versioni vecchie si chiama `torch_dtype`
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, dtype=torch.float16 if self.device == "cuda" else torch.float32
        ).to(self.device).eval()
        self.batch_size, self.max_new_tokens = batch_size, max_new_tokens

        self.messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        if mode == "fewshot":
            pool = load_split("train", LANGS, n_per_lang=2000)
            for ex in select_examples(pool, k):
                self.messages.append({"role": "user", "content": self._user(ex["tokens"])})
                self.messages.append({"role": "assistant", "content": json.dumps(
                    tags_to_entities(ex["tokens"], ex["gold"]), ensure_ascii=False)})

    @staticmethod
    def _user(tokens: list[str]) -> str:
        return f"Sentence: {' '.join(tokens)}"

    def _prompt(self, tokens: list[str]) -> str:
        msgs = self.messages + [{"role": "user", "content": self._user(tokens)}]
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    @torch.inference_mode()
    def predict(self, sentences: list[list[str]]) -> dict[str, list]:
        prompts = [self._prompt(s) for s in sentences]
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        raw = [""] * len(prompts)
        for start in range(0, len(order), self.batch_size):
            idx = order[start : start + self.batch_size]
            enc = self.tok([prompts[i] for i in idx], return_tensors="pt", padding=True,
                           add_special_tokens=False).to(self.device)
            gen = self.model.generate(**enc, max_new_tokens=self.max_new_tokens, do_sample=False,
                                      temperature=None, top_p=None, top_k=None,
                                      pad_token_id=self.tok.pad_token_id)
            texts = self.tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            for i, t in zip(idx, texts):
                raw[i] = t
        parsed = [parse_output(t) for t in raw]
        return {
            "pred": [entities_to_tags(s, ents) for s, (ents, _) in zip(sentences, parsed)],
            "raw_output": raw,
            "parse_ok": [ok for _, ok in parsed],
        }
