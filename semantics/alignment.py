"""Conversione output LLM (JSON) <-> tag BIO allineati ai token originali."""
import json
import re

from seqeval.metrics.sequence_labeling import get_entities

from semantics.labels import ENTITY_TYPES


def tags_to_entities(tokens: list[str], tags: list[str]) -> list[dict]:
    """Da BIO a [{'text': ..., 'type': ...}] (usato per gli esempi few-shot)."""
    return [
        {"text": " ".join(tokens[s : e + 1]), "type": t}
        for t, s, e in get_entities(tags)
    ]


def parse_output(text: str) -> tuple[list[dict], bool]:
    """Estrae la lista JSON dall'output del modello. Ritorna (entità, parsing_ok)."""
    m = re.search(r"\[.*\]", text, re.S)
    if not m:
        return [], False
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError:
        return [], False
    if not isinstance(data, list):
        return [], False
    return [e for e in data if isinstance(e, dict)], True


def entities_to_tags(tokens: list[str], entities: list[dict]) -> list[str]:
    """Allinea le entità generate ai token originali.

    Le entità più lunghe vengono assegnate per prime; ogni entità viene marcata
    in tutte le sue occorrenze non ancora etichettate (MultiNERD annota tutte le menzioni).
    """
    tags = ["O"] * len(tokens)
    clean = []
    for e in entities:
        etype = str(e.get("type", "")).strip().upper()
        ent_tokens = str(e.get("text", "")).split()
        if ent_tokens and etype in ENTITY_TYPES:
            clean.append((ent_tokens, etype))
    for ent_tokens, etype in sorted(clean, key=lambda x: -len(x[0])):
        n = len(ent_tokens)
        for s in range(len(tokens) - n + 1):
            if tokens[s : s + n] == ent_tokens and all(t == "O" for t in tags[s : s + n]):
                tags[s] = f"B-{etype}"
                for j in range(1, n):
                    tags[s + j] = f"I-{etype}"
    return tags
