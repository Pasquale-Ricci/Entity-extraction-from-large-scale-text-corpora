"""Parametri centrali dell'esperimento: modificali qui, non sparsi nel codice."""
from semantics.config import MODELS_DIR, PROCESSED_DATA_DIR

LANGS = ["it", "en"]
SEED = 42
EXPERIMENT_NAME = "multinerd-it-en"

# Dimensioni dei campioni (per lingua)
TRAIN_PER_LANG = 50_000      # train del NER classico
VAL_PER_LANG_TRAIN = 2_500   # validation usata dal Trainer (scelta epoca)
EVAL_PER_LANG = 1_000        # validation/test usati per il confronto tra i 3 approcci
WARMUP_SENTENCES = 8

NER_BASE_MODEL = "xlm-roberta-base"
NER_MODEL_DIR = MODELS_DIR / "xlmr-multinerd"
LLM_MODEL = "Qwen/Qwen2.5-3B-Instruct"

PRED_DIR = PROCESSED_DATA_DIR / "predictions"
