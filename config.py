"""Central configuration. Override values with environment variables."""

import json
import os


def _env_bool(name, default="true"):
    return os.getenv(name, default).strip().lower() in {"1", "true", "yes", "on"}


def _env_list(name, default=""):
    raw = os.getenv(name, default).strip()
    if not raw or raw.lower() in {"all", "*"}:
        return None
    if raw.startswith("["):
        parsed = json.loads(raw)
        if not isinstance(parsed, list):
            raise ValueError(f"{name} JSON value must be a list, got {type(parsed).__name__}.")
        items = [str(item).strip() for item in parsed if str(item).strip()]
        return items or None
    items = [part.strip() for part in raw.split(",") if part.strip()]
    return items or None


def _env_samples_spec(name, default=""):
    raw = os.getenv(name, default).strip()
    if not raw:
        return None
    if raw.endswith("%"):
        pct = float(raw[:-1].strip())
        if pct < 0 or pct > 100:
            raise ValueError(f"{name} percentage must be in [0%, 100%], got {raw!r}.")
        return raw
    if raw.lstrip("-").isdigit():
        return int(raw)
    try:
        val = float(raw)
    except ValueError:
        val = None
    if val is not None:
        if val < 0 or val > 1:
            raise ValueError(f"{name} ratio float must be in [0, 1], got {raw!r}.")
        return val
    parsed = json.loads(raw)
    if not isinstance(parsed, (dict, int, float, str)):
        raise ValueError(
            f"{name} must be an int, percentage/ratio, or JSON object mapping language/category targets."
        )
    return parsed


# Model and dataset locations are local paths or Hugging Face identifiers/URLs.
MODEL_NAME = os.getenv("QWEN_MODEL_NAME", "Qwen/Qwen3-1.7B")
DATASET_SOURCE = os.getenv(
    "QWEN_DATASET_SOURCE",
    "hf://datasets/adityabanerjee13/indic-sft-mini/indicalign_sft_80k.jsonl",
)
INDIC_DATA_DIR = os.getenv("QWEN_INDIC_DATA_DIR", "./data/indic_sft_assistant_only").strip()
ENGLISH_DATASET_SOURCE = os.getenv(
    "QWEN_ENGLISH_DATASET_SOURCE", "declare-lab/flan-mini"
).strip()
ENGLISH_DATASET_CONFIG = os.getenv("QWEN_ENGLISH_DATASET_CONFIG", "").strip() or None
ENGLISH_DATASET_SPLIT = os.getenv("QWEN_ENGLISH_DATASET_SPLIT", "train").strip()
ENGLISH_MAX_SAMPLES = int(os.getenv("QWEN_ENGLISH_MAX_SAMPLES", "10000"))
ENGLISH_SEED = int(
    os.getenv("QWEN_ENGLISH_SEED", os.getenv("QWEN_SPLIT_SEED", "42"))
)
ENGLISH_SAMPLING_STRATEGY = os.getenv(
    "QWEN_ENGLISH_SAMPLING_STRATEGY", "stratified"
).strip().lower()
ENGLISH_DATASET_CACHE_DIR = os.getenv(
    "QWEN_ENGLISH_DATASET_CACHE_DIR", "./data/cache"
).strip() or None
ENGLISH_OUTPUT_DIR = os.getenv(
    "QWEN_ENGLISH_OUTPUT_DIR", "./data/english_replay_flan_mini"
).strip()
ENGLISH_REPLAY_RATIO = float(os.getenv("QWEN_ENGLISH_REPLAY_RATIO", "0.25"))
ENGLISH_REPLAY_RATIO_MODE = os.getenv(
    "QWEN_ENGLISH_REPLAY_RATIO_MODE", "supervised_tokens"
).strip().lower()
ENGLISH_REPLAY_ENFORCE_SAMPLER = _env_bool(
    "QWEN_ENGLISH_REPLAY_ENFORCE_SAMPLER", "true"
)
ENGLISH_LOAD_ALL_SHARDS = _env_bool("QWEN_ENGLISH_LOAD_ALL_SHARDS", "false")
DATA_DIR = os.getenv("QWEN_DATA_DIR", "./data/indic_sft_with_english_replay").strip()
OUTPUT_DIR = os.getenv("QWEN_OUTPUT_DIR", "./outputs/qwen3-1.7b-indic")
FINAL_DIR = os.getenv("QWEN_FINAL_DIR", "./outputs/qwen3-1.7b-indic-final")

# Dataset preparation
DATASET_CONFIG_FILE = os.getenv("QWEN_DATASET_CONFIG_FILE", "").strip() or None
DATASET_CONFIGS = _env_list("QWEN_DATASET_CONFIGS", "")
INDIC_ALIGN_STREAM_BUFFER = float(os.getenv("QWEN_INDIC_ALIGN_STREAM_BUFFER", "2.5"))
INDIC_ALIGN_MAX_ROWS_PER_CONFIG = int(
    os.getenv("QWEN_INDIC_ALIGN_MAX_ROWS_PER_CONFIG", "50000")
)
INDIC_ALIGN_INCLUDE_ROMANIZED = _env_bool("QWEN_INDIC_ALIGN_INCLUDE_ROMANIZED", "false")
# Default excludes Punjabi ('pa') and Odia ('or') from the 10-language IndicAlign set.
INDIC_LANGUAGES = _env_list("QWEN_INDIC_LANGUAGES", "bn,gu,hi,kn,ml,mr,ta,te")
DATASET_LANGUAGE_COLUMN = os.getenv("QWEN_DATASET_LANGUAGE_COLUMN", "language").strip() or "language"
DATASET_CATEGORY_COLUMN = os.getenv("QWEN_DATASET_CATEGORY_COLUMN", "category").strip() or "category"
SAMPLES_PER_LANGUAGE_PER_CATEGORY = _env_samples_spec(
    "QWEN_SAMPLES_PER_LANGUAGE_PER_CATEGORY", ""
)
MAX_LENGTH = int(os.getenv("QWEN_MAX_LENGTH", "512"))
DATASET_MAP_BATCH_SIZE = int(os.getenv("QWEN_DATASET_MAP_BATCH_SIZE", "32"))
SPLIT_SEED = int(os.getenv("QWEN_SPLIT_SEED", "42"))
ASSISTANT_ONLY_LOSS = _env_bool("QWEN_ASSISTANT_ONLY_LOSS", "true")
ENABLE_THINKING = _env_bool("QWEN_ENABLE_THINKING", "false")
PACKING = _env_bool("QWEN_PACKING", "false")

# Training configuration
NUM_EPOCHS = float(os.getenv("QWEN_NUM_EPOCHS", "1"))
SEED = int(os.getenv("QWEN_SEED", "42"))
RESUME_FROM_CHECKPOINT = os.getenv("QWEN_RESUME_FROM_CHECKPOINT", "").strip()
PER_DEVICE_BATCH_SIZE = int(os.getenv("QWEN_PER_DEVICE_BATCH_SIZE", "1"))
PER_DEVICE_EVAL_BATCH_SIZE = int(os.getenv("QWEN_PER_DEVICE_EVAL_BATCH_SIZE", "1"))
GRADIENT_ACCUMULATION_STEPS = int(os.getenv("QWEN_GRADIENT_ACCUMULATION_STEPS", "16"))
LEARNING_RATE = float(os.getenv("QWEN_LEARNING_RATE", "1e-5"))
WEIGHT_DECAY = float(os.getenv("QWEN_WEIGHT_DECAY", "0.01"))
WARMUP_STEPS = int(os.getenv("QWEN_WARMUP_STEPS", "100"))
PRECISION = os.getenv("QWEN_PRECISION", "auto").strip().lower()
VALIDATE_DATASET = _env_bool("QWEN_VALIDATE_DATASET", "true")
MAX_GRAD_NORM = float(os.getenv("QWEN_MAX_GRAD_NORM", "1.0"))
GRADIENT_CHECKPOINTING = _env_bool("QWEN_GRADIENT_CHECKPOINTING", "true")
EVAL_STEPS = int(os.getenv("QWEN_EVAL_STEPS", "500"))
EVAL_MAX_SAMPLES = int(os.getenv("QWEN_EVAL_MAX_SAMPLES", "0"))
EVAL_SAMPLE_RATIO = float(os.getenv("QWEN_EVAL_SAMPLE_RATIO", "1.0"))
EVAL_SAMPLE_SEED = int(os.getenv("QWEN_EVAL_SAMPLE_SEED", str(SPLIT_SEED)))
SAVE_STEPS = int(os.getenv("QWEN_SAVE_STEPS", str(EVAL_STEPS)))
LOGGING_STEPS = int(os.getenv("QWEN_LOGGING_STEPS", "10"))
SAVE_TOTAL_LIMIT = int(os.getenv("QWEN_SAVE_TOTAL_LIMIT", "2"))
MAX_STEPS = int(os.getenv("QWEN_MAX_STEPS", "-1"))

# Early stopping (set QWEN_EARLY_STOPPING_PATIENCE=0 to disable)
EARLY_STOPPING_PATIENCE = int(os.getenv("QWEN_EARLY_STOPPING_PATIENCE", "3"))
EARLY_STOPPING_THRESHOLD = float(os.getenv("QWEN_EARLY_STOPPING_THRESHOLD", "0.0"))
LOAD_BEST_MODEL_AT_END = _env_bool("QWEN_LOAD_BEST_MODEL_AT_END", "true")

# Checkpoint & final-model Hugging Face Hub sync
PULL_CKPT_FROM_HUB = os.getenv("QWEN_PULL_CKPT_FROM_HUB", "").strip()
PULL_CKPT_NAME = os.getenv("QWEN_PULL_CKPT_NAME", "latest").strip() or "latest"
PULL_CKPT_FORCE = _env_bool("QWEN_PULL_CKPT_FORCE", "false")
PUSH_CKPT_TO_HUB = os.getenv("QWEN_PUSH_CKPT_TO_HUB", "").strip()
PUSH_CKPT_ON_SAVE = _env_bool("QWEN_PUSH_CKPT_ON_SAVE", "false")
PUSH_FINAL_TO_HUB = os.getenv("QWEN_PUSH_FINAL_TO_HUB", "").strip()
HUB_PRIVATE = _env_bool("QWEN_HUB_PRIVATE", "true")

PAD_TOKEN_ID = int(os.getenv("QWEN_PAD_TOKEN_ID", "151643"))
PAD_TO_MULTIPLE_OF = int(os.getenv("QWEN_PAD_TO_MULTIPLE_OF", "8"))
DATALOADER_NUM_WORKERS = int(
    os.getenv("QWEN_DATALOADER_NUM_WORKERS", "0" if os.name == "nt" else "2")
)

# Standalone evaluation & base-vs-trained model comparison
EVAL_OUTPUT_DIR = os.getenv("QWEN_EVAL_OUTPUT_DIR", "./outputs/eval_comparison").strip()
EVAL_BASE_MODEL = os.getenv("QWEN_EVAL_BASE_MODEL", MODEL_NAME).strip()
EVAL_TRAINED_MODEL = os.getenv("QWEN_EVAL_TRAINED_MODEL", FINAL_DIR).strip()
EVAL_SPLITS = _env_list("QWEN_EVAL_SPLITS", "test,test_english") or ["test", "test_english"]
EVAL_GENERATION_SAMPLES = int(os.getenv("QWEN_EVAL_GENERATION_SAMPLES", "50"))
EVAL_MAX_NEW_TOKENS = int(os.getenv("QWEN_EVAL_MAX_NEW_TOKENS", "256"))
EVAL_TEMPERATURE = float(os.getenv("QWEN_EVAL_TEMPERATURE", "0.0"))
EVAL_TOP_P = float(os.getenv("QWEN_EVAL_TOP_P", "1.0"))
EVAL_COMPARE_BASE = _env_bool("QWEN_EVAL_COMPARE_BASE", "false")


if __name__ == "__main__":
    for name in sorted(key for key in globals() if key.isupper()):
        print(f"{name}={globals()[name]}")
