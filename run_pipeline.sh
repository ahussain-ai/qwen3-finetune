#!/usr/bin/env bash
# End-to-end pipeline orchestrator:
#   1. Environment & GPU verification
#   2. Dataset preparation (IndicAlign / Indic SFT + English replay)
#   3. Dataset validation
#   4. Single-batch GPU smoke test
#   5. Fine-tuning (main.py)
#   6. Base vs. trained model evaluation (evaluation.compare)

set -Eeuo pipefail

# Defaults (CLI flags override these; env vars override built-in defaults)
DATASET_CONFIG="${QWEN_DATASET_CONFIG_FILE:-}"
SOURCE="${QWEN_DATASET_SOURCE:-ai4bharat/indic-align}"
INDIC_DATA_DIR_ARG=""
DATA_DIR="${QWEN_DATA_DIR:-./data/indic_sft_with_english_replay}"
ENGLISH_DIR="${QWEN_ENGLISH_OUTPUT_DIR:-./data/english_replay_flan_mini}"
ENGLISH_CACHE_DIR="${QWEN_ENGLISH_DATASET_CACHE_DIR:-./data/cache}"
CKPT_DIR="${QWEN_OUTPUT_DIR:-./outputs/qwen3-1.7b-indic}"
FINAL_DIR="${QWEN_FINAL_DIR:-./outputs/qwen3-1.7b-indic-final}"
EVAL_DIR="${QWEN_EVAL_OUTPUT_DIR:-./outputs/eval_comparison}"
LOG_DIR=""

MODEL_NAME="${QWEN_MODEL_NAME:-Qwen/Qwen3-1.7B}"
MAX_LENGTH="${QWEN_MAX_LENGTH:-2048}"
ENGLISH_RATIO="${QWEN_ENGLISH_REPLAY_RATIO:-0.25}"
ENGLISH_MAX_SAMPLES="${QWEN_ENGLISH_MAX_SAMPLES:-35000}"
STREAM_BUFFER="${QWEN_INDIC_ALIGN_STREAM_BUFFER:-1.5}"
MAX_ROWS_PER_CONFIG="${QWEN_INDIC_ALIGN_MAX_ROWS_PER_CONFIG:-50000}"
PREP_BATCH_SIZE="${QWEN_DATASET_MAP_BATCH_SIZE:-64}"

TRAIN_BATCH_SIZE="${QWEN_PER_DEVICE_BATCH_SIZE:-4}"
EVAL_BATCH_SIZE="${QWEN_PER_DEVICE_EVAL_BATCH_SIZE:-4}"
GRAD_ACCUM="${QWEN_GRADIENT_ACCUMULATION_STEPS:-4}"
NUM_EPOCHS="${QWEN_NUM_EPOCHS:-1}"
LEARNING_RATE="${QWEN_LEARNING_RATE:-1e-5}"
WARMUP_STEPS="${QWEN_WARMUP_STEPS:-100}"
EVAL_STEPS="${QWEN_EVAL_STEPS:-200}"
SAVE_STEPS="${QWEN_SAVE_STEPS:-}"
EVAL_MAX_SAMPLES="${QWEN_EVAL_MAX_SAMPLES:-500}"
GENERATION_SAMPLES="${QWEN_EVAL_GENERATION_SAMPLES:-50}"

DATA_ONLY=false
SKIP_PREP=false
SKIP_SMOKE=false
SKIP_TRAIN=false
SKIP_EVAL=false
FORCE_PREP=false
FORCE_TRAIN=false
AUTO_RESUME=true
DRY_RUN=false
PYTHON_BIN=""
PUSH_TO_HUB=""
PULL_FROM_HUB=""
PULL_CKPT_FROM_HUB="${QWEN_PULL_CKPT_FROM_HUB:-}"
PULL_CKPT_NAME="${QWEN_PULL_CKPT_NAME:-latest}"
PULL_CKPT_FORCE="${QWEN_PULL_CKPT_FORCE:-false}"
PUSH_CKPT_TO_HUB="${QWEN_PUSH_CKPT_TO_HUB:-}"
PUSH_CKPT_ON_SAVE="${QWEN_PUSH_CKPT_ON_SAVE:-false}"
PUSH_FINAL_TO_HUB="${QWEN_PUSH_FINAL_TO_HUB:-}"
HUB_PUBLIC=false

usage() {
  cat <<'EOF'
Usage: bash run_pipeline.sh [OPTIONS]

Run the full Qwen3 Indic fine-tuning & evaluation pipeline with per-step logs.

Core Inputs & Directories:
  --dataset-config PATH     Dataset JSON config (default: dataset_config.json if present,
                            else dataset_config.example.json)
  --source SOURCE           Indic dataset source (default: ai4bharat/indic-align)
  --indic-data-dir DIR      Existing Indic dir (default: "" to load fresh from --source)
  --data-dir DIR            Prepared dataset output dir (default: ./data/indic_sft_with_english_replay)
  --english-dir DIR         Curated English replay dir (default: ./data/english_replay_flan_mini)
  --english-cache-dir DIR   English HF cache dir (default: ./data/cache)
  --ckpt-dir DIR            Training checkpoints dir (default: ./outputs/qwen3-1.7b-indic)
  --final-dir DIR           Final exported model dir (default: ./outputs/qwen3-1.7b-indic-final)
  --eval-dir DIR            Evaluation & comparison output dir (default: ./outputs/eval_comparison)
  --log-dir DIR             Logs directory (default: ./logs/run_<TIMESTAMP>)
  --model MODEL             Base model ID/path (default: Qwen/Qwen3-1.7B)

Dataset & Training Hyperparameters:
  --max-length N            Max sequence tokens for prep, train, eval (default: 2048)
  --english-ratio R         English supervised-token replay share (default: 0.25)
  --english-max-samples N   English replay pool cap (default: 35000)
  --stream-buffer F         IndicAlign over-fetch multiplier (default: 1.5)
  --max-rows-per-config N   Max Parquet rows scanned per IndicAlign subset (default: 50000, 0=unlimited)
  --prep-batch-size N       Tokenization batch size during prep (default: 64)
  --batch-size N            Per-device train batch size (default: 4)
  --eval-batch-size N       Per-device eval batch size (default: 4)
  --grad-accum N            Gradient accumulation steps (default: 4)
  --epochs F                Training epochs (default: 1)
  --lr RATE                 Learning rate (default: 1e-5)
  --warmup-steps N          Number of linear warmup steps (default: 100)
  --eval-steps N            Validation/checkpoint interval (default: 200)
  --save-steps N            Checkpoint save interval (default: same as --eval-steps)
  --eval-max-samples N      Validation cap during training eval (default: 500, 0=full)
  --generation-samples N    Samples generated per split in evaluation (default: 50)

Flow & Recovery Controls:
  --data-only               Run Steps 1-3 only (env check, dataset prep, validation)
  --skip-prep               Skip dataset preparation
  --skip-smoke              Skip GPU smoke test
  --skip-train              Skip training (e.g., evaluate an existing --final-dir)
  --skip-eval               Skip base-vs-trained evaluation
  --force-prep              Rebuild dataset even if --data-dir/dataset_dict.json exists
  --force-train             Retrain even if --final-dir/model.safetensors exists
  --no-resume               Disable auto-resume from latest checkpoint
  --push-to-hub REPO        Push validated prepared dataset to HF Hub (e.g. user/my-dataset)
  --pull-from-hub REPO      Pull prepared dataset from HF Hub into --data-dir (skips prep)
  --pull-ckpt-from-hub REPO Pull checkpoint from HF Hub into --ckpt-dir before training
  --pull-ckpt-name NAME     Checkpoint to pull: 'latest' (default), step, checkpoint-<step>, or 'all'
  --force-pull-ckpt         Re-download checkpoint even if it already exists in --ckpt-dir
  --push-ckpt-to-hub REPO   Push latest checkpoint in --ckpt-dir to HF Hub after training
  --push-ckpt-on-save       Also upload each checkpoint-<step> immediately on save steps
  --push-final-to-hub REPO  Push exported --final-dir model & tokenizer to HF Hub after training
  --hub-public              Push HF dataset/model/checkpoint repos as public (default: private)
  --python PATH             Python interpreter path (auto-detected if omitted)
  --dry-run                 Print resolved config and commands without executing
  -h, --help                Show this help and exit

Examples:
  # Full run with custom JSON config and Google Drive storage
  bash run_pipeline.sh \
    --dataset-config dataset_config.json \
    --data-dir /content/drive/MyDrive/qwen3/data \
    --ckpt-dir /content/drive/MyDrive/qwen3/ckpts \
    --final-dir /content/drive/MyDrive/qwen3/final \
    --eval-dir /content/drive/MyDrive/qwen3/eval

  # CPU Colab: prepare and validate dataset only
  bash run_pipeline.sh --dataset-config dataset_config.json --data-only

  # Step A (CPU/Colab): prepare once and push to Hugging Face Hub
  bash run_pipeline.sh --dataset-config dataset_config.json --data-only --push-to-hub user/indic-qwen3-sft

  # Step B (H100): pull prepared dataset from Hub and run smoke test + train + eval
  bash run_pipeline.sh --pull-from-hub user/indic-qwen3-sft --ckpt-dir /workspace/ckpt
EOF
}

require_arg() {
  if [[ $# -lt 2 || -z "${2:-}" ]]; then
    echo "Error: option $1 requires a value." >&2
    exit 2
  fi
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dataset-config) require_arg "$1" "${2:-}"; DATASET_CONFIG="$2"; shift 2 ;;
    --source) require_arg "$1" "${2:-}"; SOURCE="$2"; shift 2 ;;
    --indic-data-dir) INDIC_DATA_DIR_ARG="${2-}"; shift 2 ;;
    --data-dir) require_arg "$1" "${2:-}"; DATA_DIR="$2"; shift 2 ;;
    --english-dir) require_arg "$1" "${2:-}"; ENGLISH_DIR="$2"; shift 2 ;;
    --english-cache-dir) require_arg "$1" "${2:-}"; ENGLISH_CACHE_DIR="$2"; shift 2 ;;
    --ckpt-dir) require_arg "$1" "${2:-}"; CKPT_DIR="$2"; shift 2 ;;
    --final-dir) require_arg "$1" "${2:-}"; FINAL_DIR="$2"; shift 2 ;;
    --eval-dir) require_arg "$1" "${2:-}"; EVAL_DIR="$2"; shift 2 ;;
    --log-dir) require_arg "$1" "${2:-}"; LOG_DIR="$2"; shift 2 ;;
    --model) require_arg "$1" "${2:-}"; MODEL_NAME="$2"; shift 2 ;;
    --max-length) require_arg "$1" "${2:-}"; MAX_LENGTH="$2"; shift 2 ;;
    --english-ratio) require_arg "$1" "${2:-}"; ENGLISH_RATIO="$2"; shift 2 ;;
    --english-max-samples) require_arg "$1" "${2:-}"; ENGLISH_MAX_SAMPLES="$2"; shift 2 ;;
    --stream-buffer) require_arg "$1" "${2:-}"; STREAM_BUFFER="$2"; shift 2 ;;
    --max-rows-per-config) require_arg "$1" "${2:-}"; MAX_ROWS_PER_CONFIG="$2"; shift 2 ;;
    --prep-batch-size) require_arg "$1" "${2:-}"; PREP_BATCH_SIZE="$2"; shift 2 ;;
    --batch-size) require_arg "$1" "${2:-}"; TRAIN_BATCH_SIZE="$2"; shift 2 ;;
    --eval-batch-size) require_arg "$1" "${2:-}"; EVAL_BATCH_SIZE="$2"; shift 2 ;;
    --grad-accum) require_arg "$1" "${2:-}"; GRAD_ACCUM="$2"; shift 2 ;;
    --epochs) require_arg "$1" "${2:-}"; NUM_EPOCHS="$2"; shift 2 ;;
    --lr) require_arg "$1" "${2:-}"; LEARNING_RATE="$2"; shift 2 ;;
    --warmup-steps) require_arg "$1" "${2:-}"; WARMUP_STEPS="$2"; shift 2 ;;
    --eval-steps) require_arg "$1" "${2:-}"; EVAL_STEPS="$2"; shift 2 ;;
    --save-steps) require_arg "$1" "${2:-}"; SAVE_STEPS="$2"; shift 2 ;;
    --eval-max-samples) require_arg "$1" "${2:-}"; EVAL_MAX_SAMPLES="$2"; shift 2 ;;
    --generation-samples) require_arg "$1" "${2:-}"; GENERATION_SAMPLES="$2"; shift 2 ;;
    --data-only) DATA_ONLY=true; shift ;;
    --skip-prep) SKIP_PREP=true; shift ;;
    --skip-smoke) SKIP_SMOKE=true; shift ;;
    --skip-train) SKIP_TRAIN=true; shift ;;
    --skip-eval) SKIP_EVAL=true; shift ;;
    --force-prep) FORCE_PREP=true; shift ;;
    --force-train) FORCE_TRAIN=true; shift ;;
    --no-resume) AUTO_RESUME=false; shift ;;
    --push-to-hub) require_arg "$1" "${2:-}"; PUSH_TO_HUB="$2"; shift 2 ;;
    --pull-from-hub) require_arg "$1" "${2:-}"; PULL_FROM_HUB="$2"; shift 2 ;;
    --pull-ckpt-from-hub) require_arg "$1" "${2:-}"; PULL_CKPT_FROM_HUB="$2"; shift 2 ;;
    --pull-ckpt-name) require_arg "$1" "${2:-}"; PULL_CKPT_NAME="$2"; shift 2 ;;
    --force-pull-ckpt) PULL_CKPT_FORCE=true; shift ;;
    --push-ckpt-to-hub) require_arg "$1" "${2:-}"; PUSH_CKPT_TO_HUB="$2"; shift 2 ;;
    --push-ckpt-on-save) PUSH_CKPT_ON_SAVE=true; shift ;;
    --push-final-to-hub) require_arg "$1" "${2:-}"; PUSH_FINAL_TO_HUB="$2"; shift 2 ;;
    --hub-public) HUB_PUBLIC=true; shift ;;
    --python) require_arg "$1" "${2:-}"; PYTHON_BIN="$2"; shift 2 ;;
    --dry-run) DRY_RUN=true; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1 (use --help for usage)" >&2; exit 2 ;;
  esac
done

# Resolve defaults dependent on parsed options
if [[ -z "$DATASET_CONFIG" ]]; then
  if [[ -f "dataset_config.json" ]]; then
    DATASET_CONFIG="dataset_config.json"
  elif [[ -f "dataset_config.example.json" ]]; then
    DATASET_CONFIG="dataset_config.example.json"
  fi
fi

if [[ -n "$DATASET_CONFIG" && ! -f "$DATASET_CONFIG" ]]; then
  echo "Error: dataset config file not found: $DATASET_CONFIG" >&2
  exit 1
fi

if [[ -n "$PUSH_TO_HUB" && -n "$PULL_FROM_HUB" ]]; then
  echo "Error: --push-to-hub and --pull-from-hub cannot be used together." >&2
  exit 1
fi

if [[ -z "$SAVE_STEPS" ]]; then
  SAVE_STEPS="$EVAL_STEPS"
fi

if [[ -z "$PYTHON_BIN" ]]; then
  if [[ -x "./slm/Scripts/python.exe" ]]; then
    PYTHON_BIN="./slm/Scripts/python.exe"
  elif [[ -x "./.venv/bin/python" ]]; then
    PYTHON_BIN="./.venv/bin/python"
  elif command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN="python3"
  elif command -v python >/dev/null 2>&1; then
    PYTHON_BIN="python"
  else
    echo "Error: no Python interpreter found. Pass --python PATH." >&2
    exit 1
  fi
fi

RUN_TS="$(date +%Y%m%d_%H%M%S)"
if [[ -z "$LOG_DIR" ]]; then
  LOG_DIR="./logs/run_${RUN_TS}"
fi

# Export QWEN_* env vars so every Python module sees identical configuration
export QWEN_MODEL_NAME="$MODEL_NAME"
export QWEN_DATASET_SOURCE="$SOURCE"
export QWEN_INDIC_DATA_DIR="$INDIC_DATA_DIR_ARG"
export QWEN_DATA_DIR="$DATA_DIR"
export QWEN_ENGLISH_OUTPUT_DIR="$ENGLISH_DIR"
export QWEN_ENGLISH_DATASET_CACHE_DIR="$ENGLISH_CACHE_DIR"
export QWEN_OUTPUT_DIR="$CKPT_DIR"
export QWEN_FINAL_DIR="$FINAL_DIR"
export QWEN_EVAL_OUTPUT_DIR="$EVAL_DIR"
export QWEN_EVAL_BASE_MODEL="$MODEL_NAME"
export QWEN_EVAL_TRAINED_MODEL="$FINAL_DIR"
export QWEN_MAX_LENGTH="$MAX_LENGTH"
export QWEN_ENGLISH_REPLAY_RATIO="$ENGLISH_RATIO"
export QWEN_ENGLISH_MAX_SAMPLES="$ENGLISH_MAX_SAMPLES"
export QWEN_INDIC_ALIGN_STREAM_BUFFER="$STREAM_BUFFER"
export QWEN_INDIC_ALIGN_MAX_ROWS_PER_CONFIG="$MAX_ROWS_PER_CONFIG"
export QWEN_DATASET_MAP_BATCH_SIZE="$PREP_BATCH_SIZE"
export QWEN_PER_DEVICE_BATCH_SIZE="$TRAIN_BATCH_SIZE"
export QWEN_PER_DEVICE_EVAL_BATCH_SIZE="$EVAL_BATCH_SIZE"
export QWEN_GRADIENT_ACCUMULATION_STEPS="$GRAD_ACCUM"
export QWEN_NUM_EPOCHS="$NUM_EPOCHS"
export QWEN_LEARNING_RATE="$LEARNING_RATE"
export QWEN_WARMUP_STEPS="$WARMUP_STEPS"
export QWEN_EVAL_STEPS="$EVAL_STEPS"
export QWEN_SAVE_STEPS="$SAVE_STEPS"
export QWEN_EVAL_MAX_SAMPLES="$EVAL_MAX_SAMPLES"
export QWEN_EVAL_GENERATION_SAMPLES="$GENERATION_SAMPLES"
export QWEN_EVAL_COMPARE_BASE="false"
if [[ -n "$DATASET_CONFIG" ]]; then
  export QWEN_DATASET_CONFIG_FILE="$DATASET_CONFIG"
fi
if [[ "$AUTO_RESUME" == true ]]; then
  export QWEN_RESUME_FROM_CHECKPOINT="auto"
else
  export QWEN_RESUME_FROM_CHECKPOINT=""
fi
if [[ "$HUB_PUBLIC" == true ]]; then
  export QWEN_HUB_PRIVATE="false"
else
  export QWEN_HUB_PRIVATE="true"
fi
export QWEN_PULL_CKPT_FROM_HUB=""
if [[ "$PUSH_CKPT_ON_SAVE" == true && -n "$PUSH_CKPT_TO_HUB" ]]; then
  export QWEN_PUSH_CKPT_TO_HUB="$PUSH_CKPT_TO_HUB"
  export QWEN_PUSH_CKPT_ON_SAVE="true"
else
  export QWEN_PUSH_CKPT_TO_HUB=""
  export QWEN_PUSH_CKPT_ON_SAVE="false"
fi
export QWEN_PUSH_FINAL_TO_HUB=""
export PYTHONUNBUFFERED=1

CURRENT_STEP="initialization"
CURRENT_LOG=""
PIPELINE_START="$(date +%s)"

if [[ "$DRY_RUN" == false ]]; then
  mkdir -p "$LOG_DIR"
fi
MASTER_LOG="${LOG_DIR}/pipeline.log"
STATUS_FILE="${LOG_DIR}/pipeline_status.txt"

_emit() {
  if [[ "$DRY_RUN" == true ]]; then
    cat
  else
    tee -a "$MASTER_LOG"
  fi
}

log_msg() {
  local msg="[$(date '+%Y-%m-%d %H:%M:%S')] $*"
  echo "$msg" | _emit
}

record_status() {
  if [[ "$DRY_RUN" == false ]]; then
    printf "%-24s | %-8s | %ss | %s\n" "$1" "$2" "$3" "$4" >> "$STATUS_FILE"
  fi
}

on_error() {
  local exit_code=$?
  local line_no="${1:-?}"
  {
    echo ""
    echo "================================================================="
    echo "PIPELINE FAILED at step '${CURRENT_STEP}' (line ${line_no}, exit=${exit_code})"
    if [[ -n "$CURRENT_LOG" ]]; then
      echo "Step log: ${CURRENT_LOG}"
    fi
    echo "Master log: ${MASTER_LOG}"
    echo "Resume tip: fix the issue and re-run the same command (completed steps/checkpoints auto-resume)."
    echo "================================================================="
  } | _emit
  record_status "$CURRENT_STEP" "FAILED" "-" "exit=${exit_code} log=${CURRENT_LOG}"
  exit "$exit_code"
}
trap 'on_error $LINENO' ERR

run_step() {
  local step_id="$1"
  local log_name="$2"
  shift 2
  CURRENT_STEP="$step_id"
  CURRENT_LOG="${LOG_DIR}/${log_name}"

  log_msg "=== START ${step_id} ==="
  log_msg "Command: $*"

  if [[ "$DRY_RUN" == true ]]; then
    log_msg "[dry-run] Skipped execution of ${step_id}"
    record_status "$step_id" "DRY_RUN" "0" "$*"
    return 0
  fi

  local t0
  t0="$(date +%s)"
  "$@" 2>&1 | tee -a "$CURRENT_LOG" "$MASTER_LOG"
  local t1
  t1="$(date +%s)"
  local elapsed=$((t1 - t0))
  log_msg "=== PASSED ${step_id} (${elapsed}s) ==="
  record_status "$step_id" "PASSED" "$elapsed" "$CURRENT_LOG"
}

# Print configuration header
{
  echo "================================================================="
  echo "QWEN3 INDIC SFT PIPELINE"
  echo "================================================================="
  echo "Python           : $PYTHON_BIN"
  echo "Model            : $MODEL_NAME"
  echo "Dataset source   : $SOURCE"
  echo "Dataset config   : ${DATASET_CONFIG:-<none>}"
  echo "Data dir         : $DATA_DIR"
  echo "English dir      : $ENGLISH_DIR"
  echo "English cache    : $ENGLISH_CACHE_DIR"
  echo "Checkpoints dir  : $CKPT_DIR"
  echo "Final model dir  : $FINAL_DIR"
  echo "Eval output dir  : $EVAL_DIR"
  echo "Log dir          : $LOG_DIR"
  echo "Max length       : $MAX_LENGTH"
  echo "English ratio    : $ENGLISH_RATIO (max_samples=$ENGLISH_MAX_SAMPLES)"
  echo "Train batch/accum: $TRAIN_BATCH_SIZE x $GRAD_ACCUM | epochs=$NUM_EPOCHS | lr=$LEARNING_RATE | warmup=$WARMUP_STEPS"
  echo "Eval/save steps  : $EVAL_STEPS / $SAVE_STEPS | val_cap=$EVAL_MAX_SAMPLES"
  echo "Auto-resume      : $AUTO_RESUME | Data-only: $DATA_ONLY | Dry-run: $DRY_RUN"
  if [[ -n "$PULL_FROM_HUB" ]]; then
    echo "Pull from HF Hub : $PULL_FROM_HUB"
  fi
  if [[ -n "$PUSH_TO_HUB" ]]; then
    echo "Push to HF Hub   : $PUSH_TO_HUB (public=$HUB_PUBLIC)"
  fi
  if [[ -n "$PULL_CKPT_FROM_HUB" ]]; then
    echo "Pull ckpt Hub    : $PULL_CKPT_FROM_HUB (checkpoint=$PULL_CKPT_NAME)"
  fi
  if [[ -n "$PUSH_CKPT_TO_HUB" ]]; then
    echo "Push ckpt Hub    : $PUSH_CKPT_TO_HUB (public=$HUB_PUBLIC)"
  fi
  if [[ -n "$PUSH_FINAL_TO_HUB" ]]; then
    echo "Push final Hub   : $PUSH_FINAL_TO_HUB (public=$HUB_PUBLIC)"
  fi
  echo "================================================================="
} | _emit

if [[ "$DRY_RUN" == false ]]; then
  printf "%-24s | %-8s | %-6s | %s\n" "STEP" "STATUS" "TIME" "DETAILS" > "$STATUS_FILE"
  "$PYTHON_BIN" config.py > "${LOG_DIR}/effective_config.txt" 2>&1 || true
fi

# Step 1: Environment & GPU check
run_step "01_env_deps" "01_env.log" "$PYTHON_BIN" -m environment.dependencies
if [[ "$DATA_ONLY" == false ]]; then
  run_step "01_env_gpu" "01_env.log" "$PYTHON_BIN" -m environment.environment
fi

# Step 2: Dataset preparation (or pull from Hugging Face Hub)
if [[ -n "$PULL_FROM_HUB" ]]; then
  if [[ "$FORCE_PREP" == false && -f "${DATA_DIR}/dataset_dict.json" ]]; then
    log_msg "Skipping 02_pull_dataset (${DATA_DIR}/dataset_dict.json already exists; pass --force-prep to re-download)."
    record_status "02_pull_dataset" "SKIPPED" "0" "already exists"
  else
    PULL_CMD=(
      "$PYTHON_BIN" -m data.hub_sync pull
      --repo-id "$PULL_FROM_HUB"
      --output-dir "$DATA_DIR"
    )
    if [[ "$FORCE_PREP" == true ]]; then
      PULL_CMD+=(--force)
    fi
    run_step "02_pull_dataset" "02_prepare_dataset.log" "${PULL_CMD[@]}"
  fi
elif [[ "$SKIP_PREP" == true ]]; then
  log_msg "Skipping 02_prepare_dataset (--skip-prep)."
  record_status "02_prepare_dataset" "SKIPPED" "0" "--skip-prep"
elif [[ "$FORCE_PREP" == false && -f "${DATA_DIR}/dataset_dict.json" ]]; then
  log_msg "Skipping 02_prepare_dataset (${DATA_DIR}/dataset_dict.json already exists; pass --force-prep to rebuild)."
  record_status "02_prepare_dataset" "SKIPPED" "0" "already exists"
else
  PREP_CMD=(
    "$PYTHON_BIN" -m data.prepare_dataset
    --source "$SOURCE"
    --indic-data-dir "$INDIC_DATA_DIR_ARG"
    --output-dir "$DATA_DIR"
    --model-name "$MODEL_NAME"
    --max-length "$MAX_LENGTH"
    --batch-size "$PREP_BATCH_SIZE"
    --stream-buffer "$STREAM_BUFFER"
    --indic-max-rows-per-config "$MAX_ROWS_PER_CONFIG"
    --english-ratio "$ENGLISH_RATIO"
    --english-max-samples "$ENGLISH_MAX_SAMPLES"
    --english-cache-dir "$ENGLISH_CACHE_DIR"
    --english-output-dir "$ENGLISH_DIR"
  )
  if [[ -n "$DATASET_CONFIG" ]]; then
    PREP_CMD+=(--dataset-config "$DATASET_CONFIG")
  fi
  run_step "02_prepare_dataset" "02_prepare_dataset.log" "${PREP_CMD[@]}"
fi

# Step 3: Dataset validation
run_step "03_validate_dataset" "03_validate_dataset.log" \
  "$PYTHON_BIN" -m data.validate_dataset --data-dir "$DATA_DIR"

# Optional Step 3b: Push validated prepared dataset to Hugging Face Hub
if [[ -n "$PUSH_TO_HUB" ]]; then
  PUSH_CMD=(
    "$PYTHON_BIN" -m data.hub_sync push
    --repo-id "$PUSH_TO_HUB"
    --data-dir "$DATA_DIR"
  )
  if [[ "$HUB_PUBLIC" == true ]]; then
    PUSH_CMD+=(--public)
  fi
  run_step "03b_push_dataset" "03b_push_dataset.log" "${PUSH_CMD[@]}"
fi

if [[ "$DATA_ONLY" == true ]]; then
  TOTAL_ELAPSED=$(($(date +%s) - PIPELINE_START))
  log_msg "Data-only pipeline finished in ${TOTAL_ELAPSED}s. Prepared dataset: ${DATA_DIR}"
  if [[ "$DRY_RUN" == false ]]; then
    cat "$STATUS_FILE" | _emit
  fi
  exit 0
fi

# Step 4: Single-batch GPU smoke test
if [[ "$SKIP_SMOKE" == true ]]; then
  log_msg "Skipping 04_smoke_test (--skip-smoke)."
  record_status "04_smoke_test" "SKIPPED" "0" "--skip-smoke"
else
  run_step "04_smoke_test" "04_smoke_test.log" \
    "$PYTHON_BIN" -m hardware.smoke_test --model-name "$MODEL_NAME" --data-dir "$DATA_DIR"
fi

# Step 5: Fine-tuning (with optional Hub checkpoint pull before training)
if [[ "$SKIP_TRAIN" == true ]]; then
  log_msg "Skipping 05_train (--skip-train)."
  record_status "05_train" "SKIPPED" "0" "--skip-train"
elif [[ "$FORCE_TRAIN" == false && -f "${FINAL_DIR}/model.safetensors" ]]; then
  log_msg "Skipping 05_train (${FINAL_DIR}/model.safetensors already exists; pass --force-train to retrain)."
  record_status "05_train" "SKIPPED" "0" "final model exists"
else
  if [[ -n "$PULL_CKPT_FROM_HUB" ]]; then
    PULL_CKPT_CMD=(
      "$PYTHON_BIN" -m training.hub_sync pull
      --repo-id "$PULL_CKPT_FROM_HUB"
      --output-dir "$CKPT_DIR"
      --checkpoint "$PULL_CKPT_NAME"
    )
    if [[ "$PULL_CKPT_FORCE" == true ]]; then
      PULL_CKPT_CMD+=(--force)
    fi
    run_step "04b_pull_checkpoint" "04b_pull_checkpoint.log" "${PULL_CKPT_CMD[@]}"
  fi
  run_step "05_train" "05_train.log" "$PYTHON_BIN" main.py
fi

# Optional Step 5b/5c: Push latest checkpoint or exported final model to HF Hub
if [[ -n "$PUSH_CKPT_TO_HUB" ]]; then
  PUSH_CKPT_CMD=(
    "$PYTHON_BIN" -m training.hub_sync push
    --repo-id "$PUSH_CKPT_TO_HUB"
    --ckpt-dir "$CKPT_DIR"
    --checkpoint latest
  )
  if [[ "$HUB_PUBLIC" == true ]]; then
    PUSH_CKPT_CMD+=(--public)
  fi
  run_step "05b_push_checkpoint" "05b_push_checkpoint.log" "${PUSH_CKPT_CMD[@]}"
fi

if [[ -n "$PUSH_FINAL_TO_HUB" ]]; then
  PUSH_FINAL_CMD=(
    "$PYTHON_BIN" -m training.hub_sync push
    --repo-id "$PUSH_FINAL_TO_HUB"
    --ckpt-dir "$FINAL_DIR"
    --at-root
  )
  if [[ "$HUB_PUBLIC" == true ]]; then
    PUSH_FINAL_CMD+=(--public)
  fi
  run_step "05c_push_final_model" "05c_push_final_model.log" "${PUSH_FINAL_CMD[@]}"
fi

# Step 6: Base vs. trained model evaluation
if [[ "$SKIP_EVAL" == true ]]; then
  log_msg "Skipping 06_eval (--skip-eval)."
  record_status "06_eval" "SKIPPED" "0" "--skip-eval"
else
  EVAL_CMD=(
    "$PYTHON_BIN" -m evaluation.compare
    --base-model "$MODEL_NAME"
    --trained-model "$FINAL_DIR"
    --data-dir "$DATA_DIR"
    --output-dir "$EVAL_DIR"
    --batch-size "$EVAL_BATCH_SIZE"
    --max-length "$MAX_LENGTH"
    --generation-samples "$GENERATION_SAMPLES"
  )
  if [[ -f "${EVAL_DIR}/base_results.json" ]]; then
    EVAL_CMD+=(--base-results "${EVAL_DIR}/base_results.json")
  fi
  run_step "06_eval" "06_eval.log" "${EVAL_CMD[@]}"
fi

TOTAL_ELAPSED=$(($(date +%s) - PIPELINE_START))
{
  echo ""
  echo "================================================================="
  echo "PIPELINE COMPLETED in ${TOTAL_ELAPSED}s"
  echo "Dataset     : ${DATA_DIR}"
  echo "Final model : ${FINAL_DIR}"
  echo "Eval report : ${EVAL_DIR}/comparison_report.md"
  echo "Logs        : ${LOG_DIR}"
  echo "================================================================="
  if [[ "$DRY_RUN" == false ]]; then
    cat "$STATUS_FILE"
  fi
} | _emit
