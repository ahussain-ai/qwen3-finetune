# Indic & English Replay Fine-Tuning Framework — User Guide & Documentation

Welcome! This guide explains how the fine-tuning framework works in plain language, how the modules fit together, and how to run it across common real-world workflows (Colab, single H100/H200, Modal cloud GPUs, and Hugging Face Hub resume/sync).

---

## 1. What This Framework Does (In Plain English)

When you fine-tune an LLM (default: `Qwen/Qwen3-1.7B`) only on regional/Indic instruction data, it often loses general English instruction-following and reasoning ability (*catastrophic forgetting*). This framework solves that with a 6-stage automated pipeline:

1. **Checks environment & GPU** (`environment/`) — verifies package versions and CUDA hardware.
2. **Builds or pulls a clean dataset** (`data/`) — streams only the Indic languages & categories you want, mixes in curated English replay data (default: **25% of supervised assistant tokens** from `declare-lab/flan-mini`), and keeps `validation` and `test` 100% Indic-only while creating a separate `test_english` retention split.
3. **Validates the dataset** (`data/validate_dataset.py`) — ensures every split has valid non-empty assistant turns and checks tokenizer chat-template markers.
4. **Runs a 1-batch GPU smoke test** (`hardware/smoke_test.py`) — proves forward + backward gradients work with `assistant_only_loss=True` before you spend hours training.
5. **Fine-tunes with replay interleaving & Hub checkpointing** (`training/`) — trains using TRL `SFTTrainer`, keeps Indic/English balanced in every window (`InterleavedReplaySampler`), saves checkpoints, auto-resumes if interrupted, and optionally syncs checkpoints/models with Hugging Face Hub.
6. **Evaluates trained vs. base model** (`evaluation/`) — measures assistant-only loss, perplexity, token accuracy, `ROUGE-L`, and `chrF4` (`char_4gram_f1` for Indic scripts), broken down by language and category.

---

## 2. Architecture Overview

```mermaid
flowchart TD
    A["Raw Sources\nIndicAlign / indic-sft-mini + flan-mini"] --> B["Step 2: data.prepare_dataset\nFilter, 90/5/5 Split, Replay Calibration"]
    B --> C["Saved Arrow DatasetDict (DATA_DIR)\ntrain | validation | test | test_english"]
    B -- "--push-to-hub" --> HF_D["Hugging Face Dataset Repo"]
    HF_D -- "--pull-from-hub" --> C

    C --> D["Step 3: data.validate_dataset"]
    D --> E["Step 4: hardware.smoke_test"]
    HF_C["Hugging Face Checkpoint Repo"] -- "--pull-ckpt-from-hub\n(04b_pull_checkpoint)" --> CKPT["Local Checkpoints (CKPT_DIR)\ncheckpoint-<step>/"]
    E --> CKPT
    CKPT --> F["Step 5: main.py / training.engine\nReplayRatioSFTTrainer + Auto-Resume"]
    F -- "--push-ckpt-on-save / --push-ckpt-to-hub" --> HF_C
    F --> FINAL["Exported Model (FINAL_DIR)"]
    FINAL -- "--push-final-to-hub" --> HF_M["Hugging Face Model Repo"]
    FINAL --> G["Step 6: evaluation.compare\nBase vs Trained Report + Samples"]
```

### Module Map

| Directory / File | Plain-English Role |
| :--- | :--- |
| [run_pipeline.sh](file:///d:/qwen3_finetuning/run_pipeline.sh) | One-command orchestrator for all steps with timestamps, per-step logs in `logs/`, `--dry-run`, skip flags, and auto-resume. |
| [config.py](file:///d:/qwen3_finetuning/config.py) | Central defaults for paths, dataset filtering, training, Hub sync, and eval. Every option can be overridden via `QWEN_*` env vars. |
| [dataset_config.example.json](file:///d:/qwen3_finetuning/dataset_config.example.json) | Template JSON for selecting languages and per-language/per-category sample quotas. |
| [data/indic_align.py](file:///d:/qwen3_finetuning/data/indic_align.py) | Low-disk streaming Parquet loader for `ai4bharat/indic-align` (reads only requested language columns instead of downloading 28 GB). |
| [data/english_replay.py](file:///d:/qwen3_finetuning/data/english_replay.py) | Curates `declare-lab/flan-mini` (removes code, non-English, echoes, duplicates, and over-length rows). |
| [data/selection.py](file:///d:/qwen3_finetuning/data/selection.py) | Language filtering and water-filling / percentage / weighted category sampling. |
| [data/prepare_dataset.py](file:///d:/qwen3_finetuning/data/prepare_dataset.py) | Runs 90/5/5 splitting, Qwen3 length measurement, supervised-token English mixing, and writes `DATA_DIR` + `dataset_summary.json`. |
| [data/validate_dataset.py](file:///d:/qwen3_finetuning/data/validate_dataset.py) | Validates splits, strips non-`messages` metadata for TRL, and patches Qwen3 `{% generation %}` chat template markers (`ensure_assistant_chat_template()`). |
| [data/hub_sync.py](file:///d:/qwen3_finetuning/data/hub_sync.py) | Pushes and pulls prepared `DatasetDict` splits to/from Hugging Face Hub. |
| [hardware/smoke_test.py](file:///d:/qwen3_finetuning/hardware/smoke_test.py) | Single-batch forward/backward GPU check before launching a long run. |
| [training/engine.py](file:///d:/qwen3_finetuning/training/engine.py) | Core training loop (`ReplayRatioSFTTrainer`, early stopping, auto-resume, `max_steps` / `warmup_steps`, Hub sync hooks, test eval, `FINAL_DIR` export). |
| [training/replay_sampler.py](file:///d:/qwen3_finetuning/training/replay_sampler.py) | `InterleavedReplaySampler` using Bresenham error accumulation so partial epochs still keep the exact English/Indic ratio. |
| [training/hub_sync.py](file:///d:/qwen3_finetuning/training/hub_sync.py) | Pushes and pulls `checkpoint-<step>` folders (for auto-resume) and `FINAL_DIR` models to/from Hugging Face Hub, plus `HubCheckpointSyncCallback`. |
| [evaluation/compare.py](file:///d:/qwen3_finetuning/evaluation/compare.py) | Compares Base vs. Trained model and writes `comparison_report.md`, JSON summaries, and `side_by_side_samples.jsonl`. |
| [modal_train.py](file:///d:/qwen3_finetuning/modal_train.py) | Cloud serverless GPU runner for Modal using a persistent `/vol` Volume and HF secret. |

---

## 3. Core Concepts (Made Simple)

### A. Untokenized Arrow Storage on Disk
During dataset prep ([data/prepare_dataset.py](file:///d:/qwen3_finetuning/data/prepare_dataset.py)), conversations are **not** stored as model-specific `input_ids`. Instead, the dataset stores standard conversational `messages` (`[{"role": "user", ...}, {"role": "assistant", ...}]`) alongside metadata (`language`, `category`, `domain`, `total_tokens`, `supervised_tokens`).
- Why this helps: You can inspect samples easily, compute per-language evaluation metrics, and switch between compatible Qwen3 sizes (e.g., `Qwen/Qwen3-0.6B` and `Qwen/Qwen3-1.7B`) using the same prepared dataset.
- During training, `ensure_conversational_dataset()` passes **only** the `messages` column to TRL `SFTTrainer`, which handles tokenization and `-100` assistant-only masking dynamically.

### B. Supervised-Token Replay Mixing (Why 25% ≠ 25% Rows)
English answers in `flan-mini` are usually shorter than long Indic responses. Mixing 25% by *row count* would give English far less than 25% of the gradient updates. Instead, `select_english_by_supervised_tokens()` picks enough English rows to match:

$$T_{\text{en}}^{\text{target}} = T_{\text{indic}} \cdot \frac{r}{1 - r}$$

where $r = \text{ENGLISH\_REPLAY\_RATIO}$ (`0.25` by default). During training, `InterleavedReplaySampler` weaves Indic and English samples evenly across every epoch so even a short `--max-steps 500` run sees a steady mix.

### C. Strict Split Isolation
- **`train`**: Merged & shuffled `Indic + English`.
- **`validation`**: **100% Indic-only** (used for early stopping & best checkpoint selection).
- **`test`**: **100% Indic-only** (measures Indic performance).
- **`test_english`**: **100% English-only** (measures English retention / forgetting).

---

## 4. Dataset Selection Examples (`dataset_config.json`)

Selection precedence is **CLI flags > JSON config file (`--dataset-config`) > `config.py` / `QWEN_*` defaults**.

### Example 1: Equal Budget per Language (Default Style)
Give each of the 8 default Indic languages (excluding `pa` and `or`) `4,000` samples, spread evenly across categories (`water-filling` redistributes leftover quota if one category is smaller than its share):

```json
{
  "languages": ["bn", "gu", "hi", "kn", "ml", "mr", "ta", "te"],
  "language_column": "language",
  "category_column": "source",
  "samples_per_language_per_category": 4000
}
```
*(Note: For `ai4bharat/indic-align`, the raw category column is `source`; in `indicalign_sft_80k.jsonl`, check `category` vs `source`—the loader maps subset names automatically during IndicAlign streaming.)*

### Example 2: Percentage per Language
Take `25%` of available examples per language (distributed evenly across categories), only for Hindi, Bengali, and Tamil:

```json
{
  "languages": ["hi", "bn", "ta"],
  "language_column": "language",
  "category_column": "category",
  "samples_per_language_per_category": "25%"
}
```

### Example 3: Weighted Categories or Direct Per-Category Caps
Give Hindi `10,000` total with custom weights, while capping every other requested language at `500` per category:

```json
{
  "languages": ["hi", "bn", "ta"],
  "language_column": "language",
  "category_column": "category",
  "samples_per_language_per_category": {
    "hi": {"total": 10000, "Dolly_T": "50%", "WikiHow": "30%", "OpenAssistant_T": "20%"},
    "*": {"*": 500}
  }
}
```

### Example 4: Stream Full `ai4bharat/indic-align` Without Downloading 28 GB
`data/indic_align.py` projects only the requested Flores-200 columns from Parquet row groups and stops streaming each subset as soon as your buffered quota is met:

```bash
python -m data.prepare_dataset \
  --source ai4bharat/indic-align \
  --indic-data-dir "" \
  --dataset-config dataset_config.example.json \
  --max-length 2048 \
  --stream-buffer 2.5 \
  --indic-max-rows-per-config 50000 \
  --english-ratio 0.25 \
  --english-max-samples 35000 \
  --english-load-all-shards
```

---

## 5. Step-by-Step Use Cases

### Use Case 1: Quick Sanity Test on Colab / Small GPU (`Qwen3-0.6B`, 500 Steps)
Great for verifying everything end-to-end quickly on a T4/L4 GPU:

```bash
# 1) Preview exact commands first without executing anything
bash run_pipeline.sh --dataset-config dataset_config.example.json --dry-run

# 2) Run 500 optimizer steps with Qwen/Qwen3-0.6B, short 512 context, full val split
QWEN_MAX_STEPS=500 \
bash run_pipeline.sh \
  --model Qwen/Qwen3-0.6B \
  --dataset-config dataset_config.example.json \
  --max-length 512 \
  --batch-size 1 \
  --eval-batch-size 1 \
  --grad-accum 2 \
  --eval-steps 100 \
  --save-steps 200 \
  --eval-max-samples 0
```
*(Notice `--save-steps 200` is an exact multiple of `--eval-steps 100`, which `LOAD_BEST_MODEL_AT_END=true` requires.)*

---

### Use Case 2: Two-Machine Cost Saver (Prep on Free CPU -> Train on H100/H200)
Avoid paying for an H100/H200 while downloading, filtering, and deduplicating datasets:

**Step A — On CPU / Colab:**
```bash
export HF_TOKEN=hf_your_write_token

bash run_pipeline.sh \
  --dataset-config dataset_config.example.json \
  --max-length 8192 \
  --data-only \
  --push-to-hub username/indic-qwen3-sft
```

**Step B — On your H100 / H200 VM:**
```bash
export HF_TOKEN=hf_your_read_or_write_token

bash run_pipeline.sh \
  --pull-from-hub username/indic-qwen3-sft \
  --model Qwen/Qwen3-1.7B \
  --data-dir /workspace/data \
  --ckpt-dir /workspace/checkpoints \
  --final-dir /workspace/final \
  --eval-dir /workspace/eval \
  --max-length 8192 \
  --batch-size 4 \
  --eval-batch-size 4 \
  --grad-accum 4 \
  --epochs 1 \
  --warmup-steps 100 \
  --eval-steps 1000 \
  --save-steps 1000 \
  --push-final-to-hub username/qwen3-1.7b-indic-final
```

---

### Use Case 3: Preemptible / Long Runs with HF Checkpoint Sync & Auto-Resume
If your VM can be preempted or you are switching GPUs mid-training, back up every saved checkpoint to Hugging Face Hub and resume from it later:

**Run 1 — Train and auto-upload checkpoints on every save:**
```bash
export HF_TOKEN=hf_your_write_token

bash run_pipeline.sh \
  --pull-from-hub username/indic-qwen3-sft \
  --model Qwen/Qwen3-1.7B \
  --ckpt-dir /workspace/checkpoints \
  --final-dir /workspace/final \
  --eval-steps 1000 \
  --save-steps 1000 \
  --push-ckpt-to-hub username/qwen3-1.7b-indic-ckpts \
  --push-ckpt-on-save
```

**Run 2 (on a brand-new machine) — Pull the latest checkpoint and continue seamlessly:**
```bash
export HF_TOKEN=hf_your_write_token

bash run_pipeline.sh \
  --pull-from-hub username/indic-qwen3-sft \
  --pull-ckpt-from-hub username/qwen3-1.7b-indic-ckpts \
  --pull-ckpt-name latest \
  --model Qwen/Qwen3-1.7B \
  --ckpt-dir /workspace/checkpoints \
  --final-dir /workspace/final \
  --eval-steps 1000 \
  --save-steps 1000 \
  --push-ckpt-to-hub username/qwen3-1.7b-indic-ckpts \
  --push-ckpt-on-save \
  --push-final-to-hub username/qwen3-1.7b-indic-final
```
You can also pull/push checkpoints standalone anytime:
```bash
# Pull a specific step instead of latest
python -m training.hub_sync pull --repo-id username/qwen3-1.7b-indic-ckpts --output-dir /workspace/checkpoints --checkpoint 2000

# Push all local checkpoints at once
python -m training.hub_sync push --repo-id username/qwen3-1.7b-indic-ckpts --ckpt-dir /workspace/checkpoints --checkpoint all
```

---

### Use Case 4: Custom Training Controls (`MAX_STEPS`, Early Stopping, Validation Cap)
Use environment overrides or `run_pipeline.sh` flags to tune training behavior without modifying Python files:

- **Step budget instead of full epochs**: Set `QWEN_MAX_STEPS=5000` (overrides `NUM_EPOCHS` when `> 0`).
- **Linear warmup**: Pass `--warmup-steps 100` (or `QWEN_WARMUP_STEPS=200`).
- **Validation speed vs. precision**: Set `--eval-max-samples 500` for fast mid-training checks on a fixed stratified subset, or `--eval-max-samples 0` to score the entire `validation` split.
- **Early stopping patience**: Set `QWEN_EARLY_STOPPING_PATIENCE=5` (stops after 5 consecutive non-improving `eval_loss` checks; `0` disables early stopping).

Example:
```bash
QWEN_MAX_STEPS=10000 QWEN_EARLY_STOPPING_PATIENCE=5 \
bash run_pipeline.sh --skip-prep --eval-steps 1000 --save-steps 1000
```

---

### Use Case 5: Standalone Base-vs-Trained Evaluation (Fast Iteration)
Compare any trained model or intermediate checkpoint against its base model on both `test` (Indic) and `test_english` (English retention):

```bash
python -m evaluation.compare \
  --base-model Qwen/Qwen3-1.7B \
  --trained-model ./outputs/qwen3-1.7b-indic-final \
  --data-dir ./data/indic_sft_with_english_replay \
  --output-dir ./outputs/eval_comparison \
  --generation-samples 50
```

**Tip — Skip re-running the base model on future checkpoints:**
```bash
# Reuses cached base_results.json from your first evaluation run
python -m evaluation.compare \
  --trained-model ./outputs/qwen3-1.7b-indic/checkpoint-2000 \
  --base-results ./outputs/eval_comparison/base_results.json \
  --output-dir ./outputs/eval_ckpt_2000

# Or evaluate only the trained model without base comparison
python -m evaluation.compare \
  --trained-model ./outputs/qwen3-1.7b-indic-final \
  --trained-only \
  --output-dir ./outputs/eval_trained_only
```

Generated outputs in `--output-dir`:
- `comparison_report.md` — human-readable tables (overall, by language, by category, deltas).
- `comparison_summary.json` — machine-readable deltas.
- `base_results.json` & `trained_results.json` — full per-split metrics (`loss`, `perplexity`, `token_accuracy`, `rouge_l_f1`, `char_4gram_f1`, `token_f1`, `exact_match`, `distinct_3gram`, `length_ratio`).
- `side_by_side_samples.jsonl` — prompt, reference, base prediction, and trained prediction per evaluated sample.

---

### Use Case 6: Serverless Cloud GPU Execution with Modal (`modal_train.py`)
[modal_train.py](file:///d:/qwen3_finetuning/modal_train.py) wraps the pipeline for Modal using:
- A persistent `modal.Volume` (`"qwen3-indic-storage"`) mounted at `/vol` for datasets, checkpoints, final models, and evaluation outputs.
- A Modal secret (`modal.Secret.from_name("hf-token")`) for private Hugging Face access.
- Built-in `volume.commit()` inside `finally:` so saved progress persists even if a run stops early.

Run via:
```bash
modal run modal_train.py
```

---

## 6. Troubleshooting & Common Pitfalls

| Issue | Why It Happens & How to Fix It |
| :--- | :--- |
| `ValueError: When LOAD_BEST_MODEL_AT_END=True, SAVE_STEPS must be a multiple of EVAL_STEPS` | Checkpointing must align with validation when `load_best_model_at_end=True`. Make `--save-steps` equal to or a multiple of `--eval-steps` (e.g., `eval=100, save=200`), or set `QWEN_LOAD_BEST_MODEL_AT_END=false`. |
| `run_pipeline.sh` skips `05_train` even though you pulled a checkpoint | `run_pipeline.sh` skips training whenever `${FINAL_DIR}/model.safetensors` already exists. Pass `--force-train` or use a fresh `--final-dir`. |
| `assistant_only_loss=True` complains about missing `{% generation %}` markers | Older TRL releases or raw tokenizer templates lack `{% generation %}`. `ensure_assistant_chat_template()` in [data/validate_dataset.py](file:///d:/qwen3_finetuning/data/validate_dataset.py) patches Qwen3 templates automatically during smoke test and training. |
| Want a completely fresh training run instead of resuming | `run_pipeline.sh` enables auto-resume (`QWEN_RESUME_FROM_CHECKPOINT=auto`) by default. Pass `--no-resume` (or point `--ckpt-dir` to a new empty folder) to start from step 0. |
| `indic-align` streaming reads too few or too many rows | Increase `--stream-buffer` (e.g., `2.5` or `3.5`) when `--max-length` is small (lots of long rows get dropped), or raise `--max-rows-per-config` (set `0` for unlimited scan). |
| Evaluating or resuming a manually downloaded HF checkpoint | `get_last_checkpoint(OUTPUT_DIR)` looks for `<ckpt-dir>/checkpoint-<step>/` folders. Using `python -m training.hub_sync pull` or `--pull-ckpt-from-hub` automatically places checkpoints into that exact layout. |

---

## 7. Quick Command Cheat Sheet

```bash
# Inspect active configuration (with any QWEN_* env overrides)
python config.py

# Run all unit tests
python -m unittest discover -s tests -v

# Prepare dataset + push to HF Hub
bash run_pipeline.sh --dataset-config dataset_config.example.json --data-only --push-to-hub user/dataset

# Pull dataset + pull checkpoint + train + push checkpoints & final model + evaluate
bash run_pipeline.sh \
  --pull-from-hub user/dataset \
  --pull-ckpt-from-hub user/ckpts \
  --push-ckpt-to-hub user/ckpts \
  --push-ckpt-on-save \
  --push-final-to-hub user/final

# Evaluate trained model vs cached base results
python -m evaluation.compare --trained-model ./outputs/qwen3-1.7b-indic-final --base-results ./outputs/eval_comparison/base_results.json
```
