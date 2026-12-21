# Qwen3-1.7B Assistant-Only Fine-Tuning

Single-GPU supervised fine-tuning (SFT) pipeline for Qwen3 models (default: `Qwen/Qwen3-1.7B`) on Indic instruction data using TRL `SFTTrainer` (`assistant_only_loss=True`), with 25% supervised-token English replay mixing to mitigate catastrophic forgetting, early stopping, checkpoint resume, Hugging Face Hub sync, and standalone base-vs-trained evaluation.

> **New to the framework?** Read [PROJECT_DOCUMENTATION.md](PROJECT_DOCUMENTATION.md) for an easy-to-follow walkthrough, dataset config examples, and step-by-step use cases.

## End-to-End Pipeline Quickstart (Dataset -> Training -> Evaluation)

### One-Command Automated Pipeline (`run_pipeline.sh`)

Run the entire workflow (env check → dataset prep → validation → GPU smoke test → training → base-vs-trained evaluation) with per-step logging (`logs/run_<TIMESTAMP>/`) and automatic checkpoint/step recovery:

```bash
# Full end-to-end run with custom dataset JSON and storage directories
bash run_pipeline.sh \
  --dataset-config dataset_config.example.json \
  --data-dir ./data/indic_sft_with_english_replay \
  --ckpt-dir ./outputs/qwen3-1.7b-indic \
  --final-dir ./outputs/qwen3-1.7b-indic-final \
  --eval-dir ./outputs/eval_comparison

# Preview commands without running (--dry-run) or prep dataset only (--data-only)
bash run_pipeline.sh --dataset-config dataset_config.example.json --dry-run
bash run_pipeline.sh --dataset-config dataset_config.example.json --data-only

# Two-machine workflow: prepare on CPU/Colab + push to HF Hub, then pull + train on H100
export HF_TOKEN=hf_xxx
bash run_pipeline.sh --dataset-config dataset_config.example.json --data-only --push-to-hub username/indic-qwen3-sft
bash run_pipeline.sh --pull-from-hub username/indic-qwen3-sft --ckpt-dir /workspace/ckpt --final-dir /workspace/final --eval-dir /workspace/eval

# Checkpoint Hub sync: push checkpoints / final model to HF Hub, or resume from a remote checkpoint
bash run_pipeline.sh \
  --pull-from-hub username/indic-qwen3-sft \
  --pull-ckpt-from-hub username/qwen3-indic-ckpts \
  --push-ckpt-to-hub username/qwen3-indic-ckpts \
  --push-final-to-hub username/qwen3-indic-final
```

Or run each stage manually:

### Step 1 — Environment setup
```bash
git clone https://github.com/ahussain-ai/qwen3-finetune.git
cd qwen3-finetune

# On Colab/H100 images where PyTorch+CUDA is already installed:
pip install -q "transformers==5.27.1" "datasets==5.2.0" "accelerate==1.16.0" "trl==1.20.0" "pyarrow>=24" numpy pandas tqdm huggingface_hub
python -m environment.dependencies
python -m environment.environment
```

### Step 2 — Prepare & validate dataset (Indic + 25% English replay)
```bash
# Option A: Default (indic-sft-mini, 8 Indic languages excluding pa/or, 25% flan-mini replay)
python -m data.prepare_dataset

# Option B: Full ai4bharat/indic-align (streams only needed languages/shards, no 28 GB download)
python -m data.prepare_dataset \
  --source ai4bharat/indic-align \
  --indic-data-dir "" \
  --dataset-config dataset_config.example.json \
  --max-length 2048 \
  --english-ratio 0.25 \
  --english-max-samples 35000 \
  --english-load-all-shards

# Validate splits (train, validation, test, test_english)
python -m data.validate_dataset
```

### Step 3 — Pre-flight GPU smoke test
```bash
python -m hardware.smoke_test --model-name Qwen/Qwen3-1.7B --data-dir ./data/indic_sft_with_english_replay
```

### Step 4 — Train on single GPU (H100 / 24GB+)
```bash
# Default training run
python main.py

# Recommended H100 overrides (BF16 auto-enabled; adjust QWEN_MAX_LENGTH if you changed --max-length above)
QWEN_PER_DEVICE_BATCH_SIZE=8 \
QWEN_GRADIENT_ACCUMULATION_STEPS=2 \
QWEN_GRADIENT_CHECKPOINTING=false \
QWEN_EVAL_STEPS=200 \
QWEN_SAVE_STEPS=200 \
python main.py
```

*(To store data/checkpoints on Google Drive or a custom volume, set `QWEN_DATA_DIR`, `QWEN_OUTPUT_DIR`, `QWEN_FINAL_DIR`, and `QWEN_EVAL_OUTPUT_DIR` before running.)*

### Step 5 — Evaluate trained model & compare with base model
```bash
python -m evaluation.compare \
  --base-model Qwen/Qwen3-1.7B \
  --trained-model ./outputs/qwen3-1.7b-indic-final \
  --data-dir ./data/indic_sft_with_english_replay \
  --output-dir ./outputs/eval_comparison
```
This writes `comparison_report.md` (overall, per-language, and per-category tables), `comparison_summary.json`, `base_results.json`, `trained_results.json`, and `side_by_side_samples.jsonl`. Reuse `--base-results ./outputs/eval_comparison/base_results.json` to skip re-evaluating the base model on future checkpoints, or set `QWEN_EVAL_COMPARE_BASE=true` to run this automatically at the end of `main.py`.

---

## Project layout

```text
qwen3_finetuning/
├── __init__.py
├── .gitattributes
├── .gitignore
├── config.py
├── dataset_config.example.json
├── main.py
├── modal_train.py
├── PROJECT_DOCUMENTATION.md
├── README.md
├── requirements.txt
├── run_pipeline.sh
├── data/
│   ├── __init__.py
│   ├── english_replay.py
│   ├── hub_sync.py
│   ├── indic_align.py
│   ├── prepare_dataset.py
│   ├── selection.py
│   └── validate_dataset.py
├── environment/
│   ├── __init__.py
│   ├── dependencies.py
│   └── environment.py
├── evaluation/
│   ├── __init__.py
│   ├── compare.py
│   ├── evaluator.py
│   └── metrics.py
├── hardware/
│   ├── __init__.py
│   └── smoke_test.py
├── tests/
│   ├── __init__.py
│   ├── test_checkpoint_hub_sync.py
│   ├── test_english_replay.py
│   ├── test_evaluation_and_dataset_config.py
│   ├── test_hub_sync.py
│   └── test_indic_align.py
├── training/
│   ├── __init__.py
│   ├── engine.py
│   ├── hub_sync.py
│   └── replay_sampler.py
└── notebooks/
    ├── qwen3-0-6b-sft-v2.ipynb
    └── qwen3-0-6b-sft-v2v2.ipynb
```

## Detailed file reference

### Root files

- **`config.py`**: Central configuration module. Defines all default paths, dataset selection & replay options, model hyperparameters, precision, validation sampling, checkpointing, early stopping, and standalone evaluation parameters. Every setting can be overridden via `QWEN_*` environment variables (boolean flags are parsed with `_env_bool`, accepting `1`, `true`, `yes`, `on`). Running `python config.py` prints all active configuration values.
- **`dataset_config.example.json`**: Example JSON dataset selection config defining `languages`, `language_column`, `category_column`, and `samples_per_language_per_category`. Pass via `--dataset-config` or `QWEN_DATASET_CONFIG_FILE`.
- **`main.py`**: Top-level entry point for training. Invokes `training.engine.run_training()`.
- **`modal_train.py`**: Optional Modal cloud GPU runner (`app = "qwen3-indic-training"`) that clones the repo, mounts a persistent `modal.Volume` (`/vol`), and runs `run_pipeline.sh`.
- **`PROJECT_DOCUMENTATION.md`**: Extended project architecture and design documentation.
- **`requirements.txt`**: Pinned Python dependency list (`torch==2.14.1+cu130` with the PyTorch CUDA 13.0 index, `transformers==5.27.1`, `datasets==5.2.0`, `accelerate==1.16.0`, `trl==1.20.0`, `pyarrow>=24`, `numpy>=1.26,<3`, `pandas>=2.1.1,<4`, `tqdm`).
- **`__init__.py`**: Marks the repository root as a Python package.
- **`.gitignore`**: Excludes caches, virtual environments, checkpoints, logs (`logs/`), and generated output artifacts from Git.
- **`.gitattributes`**: Enforces LF line endings on `*.sh` scripts (`run_pipeline.sh`).
- **`run_pipeline.sh`**: Single-command Bash orchestrator (`env check -> dataset prep/HF pull -> validate -> optional HF dataset push -> smoke test -> optional HF checkpoint pull -> train -> optional HF checkpoint/final push -> base-vs-trained evaluation`) with per-step logs under `logs/run_<TIMESTAMP>/` and automatic skip/resume. Supports `--warmup-steps`, `--pull-from-hub`, `--push-to-hub`, `--pull-ckpt-from-hub`, `--pull-ckpt-name`, `--force-pull-ckpt`, `--push-ckpt-to-hub`, `--push-ckpt-on-save`, `--push-final-to-hub`, and `--hub-public`.

### `environment/`

- **`environment/dependencies.py`**: Verifies that all required runtime packages (`torch`, `transformers`, `datasets`, `accelerate`, `trl`, `pyarrow`, `numpy`, `pandas`, `tqdm`) can be imported and prints their installed versions via `check_modules()`. Exits with a non-zero status if any required package is missing.
- **`environment/environment.py`**: Reports Python version, OS platform, PyTorch version, CUDA availability/runtime version, visible GPU count, and each GPU's name, VRAM (GiB), and compute capability.

### `data/`

- **`data/english_replay.py`**: Loads, inspects, normalizes, filters, deduplicates, Qwen3-formats, and samples the English replay dataset (default `declare-lab/flan-mini`, with automatic parquet shard fallback when dataset-card YAML metadata fails `datasets` validation). Logs sample counts before/after schema validation, English-only filtering, code-heavy exclusion, suitability filtering, intra/cross-dataset deduplication, and `MAX_LENGTH` + assistant-mask filtering, then saves the curated English replay pool separately to `ENGLISH_OUTPUT_DIR`.
- **`data/hub_sync.py`**: Pushes a validated prepared `DatasetDict` (plus `dataset_summary.json`) from `DATA_DIR` to Hugging Face Hub (`python -m data.hub_sync push --repo-id ...`) and pulls it back into local `load_from_disk` Arrow format (`python -m data.hub_sync pull --repo-id ...`) so dataset preparation can run on a cheap CPU node while the H100 pulls and trains directly.
- **`data/indic_align.py`**: Low-disk streaming loader (`load_indic_align_dataset()`) for the full multi-config `ai4bharat/indic-align` repository. Uses `HfFileSystem` + `pyarrow.parquet.ParquetFile` row-group column projection to stream only the requested Flores-200 native language columns (e.g. `ben_Beng`, `hin_Deva`), dynamically drops finished language columns between row groups, applies a fast coarse-character + batch token-length filter (`MAX_LENGTH`), adjusts per-config caps from prior shortfalls, and enforces an optional `INDIC_ALIGN_MAX_ROWS_PER_CONFIG` scan guard (`50,000` rows by default when capped)—avoiding downloading the 28 GB repo to disk. Converts wide `[[user, assistant], ...]` pairs and `IndoWordNet`/`Anudesh` `interactions` into standard `messages`.
- **`data/prepare_dataset.py`**: End-to-end dataset builder that writes the merged `DatasetDict` and `dataset_summary.json` to `DATA_DIR`:
  1. **Indic loading & language/category selection**: Reloads `INDIC_DATA_DIR` if present (filtering/capping splits when selection rules are active) or loads `DATASET_SOURCE` (`indicalign_sft_80k.jsonl`), filters to `INDIC_LANGUAGES` (default: 8 IndicAlign languages excluding `pa` and `or`), and applies `SAMPLES_PER_LANGUAGE_PER_CATEGORY` before splitting.
  2. **Per-language stratified 90/5/5 split & length filtering**: Splits each language 90/5/5 into `train`/`validation`/`test` (`_split_90_5_5()`), normalizes schemas to `messages`, computes Qwen3 token lengths and assistant-only supervised token counts, drops empty-assistant or `> MAX_LENGTH` (`512`) rows, and preserves `language` and `category` metadata.
  3. **English replay curation & deduplication**: When `ENGLISH_DATASET_SOURCE` is set and `ENGLISH_REPLAY_RATIO > 0`, collects canonical SHA-256 fingerprints across all Indic splits and calls `prepare_english_replay_dataset()` (`ENGLISH_OUTPUT_DIR`) to curate up to `ENGLISH_MAX_SAMPLES` (`10,000`) `train` examples plus a disjoint `500`-row `test_english` holdout.
  4. **Supervised-token ratio calibration & isolated merge**: Selects an English `train` prefix matching $T_{\text{en}}^{\text{target}} = T_{\text{indic}} \cdot \frac{r}{1 - r}$ (`r = 0.25` default), merges and shuffles **only `train`** (tagging `domain="indic"`/`"english"`), keeps `validation` and `test` 100% Indic-only, and attaches `test_english` separately.
  5. **Clean disk write**: Removes stale split folders and `dataset_dict.json` before saving the new `DatasetDict` and `dataset_summary.json`.
- **`data/selection.py`**: Configurable language filtering (defaulting to the 8 IndicAlign languages excluding `pa` and `or`) and deterministic per-`(language, category)` sample allocation supporting language totals with even water-filling across categories, percentage targets (`"50%"` / `0.5`), and explicit per-category caps (`load_dataset_selection_config()`, `filter_and_sample_by_language_and_category()`, `allocate_language_category_quotas()`).
- **`data/validate_dataset.py`**: Provides shared conversational dataset, Qwen3 assistant-only masking (`build_assistant_only_labels()`, `compute_batch_token_stats()`), chat-template patching (`ensure_assistant_chat_template()`), and tokenizer utilities alongside a CLI validator (`python -m data.validate_dataset`):
  - `count_non_empty_assistant_turns()` / `has_non_empty_assistant()`: Validates conversation turn structure and non-empty assistant content.
  - `ensure_conversational_dataset()`: Ensures only the `messages` column is passed to `SFTTrainer` (stripping metadata or legacy pre-tokenized columns).
  - `ensure_assistant_chat_template()`: Ensures `tokenizer.chat_template` contains `{% generation %}` markers required by TRL `assistant_only_loss=True`, using TRL's `get_training_chat_template()` or `_QWEN3_TRAINING_CHAT_TEMPLATE` fallback and verifying `assistant_masks`.
  - `load_tokenizer()`: Loads `AutoTokenizer`, sets `pad_token = eos_token` if missing, and verifies `pad_token_id` matches `PAD_TOKEN_ID`.
  - `validate_dataset()`: Checks all splits in `DATA_DIR` are non-empty, contain `messages`, and have no empty-assistant rows.

### `hardware/`

- **`hardware/smoke_test.py`**: Pre-flight CUDA sanity check (`run_smoke_test()`). Loads the tokenizer and model using the configured precision (`PRECISION`), ensures `{% generation %}` markers via `ensure_assistant_chat_template()` when `ASSISTANT_ONLY_LOSS=True`, formats `sample_count` training examples through `SFTConfig` + `SFTTrainer` (with `assistant_only_loss` and `_resolve_chat_template_kwargs()`), verifies that both masked (`-100`) and supervised (`!= -100`) label tokens exist, runs one forward/backward pass under `torch.autocast`, and asserts finite loss and finite non-zero gradients.

### `training/`

- **`training/hub_sync.py`**: Pushes and pulls training checkpoints (`checkpoint-<step>`) and exported final models (`FINAL_DIR`) between local storage and Hugging Face Hub (`python -m training.hub_sync push ...` / `python -m training.hub_sync pull ...`), preserving the `checkpoint-<step>` directory structure required by `get_last_checkpoint()` for auto-resume, inferring `global_step` when pulling root-hosted checkpoints, and providing `HubCheckpointSyncCallback` for optional per-save uploads.
- **`training/replay_sampler.py`**: Provides `InterleavedReplaySampler` (epoch-deterministic Bresenham interleaving of Indic and English indices so every training window/partial epoch respects the calibrated replay ratio without dropping or duplicating examples) and `summarize_replay_split()`.
- **`training/engine.py`**: Core single-GPU training and evaluation pipeline (`run_training()`).
  - **Precision, chat template & warmup compatibility**: `resolve_precision()` resolves `auto` (`bf16` when supported by CUDA, else `fp16`), `bf16`, `fp16`, or `fp32`. Calls `ensure_assistant_chat_template()` when `ASSISTANT_ONLY_LOSS=True`. `_resolve_warmup_kwargs()` passes integer `WARMUP_STEPS` (default `100`) to `SFTConfig(warmup_steps=...)`, and `MAX_STEPS` (`QWEN_MAX_STEPS`, default `-1`) caps optimizer steps when set `> 0`.
  - **Dataset loading & validation subsampling**: Loads `train`, `validation`, `test`, and optional `test_english`, logs the actual English replay supervised-token share, and strips non-`messages` columns via `ensure_conversational_dataset()`. Deterministically subsamples `validation` during training via `_subsample_validation_dataset()` (`EVAL_MAX_SAMPLES`, `EVAL_SAMPLE_RATIO`, `EVAL_SAMPLE_SEED`) while keeping test splits intact. Runs `validate_dataset()` when `VALIDATE_DATASET=True`.
  - **Training, callbacks & early stopping**: Uses `ReplayRatioSFTTrainer` (wrapping `SFTTrainer` with `InterleavedReplaySampler` when `ENGLISH_REPLAY_ENFORCE_SAMPLER=true` and `PACKING=false`), configures `SFTConfig` (`max_length`, `max_steps`, `packing`, `assistant_only_loss`, `pad_to_multiple_of`, `_resolve_chat_template_kwargs(ENABLE_THINKING)`, `gradient_checkpointing` with `use_reentrant=False`, cosine LR schedule, `load_best_model_at_end`, `metric_for_best_model="eval_loss"`), attaches `EarlyStoppingCallback` when `EARLY_STOPPING_PATIENCE > 0` and `HubCheckpointSyncCallback` when `PUSH_CKPT_TO_HUB` and `PUSH_CKPT_ON_SAVE` are enabled, and verifies TRL assistant-only `labels` (or `assistant_masks`) on sample `0`.
  - **Resume, metrics & Hub/local saving**: When `PULL_CKPT_FROM_HUB` is configured (and resume is not disabled), pulls the remote checkpoint into `OUTPUT_DIR` before `_resolve_resume_checkpoint()` resolves fresh runs, `auto` (latest checkpoint in `OUTPUT_DIR`), or an explicit local path. Persists `train_results.json`, `trainer_state.json`, `test_results.json`, optional `test_english_results.json`, and `all_results.json` to `OUTPUT_DIR`, copies them alongside the best/final model and tokenizer in `FINAL_DIR`, optionally pushes the latest checkpoint (`PUSH_CKPT_TO_HUB`) and `FINAL_DIR` (`PUSH_FINAL_TO_HUB`) to HF Hub, and logs peak CUDA memory usage.

### `evaluation/`

- **`evaluation/metrics.py`**: Perplexity, shifted next-token accuracy, ROUGE-L F1, unigram token F1, character 4-gram F1 (chrF-style for Indic scripts), and distinct 3-gram diversity.
- **`evaluation/evaluator.py`**: Sequential single-model evaluator (`evaluate_model_on_splits()`) computing assistant-only loss, perplexity, token accuracy, and stratified generation quality across `overall`, `by_language`, `by_category`, and `by_language_category`, then freeing CUDA memory.
- **`evaluation/compare.py`**: Standalone CLI and API (`python -m evaluation.compare`) evaluating the trained checkpoint against its base model (with optional `--base-results` caching or `--trained-only` mode) and writing `base_results.json`, `trained_results.json`, `comparison_summary.json`, `comparison_report.md`, and `side_by_side_samples.jsonl`.

### `tests/`

- **`tests/test_checkpoint_hub_sync.py`**: Unit tests covering Hugging Face Hub checkpoint/final-model push/pull, remote `checkpoint-<step>` discovery for `get_last_checkpoint()` auto-resume, root-level checkpoint step inference, `HubCheckpointSyncCallback`, and CLI parsing.
- **`tests/test_english_replay.py`**: Unit and integration tests covering English normalization, filtering, Qwen3 assistant-only masking, deduplication, supervised-token ratio calibration, `InterleavedReplaySampler`, and `ReplayRatioSFTTrainer` consumption.
- **`tests/test_evaluation_and_dataset_config.py`**: Unit and end-to-end tests covering `QWEN_*` config overrides, `dataset_config.json` precedence, even/weighted water-filling and percentage sampling, metadata preservation, evaluation metrics, and sequential tiny-`Qwen3ForCausalLM` base-vs-trained comparison.
- **`tests/test_hub_sync.py`**: Unit tests covering Hugging Face Hub dataset push/pull serialization, validation, `dataset_summary.json` sync, and local reuse behavior.
- **`tests/test_indic_align.py`**: Unit tests covering `ai4bharat/indic-align` Parquet streaming, Flores-200 column resolution, coarse character + fast token-length filtering, row-group column dropping, and `max_rows_per_config` limits.

### `notebooks/`

- **`notebooks/qwen3-0-6b-sft-v2.ipynb`** & **`notebooks/qwen3-0-6b-sft-v2v2.ipynb`**: Original archived Kaggle notebooks preserved unchanged for historical reference.

---

## Setup

Run commands from this project directory:

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -r requirements.txt
python -m environment.dependencies
python -m environment.environment
```

Install a PyTorch build appropriate for your host's CUDA driver/runtime if the CUDA 13.0 wheel in `requirements.txt` does not match your node.

## Dataset workflow

Prepare the source dataset, normalize to conversational `messages`, filter empty assistant turns and over-length sequences, and save the `DatasetDict`:

```bash
# Indic + English replay (default: declare-lab/flan-mini, 10,000 pool, 25% supervised-token share)
python -m data.prepare_dataset

# Custom English replay sample count and supervised-token ratio without code edits
python -m data.prepare_dataset --english-max-samples 10000 --english-ratio 0.25 --english-sampling-strategy stratified

# Indic-only (disable English replay)
python -m data.prepare_dataset --english-source "" --english-ratio 0

# Indic + English replay with a JSON dataset selection config (languages + per-language/category caps)
python -m data.prepare_dataset --dataset-config dataset_config.example.json

# Or specify languages and per-language totals / percentages / category caps directly via CLI
python -m data.prepare_dataset --languages hi,bn,ta --samples-per-lang-cat 10000

# Stream full ai4bharat/indic-align without downloading all 28 GB (only requested languages + buffered caps)
python -m data.prepare_dataset \
  --source ai4bharat/indic-align \
  --indic-data-dir "" \
  --samples-per-lang-cat 4000 \
  --dataset-configs Dolly_T,Indic_ShareLlama,OpenAssistant_T,WikiHow,Wiki_Conv,Wiki_Chat

# Validate saved splits
python -m data.validate_dataset

# Run unit tests
python -m unittest discover -s tests -v
```

### Complete Dataset Processing Pipeline

1. **Configuration resolution** (`load_dataset_selection_config()`): Precedence is **CLI args > JSON config file (`--dataset-config` / `QWEN_DATASET_CONFIG_FILE`) > `config.py` / `QWEN_*` defaults**.
2. **Indic language filtering & category sampling** (`filter_and_sample_by_language_and_category()`): Filters raw Indic data to `INDIC_LANGUAGES` (default `bn,gu,hi,kn,ml,mr,ta,te`, excluding `pa` and `or`; use `all` or `*` for all languages), then applies `SAMPLES_PER_LANGUAGE_PER_CATEGORY`:
   - Integer (e.g. `4000` or `{"hi": 4000}`): total budget per language distributed evenly across categories via water-filling (shortfalls in smaller categories are redistributed across the rest).
   - Percentage/ratio (e.g. `"50%"` or `0.5`): percentage of each language's available rows, distributed evenly across its categories.
   - Weighted split (e.g. `{"ta": {"total": 6000, "chat": "50%", "instruction": "30%", "howto": "20%"}}`): weighted water-filling across categories.
   - Direct category caps (e.g. `{"*": {"*": 500}}`): caps each `(language, category)` group directly.
3. **Per-language stratified 90/5/5 split & length filter** (`_split_90_5_5()` + `_prepare_splits()`): Splits each language 90% `train` / 5% `validation` / 5% `test`, normalizes conversations to `messages`, drops rows with empty assistant turns or Qwen3 length `> MAX_LENGTH` (`512`), and preserves `language`, `category`, `total_tokens`, and `supervised_tokens`.
4. **English replay curation & cross-split deduplication** (`prepare_english_replay_dataset()`): Cleans `declare-lab/flan-mini` (schema validation, English-only, non-code, suitability, deduplication against all Indic splits, Qwen3 `<= 512` token filter) and creates a `10,000`-row stratified `train` pool plus a disjoint `500`-row `test_english` split.
5. **Supervised-token ratio mixing & isolation** (`select_english_by_supervised_tokens()` + `InterleavedReplaySampler`):
   - Selects an English `train` prefix matching $T_{\text{en}}^{\text{target}} = T_{\text{indic}} \cdot \frac{r}{1 - r}$ (`r = ENGLISH_REPLAY_RATIO`, default `0.25`) using Qwen3 assistant-only token counts.
   - Merges and shuffles **only `train`** (`Indic + English`); `validation` and `test` remain **100% IndicAlign-only**, and `test_english` remains **100% English-only**.
   - During training, `ReplayRatioSFTTrainer` attaches `InterleavedReplaySampler` so every epoch visits each example once while interleaving Indic and English indices across batches at the calibrated ratio. `ensure_conversational_dataset()` strips metadata columns (`domain`, `language`, `category`, `total_tokens`, `supervised_tokens`) before `SFTTrainer`, while keeping them on disk for `evaluation.compare`.

Override dataset paths or options with environment variables without editing source code:

```bash
# Linux/macOS
export QWEN_DATASET_SOURCE='hf://datasets/adityabanerjee13/indic-sft-mini/indicalign_sft_80k.jsonl'
export QWEN_DATA_DIR='./data/indic_sft_with_english_replay'

# Windows PowerShell
$env:QWEN_DATASET_SOURCE='hf://datasets/adityabanerjee13/indic-sft-mini/indicalign_sft_80k.jsonl'
$env:QWEN_DATA_DIR='.\data\indic_sft_with_english_replay'
```

## Hugging Face Hub Sync (Datasets, Checkpoints & Final Models)

Use `data.hub_sync` and `training.hub_sync` (or the `run_pipeline.sh` flags) to transfer prepared datasets, mid-training checkpoints, and final exported models across machines (e.g., Colab CPU -> H100/H200/Modal):

```bash
export HF_TOKEN=hf_xxx

# 1) Dataset push & pull
python -m data.hub_sync push --repo-id username/indic-qwen3-sft --data-dir ./data/indic_sft_with_english_replay
python -m data.hub_sync pull --repo-id username/indic-qwen3-sft --output-dir ./data/indic_sft_with_english_replay

# 2) Checkpoint push & pull (keeps checkpoint-<step>/ layout for auto-resume)
python -m training.hub_sync push --repo-id username/qwen3-indic-ckpts --ckpt-dir ./outputs/qwen3-1.7b-indic --checkpoint latest
python -m training.hub_sync pull --repo-id username/qwen3-indic-ckpts --output-dir ./outputs/qwen3-1.7b-indic --checkpoint latest

# Push a specific step or all checkpoints, or push the final model directory to repo root
python -m training.hub_sync push --repo-id username/qwen3-indic-ckpts --checkpoint 2000
python -m training.hub_sync push --repo-id username/qwen3-indic-ckpts --checkpoint all
python -m training.hub_sync push --repo-id username/qwen3-indic-final --ckpt-dir ./outputs/qwen3-1.7b-indic-final --at-root

# 3) Full pipeline with checkpoint auto-pull, periodic upload on save, and final model upload
bash run_pipeline.sh \
  --pull-from-hub username/indic-qwen3-sft \
  --pull-ckpt-from-hub username/qwen3-indic-ckpts \
  --push-ckpt-to-hub username/qwen3-indic-ckpts \
  --push-ckpt-on-save \
  --push-final-to-hub username/qwen3-indic-final
```

When pulling a checkpoint via `training.hub_sync` or `--pull-ckpt-from-hub`, it is placed under `--ckpt-dir` (`OUTPUT_DIR`, e.g. `./outputs/qwen3-1.7b-indic/checkpoint-<step>`), which is the same directory scanned by `get_last_checkpoint(OUTPUT_DIR)` for automatic resume. Pass `--no-resume` only if you want a fresh run; note that `run_pipeline.sh` skips `05_train` if `--final-dir/model.safetensors` already exists unless `--force-train` is passed.

## Hardware checks

```bash
python -m environment.environment
python -m hardware.smoke_test --model-name Qwen/Qwen3-1.7B --data-dir ./data/indic_sft_with_english_replay
```

## Training

Set model/data/output locations and any hyperparameter overrides through environment variables listed in `config.py`, then run on a single CUDA GPU:

```bash
python main.py
```

Common batch-job overrides:

```bash
# Subsample validation to 500 fixed examples every 250 steps, cap at 5000 steps, enable auto-resume + checkpoint Hub sync
QWEN_MAX_STEPS=5000 \
QWEN_EVAL_STEPS=250 \
QWEN_EVAL_MAX_SAMPLES=500 \
QWEN_RESUME_FROM_CHECKPOINT=auto \
QWEN_PULL_CKPT_FROM_HUB=username/qwen3-indic-ckpts \
QWEN_PUSH_CKPT_TO_HUB=username/qwen3-indic-ckpts \
QWEN_PUSH_CKPT_ON_SAVE=true \
python main.py
```

## Evaluation & Base-Model Comparison

Run standalone evaluation comparing the fine-tuned model (`FINAL_DIR`) against the base model (`MODEL_NAME`) on `test` and `test_english`:

```bash
python -m evaluation.compare \
  --base-model Qwen/Qwen3-1.7B \
  --trained-model ./outputs/qwen3-1.7b-indic-final \
  --data-dir ./data/indic_sft_with_english_replay \
  --output-dir ./outputs/eval_comparison
```

Reuse a cached base evaluation across multiple checkpoints with `--base-results ./outputs/eval_comparison/base_results.json`, or run automatically at the end of `main.py` by setting `QWEN_EVAL_COMPARE_BASE=true`.

## Central configuration (`config.py`)

| Group | Environment Variables & Defaults |
| :--- | :--- |
| **Model & Paths** | `QWEN_MODEL_NAME` (`Qwen/Qwen3-1.7B`), `QWEN_INDIC_DATA_DIR` (`./data/indic_sft_assistant_only`), `QWEN_DATA_DIR` (`./data/indic_sft_with_english_replay`), `QWEN_ENGLISH_OUTPUT_DIR` (`./data/english_replay_flan_mini`), `QWEN_ENGLISH_DATASET_CACHE_DIR` (`./data/cache`), `QWEN_OUTPUT_DIR` (`./outputs/qwen3-1.7b-indic`), `QWEN_FINAL_DIR` (`./outputs/qwen3-1.7b-indic-final`) |
| **Datasets, Selection & English Replay** | `QWEN_DATASET_SOURCE`, `QWEN_DATASET_CONFIGS` (`None` -> 6 instruct configs on `ai4bharat/indic-align`), `QWEN_DATASET_CONFIG_FILE` (`None`), `QWEN_INDIC_LANGUAGES` (`bn,gu,hi,kn,ml,mr,ta,te`), `QWEN_DATASET_LANGUAGE_COLUMN` (`language`), `QWEN_DATASET_CATEGORY_COLUMN` (`category`), `QWEN_SAMPLES_PER_LANGUAGE_PER_CATEGORY` (`None`), `QWEN_INDIC_ALIGN_STREAM_BUFFER` (`2.5`), `QWEN_INDIC_ALIGN_MAX_ROWS_PER_CONFIG` (`50000`), `QWEN_INDIC_ALIGN_INCLUDE_ROMANIZED` (`false`), `QWEN_ENGLISH_DATASET_SOURCE` (`declare-lab/flan-mini`), `QWEN_ENGLISH_DATASET_CONFIG` (`None`), `QWEN_ENGLISH_DATASET_SPLIT` (`train`), `QWEN_ENGLISH_MAX_SAMPLES` (`10000`), `QWEN_ENGLISH_SEED` (`42`), `QWEN_ENGLISH_SAMPLING_STRATEGY` (`stratified`), `QWEN_ENGLISH_REPLAY_RATIO` (`0.25`), `QWEN_ENGLISH_REPLAY_RATIO_MODE` (`supervised_tokens`), `QWEN_ENGLISH_REPLAY_ENFORCE_SAMPLER` (`true`), `QWEN_ENGLISH_LOAD_ALL_SHARDS` (`false`) |
| **Formatting & Packing** | `QWEN_MAX_LENGTH` (`512`), `QWEN_DATASET_MAP_BATCH_SIZE` (`32`), `QWEN_SPLIT_SEED` (`42`), `QWEN_ASSISTANT_ONLY_LOSS` (`true`), `QWEN_ENABLE_THINKING` (`false`), `QWEN_PACKING` (`false`) |
| **Training & Optimization** | `QWEN_NUM_EPOCHS` (`1`), `QWEN_MAX_STEPS` (`-1`, >0 overrides epochs), `QWEN_SEED` (`42`), `QWEN_RESUME_FROM_CHECKPOINT` (`""`), `QWEN_PER_DEVICE_BATCH_SIZE` (`1`), `QWEN_PER_DEVICE_EVAL_BATCH_SIZE` (`1`), `QWEN_GRADIENT_ACCUMULATION_STEPS` (`16`), `QWEN_LEARNING_RATE` (`1e-5`), `QWEN_WEIGHT_DECAY` (`0.01`), `QWEN_WARMUP_STEPS` (`100`), `QWEN_MAX_GRAD_NORM` (`1.0`), `QWEN_PRECISION` (`auto`), `QWEN_GRADIENT_CHECKPOINTING` (`true`) |
| **Validation & Checkpointing** | `QWEN_VALIDATE_DATASET` (`true`), `QWEN_EVAL_STEPS` (`500`), `QWEN_EVAL_MAX_SAMPLES` (`0` = full split), `QWEN_EVAL_SAMPLE_RATIO` (`1.0`), `QWEN_EVAL_SAMPLE_SEED` (`42`), `QWEN_SAVE_STEPS` (defaults to `EVAL_STEPS`), `QWEN_LOGGING_STEPS` (`10`), `QWEN_SAVE_TOTAL_LIMIT` (`2`) |
| **Checkpoint & Model Hub Sync** | `QWEN_PULL_CKPT_FROM_HUB` (`""`), `QWEN_PULL_CKPT_NAME` (`latest`), `QWEN_PULL_CKPT_FORCE` (`false`), `QWEN_PUSH_CKPT_TO_HUB` (`""`), `QWEN_PUSH_CKPT_ON_SAVE` (`false`), `QWEN_PUSH_FINAL_TO_HUB` (`""`), `QWEN_HUB_PRIVATE` (`true`) |
| **Early Stopping** | `QWEN_EARLY_STOPPING_PATIENCE` (`3`; `0` disables), `QWEN_EARLY_STOPPING_THRESHOLD` (`0.0`), `QWEN_LOAD_BEST_MODEL_AT_END` (`true`) |
| **Evaluation & Comparison** | `QWEN_EVAL_OUTPUT_DIR` (`./outputs/eval_comparison`), `QWEN_EVAL_BASE_MODEL` (`MODEL_NAME`), `QWEN_EVAL_TRAINED_MODEL` (`FINAL_DIR`), `QWEN_EVAL_SPLITS` (`test,test_english`), `QWEN_EVAL_GENERATION_SAMPLES` (`50`), `QWEN_EVAL_MAX_NEW_TOKENS` (`256`), `QWEN_EVAL_TEMPERATURE` (`0.0`), `QWEN_EVAL_TOP_P` (`1.0`), `QWEN_EVAL_COMPARE_BASE` (`false`) |
| **Padding & Runtime** | `QWEN_PAD_TOKEN_ID` (`151643`), `QWEN_PAD_TO_MULTIPLE_OF` (`8`), `QWEN_DATALOADER_NUM_WORKERS` (`0` on Windows, `2` on POSIX) |
