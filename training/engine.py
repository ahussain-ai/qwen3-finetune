import os

# Set before importing torch
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import gc
import shutil
import torch
from datasets import load_from_disk
from transformers import (
    AutoModelForCausalLM,
    EarlyStoppingCallback,
)
from transformers.trainer_utils import get_last_checkpoint
from trl import SFTConfig, SFTTrainer

from config import (
    MODEL_NAME, DATA_DIR, OUTPUT_DIR, FINAL_DIR, NUM_EPOCHS, SEED,
    RESUME_FROM_CHECKPOINT, PER_DEVICE_BATCH_SIZE, PER_DEVICE_EVAL_BATCH_SIZE,
    GRADIENT_ACCUMULATION_STEPS, LEARNING_RATE, WEIGHT_DECAY,
    WARMUP_STEPS, PRECISION, VALIDATE_DATASET,
    MAX_LENGTH, ASSISTANT_ONLY_LOSS, ENABLE_THINKING, PACKING,
    ENGLISH_REPLAY_ENFORCE_SAMPLER, ENGLISH_REPLAY_RATIO,
    MAX_GRAD_NORM, GRADIENT_CHECKPOINTING, EVAL_STEPS,
    EVAL_MAX_SAMPLES, EVAL_SAMPLE_RATIO, EVAL_SAMPLE_SEED, SAVE_STEPS,
    LOGGING_STEPS, SAVE_TOTAL_LIMIT, EARLY_STOPPING_PATIENCE,
    EARLY_STOPPING_THRESHOLD, LOAD_BEST_MODEL_AT_END,
    PULL_CKPT_FROM_HUB, PULL_CKPT_NAME, PULL_CKPT_FORCE,
    PUSH_CKPT_TO_HUB, PUSH_CKPT_ON_SAVE, PUSH_FINAL_TO_HUB, HUB_PRIVATE,
    PAD_TOKEN_ID, PAD_TO_MULTIPLE_OF, DATALOADER_NUM_WORKERS, SPLIT_SEED,
    EVAL_COMPARE_BASE, EVAL_SPLITS, EVAL_GENERATION_SAMPLES,
    EVAL_MAX_NEW_TOKENS, EVAL_TEMPERATURE, EVAL_TOP_P,MAX_STEPS,
)
from data.validate_dataset import (
    ensure_assistant_chat_template,
    ensure_conversational_dataset,
    load_tokenizer,
    validate_dataset,
)
from training.hub_sync import (
    HubCheckpointSyncCallback,
    list_local_checkpoints,
    pull_checkpoint_from_hub,
    push_checkpoint_to_hub,
    push_final_model_to_hub,
)
from training.replay_sampler import (
    InterleavedReplaySampler,
    summarize_replay_split,
)


class ReplayRatioSFTTrainer(SFTTrainer):
    """SFTTrainer that enforces balanced Indic/English replay when metadata is provided."""

    def __init__(self, *args, replay_domains=None, **kwargs):
        self.replay_domains = replay_domains
        super().__init__(*args, **kwargs)

    def _get_train_sampler(self, train_dataset=None):
        target_dataset = train_dataset if train_dataset is not None else self.train_dataset
        if (
            self.replay_domains is not None
            and target_dataset is not None
            and len(target_dataset) == len(self.replay_domains)
        ):
            return InterleavedReplaySampler(self.replay_domains, seed=self.args.seed)
        return super()._get_train_sampler(train_dataset)


def resolve_precision(precision):
    """Resolve mixed-precision SFTConfig flags and a display label."""
    mode = precision.strip().lower()
    if mode == "auto":
        if torch.cuda.is_bf16_supported():
            return False, True, "BF16 mixed precision (auto)"
        return True, False, "FP16 mixed precision (auto)"
    if mode == "bf16":
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError(
                "QWEN_PRECISION=bf16 requested, but BF16 is not supported on this CUDA device."
            )
        return False, True, "BF16 mixed precision"
    if mode == "fp16":
        return True, False, "FP16 mixed precision"
    if mode == "fp32":
        return False, False, "FP32 full precision"
    raise ValueError(
        f"Unsupported QWEN_PRECISION={precision!r}. "
        "Expected one of: auto, bf16, fp16, fp32."
    )


def _resolve_chat_template_kwargs(enable_thinking):
    """Pass chat_template_kwargs to SFTConfig only on TRL versions that support it."""
    if "chat_template_kwargs" in SFTConfig.__dataclass_fields__:
        return {"chat_template_kwargs": {"enable_thinking": enable_thinking}}
    return {}


def _resolve_warmup_kwargs(warmup_steps):
    """Return SFTConfig warmup kwargs using warmup_steps (with v4 ratio fallback if < 1)."""
    supports_warmup_ratio = "warmup_ratio" in SFTConfig.__dataclass_fields__
    if warmup_steps < 0:
        raise ValueError(f"QWEN_WARMUP_STEPS must be >= 0, got {warmup_steps}.")
    if 0 < warmup_steps < 1:
        if supports_warmup_ratio:
            return {"warmup_ratio": float(warmup_steps)}, f"{warmup_steps:.4g} (ratio)"
        return {"warmup_steps": float(warmup_steps)}, f"{warmup_steps:.4g} (ratio via warmup_steps)"
    steps = int(warmup_steps)
    return {"warmup_steps": steps}, f"{steps} steps"


def _resolve_resume_checkpoint(resume_setting, output_dir):
    """Resolve optional checkpoint resume mode ('auto', false/empty, or explicit path)."""
    raw = (resume_setting or "").strip()
    if not raw or raw.lower() in {"false", "none", "0", "no"}:
        return None
    if raw.lower() in {"auto", "true", "1", "yes"}:
        if os.path.isdir(output_dir):
            return get_last_checkpoint(output_dir)
        return None
    if not os.path.isdir(raw):
        raise FileNotFoundError(
            f"QWEN_RESUME_FROM_CHECKPOINT path does not exist: {raw}"
        )
    return raw


def _run_test_eval(trainer, dataset, metric_key_prefix, header, start_msg):
    """Evaluate on a test split, save metrics, and print a summary table."""
    print(f"\n{start_msg}", flush=True)
    metrics = trainer.evaluate(
        eval_dataset=dataset,
        metric_key_prefix=metric_key_prefix,
    )
    trainer.save_metrics(metric_key_prefix, metrics)

    print("\n" + "=" * 65)
    print(header)
    print("=" * 65)
    for key, value in metrics.items():
        print(f"{key}: {value}")
    return metrics


def _subsample_validation_dataset(dataset, max_samples, sample_ratio, seed):
    """Deterministically cap validation examples used during periodic training eval."""
    if max_samples < 0:
        raise ValueError(f"EVAL_MAX_SAMPLES must be >= 0, got {max_samples}.")
    if not (0.0 < sample_ratio <= 1.0):
        raise ValueError(
            f"EVAL_SAMPLE_RATIO must be in (0, 1], got {sample_ratio}."
        )
    target = len(dataset)
    if sample_ratio < 1.0:
        target = max(1, int(target * sample_ratio))
    if max_samples > 0:
        target = min(target, max_samples)
    if target < len(dataset):
        return dataset.shuffle(seed=seed).select(range(target))
    return dataset


# MAIN


def run_training():

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for model training.")

    torch.cuda.set_device(0)
    torch.cuda.reset_peak_memory_stats(0)

    print("\nStarting single-GPU training process.", flush=True)

    # TOKENIZER

    print("Loading tokenizer...", flush=True)

    tokenizer = load_tokenizer(MODEL_NAME, expected_pad_token_id=PAD_TOKEN_ID)
    if ASSISTANT_ONLY_LOSS and ensure_assistant_chat_template(tokenizer):
        print(
            "Patched tokenizer chat_template with {% generation %} markers for assistant_only_loss.",
            flush=True,
        )

    # DATASETS

    print("Loading datasets...", flush=True)

    raw_train_dataset = load_from_disk(f"{DATA_DIR}/train")
    replay_stats = summarize_replay_split(raw_train_dataset)
    train_dataset = ensure_conversational_dataset(raw_train_dataset, "Train")
    validation_dataset = ensure_conversational_dataset(
        load_from_disk(f"{DATA_DIR}/validation"), "Validation"
    )
    test_dataset = ensure_conversational_dataset(
        load_from_disk(f"{DATA_DIR}/test"), "Test"
    )
    test_english_path = f"{DATA_DIR}/test_english"
    test_english_dataset = (
        ensure_conversational_dataset(
            load_from_disk(test_english_path), "Test (English)"
        )
        if os.path.isdir(test_english_path)
        else None
    )

    full_val_size = len(validation_dataset)
    validation_dataset = _subsample_validation_dataset(
        validation_dataset,
        EVAL_MAX_SAMPLES,
        EVAL_SAMPLE_RATIO,
        EVAL_SAMPLE_SEED,
    )
    if len(validation_dataset) < full_val_size:
        print(
            f"Subsampled validation split for training eval: "
            f"{len(validation_dataset):,} / {full_val_size:,} examples "
            f"(seed={EVAL_SAMPLE_SEED})",
            flush=True,
        )
    size_summary = (
        f"Dataset sizes: "
        f"Train={len(train_dataset):,}, "
        f"Validation={len(validation_dataset):,}, "
        f"Test={len(test_dataset):,}"
    )
    if test_english_dataset is not None:
        size_summary += f", Test (English)={len(test_english_dataset):,}"
    print(size_summary, flush=True)
    if replay_stats is not None:
        replay_msg = (
            f"English replay mix: {replay_stats['english_samples']:,} english / "
            f"{replay_stats['total_samples']:,} train examples ({replay_stats['sample_ratio']:.2%})"
        )
        if "supervised_token_ratio" in replay_stats:
            replay_msg += (
                f" | supervised-token share={replay_stats['supervised_token_ratio']:.2%} "
                f"(target={ENGLISH_REPLAY_RATIO:.2%})"
            )
        print(replay_msg, flush=True)

    if VALIDATE_DATASET:
        validate_dataset(train_dataset, "Train")
        validate_dataset(validation_dataset, "Validation")
        validate_dataset(test_dataset, "Test")
        if test_english_dataset is not None:
            validate_dataset(test_english_dataset, "Test (English)")

    # MODEL

    print(f"Loading {MODEL_NAME}...", flush=True)

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        dtype=torch.float32,
        attn_implementation="sdpa",
    )

    model.config.use_cache = False
    model.config.pad_token_id = tokenizer.pad_token_id

    total_params = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print(f"Parameters: {total_params:,}", flush=True)

    # SFT CONFIGURATION

    if EARLY_STOPPING_PATIENCE < 0:
        raise ValueError(
            f"EARLY_STOPPING_PATIENCE must be >= 0, got {EARLY_STOPPING_PATIENCE}."
        )
    if MAX_STEPS == 0 or MAX_STEPS < -1:
        raise ValueError(
            f"QWEN_MAX_STEPS must be -1 (disabled) or > 0, got {MAX_STEPS}."
        )
    if LOAD_BEST_MODEL_AT_END and SAVE_STEPS % EVAL_STEPS != 0:
        raise ValueError(
            f"SAVE_STEPS ({SAVE_STEPS}) must be a multiple of EVAL_STEPS ({EVAL_STEPS}) "
            "when LOAD_BEST_MODEL_AT_END is enabled."
        )
    if EARLY_STOPPING_PATIENCE > 0 and SAVE_STEPS != EVAL_STEPS:
        print(
            f"Warning: SAVE_STEPS ({SAVE_STEPS}) differs from "
            f"EVAL_STEPS ({EVAL_STEPS}); best checkpoints are only recorded on save steps.",
            flush=True,
        )

    use_fp16, use_bf16, precision_label = resolve_precision(PRECISION)
    warmup_kwargs, warmup_label = _resolve_warmup_kwargs(WARMUP_STEPS)
    effective_resume_setting = RESUME_FROM_CHECKPOINT
    if (
        PULL_CKPT_FROM_HUB
        and (RESUME_FROM_CHECKPOINT or "").strip().lower() not in {"false", "none", "0", "no"}
    ):
        pull_checkpoint_from_hub(
            repo_id=PULL_CKPT_FROM_HUB,
            output_dir=OUTPUT_DIR,
            checkpoint=PULL_CKPT_NAME,
            force=PULL_CKPT_FORCE,
        )
        if not (RESUME_FROM_CHECKPOINT or "").strip():
            effective_resume_setting = "auto"

    resume_checkpoint = _resolve_resume_checkpoint(
        effective_resume_setting, OUTPUT_DIR
    )

    training_args = SFTConfig(

        output_dir=OUTPUT_DIR,

        # Training duration & reproducibility
        num_train_epochs=NUM_EPOCHS,
        seed=SEED,

        # Batch configuration
        per_device_train_batch_size=PER_DEVICE_BATCH_SIZE,
        per_device_eval_batch_size=PER_DEVICE_EVAL_BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,

        # Optimizer
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        optim="adamw_torch",

        # Scheduler
        lr_scheduler_type="cosine",
        **warmup_kwargs,

        # Gradient clipping
        max_grad_norm=MAX_GRAD_NORM,

        # Precision & memory
        fp16=use_fp16,
        bf16=use_bf16,
        gradient_checkpointing=GRADIENT_CHECKPOINTING,
        gradient_checkpointing_kwargs=(
            {"use_reentrant": False}
            if GRADIENT_CHECKPOINTING
            else None
        ),

        # SFT formatting & masking
        max_length=MAX_LENGTH,
        packing=PACKING,
        assistant_only_loss=ASSISTANT_ONLY_LOSS,
        pad_to_multiple_of=PAD_TO_MULTIPLE_OF,
        **_resolve_chat_template_kwargs(ENABLE_THINKING),

        # Validation
        eval_strategy="steps",
        eval_steps=EVAL_STEPS,
        prediction_loss_only=True,
        eval_accumulation_steps=8,

        # Checkpointing & best-model tracking
        save_strategy="steps",
        save_steps=SAVE_STEPS,
        save_total_limit=SAVE_TOTAL_LIMIT,
        save_only_model=False,
        load_best_model_at_end=LOAD_BEST_MODEL_AT_END,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        max_steps=MAX_STEPS,

        # Logging
        logging_strategy="steps",
        logging_steps=LOGGING_STEPS,

        # Runtime
        dataloader_num_workers=DATALOADER_NUM_WORKERS,
        dataloader_pin_memory=True,
        disable_tqdm=False,
        logging_first_step=True,

        # Dataset handling
        remove_unused_columns=True,

        # Reporting
        report_to="none",
    )

    # SFT TRAINER

    callbacks = []
    if EARLY_STOPPING_PATIENCE > 0:
        callbacks.append(
            EarlyStoppingCallback(
                early_stopping_patience=EARLY_STOPPING_PATIENCE,
                early_stopping_threshold=EARLY_STOPPING_THRESHOLD,
            )
        )
    if PUSH_CKPT_TO_HUB and PUSH_CKPT_ON_SAVE:
        callbacks.append(
            HubCheckpointSyncCallback(
                repo_id=PUSH_CKPT_TO_HUB,
                private=HUB_PRIVATE,
            )
        )

    use_replay_sampler = (
        ENGLISH_REPLAY_ENFORCE_SAMPLER
        and not PACKING
        and replay_stats is not None
        and replay_stats["english_samples"] > 0
        and replay_stats["indic_samples"] > 0
    )
    trainer = ReplayRatioSFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        processing_class=tokenizer,
        callbacks=callbacks or None,
        replay_domains=replay_stats["domains"] if use_replay_sampler else None,
    )

    if ASSISTANT_ONLY_LOSS:
        train_cols = set(trainer.train_dataset.column_names)
        if "labels" in train_cols:
            sample_labels = trainer.train_dataset[0]["labels"]
            masked = sum(1 for tok in sample_labels if tok == -100)
            supervised = len(sample_labels) - masked
        elif "assistant_masks" in train_cols:
            sample_mask = trainer.train_dataset[0]["assistant_masks"]
            supervised = sum(sample_mask)
            masked = len(sample_mask) - supervised
        else:
            raise ValueError(
                "TRL SFTTrainer did not produce 'labels' or 'assistant_masks' with assistant_only_loss=True."
            )
        if masked == 0 or supervised == 0:
            raise ValueError(
                f"Sample 0 has invalid TRL assistant-only masking (masked={masked}, supervised={supervised})."
            )
        print(
            f"TRL assistant-only masking verified on sample 0: "
            f"{supervised}/{masked + supervised} tokens supervised ({masked} masked).",
            flush=True,
        )

    # TRAINING SUMMARY

    print("\n" + "=" * 65)
    print(f"{MODEL_NAME} TRL SFTTrainer FINE-TUNING (SINGLE GPU)")
    print("=" * 65)

    print(f"Epochs: {NUM_EPOCHS}")
    print(f"Max steps: {MAX_STEPS if MAX_STEPS > 0 else 'DISABLED (epoch-based)'}")
    print(f"Seed: {SEED}")
    print(
        "Resume from checkpoint: "
        f"{resume_checkpoint if resume_checkpoint else 'DISABLED (fresh run)'}"
    )
    print(f"Batch size: {PER_DEVICE_BATCH_SIZE}")
    print(f"Gradient accumulation: {GRADIENT_ACCUMULATION_STEPS}")
    print(
        "Effective batch size:",
        PER_DEVICE_BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS,
    )
    print(f"Learning rate: {LEARNING_RATE}")
    print(f"Warmup: {warmup_label}")
    print(f"Precision: {precision_label}")
    print(f"Max sequence length: {MAX_LENGTH}")
    print(f"Assistant-only loss: {'ENABLED' if ASSISTANT_ONLY_LOSS else 'DISABLED'}")
    print(f"Enable thinking: {ENABLE_THINKING}")
    print(f"Packing: {'ENABLED' if PACKING else 'DISABLED'}")
    print(
        "Startup dataset validation: "
        f"{'ENABLED' if VALIDATE_DATASET else 'DISABLED'}"
    )
    print(
        "Gradient checkpointing: "
        f"{'ENABLED' if GRADIENT_CHECKPOINTING else 'DISABLED'}"
    )
    print(f"Validation interval: {EVAL_STEPS}")
    print(f"Validation samples per eval: {len(validation_dataset):,}")
    print(f"Checkpoint interval: {SAVE_STEPS}")
    print(f"Maximum retained checkpoints: {SAVE_TOTAL_LIMIT}")
    if EARLY_STOPPING_PATIENCE > 0:
        print(
            f"Early stopping: ENABLED "
            f"(patience={EARLY_STOPPING_PATIENCE}, "
            f"threshold={EARLY_STOPPING_THRESHOLD})"
        )
    else:
        print("Early stopping: DISABLED")
    print(
        "Load best model at end: "
        f"{'ENABLED' if LOAD_BEST_MODEL_AT_END else 'DISABLED'}"
    )
    print("Full optimizer/scheduler state: ENABLED")
    print("Final model saving: ENABLED")

    print("=" * 65 + "\n")

    # TRAIN

    train_result = trainer.train(resume_from_checkpoint=resume_checkpoint)
    trainer.save_metrics("train", train_result.metrics)
    trainer.save_state()

    print("\n" + "=" * 65)
    print("TRAINING COMPLETED")
    print("=" * 65)

    print(
        "Training metrics:",
        train_result.metrics,
        flush=True,
    )
    if trainer.state.max_steps and trainer.state.global_step < trainer.state.max_steps:
        print(
            f"Stopped early at step {trainer.state.global_step} "
            f"of {trainer.state.max_steps}.",
            flush=True,
        )
    if trainer.state.best_metric is not None:
        print(
            f"Best validation loss: {trainer.state.best_metric:.6f} "
            f"(checkpoint: {trainer.state.best_model_checkpoint})",
            flush=True,
        )

    # FINAL TEST EVALUATION

    if EARLY_STOPPING_PATIENCE > 0:
        trainer.remove_callback(EarlyStoppingCallback)

    _run_test_eval(
        trainer,
        test_dataset,
        "test",
        "FINAL TEST RESULTS",
        "Starting final test evaluation...",
    )

    if test_english_dataset is not None:
        _run_test_eval(
            trainer,
            test_english_dataset,
            "test_english",
            "FINAL ENGLISH RETENTION TEST RESULTS",
            "Starting English retention test evaluation...",
        )

    # SAVE FINAL MODEL

    print("Saving final model...", flush=True)

    trainer.save_model(FINAL_DIR)
    tokenizer.save_pretrained(FINAL_DIR)
    if os.path.abspath(OUTPUT_DIR) != os.path.abspath(FINAL_DIR):
        for filename in (
            "train_results.json",
            "test_results.json",
            "test_english_results.json",
            "all_results.json",
            "trainer_state.json",
        ):
            src = os.path.join(OUTPUT_DIR, filename)
            if os.path.isfile(src):
                shutil.copy2(src, os.path.join(FINAL_DIR, filename))

    print(f"Final model saved to: {FINAL_DIR}", flush=True)

    if PUSH_CKPT_TO_HUB and list_local_checkpoints(OUTPUT_DIR):
        push_checkpoint_to_hub(
            repo_id=PUSH_CKPT_TO_HUB,
            ckpt_dir=OUTPUT_DIR,
            checkpoint="latest",
            private=HUB_PRIVATE,
        )

    if PUSH_FINAL_TO_HUB:
        push_final_model_to_hub(
            repo_id=PUSH_FINAL_TO_HUB,
            final_dir=FINAL_DIR,
            private=HUB_PRIVATE,
        )

    # GPU MEMORY

    peak_memory = torch.cuda.max_memory_allocated(0) / (1024 ** 3)

    print(
        f"Peak GPU allocated memory: {peak_memory:.2f} GB",
        flush=True,
    )

    del trainer, model
    gc.collect()
    torch.cuda.empty_cache()

    if EVAL_COMPARE_BASE:
        from evaluation.compare import compare_models

        print("\nRunning post-training base vs. trained evaluation...", flush=True)
        compare_models(
            base_model=MODEL_NAME,
            trained_model=FINAL_DIR,
            data_dir=DATA_DIR,
            output_dir=os.path.join(FINAL_DIR, "eval_comparison"),
            splits=EVAL_SPLITS,
            generation_samples=EVAL_GENERATION_SAMPLES,
            max_new_tokens=EVAL_MAX_NEW_TOKENS,
            temperature=EVAL_TEMPERATURE,
            top_p=EVAL_TOP_P,
            batch_size=PER_DEVICE_EVAL_BATCH_SIZE,
            precision=PRECISION,
            enable_thinking=ENABLE_THINKING,
            assistant_only_loss=ASSISTANT_ONLY_LOSS,
            max_length=MAX_LENGTH,
            pad_token_id=PAD_TOKEN_ID,
            pad_to_multiple_of=PAD_TO_MULTIPLE_OF,
            seed=SPLIT_SEED,
        )
