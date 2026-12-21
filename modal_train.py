
import os
import subprocess
import modal

from pathlib import Path



# CONFIGURATION


APP_NAME = "qwen3-indic-training"

REPO = "https://github.com/ahussain-ai/qwen3-finetune.git"
REPO_DIR = "/opt/qwen"
VOL_DIR = "/vol"

DATASET_REPO = "shivamchat360/IndicAlignMini"
MODEL = "Qwen/Qwen3-1.7B"

HF_CHECKPOINT_REPO = "shivamchat360/indic-qwen3-1.7b-indic-checkpoints"

app = modal.App(APP_NAME)

volume = modal.Volume.from_name(
    "qwen3-indic-storage",
    create_if_missing=True,
)



# DOCKER IMAGE


image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .run_commands(
        f"git clone {REPO} {REPO_DIR}",
        (
            f"cd {REPO_DIR} && "
            "python -m pip install --upgrade pip && "
            "python -m pip install --no-cache-dir -r requirements.txt && "
            "python -m pip check && "
            "python -c \"import torch, trl, transformers, datasets, accelerate; "
            "print('Torch:', torch.__version__); "
            "print('CUDA:', torch.version.cuda); "
            "print('TRL:', trl.__version__); "
            "print('Transformers:', transformers.__version__); "
            "print('Datasets:', datasets.__version__); "
            "print('Accelerate:', accelerate.__version__)\""
        ),
    )
)



# HELPER: DISPLAY CHECKPOINTS


def show_checkpoints(checkpoint_dir):

    checkpoint_dir = Path(checkpoint_dir)

    print("\n========== AVAILABLE CHECKPOINTS ==========", flush=True)

    if not checkpoint_dir.exists():
        print("Checkpoint directory does not exist.", flush=True)
        return []

    checkpoints = sorted(
        [
            p for p in checkpoint_dir.glob("checkpoint-*")
            if p.is_dir() and p.name.split("-")[-1].isdigit()
        ],
        key=lambda p: int(p.name.split("-")[-1]),
    )

    if not checkpoints:
        print("No checkpoints found.", flush=True)
        return []

    for checkpoint in checkpoints:
        size = sum(
            f.stat().st_size
            for f in checkpoint.rglob("*")
            if f.is_file()
        ) / (1024 ** 3)

        print(
            f"{checkpoint.name} | {size:.2f} GB",
            flush=True,
        )

    return checkpoints



# OPTIONAL: UPLOAD LATEST CHECKPOINT TO HUGGING FACE


@app.function(
    image=image,
    cpu=4,
    memory=16384,
    timeout=36000,
    volumes={VOL_DIR: volume},
    secrets=[modal.Secret.from_name("hf-token")],
)
def push_latest_checkpoint():

    from huggingface_hub import HfApi

    print("\n========== CHECKPOINT BACKUP ==========", flush=True)

    volume.reload()

    checkpoint_dir = Path(VOL_DIR) / "checkpoints"
    checkpoints = show_checkpoints(checkpoint_dir)

    if not checkpoints:
        raise RuntimeError("No checkpoints available.")

    latest = checkpoints[-1]

    print(f"Uploading: {latest.name}", flush=True)

    api = HfApi(token=os.environ["HF_TOKEN"])

    api.create_repo(
        repo_id=HF_CHECKPOINT_REPO,
        repo_type="model",
        private=True,
        exist_ok=True,
    )

    api.upload_folder(
        folder_path=str(latest),
        path_in_repo=latest.name,
        repo_id=HF_CHECKPOINT_REPO,
        repo_type="model",
        commit_message=f"Backup {latest.name}",
    )

    print("Checkpoint upload completed.", flush=True)



# MAIN TRAINING FUNCTION


@app.function(
    image=image,
    gpu="L40S",
    cpu=4,
    memory=32768,
    timeout=36000,
    volumes={VOL_DIR: volume},
    secrets=[modal.Secret.from_name("hf-token")],
)
def train():

    # --------------------------------------------------------
    # UPDATE GITHUB REPOSITORY
    # --------------------------------------------------------

    print("\n========== UPDATING GITHUB REPOSITORY ==========", flush=True)

    subprocess.run(
        ["git", "pull", "--ff-only", "origin", "main"],
        cwd=REPO_DIR,
        check=True,
    )

    print("\n========== ACTIVE REPOSITORY COMMIT ==========", flush=True)

    subprocess.run(
        ["git", "log", "-1", "--oneline"],
        cwd=REPO_DIR,
        check=True,
    )

    # --------------------------------------------------------
    # REFRESH MODAL VOLUME
    # --------------------------------------------------------

    print("\n========== REFRESHING MODAL VOLUME ==========", flush=True)

    volume.reload()

    checkpoint_dir = Path(VOL_DIR) / "checkpoints"

    checkpoints = show_checkpoints(checkpoint_dir)

    if checkpoints:
        latest = checkpoints[-1]
        print(
            f"\nLatest available checkpoint: {latest.name}",
            flush=True,
        )
    else:
        print(
            "\nWARNING: No existing checkpoints found.",
            flush=True,
        )

    # --------------------------------------------------------
    # ENVIRONMENT CONFIGURATION
    # --------------------------------------------------------

    env = os.environ.copy()

    env.update({

        "HF_HOME": f"{VOL_DIR}/hf-cache",
        "HF_HUB_CACHE": f"{VOL_DIR}/hf-cache/hub",
        "HF_DATASETS_CACHE": f"{VOL_DIR}/hf-cache/datasets",

        "QWEN_PRECISION": "bf16",
        "QWEN_GRADIENT_CHECKPOINTING": "true",
        "QWEN_ENABLE_THINKING": "false",

        "QWEN_EARLY_STOPPING_PATIENCE": "0",
        "QWEN_LOAD_BEST_MODEL_AT_END": "false",
        "QWEN_SAVE_TOTAL_LIMIT": "2",

        "QWEN_DATA_DIR": f"{VOL_DIR}/data/indic-align",
        "QWEN_OUTPUT_DIR": f"{VOL_DIR}/checkpoints",
        "QWEN_FINAL_DIR": f"{VOL_DIR}/final",
        "QWEN_EVAL_OUTPUT_DIR": f"{VOL_DIR}/evaluation",

        "QWEN_MAX_STEPS": "60000",

    })

    # --------------------------------------------------------
    # TRAINING COMMAND
    # --------------------------------------------------------

    command = [
        "bash",
        "run_pipeline.sh",

        "--pull-from-hub", DATASET_REPO,
        "--model", MODEL,

        "--data-dir", f"{VOL_DIR}/data/indic-align",
        "--ckpt-dir", f"{VOL_DIR}/checkpoints",
        "--final-dir", f"{VOL_DIR}/final",
        "--eval-dir", f"{VOL_DIR}/evaluation",

        "--max-length", "8192",
        "--epochs", "1",

        "--batch-size", "2",
        "--eval-batch-size", "1",
        "--grad-accum", "1",

        "--eval-steps", "10000",
        "--save-steps", "10000",
        "--eval-max-samples", "1024",
    ]

    # --------------------------------------------------------
    # EXECUTE TRAINING PIPELINE
    # --------------------------------------------------------

    try:

        print("\n========== STARTING QWEN3 TRAINING ==========", flush=True)

        print(f"Model: {MODEL}", flush=True)
        print("GPU: NVIDIA L40S", flush=True)
        print("Sequence length: 8192", flush=True)
        print("Precision: BF16", flush=True)
        print("Max steps: 60000", flush=True)
        print("Save interval: 10000", flush=True)
        print("Evaluation interval: 10000", flush=True)

        print("\n========== EXECUTING PIPELINE ==========", flush=True)

        subprocess.run(
            command,
            cwd=REPO_DIR,
            env=env,
            check=True,
        )

        print("\n========== PIPELINE COMPLETED ==========", flush=True)

    except subprocess.CalledProcessError as exc:

        print(
            f"\nPIPELINE FAILED: exit code {exc.returncode}",
            flush=True,
        )

        print("\n========== ALL PIPELINE LOGS ==========", flush=True)

        log_dir = Path(REPO_DIR) / "logs"

        if log_dir.exists():

            for log_file in sorted(log_dir.rglob("*.log")):

                print(
                    f"\n========== {log_file} ==========",
                    flush=True,
                )

                with open(log_file, "r", errors="replace") as f:
                    print(f.read()[-15000:], flush=True)

        raise

    finally:

        print(
            "\n========== COMMITTING MODAL VOLUME ==========",
            flush=True,
        )

        volume.commit()

        print("Volume commit completed.", flush=True)



# LOCAL ENTRYPOINTS

@app.local_entrypoint()
def main():

    call = train.spawn()

    print("\n" + "=" * 60)
    print("REMOTE TRAINING JOB SUBMITTED")
    print(f"Call ID: {call.object_id}")
    print("=" * 60)


# @app.local_entrypoint()
# def push():

#     call = push_latest_checkpoint.spawn()

#     print("\n" + "=" * 60)
#     print("CHECKPOINT BACKUP JOB SUBMITTED")
#     print(f"Call ID: {call.object_id}")
#     print("=" * 60)
