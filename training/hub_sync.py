"""Push and pull training checkpoints / final models between local storage and Hugging Face Hub."""

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import tempfile

from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from transformers import TrainerCallback
from transformers.trainer_utils import get_last_checkpoint

from config import FINAL_DIR, OUTPUT_DIR

_CHECKPOINT_DIR_RE = re.compile(r"^checkpoint-(\d+)$")
_CHECKPOINT_MARKERS = {
    "trainer_state.json",
    "config.json",
    "model.safetensors",
    "model.safetensors.index.json",
    "pytorch_model.bin",
    "pytorch_model.bin.index.json",
    "adapter_model.safetensors",
    "adapter_model.bin",
    "optimizer.pt",
    "scheduler.pt",
    "training_args.bin",
}
_DEFAULT_IGNORE_PATTERNS = ["*.tmp", "*.lock", "__pycache__/**", ".git/**"]


def _resolve_hf_token(explicit_token=None):
    token = (
        explicit_token
        or os.getenv("HF_TOKEN")
        or os.getenv("HUGGINGFACE_HUB_TOKEN")
        or ""
    ).strip()
    return token or None


def _normalize_repo_id(repo_id):
    cleaned = (repo_id or "").strip() if isinstance(repo_id, str) else str(repo_id or "").strip()
    if not cleaned:
        raise ValueError("repo_id is required (e.g. 'username/qwen3-indic-ckpts').")
    return cleaned


def _normalize_subpath(path_in_repo):
    if not path_in_repo:
        return ""
    return "/".join(part for part in str(path_in_repo).strip().strip("/").split("/") if part)


def _parse_checkpoint_step(name):
    match = _CHECKPOINT_DIR_RE.match(name)
    return int(match.group(1)) if match else None


def is_checkpoint_dir(path):
    """Return True when path is an existing directory containing checkpoint or model artifacts."""
    p = Path(path)
    if not p.is_dir():
        return False
    entries = {item.name for item in p.iterdir()}
    return bool(entries & _CHECKPOINT_MARKERS)


def list_local_checkpoints(ckpt_dir=OUTPUT_DIR):
    """Return local checkpoint-<step> subdirectories sorted by ascending step."""
    root = Path(ckpt_dir)
    if not root.is_dir():
        return []
    found = []
    for entry in root.iterdir():
        if entry.is_dir():
            step = _parse_checkpoint_step(entry.name)
            if step is not None and is_checkpoint_dir(entry):
                found.append((step, entry))
    found.sort(key=lambda pair: pair[0])
    return [entry for _, entry in found]


def resolve_local_checkpoint(ckpt_dir=OUTPUT_DIR, checkpoint="latest"):
    """Resolve a local checkpoint directory ('latest', 'all', explicit step/name, or dir)."""
    root = Path(ckpt_dir)
    spec = "latest" if checkpoint is None or not str(checkpoint).strip() else str(checkpoint).strip()

    if spec.lower() == "all":
        if not root.is_dir():
            raise FileNotFoundError(f"Checkpoint directory does not exist: {root}")
        if not list_local_checkpoints(root) and not is_checkpoint_dir(root):
            raise FileNotFoundError(
                f"No checkpoints or saved model files found in '{root}'."
            )
        return root

    if spec.lower() == "latest":
        if root.is_dir():
            last_ckpt = get_last_checkpoint(str(root))
            if last_ckpt and is_checkpoint_dir(last_ckpt):
                return Path(last_ckpt)
            local_ckpts = list_local_checkpoints(root)
            if local_ckpts:
                return local_ckpts[-1]
        if is_checkpoint_dir(root):
            return root
        raise FileNotFoundError(
            f"No checkpoint found in '{root}'. "
            "Ensure training saved a checkpoint-<step> directory or pass --ckpt-dir to a valid folder."
        )

    candidates = []
    spec_path = Path(spec)
    if spec_path.is_dir():
        candidates.append(spec_path)
    candidates.append(root / spec)
    if spec.isdigit():
        candidates.append(root / f"checkpoint-{spec}")

    for candidate in candidates:
        if is_checkpoint_dir(candidate):
            return candidate

    available = [p.name for p in list_local_checkpoints(root)]
    raise FileNotFoundError(
        f"Requested checkpoint '{spec}' not found under '{root}'. "
        f"Available checkpoints: {available}"
    )


def _discover_remote_checkpoints(repo_files, prefix=""):
    """Find (step, remote_dir, name) tuples for checkpoint-<step> folders in a HF repo."""
    prefix_parts = [p for p in prefix.split("/") if p] if prefix else []
    direct = {}
    nested = {}

    for rel_path in repo_files:
        parts = [p for p in rel_path.strip("/").split("/") if p]
        if prefix_parts:
            if len(parts) <= len(prefix_parts) or parts[: len(prefix_parts)] != prefix_parts:
                continue
            rel_parts = parts[len(prefix_parts) :]
        else:
            rel_parts = parts

        if len(rel_parts) >= 2:
            step = _parse_checkpoint_step(rel_parts[0])
            if step is not None:
                remote_dir = "/".join(prefix_parts + [rel_parts[0]])
                direct[remote_dir] = (step, remote_dir, rel_parts[0])
                continue

        for idx, segment in enumerate(rel_parts[:-1]):
            step = _parse_checkpoint_step(segment)
            if step is not None:
                remote_dir = "/".join(prefix_parts + rel_parts[: idx + 1])
                nested[remote_dir] = (step, remote_dir, segment)

    chosen = direct if direct else nested
    return sorted(chosen.values(), key=lambda item: (item[0], item[1]))


def _has_root_checkpoint_files(repo_files, prefix=""):
    prefix_parts = [p for p in prefix.split("/") if p] if prefix else []
    for rel_path in repo_files:
        parts = [p for p in rel_path.strip("/").split("/") if p]
        if prefix_parts:
            if len(parts) != len(prefix_parts) + 1 or parts[: len(prefix_parts)] != prefix_parts:
                continue
            filename = parts[-1]
        elif len(parts) == 1:
            filename = parts[0]
        else:
            continue
        if filename in _CHECKPOINT_MARKERS:
            return True
    return False


def _read_remote_global_step(
    repo_id,
    prefix="",
    token=None,
    revision=None,
    cache_dir=None,
):
    trainer_state_rel = f"{prefix}/trainer_state.json" if prefix else "trainer_state.json"
    try:
        local_state = hf_hub_download(
            repo_id=repo_id,
            filename=trainer_state_rel,
            repo_type="model",
            revision=revision,
            cache_dir=cache_dir,
            token=token,
        )
        with open(local_state, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        step = data.get("global_step")
        if step is not None:
            return int(step)
    except Exception:
        pass
    return 0


def push_checkpoint_to_hub(
    repo_id,
    ckpt_dir=OUTPUT_DIR,
    checkpoint="latest",
    path_in_repo=None,
    private=True,
    token=None,
    revision=None,
    at_root=False,
    commit_message=None,
    allow_patterns=None,
    ignore_patterns=None,
):
    """Upload a training checkpoint (or saved model dir) to a Hugging Face Hub model repository."""
    repo_id = _normalize_repo_id(repo_id)
    target_path = resolve_local_checkpoint(ckpt_dir=ckpt_dir, checkpoint=checkpoint)
    clean_prefix = _normalize_subpath(path_in_repo)
    spec = "latest" if checkpoint is None or not str(checkpoint).strip() else str(checkpoint).strip().lower()

    if at_root or spec == "all":
        remote_subpath = clean_prefix
    elif _parse_checkpoint_step(target_path.name) is not None:
        remote_subpath = f"{clean_prefix}/{target_path.name}" if clean_prefix else target_path.name
    else:
        remote_subpath = clean_prefix

    resolved_token = _resolve_hf_token(token)
    api = HfApi(token=resolved_token)
    api.create_repo(
        repo_id=repo_id,
        repo_type="model",
        private=private,
        exist_ok=True,
    )

    msg = commit_message or (
        f"Upload {target_path.name}"
        if remote_subpath
        else f"Upload model/checkpoint from {target_path.name}"
    )
    effective_ignore = _DEFAULT_IGNORE_PATTERNS if ignore_patterns is None else ignore_patterns
    remote_display = remote_subpath or "<repo-root>"
    print(
        f"[ckpt_hub_sync] Pushing '{target_path}' -> HF Hub '{repo_id}' "
        f"(path={remote_display}, private={private})...",
        flush=True,
    )

    api.upload_folder(
        folder_path=str(target_path),
        path_in_repo=remote_subpath or None,
        repo_id=repo_id,
        repo_type="model",
        revision=revision,
        commit_message=msg,
        allow_patterns=allow_patterns,
        ignore_patterns=effective_ignore,
    )

    print(
        f"[ckpt_hub_sync] Push complete: https://huggingface.co/{repo_id}",
        flush=True,
    )
    return {
        "repo_id": repo_id,
        "local_path": str(target_path),
        "path_in_repo": remote_subpath,
    }


def pull_checkpoint_from_hub(
    repo_id,
    output_dir=OUTPUT_DIR,
    checkpoint="latest",
    path_in_repo=None,
    token=None,
    revision=None,
    cache_dir=None,
    force=False,
):
    """Download a training checkpoint from HF Hub into output_dir ready for get_last_checkpoint."""
    repo_id = _normalize_repo_id(repo_id)
    output_path = Path(output_dir)
    clean_prefix = _normalize_subpath(path_in_repo)
    spec = "latest" if checkpoint is None or not str(checkpoint).strip() else str(checkpoint).strip()
    resolved_token = _resolve_hf_token(token)

    api = HfApi(token=resolved_token)
    repo_files = api.list_repo_files(
        repo_id=repo_id,
        repo_type="model",
        revision=revision,
    )
    remote_ckpts = _discover_remote_checkpoints(repo_files, prefix=clean_prefix)

    if spec.lower() == "all":
        if not remote_ckpts and not _has_root_checkpoint_files(repo_files, prefix=clean_prefix):
            raise FileNotFoundError(
                f"No checkpoint directories or model files found in HF repo '{repo_id}'"
                + (f" under '{clean_prefix}'." if clean_prefix else ".")
            )
        output_path.mkdir(parents=True, exist_ok=True)
        print(
            f"[ckpt_hub_sync] Pulling all checkpoints from '{repo_id}' into '{output_path}'...",
            flush=True,
        )
        if remote_ckpts and not clean_prefix:
            patterns = [f"{remote_dir}/**" for _, remote_dir, _ in remote_ckpts]
            if _has_root_checkpoint_files(repo_files, prefix=""):
                patterns.extend(["trainer_state.json", "*.json"])
            snapshot_download(
                repo_id=repo_id,
                repo_type="model",
                revision=revision,
                token=resolved_token,
                cache_dir=cache_dir,
                local_dir=str(output_path),
                allow_patterns=patterns,
            )
        else:
            with tempfile.TemporaryDirectory() as tmp_stage:
                patterns = [f"{clean_prefix}/**"] if clean_prefix else None
                snapshot_download(
                    repo_id=repo_id,
                    repo_type="model",
                    revision=revision,
                    token=resolved_token,
                    cache_dir=cache_dir,
                    local_dir=tmp_stage,
                    allow_patterns=patterns,
                )
                stage_root = Path(tmp_stage) / clean_prefix if clean_prefix else Path(tmp_stage)
                for item in stage_root.iterdir():
                    dest = output_path / item.name
                    if dest.exists():
                        if not force:
                            continue
                        if dest.is_dir():
                            shutil.rmtree(dest)
                        else:
                            dest.unlink()
                    if item.is_dir():
                        shutil.copytree(item, dest)
                    else:
                        shutil.copy2(item, dest)
        return output_path

    if remote_ckpts:
        if spec.lower() == "latest":
            _, selected_remote_dir, ckpt_name = remote_ckpts[-1]
        else:
            normalized_name = f"checkpoint-{spec}" if spec.isdigit() else Path(spec.strip("/")).name
            matches = [
                item
                for item in remote_ckpts
                if item[2] == normalized_name or item[1] == spec.strip("/")
            ]
            if not matches:
                available = [item[2] for item in remote_ckpts]
                raise FileNotFoundError(
                    f"Checkpoint '{spec}' not found in '{repo_id}'. Available remote checkpoints: {available}"
                )
            _, selected_remote_dir, ckpt_name = matches[-1]

        local_ckpt_dir = output_path / ckpt_name
        if not force and is_checkpoint_dir(local_ckpt_dir):
            print(
                f"[ckpt_hub_sync] Checkpoint already exists at '{local_ckpt_dir}'. "
                "Reusing local copy (pass --force to re-download).",
                flush=True,
            )
            return local_ckpt_dir

        output_path.mkdir(parents=True, exist_ok=True)
        print(
            f"[ckpt_hub_sync] Pulling '{repo_id}/{selected_remote_dir}' into '{local_ckpt_dir}'...",
            flush=True,
        )
        if selected_remote_dir == ckpt_name:
            if force and local_ckpt_dir.exists():
                shutil.rmtree(local_ckpt_dir)
            snapshot_download(
                repo_id=repo_id,
                repo_type="model",
                revision=revision,
                token=resolved_token,
                cache_dir=cache_dir,
                local_dir=str(output_path),
                allow_patterns=[f"{selected_remote_dir}/**"],
            )
        else:
            with tempfile.TemporaryDirectory() as tmp_stage:
                snapshot_download(
                    repo_id=repo_id,
                    repo_type="model",
                    revision=revision,
                    token=resolved_token,
                    cache_dir=cache_dir,
                    local_dir=tmp_stage,
                    allow_patterns=[f"{selected_remote_dir}/**"],
                )
                src_dir = Path(tmp_stage) / selected_remote_dir
                if local_ckpt_dir.exists():
                    shutil.rmtree(local_ckpt_dir)
                shutil.copytree(src_dir, local_ckpt_dir)

        if not is_checkpoint_dir(local_ckpt_dir):
            raise FileNotFoundError(
                f"Downloaded '{selected_remote_dir}' from '{repo_id}' to '{local_ckpt_dir}', "
                "but no valid checkpoint/model files were found."
            )
        print(f"[ckpt_hub_sync] Checkpoint ready at '{local_ckpt_dir.resolve()}'.", flush=True)
        return local_ckpt_dir

    # Fallback: checkpoint files were uploaded directly at repo root or under path_in_repo
    if not _has_root_checkpoint_files(repo_files, prefix=clean_prefix):
        raise FileNotFoundError(
            f"No checkpoint directories or checkpoint/model files found in HF repo '{repo_id}'"
            + (f" under '{clean_prefix}'." if clean_prefix else ".")
        )

    if spec.lower() not in {"latest", "root"}:
        if spec.isdigit():
            ckpt_name = f"checkpoint-{spec}"
        elif _parse_checkpoint_step(spec) is not None:
            ckpt_name = spec
        else:
            raise FileNotFoundError(
                f"Requested checkpoint '{spec}' not found in '{repo_id}' (repo only has root-level files)."
            )
    else:
        global_step = _read_remote_global_step(
            repo_id=repo_id,
            prefix=clean_prefix,
            token=resolved_token,
            revision=revision,
            cache_dir=cache_dir,
        )
        ckpt_name = f"checkpoint-{global_step}"

    local_ckpt_dir = output_path / ckpt_name
    if not force and is_checkpoint_dir(local_ckpt_dir):
        print(
            f"[ckpt_hub_sync] Checkpoint already exists at '{local_ckpt_dir}'. "
            "Reusing local copy (pass --force to re-download).",
            flush=True,
        )
        return local_ckpt_dir

    output_path.mkdir(parents=True, exist_ok=True)
    print(
        f"[ckpt_hub_sync] Pulling root checkpoint '{repo_id}' into '{local_ckpt_dir}'...",
        flush=True,
    )
    if not clean_prefix:
        if force and local_ckpt_dir.exists():
            shutil.rmtree(local_ckpt_dir)
        snapshot_download(
            repo_id=repo_id,
            repo_type="model",
            revision=revision,
            token=resolved_token,
            cache_dir=cache_dir,
            local_dir=str(local_ckpt_dir),
        )
    else:
        with tempfile.TemporaryDirectory() as tmp_stage:
            snapshot_download(
                repo_id=repo_id,
                repo_type="model",
                revision=revision,
                token=resolved_token,
                cache_dir=cache_dir,
                local_dir=tmp_stage,
                allow_patterns=[f"{clean_prefix}/**"],
            )
            src_dir = Path(tmp_stage) / clean_prefix
            if local_ckpt_dir.exists():
                shutil.rmtree(local_ckpt_dir)
            shutil.copytree(src_dir, local_ckpt_dir)

    if not is_checkpoint_dir(local_ckpt_dir):
        raise FileNotFoundError(
            f"Downloaded files from '{repo_id}' to '{local_ckpt_dir}', "
            "but no valid checkpoint/model files were found."
        )
    print(f"[ckpt_hub_sync] Checkpoint ready at '{local_ckpt_dir.resolve()}'.", flush=True)
    return local_ckpt_dir


def push_final_model_to_hub(
    repo_id,
    final_dir=FINAL_DIR,
    path_in_repo=None,
    private=True,
    token=None,
    revision=None,
    commit_message="Upload fine-tuned final model",
):
    """Upload the exported FINAL_DIR model and tokenizer to the root (or subpath) of an HF repo."""
    return push_checkpoint_to_hub(
        repo_id=repo_id,
        ckpt_dir=final_dir,
        checkpoint="latest",
        path_in_repo=path_in_repo,
        private=private,
        token=token,
        revision=revision,
        at_root=not bool(path_in_repo),
        commit_message=commit_message,
    )


class HubCheckpointSyncCallback(TrainerCallback):
    """Optional callback that uploads each newly saved checkpoint-<step> to HF Hub."""

    def __init__(
        self,
        repo_id,
        private=True,
        path_in_repo=None,
        token=None,
        revision=None,
        fail_on_error=False,
    ):
        self.repo_id = _normalize_repo_id(repo_id)
        self.private = private
        self.path_in_repo = path_in_repo
        self.token = token
        self.revision = revision
        self.fail_on_error = fail_on_error

    def on_save(self, args, state, control, **kwargs):
        if not getattr(args, "should_save", True):
            return control
        ckpt_name = f"checkpoint-{state.global_step}"
        ckpt_path = Path(args.output_dir) / ckpt_name
        if not is_checkpoint_dir(ckpt_path):
            return control
        try:
            push_checkpoint_to_hub(
                repo_id=self.repo_id,
                ckpt_dir=args.output_dir,
                checkpoint=ckpt_name,
                path_in_repo=self.path_in_repo,
                private=self.private,
                token=self.token,
                revision=self.revision,
                commit_message=f"Upload {ckpt_name} (step {state.global_step})",
            )
        except Exception as exc:
            if self.fail_on_error:
                raise
            print(
                f"[ckpt_hub_sync] Warning: failed to upload {ckpt_name} to '{self.repo_id}': {exc}",
                flush=True,
            )
        return control


def main():
    parser = argparse.ArgumentParser(
        description="Push/pull training checkpoints and models between local storage and Hugging Face Hub."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    push_p = sub.add_parser("push", help="Push a local checkpoint or saved model directory to HF Hub.")
    push_p.add_argument("--repo-id", required=True, help="HF model repo ID (e.g. user/qwen3-indic-ckpts)")
    push_p.add_argument("--ckpt-dir", default=OUTPUT_DIR, help="Local checkpoints or model directory")
    push_p.add_argument(
        "--checkpoint",
        default="latest",
        help="Which checkpoint to push: 'latest' (default), step number, 'checkpoint-<step>', or 'all'",
    )
    push_p.add_argument("--path-in-repo", default=None, help="Optional target folder prefix in HF repo")
    push_p.add_argument(
        "--at-root",
        action="store_true",
        help="Upload checkpoint contents directly to repo root instead of checkpoint-<step>/",
    )
    push_p.add_argument("--public", action="store_true", help="Create/update repo as public (default: private)")
    push_p.add_argument("--token", default=None, help="HF token (defaults to HF_TOKEN or cached login)")
    push_p.add_argument("--revision", default=None, help="Target branch/revision")
    push_p.add_argument("--commit-message", default=None, help="Custom Hub commit message")

    pull_p = sub.add_parser("pull", help="Pull a checkpoint from HF Hub into local --output-dir.")
    pull_p.add_argument("--repo-id", required=True, help="HF model repo ID (e.g. user/qwen3-indic-ckpts)")
    pull_p.add_argument("--output-dir", default=OUTPUT_DIR, help="Local checkpoints directory (--ckpt-dir)")
    pull_p.add_argument(
        "--checkpoint",
        default="latest",
        help="Which checkpoint to pull: 'latest' (default), step number, 'checkpoint-<step>', or 'all'",
    )
    pull_p.add_argument("--path-in-repo", default=None, help="Optional source folder prefix in HF repo")
    pull_p.add_argument("--token", default=None, help="HF token (defaults to HF_TOKEN or cached login)")
    pull_p.add_argument("--revision", default=None, help="Source branch/revision")
    pull_p.add_argument("--cache-dir", default=None, help="Optional HF Hub cache directory")
    pull_p.add_argument("--force", action="store_true", help="Re-download even if checkpoint already exists locally")

    args = parser.parse_args()
    if args.command == "push":
        push_checkpoint_to_hub(
            repo_id=args.repo_id,
            ckpt_dir=args.ckpt_dir,
            checkpoint=args.checkpoint,
            path_in_repo=args.path_in_repo,
            private=not args.public,
            token=args.token,
            revision=args.revision,
            at_root=args.at_root,
            commit_message=args.commit_message,
        )
    elif args.command == "pull":
        pull_checkpoint_from_hub(
            repo_id=args.repo_id,
            output_dir=args.output_dir,
            checkpoint=args.checkpoint,
            path_in_repo=args.path_in_repo,
            token=args.token,
            revision=args.revision,
            cache_dir=args.cache_dir,
            force=args.force,
        )


if __name__ == "__main__":
    main()
