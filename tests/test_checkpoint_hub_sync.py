"""Unit tests for training.hub_sync HF checkpoint & model push/pull helpers."""

import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from transformers.trainer_utils import get_last_checkpoint

from training.hub_sync import (
    HubCheckpointSyncCallback,
    main as hub_sync_main,
    pull_checkpoint_from_hub,
    push_checkpoint_to_hub,
    push_final_model_to_hub,
    resolve_local_checkpoint,
)


def _create_fake_checkpoint(folder: Path, step: int, with_optimizer: bool = True):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_text('{"model_type": "qwen3"}', encoding="utf-8")
    (folder / "model.safetensors").write_bytes(b"fake-weights")
    (folder / "trainer_state.json").write_text(
        json.dumps({"global_step": step, "epoch": 0.5}),
        encoding="utf-8",
    )
    if with_optimizer:
        (folder / "optimizer.pt").write_bytes(b"fake-opt")
        (folder / "scheduler.pt").write_bytes(b"fake-sched")


class CheckpointHubSyncTests(unittest.TestCase):
    def test_push_latest_and_specific_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            ckpt_dir = Path(tmp_dir) / "ckpts"
            _create_fake_checkpoint(ckpt_dir / "checkpoint-1000", 1000)
            _create_fake_checkpoint(ckpt_dir / "checkpoint-2000", 2000)

            mock_api = MagicMock()
            with patch("training.hub_sync.HfApi", return_value=mock_api):
                res_latest = push_checkpoint_to_hub(
                    repo_id="user/qwen3-ckpts",
                    ckpt_dir=ckpt_dir,
                    checkpoint="latest",
                    private=True,
                    token="hf_test",
                )

            self.assertEqual(res_latest["path_in_repo"], "checkpoint-2000")
            mock_api.create_repo.assert_called_once_with(
                repo_id="user/qwen3-ckpts",
                repo_type="model",
                private=True,
                exist_ok=True,
            )
            upload_kwargs = mock_api.upload_folder.call_args.kwargs
            self.assertEqual(Path(upload_kwargs["folder_path"]), ckpt_dir / "checkpoint-2000")
            self.assertEqual(upload_kwargs["path_in_repo"], "checkpoint-2000")
            self.assertEqual(upload_kwargs["repo_type"], "model")

            mock_api.reset_mock()
            with patch("training.hub_sync.HfApi", return_value=mock_api):
                res_1000 = push_checkpoint_to_hub(
                    repo_id="user/qwen3-ckpts",
                    ckpt_dir=ckpt_dir,
                    checkpoint="1000",
                    path_in_repo="runs/exp1",
                    private=False,
                    token="hf_test",
                )

            self.assertEqual(res_1000["path_in_repo"], "runs/exp1/checkpoint-1000")
            self.assertEqual(
                Path(mock_api.upload_folder.call_args.kwargs["folder_path"]),
                ckpt_dir / "checkpoint-1000",
            )
            self.assertEqual(
                mock_api.upload_folder.call_args.kwargs["path_in_repo"],
                "runs/exp1/checkpoint-1000",
            )

    def test_push_all_and_push_final_model(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            ckpt_dir = root / "ckpts"
            _create_fake_checkpoint(ckpt_dir / "checkpoint-500", 500)
            final_dir = root / "final"
            _create_fake_checkpoint(final_dir, 500, with_optimizer=False)

            mock_api = MagicMock()
            with patch("training.hub_sync.HfApi", return_value=mock_api):
                res_all = push_checkpoint_to_hub(
                    repo_id="user/qwen3-ckpts",
                    ckpt_dir=ckpt_dir,
                    checkpoint="all",
                    token="hf_test",
                )
            self.assertEqual(res_all["path_in_repo"], "")
            self.assertIsNone(mock_api.upload_folder.call_args.kwargs["path_in_repo"])

            mock_api.reset_mock()
            with patch("training.hub_sync.HfApi", return_value=mock_api):
                res_final = push_final_model_to_hub(
                    repo_id="user/qwen3-final",
                    final_dir=final_dir,
                    private=False,
                    token="hf_test",
                )
            self.assertEqual(res_final["path_in_repo"], "")
            self.assertEqual(Path(mock_api.upload_folder.call_args.kwargs["folder_path"]), final_dir)
            self.assertIsNone(mock_api.upload_folder.call_args.kwargs["path_in_repo"])

    def test_pull_latest_checkpoint_for_get_last_checkpoint_and_reuse(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_dir = Path(tmp_dir) / "ckpts"
            mock_api = MagicMock()
            mock_api.list_repo_files.return_value = [
                "README.md",
                "checkpoint-1000/trainer_state.json",
                "checkpoint-1000/model.safetensors",
                "checkpoint-2000/trainer_state.json",
                "checkpoint-2000/model.safetensors",
                "checkpoint-2000/optimizer.pt",
            ]

            def fake_snapshot_download(**kwargs):
                local_dir = Path(kwargs["local_dir"])
                _create_fake_checkpoint(local_dir / "checkpoint-2000", 2000)
                return str(local_dir)

            with (
                patch("training.hub_sync.HfApi", return_value=mock_api),
                patch("training.hub_sync.snapshot_download", side_effect=fake_snapshot_download) as mock_dl,
            ):
                pulled_path = pull_checkpoint_from_hub(
                    repo_id="user/qwen3-ckpts",
                    output_dir=out_dir,
                    checkpoint="latest",
                    token="hf_test",
                )

            self.assertEqual(pulled_path, out_dir / "checkpoint-2000")
            self.assertEqual(
                mock_dl.call_args.kwargs["allow_patterns"],
                ["checkpoint-2000/**"],
            )
            self.assertEqual(
                Path(get_last_checkpoint(str(out_dir))),
                out_dir / "checkpoint-2000",
            )

            # Second pull without force should skip snapshot_download
            with (
                patch("training.hub_sync.HfApi", return_value=mock_api),
                patch("training.hub_sync.snapshot_download") as mock_dl_skip,
            ):
                reused_path = pull_checkpoint_from_hub(
                    repo_id="user/qwen3-ckpts",
                    output_dir=out_dir,
                    checkpoint="latest",
                    force=False,
                )
            self.assertEqual(reused_path, out_dir / "checkpoint-2000")
            mock_dl_skip.assert_not_called()

    def test_pull_nested_checkpoint_moves_to_top_level_ckpt_dir(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_dir = Path(tmp_dir) / "ckpts"
            mock_api = MagicMock()
            mock_api.list_repo_files.return_value = [
                "runs/exp1/checkpoint-1500/trainer_state.json",
                "runs/exp1/checkpoint-1500/model.safetensors",
            ]

            def fake_snapshot_download(**kwargs):
                local_dir = Path(kwargs["local_dir"])
                _create_fake_checkpoint(local_dir / "runs" / "exp1" / "checkpoint-1500", 1500)
                return str(local_dir)

            with (
                patch("training.hub_sync.HfApi", return_value=mock_api),
                patch("training.hub_sync.snapshot_download", side_effect=fake_snapshot_download),
            ):
                pulled_path = pull_checkpoint_from_hub(
                    repo_id="user/qwen3-ckpts",
                    output_dir=out_dir,
                    path_in_repo="runs/exp1",
                    checkpoint="1500",
                )

            self.assertEqual(pulled_path, out_dir / "checkpoint-1500")
            self.assertEqual(
                Path(get_last_checkpoint(str(out_dir))),
                out_dir / "checkpoint-1500",
            )

    def test_pull_root_checkpoint_infers_step_for_auto_resume(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            out_dir = tmp / "ckpts"
            remote_state = tmp / "remote_trainer_state.json"
            remote_state.write_text(json.dumps({"global_step": 3200}), encoding="utf-8")

            mock_api = MagicMock()
            mock_api.list_repo_files.return_value = [
                "config.json",
                "model.safetensors",
                "trainer_state.json",
                "optimizer.pt",
            ]

            def fake_snapshot_download(**kwargs):
                _create_fake_checkpoint(Path(kwargs["local_dir"]), 3200)
                return kwargs["local_dir"]

            with (
                patch("training.hub_sync.HfApi", return_value=mock_api),
                patch("training.hub_sync.hf_hub_download", return_value=str(remote_state)),
                patch("training.hub_sync.snapshot_download", side_effect=fake_snapshot_download),
            ):
                pulled_path = pull_checkpoint_from_hub(
                    repo_id="user/qwen3-root-ckpt",
                    output_dir=out_dir,
                )

            self.assertEqual(pulled_path, out_dir / "checkpoint-3200")
            self.assertEqual(
                Path(get_last_checkpoint(str(out_dir))),
                out_dir / "checkpoint-3200",
            )

    def test_callback_on_save_and_error_handling(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            ckpt_dir = Path(tmp_dir) / "ckpts"
            _create_fake_checkpoint(ckpt_dir / "checkpoint-400", 400)

            callback = HubCheckpointSyncCallback(repo_id="user/qwen3-ckpts", fail_on_error=False)
            args = SimpleNamespace(output_dir=str(ckpt_dir), should_save=True)
            state = SimpleNamespace(global_step=400)
            control = SimpleNamespace()

            with patch("training.hub_sync.push_checkpoint_to_hub") as mock_push:
                callback.on_save(args, state, control)
                mock_push.assert_called_once()
                self.assertEqual(mock_push.call_args.kwargs["checkpoint"], "checkpoint-400")

            # Non-main rank should not upload
            args_non_main = SimpleNamespace(output_dir=str(ckpt_dir), should_save=False)
            with patch("training.hub_sync.push_checkpoint_to_hub") as mock_push:
                callback.on_save(args_non_main, state, control)
                mock_push.assert_not_called()

            # Network error with fail_on_error=False should warn, not crash training
            with patch("training.hub_sync.push_checkpoint_to_hub", side_effect=RuntimeError("network blip")):
                callback.on_save(args, state, control)

    def test_missing_checkpoint_errors_and_cli_dispatch(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            with self.assertRaises(FileNotFoundError):
                resolve_local_checkpoint(ckpt_dir=Path(tmp_dir) / "empty", checkpoint="latest")

            mock_api = MagicMock()
            mock_api.list_repo_files.return_value = ["README.md"]
            with patch("training.hub_sync.HfApi", return_value=mock_api):
                with self.assertRaises(FileNotFoundError):
                    pull_checkpoint_from_hub(repo_id="user/empty-repo", output_dir=tmp_dir)

            with (
                patch("training.hub_sync.pull_checkpoint_from_hub") as mock_pull,
                patch.object(
                    sys,
                    "argv",
                    [
                        "training.hub_sync",
                        "pull",
                        "--repo-id",
                        "user/qwen3-ckpts",
                        "--output-dir",
                        tmp_dir,
                        "--checkpoint",
                        "1000",
                        "--force",
                    ],
                ),
            ):
                hub_sync_main()
            mock_pull.assert_called_once()
            self.assertEqual(mock_pull.call_args.kwargs["checkpoint"], "1000")
            self.assertTrue(mock_pull.call_args.kwargs["force"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
