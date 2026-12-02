"""Offline tests for preparation, resume, relocation and local-only routing."""
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "inference"))
import local_assets
import hf_resolver

spec = importlib.util.spec_from_file_location("download_assets", Path(__file__).with_name("download_assets.py"))
downloader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(downloader)


class SavedDataset:
    def __init__(self, rows=None):
        self.rows = rows or [{"problem": "1+1?", "answer": "2"}, {"problem": "2+2?", "answer": "4"}]

    def __len__(self):
        return len(self.rows)

    def save_to_disk(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        (path / "state.json").write_text(json.dumps(self.rows), encoding="utf-8")


def fake_snapshot(**kwargs):
    target = Path(kwargs["local_dir"])
    target.mkdir(parents=True, exist_ok=True)
    (target / "config.json").write_text("{}", encoding="utf-8")
    (target / "model.safetensors").write_bytes(b"test weights")
    return str(target)


def fake_hub_file(**kwargs):
    target = Path(kwargs["local_dir"]) / kwargs["filename"]
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text('{"question_id":"test"}\n', encoding="utf-8")
    return str(target)


def no_network(*args, **kwargs):
    raise AssertionError("Unexpected network/download call")


class AssetTests(unittest.TestCase):
    def setUp(self):
        # Packaged Windows app temp paths can already be ~180 characters long.
        self.test_root = REPO / ".cache" / "asset_tests"
        self.test_root.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(dir=self.test_root)
        self.root = Path(self.temporary.name) / "assets"
        self.environment = patch.dict(os.environ, {local_assets.ASSETS_ENV: str(self.root)})
        self.environment.start()
        self.quiet = contextlib.redirect_stdout(io.StringIO())
        self.quiet.__enter__()

    def tearDown(self):
        self.quiet.__exit__(None, None, None)
        self.environment.stop()
        assert Path(self.temporary.name).resolve().is_relative_to(self.test_root.resolve())
        self.temporary.cleanup()

    def args(self, *flags):
        return downloader.build_parser().parse_args(list(flags))

    def prepare(self, *flags, **backends):
        return downloader.prepare(self.args(*flags), **{
            "snapshot_download": fake_snapshot,
            "load_dataset": lambda *args, **kwargs: SavedDataset(),
            "hub_download": fake_hub_file,
            **backends,
        })

    def test_dry_run_requires_no_downloads_or_directories(self):
        plan = self.prepare("--dry_run", snapshot_download=no_network, load_dataset=no_network, hub_download=no_network)
        self.assertEqual(len(plan["models"]), 4)
        self.assertEqual([s["name"] for s in plan["datasets"]], ["math500", "medqa"])
        self.assertFalse(self.root.exists())

    def test_default_prepare_and_second_run_are_idempotent(self):
        manifest = self.prepare()
        self.assertEqual(len(manifest["models"]), 4)
        self.assertEqual(len(manifest["datasets"]), 1)
        self.assertIn("medqa", manifest["bundled"])
        # A second preparation must not even call a download backend.
        self.prepare(snapshot_download=no_network, load_dataset=no_network, hub_download=no_network)

    def test_runtime_uses_local_models_and_saved_dataset_only(self):
        manifest = self.prepare()
        dataset_module = types.ModuleType("datasets")
        dataset_module.load_from_disk = lambda path: json.loads((Path(path) / "state.json").read_text(encoding="utf-8"))
        dataset_module.load_dataset = no_network
        hub_module = types.ModuleType("huggingface_hub")
        hub_module.snapshot_download = no_network
        with patch.dict(sys.modules, {"datasets": dataset_module, "huggingface_hub": hub_module}):
            local_assets.configure_runtime()
            self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")
            self.assertEqual(os.environ["HF_DATASETS_OFFLINE"], "1")
            for repo in manifest["models"]:
                self.assertTrue(hf_resolver.snapshot_repo(repo).is_dir())
            rows = local_assets.load_dataset("HuggingFaceH4/MATH-500", None, split="test")
            self.assertEqual(rows[0]["answer"], "2")
            medqa = hf_resolver.resolve_medqa_dataset_arg("medqa", REPO / "inference")
            self.assertTrue(Path(medqa).is_relative_to(self.root))

    def test_missing_or_truncated_assets_fail_without_download(self):
        manifest = self.prepare()
        repo, record = next(iter(manifest["models"].items()))
        (self.root / record["path"] / "model.safetensors").write_bytes(b"truncated")
        with self.assertRaisesRegex(FileNotFoundError, "incomplete"):
            hf_resolver.snapshot_repo(repo)
        with self.assertRaisesRegex(FileNotFoundError, "not prepared"):
            local_assets.prepared_model("example/unprepared-model")
        with self.assertRaisesRegex(FileNotFoundError, "not prepared"):
            local_assets.load_dataset("HuggingFaceH4/MATH-500", None, split="train")

    def test_assets_remain_usable_after_copying_to_another_directory(self):
        manifest = self.prepare()
        relocated = Path(self.temporary.name) / "relocated"
        shutil.copytree(self.root, relocated)
        with patch.dict(os.environ, {local_assets.ASSETS_ENV: str(relocated)}):
            repo = next(iter(manifest["models"]))
            self.assertTrue(local_assets.prepared_model(repo).is_relative_to(relocated))
            self.assertTrue(local_assets.prepared_medqa().is_relative_to(relocated))

    def test_interrupted_preparation_preserves_completed_models(self):
        calls = []
        def interrupted(**kwargs):
            calls.append(kwargs["repo_id"])
            if len(calls) == 2:
                raise OSError("simulated interrupted download")
            return fake_snapshot(**kwargs)
        with self.assertRaisesRegex(OSError, "interrupted"):
            self.prepare(snapshot_download=interrupted)
        self.assertEqual(len(local_assets.read_manifest()["models"]), 1)
        resumed = []
        def resume(**kwargs):
            resumed.append(kwargs["repo_id"])
            return fake_snapshot(**kwargs)
        self.prepare(snapshot_download=resume)
        self.assertEqual(len(resumed), 3)
        self.assertNotIn(calls[0], resumed)

    def test_interrupted_first_download_already_disables_online_fallback(self):
        def interrupted(**kwargs):
            raise OSError("simulated first-download interruption")
        with self.assertRaisesRegex(OSError, "interruption"):
            self.prepare(snapshot_download=interrupted)
        self.assertEqual(local_assets.read_manifest()["models"], {})
        with self.assertRaisesRegex(FileNotFoundError, "not prepared"):
            hf_resolver.snapshot_repo("RecursiveMAS/Sequential-Light-Planner-Qwen3-1.7B")

    def test_special_datasets_match_runtime_requests(self):
        manifest = self.prepare("--datasets_only", "--datasets", "livecodebench", "mbppplus", "gpqa", "hotpotqa")
        self.assertFalse(manifest["models"])
        self.assertEqual(len(manifest["hub_files"]), 6)
        for filename in local_assets.LCB_FILES:
            path = local_assets.hf_hub_download("livecodebench/code_generation_lite", filename, repo_type="dataset")
            self.assertTrue(Path(path).is_file())
        self.assertIn(local_assets.dataset_key("Idavidrein/gpqa", "gpqa_diamond", "train"), manifest["datasets"])
        self.assertIn(local_assets.dataset_key("hotpotqa/hotpot_qa", "distractor", "validation"), manifest["datasets"])
        self.assertIn(local_assets.dataset_key("evalplus/mbppplus", None, "test"), manifest["datasets"])

    def test_existing_explicit_checkpoint_override_still_wins(self):
        self.prepare()
        custom = Path(self.temporary.name) / "custom_checkpoint"
        custom.mkdir()
        self.assertEqual(hf_resolver.snapshot_repo(str(custom)), custom.resolve())

    def test_without_manifest_legacy_online_resolution_is_preserved(self):
        hub_module = types.ModuleType("huggingface_hub")
        hub_module.snapshot_download = lambda **kwargs: str(Path(self.temporary.name))
        dataset_module = types.ModuleType("datasets")
        dataset_module.load_dataset = lambda path, name, **kwargs: (path, name, kwargs["split"])
        with patch.dict(sys.modules, {"datasets": dataset_module, "huggingface_hub": hub_module}):
            self.assertEqual(hf_resolver.snapshot_repo("example/model"), Path(self.temporary.name).resolve())
            self.assertEqual(local_assets.load_dataset("example/data", None, split="test"), ("example/data", None, "test"))

    def test_manifest_paths_cannot_escape_assets_directory(self):
        with self.assertRaisesRegex(ValueError, "escapes"):
            local_assets.asset_path(self.root, "../outside")


if __name__ == "__main__":
    unittest.main(verbosity=2)
