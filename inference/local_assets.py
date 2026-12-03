"""Repository-local assets prepared once by scripts/download_assets.py.

A manifest activates local-only model/data loading. Missing assets fail with an
actionable error rather than starting a download in the middle of a benchmark.
This module deliberately has no third-party imports at module scope.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
ASSETS_ENV = "RECURSIVEMAS_ASSETS_DIR"
MANIFEST_NAME = "manifest.json"

DATASET_SPECS = {
    "math500": ("HuggingFaceH4/MATH-500", None, "test"),
    "medqa": ("GBaker/MedQA-USMLE-4-options", None, "test"),
    "gpqa": ("Idavidrein/gpqa", "gpqa_diamond", "train"),
    "mbppplus": ("evalplus/mbppplus", None, "test"),
    "aime25": ("math-ai/aime25", None, "test"),
    "aime26": ("MathArena/aime_2026", None, "train"),
    "livecodebench": ("livecodebench/code_generation_lite", None, "test"),
    "bamboogle": ("chiayewken/bamboogle", None, "test"),
    "hotpotqa": ("hotpotqa/hotpot_qa", "distractor", "validation"),
}
LCB_FILES = ["test.jsonl", "test2.jsonl", "test3.jsonl", "test4.jsonl", "test5.jsonl", "test6.jsonl"]


def assets_root() -> Path:
    value = os.environ.get(ASSETS_ENV)
    return Path(value).expanduser().resolve() if value else REPO_ROOT / "local_assets"


def dataset_key(repo_id: str, config: str | None, split: str) -> str:
    return json.dumps([repo_id, config, split], separators=(",", ":"))


def hub_file_key(repo_id: str, filename: str, repo_type: str = "dataset") -> str:
    return json.dumps([repo_type, repo_id, filename], separators=(",", ":"))


def read_manifest(root: Path | None = None) -> dict | None:
    path = (root or assets_root()) / MANIFEST_NAME
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema_version") != 1:
        raise ValueError(f"Unsupported local asset manifest: {path}")
    return data


def asset_path(root: Path, relative: str) -> Path:
    root = root.resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Asset path escapes the asset directory: {relative}")
    return path


def inventory(path: Path) -> dict[str, int]:
    if path.is_file():
        return {".": path.stat().st_size}
    return {str(p.relative_to(path).as_posix()): p.stat().st_size
            for p in sorted(path.rglob("*"))
            if p.is_file() and ".cache" not in p.relative_to(path).parts
            and "_plain_model_view" not in p.relative_to(path).parts}


def checked_path(root: Path, record: dict) -> Path:
    path = asset_path(root, record["path"])
    if not path.exists() or not record.get("files"):
        raise FileNotFoundError(f"Incomplete local asset: {path}. Run scripts/download_assets.py again.")
    for relative, size in record["files"].items():
        item = path if relative == "." else asset_path(path, relative)
        if not item.is_file() or item.stat().st_size != size:
            raise FileNotFoundError(f"Missing or incomplete local asset file: {item}. Run scripts/download_assets.py again.")
    return path


def configure_runtime() -> None:
    """Call before importing Hugging Face so offline constants are initialized correctly."""
    if read_manifest() is not None:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["HF_DATASETS_OFFLINE"] = "1"


def prepared_model(repo_id: str) -> Path | None:
    manifest = read_manifest()
    if manifest is None:
        return None
    record = manifest.get("models", {}).get(repo_id)
    if record is None:
        raise FileNotFoundError(f"Model {repo_id!r} was not prepared under {assets_root()}. "
                                "Run scripts/download_assets.py --styles <style> first.")
    return checked_path(assets_root(), record)


def prepared_medqa(split: str | None = None) -> Path | None:
    manifest = read_manifest()
    if manifest is None:
        return None
    selection = manifest.get("medqa_selection")
    if selection:
        if selection["source"] == "full":
            requested = split or selection["split"]
            record = manifest.get("medqa_splits", {}).get(requested)
            if record is None:
                raise FileNotFoundError(f"Full MedQA split {requested!r} was not prepared. Run "
                                        f"scripts/download_assets.py --datasets_only --datasets medqa --dataset_split {requested}.")
        else:
            record = manifest.get("bundled", {}).get("medqa")
            if record is None:
                raise FileNotFoundError("Bundled MedQA was not prepared. Run scripts/download_assets.py --preset light.")
        return checked_path(assets_root(), record)
    record = manifest.get("evaluation_files", {}).get("medqa")
    if record and record.get("variant") == "full" and split:
        record = manifest.get("medqa_splits", {}).get(split)
        if record is None:
            raise FileNotFoundError(f"MedQA split {split!r} was not prepared. Run "
                                    f"scripts/download_assets.py --datasets_only --datasets medqa --dataset_split {split}.")
    if record is None:
        record = manifest.get("bundled", {}).get("medqa")
    return checked_path(assets_root(), record) if record else None


def load_dataset(path, name=None, **kwargs):
    manifest = read_manifest()
    if manifest is not None:
        split = kwargs.get("split")
        key = dataset_key(str(path), name, split)
        record = manifest.get("datasets", {}).get(key)
        if record is None:
            raise FileNotFoundError(f"Dataset {path!r}, config={name!r}, split={split!r} was not prepared. "
                                    "Run scripts/download_assets.py --datasets <dataset> first.")
        local = checked_path(assets_root(), record)
        from datasets import load_from_disk
        return load_from_disk(str(local))
    from datasets import load_dataset as online_load_dataset
    return online_load_dataset(path, name, **kwargs)


def hf_hub_download(repo_id, filename, repo_type="model", **kwargs):
    manifest = read_manifest()
    if manifest is not None:
        record = manifest.get("hub_files", {}).get(hub_file_key(repo_id, filename, repo_type))
        if record is None:
            raise FileNotFoundError(f"Dataset file {repo_id}/{filename} was not prepared. "
                                    "Run scripts/download_assets.py --datasets livecodebench first.")
        return str(checked_path(assets_root(), record))
    from huggingface_hub import hf_hub_download as online_download
    return online_download(repo_id=repo_id, filename=filename, repo_type=repo_type, **kwargs)
