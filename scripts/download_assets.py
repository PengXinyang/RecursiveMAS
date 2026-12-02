#!/usr/bin/env python3
"""Download reference models/adapters and eval datasets once; requires no torch.

Default: Sequential-Light + MATH500 + bundled MedQA. Re-running skips verified
completed assets; Hugging Face handles resuming interrupted model downloads.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import sys
import uuid

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "inference"))
from load_from_repo import STYLE_SPECS
from local_assets import (ASSETS_ENV, DATASET_SPECS, LCB_FILES, MANIFEST_NAME, assets_root,
                          asset_path, checked_path, dataset_key, hub_file_key, inventory, read_manifest)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--styles", nargs="+", choices=list(STYLE_SPECS), default=["sequential_light"])
    parser.add_argument("--datasets", nargs="+", choices=list(DATASET_SPECS), default=["math500", "medqa"])
    parser.add_argument("--assets_dir", type=Path, default=None,
                        help="Default: repo/local_assets, or RECURSIVEMAS_ASSETS_DIR.")
    parser.add_argument("--proxy", default=None, help="Optional HTTP proxy, e.g. http://127.0.0.1:7890.")
    parser.add_argument("--max_workers", type=int, default=4)
    parser.add_argument("--dataset_split", default=None, help="Override the split for all selected datasets.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--datasets_only", action="store_true")
    group.add_argument("--models_only", action="store_true")
    parser.add_argument("--dry_run", action="store_true", help="Print the plan without downloads or third-party imports.")
    return parser


def build_plan(args):
    models = {}
    if not args.datasets_only:
        for style in args.styles:
            for role, repo in STYLE_SPECS[style]["repos"].items():
                models.setdefault(str(repo), []).append(f"{style}:{role}")
    datasets = []
    if not args.models_only:
        for name in dict.fromkeys(args.datasets):
            repo, config, default_split = DATASET_SPECS[name]
            datasets.append({"name": name, "repo_id": repo, "config": config,
                             "split": args.dataset_split or default_split})
    return {"models": models, "datasets": datasets}


def write_manifest(root, manifest):
    manifest["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
    temporary = root / f".manifest-{uuid.uuid4().hex}.tmp"
    temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(root / MANIFEST_NAME)


def is_ready(root, record):
    if record is None:
        return False
    try:
        checked_path(root, record)
        return True
    except FileNotFoundError:
        return False


def make_record(root, path, **metadata):
    files = inventory(path)
    if not files:
        raise ValueError(f"Downloaded asset is empty: {path}")
    return {"path": path.relative_to(root).as_posix(), "files": files, **metadata}


def prepare(args, *, snapshot_download=None, load_dataset=None, hub_download=None):
    if args.max_workers <= 0:
        raise ValueError("--max_workers must be positive.")
    root = args.assets_dir.expanduser().resolve() if args.assets_dir else assets_root()
    plan = build_plan(args)
    for spec in plan["datasets"]:
        asset_path(root, f"datasets/{spec['name']}/{spec['split']}")
    print(json.dumps({"assets_dir": str(root), **plan}, ensure_ascii=False, indent=2))
    if args.dry_run:
        return plan
    if args.proxy:
        os.environ["HTTP_PROXY"] = args.proxy
        os.environ["HTTPS_PROXY"] = args.proxy
    # Preparation is explicitly online, even if the parent shell was used for an
    # offline benchmark. Runtime processes enable offline mode from the manifest.
    os.environ["HF_HUB_OFFLINE"] = "0"
    os.environ["HF_DATASETS_OFFLINE"] = "0"
    root.mkdir(parents=True, exist_ok=True)
    manifest = read_manifest(root) or {"schema_version": 1, "models": {}, "datasets": {}, "bundled": {}, "hub_files": {}}
    for section in ("models", "datasets", "bundled", "hub_files"):
        manifest.setdefault(section, {})
    # Even an interrupted first download should leave runtime in local-only mode.
    write_manifest(root, manifest)

    for repo, roles in plan["models"].items():
        if is_ready(root, manifest["models"].get(repo)):
            print(f"[ready] model {repo}")
            continue
        if snapshot_download is None:
            from huggingface_hub import snapshot_download
        destination = root / "models" / repo
        snapshot_download(repo_id=repo, repo_type="model", local_dir=str(destination), max_workers=args.max_workers)
        manifest["models"][repo] = make_record(root, destination, repo_id=repo, roles=roles)
        write_manifest(root, manifest)
        print(f"[saved] model {repo}")

    for spec in plan["datasets"]:
        name, repo, config, split = (spec[k] for k in ("name", "repo_id", "config", "split"))
        if name == "medqa":
            if is_ready(root, manifest["bundled"].get(name)):
                print("[ready] bundled MedQA")
                continue
            source = REPO_ROOT / "inference" / "dataset" / "medqa.json"
            destination = root / "datasets" / "medqa" / "medqa.json"
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)
            manifest["bundled"][name] = make_record(root, destination, source="repository/inference/dataset/medqa.json")
        elif name == "livecodebench":
            for filename in LCB_FILES:
                key = hub_file_key(repo, filename, "dataset")
                if is_ready(root, manifest["hub_files"].get(key)):
                    print(f"[ready] {name}/{filename}")
                    continue
                if hub_download is None:
                    from huggingface_hub import hf_hub_download as hub_download
                destination_dir = root / "datasets" / name
                downloaded = Path(hub_download(repo_id=repo, filename=filename, repo_type="dataset", local_dir=str(destination_dir)))
                manifest["hub_files"][key] = make_record(root, downloaded, repo_id=repo, filename=filename)
                write_manifest(root, manifest)
        else:
            key = dataset_key(repo, config, split)
            if is_ready(root, manifest["datasets"].get(key)):
                print(f"[ready] dataset {name}/{split}")
                continue
            if load_dataset is None:
                from datasets import load_dataset
            dataset = load_dataset(repo, config, split=split)
            if not len(dataset):
                raise ValueError(f"Dataset {name}/{split} is empty.")
            destination = root / "datasets" / name / split
            destination.parent.mkdir(parents=True, exist_ok=True)
            dataset.save_to_disk(str(destination))
            manifest["datasets"][key] = make_record(root, destination, repo_id=repo, config=config, split=split, rows=len(dataset))
        write_manifest(root, manifest)
        print(f"[saved] dataset {name}")

    print(f"Ready: {root / MANIFEST_NAME}")
    if root != REPO_ROOT / "local_assets":
        print(f"Set {ASSETS_ENV}={root} when running inference.")
    print("Prepared resources are ready for local loading.")
    if plan["models"]:
        print("The prepared reference checkpoints are resolved automatically; --ckpt_override is unnecessary for them.")
    return manifest


def main():
    args = build_parser().parse_args()
    try:
        prepare(args)
    except ModuleNotFoundError as exc:
        raise SystemExit(f"Missing dependency {exc.name!r}. Install huggingface-hub and datasets in this environment.") from exc


if __name__ == "__main__":
    main()
