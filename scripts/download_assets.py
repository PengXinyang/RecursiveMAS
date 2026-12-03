#!/usr/bin/env python3
"""Download reference models/adapters and eval datasets once; requires no torch.

Default: all five system configurations and all nine evaluation datasets.
Use --preset light for the previous Sequential-Light/MATH500/bundled-MedQA set.
Re-running skips completed assets; failed downloads are reported and resumable.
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
    parser.add_argument("--preset", choices=["all", "light"], default="all")
    parser.add_argument("--styles", nargs="+", choices=list(STYLE_SPECS), default=None)
    parser.add_argument("--datasets", nargs="+", choices=list(DATASET_SPECS), default=None)
    parser.add_argument("--medqa_source", choices=["full", "bundled"], default=None,
                        help="Default: full four-option test set; light preset uses the bundled 300 examples.")
    parser.add_argument("--assets_dir", type=Path, default=None,
                        help="Default: repo/local_assets, or RECURSIVEMAS_ASSETS_DIR.")
    parser.add_argument("--proxy", default=None, help="Optional HTTP proxy, e.g. http://127.0.0.1:7890.")
    parser.add_argument("--max_workers", type=int, default=4)
    parser.add_argument("--dataset_split", default=None, help="Override the split for all selected datasets.")
    parser.add_argument("--fail_fast", action="store_true", help="Stop on the first failed asset instead of continuing.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--datasets_only", action="store_true")
    group.add_argument("--models_only", action="store_true")
    parser.add_argument("--dry_run", action="store_true", help="Print the plan without downloads or third-party imports.")
    return parser


def build_plan(args):
    styles = args.styles if args.styles is not None else (list(STYLE_SPECS) if args.preset == "all" else ["sequential_light"])
    selected_datasets = args.datasets if args.datasets is not None else (list(DATASET_SPECS) if args.preset == "all" else ["math500", "medqa"])
    medqa_source = args.medqa_source or ("full" if args.preset == "all" else "bundled")
    models = {}
    if not args.datasets_only:
        for style in dict.fromkeys(styles):
            for role, repo in STYLE_SPECS[style]["repos"].items():
                models.setdefault(str(repo), []).append(f"{style}:{role}")
    datasets = []
    if not args.models_only:
        for name in dict.fromkeys(selected_datasets):
            repo, config, default_split = DATASET_SPECS[name]
            spec = {"name": name, "repo_id": repo, "config": config,
                    "split": args.dataset_split or default_split}
            if name == "medqa":
                spec["source"] = medqa_source
                if medqa_source == "bundled":
                    spec["repo_id"] = None
            datasets.append(spec)
    return {"models": models, "datasets": datasets}


def write_manifest(root, manifest, filename=MANIFEST_NAME):
    manifest["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
    temporary = root / f".manifest-{uuid.uuid4().hex}.tmp"
    temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(root / filename)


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


def normalize_medqa(rows):
    """Convert the full A-D dataset to the existing offline evaluation JSON schema."""
    normalized = []
    for index, row in enumerate(rows):
        question, options = str(row.get("question", "")).strip(), row.get("options")
        if not question or not isinstance(options, dict) or set(options) != set("ABCD"):
            raise ValueError(f"MedQA row {index} must have a question and exactly four options A-D.")
        answer = str(row.get("answer_idx", "")).strip().upper()
        if answer not in options:
            raise ValueError(f"MedQA row {index} has no valid answer_idx.")
        normalized.append({"idx": index, "question": question,
                           "options": [f"{label}. {options[label]}" for label in "ABCD"],
                           "answer": answer, "answer_text": str(row.get("answer", options[answer]))})
    if not normalized:
        raise ValueError("Downloaded MedQA dataset is empty.")
    return normalized


def prepare(args, *, snapshot_download=None, load_dataset=None, hub_download=None):
    if args.max_workers <= 0:
        raise ValueError("--max_workers must be positive.")
    root = args.assets_dir.expanduser().resolve() if args.assets_dir else assets_root()
    plan = build_plan(args)
    for spec in plan["datasets"]:
        asset_path(root, f"datasets/{spec['name']}/{spec['split']}")
        if spec["name"] == "medqa" and spec["source"] == "full" and spec["split"] not in {"test", "train"}:
            raise ValueError("Full MedQA supports --dataset_split test or train.")
    print(json.dumps({"assets_dir": str(root), **plan}, ensure_ascii=False, indent=2))
    print(f"Plan: {len(plan['models'])} checkpoint repositories, {len(plan['datasets'])} evaluation datasets.")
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
    for section in ("models", "datasets", "bundled", "hub_files", "evaluation_files", "medqa_splits"):
        manifest.setdefault(section, {})
    for spec in plan["datasets"]:
        if spec["name"] == "medqa":
            manifest["medqa_selection"] = {"source": spec["source"], "split": spec["split"]}
    # Even an interrupted first download should leave runtime in local-only mode.
    write_manifest(root, manifest)

    report = {"plan": plan, "assets": [], "status": "running"}

    def run_asset(label, operation):
        try:
            status = operation()
            write_manifest(root, manifest)
            report["assets"].append({"asset": label, "status": status})
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            report["assets"].append({"asset": label, "status": "error", "error": error})
            print(f"[failed] {label}: {error}", file=sys.stderr)
            if args.fail_fast:
                report["status"] = "incomplete"
                write_manifest(root, report, "download_report.json")
                raise
        write_manifest(root, report, "download_report.json")

    def prepare_model(repo, roles):
        nonlocal snapshot_download
        if is_ready(root, manifest["models"].get(repo)):
            print(f"[ready] model {repo}")
            return "ready"
        if snapshot_download is None:
            from huggingface_hub import snapshot_download
        destination = root / "models" / repo
        snapshot_download(repo_id=repo, repo_type="model", local_dir=str(destination), max_workers=args.max_workers)
        manifest["models"][repo] = make_record(root, destination, repo_id=repo, roles=roles)
        print(f"[saved] model {repo}")
        return "saved"

    def prepare_dataset(spec):
        nonlocal load_dataset, hub_download
        name, repo, config, split = (spec[k] for k in ("name", "repo_id", "config", "split"))
        if name == "medqa" and spec["source"] == "bundled":
            if is_ready(root, manifest["bundled"].get(name)):
                manifest["evaluation_files"][name] = {**manifest["bundled"][name], "variant": "bundled"}
                print("[ready] bundled MedQA")
                return "ready"
            source = REPO_ROOT / "inference" / "dataset" / "medqa.json"
            destination = root / "datasets" / "medqa" / "medqa.json"
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)
            rows = json.loads(destination.read_text(encoding="utf-8"))
            manifest["bundled"][name] = make_record(root, destination, variant="bundled", rows=len(rows),
                                                    source="repository/inference/dataset/medqa.json")
            manifest["evaluation_files"][name] = manifest["bundled"][name]
        elif name == "medqa":
            record = manifest["medqa_splits"].get(split)
            if is_ready(root, record):
                manifest["evaluation_files"][name] = record
                print(f"[ready] full MedQA/{split}")
                return "ready"
            if hub_download is None:
                from huggingface_hub import hf_hub_download as hub_download
            filename = f"phrases_no_exclude_{split}.jsonl"
            raw = Path(hub_download(repo_id=repo, filename=filename, repo_type="dataset",
                                    local_dir=str(root / "datasets" / "medqa" / "raw")))
            with raw.open(encoding="utf-8") as stream:
                rows = normalize_medqa([json.loads(line) for line in stream if line.strip()])
            destination = root / "datasets" / "medqa" / split / "medqa.json"
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_suffix(".json.tmp")
            temporary.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
            temporary.replace(destination)
            record = make_record(root, destination, variant="full", repo_id=repo, split=split,
                                 source_filename=filename, rows=len(rows))
            manifest["medqa_splits"][split] = record
            manifest["evaluation_files"][name] = record
        elif name == "livecodebench":
            downloaded_any = False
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
                downloaded_any = True
            if not downloaded_any:
                return "ready"
        else:
            key = dataset_key(repo, config, split)
            if is_ready(root, manifest["datasets"].get(key)):
                print(f"[ready] dataset {name}/{split}")
                return "ready"
            if load_dataset is None:
                from datasets import load_dataset
            dataset = load_dataset(repo, config, split=split)
            if not len(dataset):
                raise ValueError(f"Dataset {name}/{split} is empty.")
            destination = root / "datasets" / name / split
            destination.parent.mkdir(parents=True, exist_ok=True)
            dataset.save_to_disk(str(destination))
            manifest["datasets"][key] = make_record(root, destination, repo_id=repo, config=config, split=split, rows=len(dataset))
        print(f"[saved] dataset {name}")
        return "saved"

    for repo, roles in plan["models"].items():
        run_asset(f"model:{repo}", lambda: prepare_model(repo, roles))
    for spec in plan["datasets"]:
        run_asset(f"dataset:{spec['name']}", lambda: prepare_dataset(spec))

    failed = [entry for entry in report["assets"] if entry["status"] == "error"]
    report["status"] = "incomplete" if failed else "ok"
    manifest["failed_assets"] = failed
    write_manifest(root, manifest)
    write_manifest(root, report, "download_report.json")

    print(f"Finished: {len(report['assets']) - len(failed)}/{len(report['assets'])} assets ready; failed={len(failed)}")
    print(f"Manifest: {root / MANIFEST_NAME}")
    print(f"Report: {root / 'download_report.json'}")
    if root != REPO_ROOT / "local_assets":
        print(f"Set {ASSETS_ENV}={root} when running inference.")
    if not failed:
        print("Selected resources are ready for local loading.")
    if plan["models"] and not failed:
        print("The prepared reference checkpoints are resolved automatically; --ckpt_override is unnecessary for them.")
    return manifest


def main():
    args = build_parser().parse_args()
    try:
        result = prepare(args)
        if result.get("failed_assets"):
            raise SystemExit(1)
    except ModuleNotFoundError as exc:
        raise SystemExit(f"Missing dependency {exc.name!r}. Install huggingface-hub and datasets in this environment.") from exc


if __name__ == "__main__":
    main()
