"""Generate a paired cost sweep; --execute runs one independent process per GPU.

Jobs use the same dataset subset and seed. Four GPUs increase experiment
throughput; they do not parallelize the sequential chain for a single request.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import queue
import subprocess
import sys


def make_jobs(args, root):
    jobs = []
    for seed in args.seeds:
        for rounds in args.rounds:
            # Text has no latent length, so evaluate it only once per (R, seed).
            settings = [("text_recursive", args.latent_lengths[0])]
            settings += [("ours_recursive", m) for m in args.latent_lengths]
            for method, length in settings:
                label = f"{method}_r{rounds}_m{length}_s{seed}"
                folder = root / label
                cli = [sys.executable, "inference/run.py", "--style", "sequential_light",
                       "--dataset", args.dataset, "--num_samples", str(args.samples),
                       "--method", method, "--num_recursive_rounds", str(rounds),
                       "--latent_length", str(length), "--seed", str(seed), "--sample_seed", str(seed),
                       "--batch_size", str(args.batch_size), "--num_rollouts", "1",
                       "--dtype", "float16", "--outer_dtype", "float16", "--device", "cuda:0",
                       "--no_answer_retry", "--max_new_tokens", str(args.max_new_tokens),
                       "--profile_output", str(folder / "costs.json"),
                       "--result_jsonl", str(folder / "predictions.jsonl")]
                if args.greedy:
                    cli.append("--greedy")
                for override in args.ckpt_override:
                    cli += ["--ckpt_override", override]
                jobs.append({"label": label, "command": cli, "folder": str(folder)})
    return jobs


def preflight(gpus):
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; no GPU experiment was started.")
    for gpu in gpus:
        index = int(gpu)
        prop = torch.cuda.get_device_properties(index)
        print(f"GPU {gpu}: {prop.name}, {prop.total_memory / 2**30:.1f} GiB, capability {prop.major}.{prop.minor}")
        # A real FP16 GEMM catches wheels lacking compatible Volta kernels.
        x = torch.ones((32, 32), device=f"cuda:{index}", dtype=torch.float16)
        assert float((x @ x)[0, 0]) == 32.0
        del x
    torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--gpus", nargs="+", default=["0", "1", "2", "3"])
    parser.add_argument("--dataset", default="math500", choices=["math500", "medqa"])
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--max_new_tokens", type=int, default=1000)
    parser.add_argument("--rounds", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--latent_lengths", nargs="+", type=int, default=[8, 16, 32, 64, 80])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--greedy", action="store_true")
    parser.add_argument("--ckpt_override", action="append", default=[])
    parser.add_argument("--out", default="experiments/cost/results/v100_pilot")
    args = parser.parse_args()
    if min(args.samples, args.batch_size, args.max_new_tokens, *args.rounds, *args.latent_lengths) <= 0:
        parser.error("Samples, batch size, lengths and rounds must be positive.")
    if len(set(args.gpus)) != len(args.gpus):
        parser.error("GPU indices must be distinct.")
    repo = Path(__file__).resolve().parents[2]
    root = Path(args.out).resolve()
    root.mkdir(parents=True, exist_ok=True)
    jobs = make_jobs(args, root)
    (root / "manifest.json").write_text(json.dumps(jobs, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Prepared {len(jobs)} jobs; manifest: {root / 'manifest.json'}")
    if not args.execute:
        print("No GPU jobs launched. Add --execute on the GPU server after the one-GPU canary.")
        return
    preflight(args.gpus)
    pending = queue.Queue()
    for job in jobs:
        pending.put(job)

    def worker(gpu):
        records = []
        while True:
            try:
                job = pending.get_nowait()
            except queue.Empty:
                return records
            folder = Path(job["folder"])
            folder.mkdir(parents=True, exist_ok=True)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, TOKENIZERS_PARALLELISM="false")
            print(f"[gpu {gpu}] {job['label']}", flush=True)
            with (folder / "run.log").open("w", encoding="utf-8") as stream:
                code = subprocess.call(job["command"], cwd=repo, env=env, stdout=stream, stderr=subprocess.STDOUT)
            record = {"label": job["label"], "gpu": gpu, "exit_code": code}
            (folder / "status.json").write_text(json.dumps(record), encoding="utf-8")
            records.append(record)

    with ThreadPoolExecutor(max_workers=len(args.gpus)) as pool:
        records = [record for batch in pool.map(worker, args.gpus) for record in batch]
    (root / "statuses.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    failed = sum(x["exit_code"] != 0 for x in records)
    print(f"Completed {len(records)} jobs; failed={failed}")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
