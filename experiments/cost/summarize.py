"""Collect measured successful jobs, preserving failed/missing jobs separately."""
import argparse
import csv
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    manifest = json.loads((args.root / "manifest.json").read_text(encoding="utf-8"))
    rows, incomplete = [], []
    for job in manifest:
        folder = args.root / job["label"]
        profile = folder / "costs.json"
        status_file = folder / "status.json"
        status = json.loads(status_file.read_text(encoding="utf-8")) if status_file.exists() else {}
        if not profile.exists() or status.get("exit_code") != 0:
            incomplete.append({"label": job["label"], "reason": "missing profile or unsuccessful process"})
            continue
        data = json.loads(profile.read_text(encoding="utf-8"))
        if data["status"] != "ok":
            incomplete.append({"label": job["label"], "reason": data.get("error")})
            continue
        meta, counts = data["metadata"], data["totals"]
        n = data["num_samples"]
        if not n:
            incomplete.append({"label": job["label"], "reason": "no evaluated samples"})
            continue
        row = {"job": job["label"], "method": meta["method"], "R": meta["num_recursive_rounds"],
               "m": meta["latent_length"] if meta["method"] == "ours_recursive" else "",
               "seed": meta["seed"], "samples": n,
               "accuracy_percent": (data.get("metric") or {}).get("value"),
               "pipeline_seconds_including_load": data["pipeline_wall_seconds_including_load"],
               "module_wall_seconds": data["module_wall_seconds"],
               "model_load_seconds": counts.get("model_load_seconds", 0),
               "latent_seconds": counts.get("latent_seconds", 0),
               "generation_seconds": counts.get("generation_seconds", 0),
               "amortized_seconds_per_sample": data["amortized_pipeline_seconds_per_sample"],
               "forward_calls_batched": counts.get("latent_forward_calls", 0) + counts.get("generation_forward_calls", 0),
               "sample_forwards_per_question": (counts.get("latent_sample_forwards", 0) + counts.get("generation_sample_forwards", 0)) / n,
               "input_text_tokens_per_question": (counts.get("latent_input_text_tokens", 0) + counts.get("generation_input_text_tokens", 0)) / n,
               "input_latent_positions_per_question": (counts.get("latent_input_latent_positions", 0) + counts.get("generation_input_latent_positions", 0)) / n,
               "all_output_text_tokens_per_question": counts.get("generated_text_tokens", 0) / n,
               "padded_query_positions_per_question": (counts.get("latent_padded_query_positions", 0) + counts.get("generation_padded_query_positions", 0)) / n,
               "logical_latent_messages_per_question": counts.get("logical_latent_messages", 0) / n,
               "logical_latent_payload_bytes_per_question": counts.get("logical_latent_payload_bytes", 0) / n,
               "logical_text_messages_per_question": counts.get("logical_text_messages", 0) / n,
               "logical_text_payload_utf8_bytes_per_question": counts.get("logical_text_payload_utf8_bytes", 0) / n,
               "peak_cuda_allocated_bytes": max((s.get("peak_cuda_allocated_bytes", 0) for s in data["stages"]), default=0)}
        rows.append(row)
    args.root.mkdir(parents=True, exist_ok=True)
    if rows:
        with (args.root / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (args.root / "incomplete.json").write_text(json.dumps(incomplete, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Measured successful jobs: {len(rows)}; incomplete/failed: {len(incomplete)}")


if __name__ == "__main__":
    main()
