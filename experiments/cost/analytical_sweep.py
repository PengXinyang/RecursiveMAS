"""Exact schedule/workload arithmetic, with explicitly assumed sequence lengths.

This is a no-weights experiment, not a GPU benchmark or accuracy experiment.
Run from the repository root: python experiments/cost/analytical_sweep.py
"""
import argparse
import csv
import json
from pathlib import Path


def sequential_cost(rounds, latent_steps, prompt_tokens=256, output_tokens=256, agents=3):
    if min(rounds, latent_steps, prompt_tokens, output_tokens, agents) <= 0:
        raise ValueError("All dimensions must be positive.")
    visits = agents * rounds
    latent_stages = visits - 1
    # The first stage has no inbound message; every subsequent stage does.
    lengths = [prompt_tokens] + [prompt_tokens + latent_steps] * (latent_stages - 1)
    repeated = sum(latent_steps * p + latent_steps * (latent_steps - 1) // 2 for p in lengths)
    cached = sum(p + latent_steps - 1 for p in lengths)
    attention_pairs = sum(sum((p + k) ** 2 for k in range(latent_steps)) for p in lengths)
    cached_pairs = sum(p * p + sum(p + k for k in range(1, latent_steps)) for p in lengths)
    text_input = visits * prompt_tokens + (visits - 1) * output_tokens
    text_query = text_input + visits * (output_tokens - 1)
    final_generation_query = prompt_tokens + latent_steps + output_tokens - 1
    return {
        "kind": "analytical_assumptions_not_gpu_measurement",
        "rounds": rounds, "latent_steps": latent_steps, "prompt_tokens_per_stage_assumed": prompt_tokens,
        "final_output_tokens_assumed": output_tokens,
        "agent_stage_visits": visits, "cross_agent_messages": visits - 1,
        "latent_stage_visits": latent_stages, "latent_sample_forwards": latent_stages * latent_steps,
        "text_generation_sample_forwards_assuming_cache": output_tokens,
        "all_sample_forwards": latent_stages * latent_steps + output_tokens,
        "logical_text_input_tokens": visits * prompt_tokens,
        "logical_latent_input_positions": (visits - 1) * latent_steps,
        "logical_latent_transferred_positions": (visits - 1) * latent_steps,
        "latent_query_positions_no_cache": repeated,
        "latent_query_positions_if_cache_equivalent": cached,
        "query_position_ratio_no_cache_to_cache": repeated / cached,
        "latent_dense_attention_square_proxy_no_cache": attention_pairs,
        "latent_dense_attention_square_proxy_if_cache": cached_pairs,
        "all_query_positions_assuming_final_text_cache": repeated + final_generation_query,
        "text_baseline_all_output_tokens_assumed": visits * output_tokens,
        "text_baseline_input_tokens_assumed": text_input,
        "text_baseline_query_positions_assuming_cache": text_query,
        "payload_bytes_if_all_hidden_2048_fp16": (visits - 1) * latent_steps * 2048 * 2,
        "payload_bytes_if_all_hidden_2048_fp32": (visits - 1) * latent_steps * 2048 * 4,
    }


def pattern_counts(rounds):
    """Counts in released code, before retries/additional rollouts; m > 0."""
    return {
        "sequential": {"stage_visits": 3 * rounds, "messages": 3 * rounds - 1,
                       "latent_stages": 3 * rounds - 1, "text_stages": 1},
        "distillation": {"stage_visits": 2 * rounds, "messages": 2 * rounds - 1,
                         "latent_stages": 2 * rounds - 1, "text_stages": 1},
        "deliberation_before_tools": {"stage_visits": 2 * rounds, "messages": 2 * rounds - 1,
                                     "latent_stages": 2 * rounds - 1, "text_stages": 1},
        # Summarizer feedback is computed once and mapped onto three outgoing edges.
        # The code also decodes summarizer text in EVERY round.
        "mixture_released_code": {"stage_visits": 5 * rounds - 1, "messages": 6 * rounds - 3,
                                  "latent_stages": 4 * rounds - 1, "text_stages": rounds},
    }


def graph_oracle_experiment():
    """Deterministic toy correctness check; dependencies are given, not learned."""
    dense_edges = [(i, j) for i in range(1, 5) for j in range(i + 1, 5)]
    sparse_edges = [(1, 4), (3, 4)]
    # A2 is a distractor; A4 truly depends only on A1 and A3.
    def execute(value, nodes):
        states = {}
        for node in nodes:
            if node == 1:
                states[node] = value + 1
            elif node == 2:
                states[node] = value * 97
            elif node == 3:
                states[node] = value * 3
            else:
                states[node] = states[1] + states[3]
        return states[4]
    correct = sum(execute(x, [1, 2, 3, 4]) == execute(x, [1, 3, 4]) for x in range(100))
    return {"kind": "synthetic_oracle_dependencies_not_llm_accuracy", "samples": 100,
            "identical_outputs": correct,
            "dense": {"nodes": 4, "edges": dense_edges, "unit_task_critical_path": 4},
            "pruned": {"nodes": 3, "edges": sparse_edges, "unit_task_critical_path": 2},
            "message_reduction_fraction": 1 - len(sparse_edges) / len(dense_edges),
            "node_execution_reduction_fraction": 0.25,
            "qualification": "Unit-duration ideal DAG scheduling; no measured GPU speedup or trained RecursiveLink transfer claim."}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="experiments/cost/results/analytical")
    parser.add_argument("--prompt_tokens", type=int, default=256)
    parser.add_argument("--output_tokens", type=int, default=256)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = [sequential_cost(r, m, args.prompt_tokens, args.output_tokens)
            for r in (1, 2, 3) for m in (8, 16, 32, 64, 80)]
    with (out / "sequential_sweep.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = {"experiment_type": "no_weights_schedule_and_assumed_lengths",
              "patterns": {str(r): pattern_counts(r) for r in (1, 2, 3)},
              "sequential": rows, "graph_oracle": graph_oracle_experiment()}
    (out / "analysis.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    for row in rows:
        if row["latent_steps"] in (32, 80):
            print(json.dumps({k: row[k] for k in ("rounds", "latent_steps", "cross_agent_messages", "latent_sample_forwards", "latent_query_positions_no_cache", "latent_query_positions_if_cache_equivalent", "query_position_ratio_no_cache_to_cache")}))
    print(f"Wrote {len(rows)} analytical configurations to {out}")


if __name__ == "__main__":
    main()
