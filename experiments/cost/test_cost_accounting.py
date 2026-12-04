"""CPU-only accounting tests against actual repository control flow.

These tests use NumPy tensor doubles. They verify accounting and execution
schedules, not PyTorch numerics, GPU compatibility, or LLM accuracy.
"""
import ast
import argparse
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "inference"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cost_profiler import CostProfiler, continuation_lengths, incoming_lengths
from analytical_sweep import sequential_cost, pattern_counts, graph_oracle_experiment


class Tensor:
    def __init__(self, data):
        self.data = np.asarray(data)
        self.shape = self.data.shape
        self.dtype = self.data.dtype
        self.device = "cpu"

    def size(self, dim): return self.shape[dim]
    def numel(self): return self.data.size
    def element_size(self): return self.data.itemsize
    def sum(self): return Tensor(self.data.sum())
    def item(self): return self.data.item()
    def unsqueeze(self, dim): return Tensor(np.expand_dims(self.data, dim))
    def clone(self): return Tensor(self.data.copy())
    def detach(self): return self
    def cpu(self): return self
    def tolist(self): return self.data.tolist()
    def __getitem__(self, index): return Tensor(self.data[index])


class Decoder:
    def __init__(self):
        self.hooks = []
        self.lengths = []

    def register_forward_pre_hook(self, hook, with_kwargs):
        self.hooks.append(hook)
        return types.SimpleNamespace(remove=lambda: self.hooks.remove(hook))

    def __call__(self, **kwargs):
        for hook in self.hooks:
            hook(self, (), kwargs)
        tensor = kwargs["inputs_embeds"]
        self.lengths.append(tensor.shape[1])
        return types.SimpleNamespace(last_hidden_state=tensor)


class Model:
    def __init__(self):
        self.decoder = Decoder()
        self.generation_config = types.SimpleNamespace(eos_token_id=9, num_beams=1, num_return_sequences=1)

    def get_decoder(self): return self.decoder

    def generate(self, inputs_embeds=None, input_ids=None, **kwargs):
        data = inputs_embeds if inputs_embeds is not None else input_ids
        batch, length = data.shape[:2]
        for step in range(3):
            self.decoder(inputs_embeds=Tensor(np.zeros((batch, length if step == 0 else 1, 4), np.float32)))
        return Tensor([[4, 9, 9], [4, 5, 6]][:batch])


def torch_double():
    return types.SimpleNamespace(
        __version__="numpy_test_double", version=types.SimpleNamespace(cuda=None),
        cuda=types.SimpleNamespace(is_available=lambda: False),
        cat=lambda values, dim: Tensor(np.concatenate([x.data for x in values], axis=dim)),
        ones=lambda shape, **kwargs: Tensor(np.ones(shape, dtype=kwargs["dtype"])),
    )


def repository_rollout():
    tree = ast.parse((REPO / "inference/inference_utils/inference_mas.py").read_text(encoding="utf-8"))
    node = next(x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name == "autoregressive_latent_rollout")
    node.decorator_list = []
    module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), node], type_ignores=[])
    ast.fix_missing_locations(module)
    scope = {"torch": torch_double(), "run_inner_adapter": lambda adapter, hidden_states, output_dtype: hidden_states}
    exec(compile(module, "repository_rollout", "exec"), scope)
    return scope["autoregressive_latent_rollout"]


class CostTests(unittest.TestCase):
    def test_eos_and_shared_padding(self):
        self.assertEqual(continuation_lengths([[3, 9, 9], [1, 2, 3], [9, 9, 9]], [9]), [2, 3, 1])
        self.assertEqual(continuation_lengths([[1, 2, 7, 0]], [7, 9]), [3])

    def test_real_rollout_recomputes_full_prefix(self):
        rollout = repository_rollout()
        for length in (1, 8, 32, 80):
            model = Model()
            out = rollout(model, None, Tensor(np.zeros((2, 11, 4), np.float32)),
                          Tensor(np.ones((2, 11), np.int64)), length)
            self.assertEqual(out.shape, (2, length, 4))
            self.assertEqual(model.decoder.lengths, list(range(11, 11 + length)))
            self.assertEqual(sum(model.decoder.lengths), length * 11 + length * (length - 1) // 2)

    def test_real_sequential_schedule(self):
        tree = ast.parse((REPO / "inference/inference_utils/inference_mas.py").read_text(encoding="utf-8"))
        main = next(x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name == "main")
        branch = next(x for x in main.body if isinstance(x, ast.If) and ast.unparse(x.test) == "args.method == 'text'")
        while len(branch.orelse) == 1 and isinstance(branch.orelse[0], ast.If):
            branch = branch.orelse[0]
        statements = []
        for statement in branch.orelse:
            statements.append(statement)
            if isinstance(statement, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "solver_outputs" for t in statement.targets):
                break
        module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)] + statements, type_ignores=[])
        ast.fix_missing_locations(module)
        for rounds in (1, 2, 3):
            calls = []
            def stage(name):
                def call(**kwargs):
                    calls.append(name)
                    return [Tensor(np.zeros((32, 4), np.float32))]
                return call
            names = {x.id for x in ast.walk(module) if isinstance(x, ast.Name) and isinstance(x.ctx, ast.Load)}
            scope = dict.fromkeys(names)
            scope.update({"int": int, "range": range, "RuntimeError": RuntimeError,
                          "args": types.SimpleNamespace(num_recursive_rounds=rounds, latent_steps=32,
                              batch_size=1, max_new_tokens=256, do_sample=False, temperature=0.6, top_p=0.95,
                              agent1_inner_aligner_path="a", agent2_inner_aligner_path="b", agent3_inner_aligner_path="c", inner_adapter_type_fallback="ln_res_adapter"),
                          "questions": ["q"]})
            for name in names:
                if name.startswith("run_"):
                    scope[name] = stage(name)
            exec(compile(module, "repository_sequential_schedule", "exec"), scope)
            self.assertEqual(len(calls), 3 * rounds)
            self.assertEqual(sum("feedback" in x and "solver" in x for x in calls), rounds - 1)
            self.assertEqual(calls[-1], "run_solver_latent_stage")
            self.assertEqual(len(calls) - 1, pattern_counts(rounds)["sequential"]["latent_stages"])

    def test_runner_passes_controlled_experiment_flags(self):
        tree = ast.parse((REPO / "inference/run.py").read_text(encoding="utf-8"))
        names = {"build_parser", "infer_temperature", "infer_max_new_tokens", "build_common_cli", "build_cli_for_style"}
        statements = [x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name in names]
        module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)] + statements, type_ignores=[])
        ast.fix_missing_locations(module)
        sentinel = object()
        scope = {"argparse": argparse, "STYLE_SPECS": {"sequential_light": {}}, "inference_mas": sentinel,
                 "GPQA_DEFAULT_CHOICE_OLD_PROMPT": 2, "MBPPPLUS_TEMPERATURE": 0.2}
        exec(compile(module, "repository_runner", "exec"), scope)
        args = scope["build_parser"]().parse_args(["--style", "sequential_light", "--dataset", "math500",
            "--method", "text_recursive", "--greedy", "--no_answer_retry", "--dtype", "float16",
            "--outer_dtype", "float16", "--max_new_tokens", "128", "--result_jsonl", "predictions.jsonl"])
        self.assertEqual(scope["infer_max_new_tokens"]("sequential_light", "math500"), 1000)
        self.assertEqual(args.max_new_tokens, 128)
        paths = {key: key for key in ("planner", "critic", "solver", "planner_adapter", "critic_adapter", "solver_adapter", "outer_12", "outer_23", "outer_31")}
        returned, cli = scope["build_cli_for_style"](args, "sequential", "math500", "test", paths, 32, args.max_new_tokens)
        self.assertIs(returned, sentinel)
        self.assertEqual(cli[cli.index("--method") + 1], "text_recursive")
        self.assertEqual(cli[cli.index("--dtype") + 1], "float16")
        self.assertEqual(cli[cli.index("--max_new_tokens") + 1], "128")
        self.assertIn("--result_jsonl", cli)
        self.assertNotIn("--do_sample", cli)
        self.assertNotIn("--ans", cli)

    def test_log_templates_do_not_add_text_messages(self):
        tree = ast.parse((REPO / "inference/inference_utils/inference_mas.py").read_text(encoding="utf-8"))
        main = next(x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name == "main")
        helpers = [x for x in main.body if isinstance(x, ast.FunctionDef) and x.name in {
            "build_planner_prompt_text", "build_refiner_prompt_text", "build_solver_prompt_text"}]
        branch = next(x for x in ast.walk(main) if isinstance(x, ast.If)
                      and ast.unparse(x.test) == "args.method == 'text_recursive'")
        log_template = next(x for x in ast.walk(main) if isinstance(x, ast.Assign)
                            and any(isinstance(t, ast.Name) and t.id == "a1_roundk_prompts" for t in x.targets))

        def compiled(statements):
            module = ast.Module(body=[ast.ImportFrom(module="__future__",
                names=[ast.alias(name="annotations")], level=0)] + statements, type_ignores=[])
            ast.fix_missing_locations(module)
            return compile(module, "repository_text_messages", "exec")

        for rounds in (1, 2, 3):
            with self.subTest(rounds=rounds):
                messages = []
                scope = {
                    "questions": ["q1", "q2"], "planner_questions": ["q1", "q2"],
                    "agent1_inputs": ["prompt1", "prompt2"], "is_code_eval": False,
                    "planner_soften_step_template": False, "refiner_force_plan_only": False,
                    "FEEDBACK_SLOT": "<feedback>",
                    "record_text_message": lambda *args: messages.append(args),
                    "build_math_planner_prompt": lambda q: q,
                    "build_math_planner_prompt_with_feedback_slot": lambda q: q + "<feedback>",
                    "build_math_refiner_prompt": lambda q, text: q + text,
                    "build_math_solver_prompt": lambda q, text, args: q + text,
                    "postprocess_planner_outputs": lambda outputs, stage: outputs,
                    "postprocess_refiner_outputs": lambda outputs, stage: outputs,
                    "args": types.SimpleNamespace(num_recursive_rounds=rounds, batch_size=1,
                        max_new_tokens=1000, do_sample=False, temperature=0.6, top_p=0.95),
                    "planner_stage_max_new_tokens": 1000,
                    "planner_model": "planner", "refiner_model": "refiner", "solver_model": "solver",
                    "device": "cpu", "model_dtype": None, "trust_remote_code": False, "enable_thinking": False,
                    "run_text_generation_stage": lambda **kw: (
                        [kw["stage_name"]] * len(kw["user_prompts"]), kw["user_prompts"]),
                }
                exec(compiled(helpers + [log_template]), scope)
                self.assertEqual(messages, [])  # Includes the R=1 canary case.
                exec(compiled(branch.body), scope)
                self.assertEqual(len(messages), 2 * (3 * rounds - 1))
                self.assertEqual(sum(src == "solver" for src, _, _ in messages), 2 * (rounds - 1))
                before = list(messages)
                exec(compiled([log_template]), scope)
                self.assertEqual(messages, before)

    def test_incoming_mixture_latents(self):
        x = [Tensor(np.zeros((8, 4))), Tensor(np.zeros((8, 4)))]
        self.assertEqual(incoming_lengths({"expert1_latents": x, "expert2_latents": x, "expert3_latents": x}), [24, 24])

    def test_profiler_integration_and_restore(self):
        base = types.ModuleType("fake_cost_pipeline")
        base.torch = torch_double()
        base.load_agent_model_and_tokenizer = lambda **kwargs: (Model(), types.SimpleNamespace(eos_token_id=9))
        base.autoregressive_latent_rollout = repository_rollout()
        base.run_inner_adapter = lambda adapter, hidden_states, output_dtype: hidden_states
        base.run_outer_adapter = lambda adapter, hidden_states, output_dtype: hidden_states
        base.load_eval_questions_and_answers = lambda: ("fake", ["q1", "q2"], ["a", "b"], None)
        base.record_text_message = lambda source, target, text: None
        def run_test_stage(questions):
            model, _ = base.load_agent_model_and_tokenizer(agent_name="test")
            embeds = Tensor(np.zeros((2, 3, 4), np.float32))
            mask = Tensor([[1, 1, 1], [0, 1, 1]])
            hidden = base.autoregressive_latent_rollout(model, None, embeds, mask, 3)
            base.run_inner_adapter(None, hidden, output_dtype=None)
            base.run_outer_adapter(None, hidden, output_dtype=None)
            return model.generate(inputs_embeds=embeds, attention_mask=mask)
        run_test_stage.__module__ = base.__name__
        base.run_test_stage = run_test_stage
        original = base.load_agent_model_and_tokenizer
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "costs.json"
            with CostProfiler(base, [base], path):
                base.load_eval_questions_and_answers()
                base.record_text_message("planner", "critic", "你好")
                base.run_test_stage(["q1", "q2"])
            report = json.loads(path.read_text(encoding="utf-8"))
        totals = report["totals"]
        self.assertEqual(report["status"], "ok")
        self.assertEqual(totals["latent_forward_calls"], 3)
        self.assertEqual(totals["latent_sample_forwards"], 6)
        self.assertEqual(totals["latent_padded_query_positions"], 24)
        self.assertEqual(totals["generation_padded_query_positions"], 10)
        self.assertEqual(totals["generated_text_tokens"], 5)
        self.assertEqual(totals["logical_latent_messages"], 2)
        self.assertEqual(totals["logical_latent_payload_bytes"], 96)
        self.assertEqual(totals["latent_input_text_tokens"], 5)
        self.assertEqual(totals["logical_text_messages"], 1)
        self.assertEqual(totals["logical_text_payload_utf8_bytes"], 6)
        self.assertGreaterEqual(report["pipeline_wall_seconds_including_load"], report["stage_wall_seconds_sum_including_load"])
        self.assertIs(base.load_agent_model_and_tokenizer, original)
        self.assertIs(base.run_test_stage, run_test_stage)

    def test_known_analytical_point_and_graph(self):
        row = sequential_cost(3, 32)
        self.assertEqual(row["latent_sample_forwards"], 256)
        self.assertEqual(row["latent_query_positions_no_cache"], 76672)
        self.assertEqual(row["latent_query_positions_if_cache_equivalent"], 2520)
        self.assertEqual(graph_oracle_experiment()["identical_outputs"], 100)


if __name__ == "__main__":
    unittest.main(verbosity=2)
