"""Opt-in measurement of the released inference path; no model math is changed.

Decoder query positions include padding and repeated full-prefix evaluation. They
are a workload proxy, NOT FLOPs. Stage timers synchronize CUDA at boundaries.
The profiler supports the runner's single-beam, single-return generation only.
"""
from __future__ import annotations

from collections import Counter
from functools import wraps
import inspect
import json
from pathlib import Path
import platform
import time
import weakref


def continuation_lengths(rows, eos_ids):
    """Include the first generated EOS; exclude padding after it (even PAD=EOS)."""
    stop = set(eos_ids)
    result = []
    for row in rows:
        result.append(next((i + 1 for i, token in enumerate(row) if token in stop), len(row)))
    return result


def incoming_lengths(arguments):
    """Count embedded latent positions entering a stage, once per sample."""
    counts = []
    for key, values in arguments.items():
        if "latents" not in key or values is None or not isinstance(values, (list, tuple)):
            continue
        if not values or not hasattr(values[0], "shape"):
            continue
        lengths = [int(x.shape[0]) for x in values]
        if not counts:
            counts = [0] * len(lengths)
        if len(counts) != len(lengths):
            raise ValueError("Latent inputs in a stage must have the same sample count.")
        counts = [a + b for a, b in zip(counts, lengths)]
    return counts


class CostProfiler:
    def __init__(self, base, modules, output_path, metadata=None):
        self.base = base
        self.modules = modules
        self.torch = base.torch
        self.path = Path(output_path)
        self.metadata = metadata or {}
        requested_device = self.metadata.get("device")
        self._cuda_enabled = self.torch.cuda.is_available() and requested_device != "cpu"
        self._cuda_device = requested_device if requested_device and str(requested_device).startswith("cuda") else None
        self.metric = None
        self.stages = []
        self.loads = []
        self.transfers = []
        self.text_transfers = []
        self.dataset_samples = None
        self._patches = []
        self._handles = []
        self._models = []
        self._current = None
        self._phase = "other"
        self._forwards = 0
        self._pipeline_start = None
        self._pipeline_end = None

    def _sync(self):
        if self._cuda_enabled:
            self.torch.cuda.synchronize(self._cuda_device)

    def _patch(self, owner, name, replacement):
        self._patches.append((owner, name, getattr(owner, name)))
        setattr(owner, name, replacement)

    def _add(self, key, value):
        if self._current is not None:
            counters = self._current["counts"]
            counters[key] = counters.get(key, 0) + value

    def _forward_hook(self, module, args, kwargs):
        tensor = kwargs.get("inputs_embeds")
        if tensor is None:
            tensor = kwargs.get("input_ids")
        if tensor is None and args:
            tensor = args[0]
        if tensor is None:
            raise RuntimeError("Cannot identify decoder inputs; refusing an incomplete profile.")
        batch, query = map(int, tensor.shape[:2])
        self._forwards += 1
        self._add(self._phase + "_forward_calls", 1)
        self._add(self._phase + "_sample_forwards", batch)
        self._add(self._phase + "_padded_query_positions", batch * query)

    def _instrument_model(self, model, tokenizer):
        try:
            decoder = model.get_decoder()
        except (AttributeError, NotImplementedError):
            decoder = getattr(model, "model", None)
        if decoder is None:
            decoder = model
        self._handles.append(decoder.register_forward_pre_hook(self._forward_hook, with_kwargs=True))
        original = weakref.WeakMethod(model.generate)
        model_ref = weakref.ref(model)
        previous_instance_generate = model.__dict__.get("generate")
        self._models.append((model_ref, previous_instance_generate))

        def generate(*args, **kwargs):
            owner = model_ref()
            config = kwargs.get("generation_config", getattr(owner, "generation_config", None))
            for key in ("num_beams", "num_return_sequences"):
                if int(kwargs.get(key, getattr(config, key, 1)) or 1) != 1:
                    raise ValueError("Cost profiling currently requires single-beam, single-return generation.")
            tensor = kwargs.get("inputs_embeds")
            embedded = tensor is not None
            if tensor is None:
                tensor = kwargs.get("input_ids")
            if tensor is None and args:
                tensor = args[0]
            if tensor is None:
                raise RuntimeError("Cannot identify generate inputs.")
            mask = kwargs.get("attention_mask")
            valid = int(mask.sum().item()) if mask is not None else int(tensor.shape[0] * tensor.shape[1])
            latent = self._batch_incoming(int(tensor.shape[0]), "generation") if embedded else 0
            self._add("generation_input_positions", valid)
            self._add("generation_input_latent_positions", latent)
            self._add("generation_input_text_tokens", valid - latent)
            old_phase = self._phase
            self._phase = "generation"
            self._sync()
            started = time.perf_counter()
            before = self._forwards
            try:
                generated = original()(*args, **kwargs)
                self._sync()
            finally:
                self._add("generation_seconds", time.perf_counter() - started)
                self._phase = old_phase
            steps = self._forwards - before
            sequences = generated.sequences if hasattr(generated, "sequences") else generated
            # Each uncached/cached decoder call yields one token in the supported
            # non-speculative single-beam path. Taking the last `steps` tokens
            # handles both inputs_embeds return conventions without a length guess.
            if steps <= 0 or steps > int(sequences.shape[1]):
                raise RuntimeError("Unsupported generation return/decoder call pattern.")
            rows = sequences[:, -steps:].detach().cpu().tolist()
            eos = kwargs.get("eos_token_id", getattr(config, "eos_token_id", tokenizer.eos_token_id))
            eos_ids = [] if eos is None else ([int(eos)] if isinstance(eos, int) else list(eos))
            lengths = continuation_lengths(rows, eos_ids)
            self._add("generated_text_tokens", sum(lengths))
            self._add("generated_padded_positions", sum(map(len, rows)))
            self._add("generation_batches", 1)
            self._add("generation_samples", len(rows))
            return generated

        model.generate = generate

    def _batch_incoming(self, batch, kind):
        if self._current is None:
            return 0
        cursor_key = "_" + kind + "_cursor"
        cursor = self._current.get(cursor_key, 0)
        self._current[cursor_key] = cursor + batch
        values = self._current["incoming_latent_positions"]
        if values and cursor + batch > len(values):
            raise RuntimeError("Cannot align repeated embedded generations to samples.")
        return sum(values[cursor:cursor + batch])

    def _stage_wrapper(self, function):
        signature = inspect.signature(function)

        @wraps(function)
        def wrapped(*args, **kwargs):
            # The current release stages do not call other stage functions.
            if self._current is not None:
                return function(*args, **kwargs)
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            arguments = bound.arguments
            samples = next((len(arguments[key]) for key in ("questions", "user_prompts", "outputs") if key in arguments), 0)
            stage = {"id": len(self.stages), "name": function.__name__,
                     "label": arguments.get("stage_name", function.__name__),
                     "samples": samples, "incoming_latent_positions": incoming_lengths(arguments), "counts": {}}
            self.stages.append(stage)
            self._current = stage
            self._sync()
            if self._cuda_enabled:
                self.torch.cuda.reset_peak_memory_stats(self._cuda_device)
            started = time.perf_counter()
            if self._pipeline_start is None:
                self._pipeline_start = started
            try:
                result = function(*args, **kwargs)
                stage["status"] = "ok"
                return result
            except BaseException as exc:
                stage["status"] = "error"
                stage["error"] = type(exc).__name__ + ": " + str(exc)
                raise
            finally:
                self._sync()
                stage["wall_seconds_including_load"] = time.perf_counter() - started
                self._pipeline_end = time.perf_counter()
                if self._cuda_enabled:
                    stage["peak_cuda_allocated_bytes"] = self.torch.cuda.max_memory_allocated(self._cuda_device)
                    stage["peak_cuda_reserved_bytes"] = self.torch.cuda.max_memory_reserved(self._cuda_device)
                for key in ("_generation_cursor", "_latent_cursor"):
                    stage.pop(key, None)
                self._current = None
        return wrapped

    def __enter__(self):
        self.started = time.perf_counter()
        if hasattr(self.base, "record_text_message"):
            def text_message(source, target, text):
                self.text_transfers.append({"source": source, "target": target,
                                            "payload_utf8_bytes": len(text.encode("utf-8"))})
            self._patch(self.base, "record_text_message", text_message)
        load = self.base.load_agent_model_and_tokenizer
        signature = inspect.signature(load)

        @wraps(load)
        def load_model(*args, **kwargs):
            bound = signature.bind(*args, **kwargs)
            self._sync()
            started = time.perf_counter()
            model, tokenizer = load(*args, **kwargs)
            self._sync()
            self.loads.append({"agent": bound.arguments.get("agent_name"),
                               "seconds": time.perf_counter() - started})
            self._instrument_model(model, tokenizer)
            return model, tokenizer
        self._patch(self.base, "load_agent_model_and_tokenizer", load_model)

        rollout = self.base.autoregressive_latent_rollout
        rollout_signature = inspect.signature(rollout)

        @wraps(rollout)
        def latent_rollout(*args, **kwargs):
            bound = rollout_signature.bind(*args, **kwargs).arguments
            embeds, mask = bound["input_embeds"], bound["attention_mask"]
            batch = int(embeds.shape[0])
            valid = int(mask.sum().item())
            incoming = self._batch_incoming(batch, "latent")
            self._add("latent_input_positions", valid)
            self._add("latent_input_latent_positions", incoming)
            self._add("latent_input_text_tokens", valid - incoming)
            self._add("latent_output_positions", batch * int(bound["latent_steps"]))
            self._add("latent_batches", 1)
            self._add("latent_samples", batch)
            previous = self._phase
            self._phase = "latent"
            self._sync()
            started = time.perf_counter()
            try:
                return rollout(*args, **kwargs)
            finally:
                self._sync()
                self._add("latent_seconds", time.perf_counter() - started)
                self._phase = previous
        self._patch(self.base, "autoregressive_latent_rollout", latent_rollout)

        outer = self.base.run_outer_adapter

        @wraps(outer)
        def outer_adapter(*args, **kwargs):
            result = outer(*args, **kwargs)
            batch, length, hidden = map(int, result.shape)
            self.transfers.append({"stage_id": self._current["id"] if self._current else None,
                                   "sample_messages": batch if length else 0,
                                   "latent_positions": batch * length, "target_hidden_size": hidden,
                                   "payload_bytes": int(result.numel() * result.element_size()),
                                   "dtype": str(result.dtype),
                                   "meaning": "logical mapped payload; excludes copies, protocol and network"})
            return result
        self._patch(self.base, "run_outer_adapter", outer_adapter)

        inner = self.base.run_inner_adapter

        @wraps(inner)
        def inner_adapter(*args, **kwargs):
            result = inner(*args, **kwargs)
            self._add("inner_adapter_calls", 1)
            self._add("inner_adapter_vectors", int(result.numel() // result.shape[-1]))
            return result
        self._patch(self.base, "run_inner_adapter", inner_adapter)

        dataset = self.base.load_eval_questions_and_answers

        @wraps(dataset)
        def load_dataset(*args, **kwargs):
            result = dataset(*args, **kwargs)
            self.dataset_samples = len(result[1])
            return result
        self._patch(self.base, "load_eval_questions_and_answers", load_dataset)

        for module in self.modules:
            for name, value in list(vars(module).items()):
                if name.startswith("run_") and name.endswith("_stage") and inspect.isfunction(value) and value.__module__ == module.__name__:
                    self._patch(module, name, self._stage_wrapper(value))
        return self

    def __exit__(self, exc_type, exc, traceback):
        self._sync()
        wall = time.perf_counter() - self.started
        for handle in self._handles:
            handle.remove()
        for model_ref, previous in self._models:
            model = model_ref()
            if model is not None:
                if previous is None:
                    del model.generate
                else:
                    model.generate = previous
        for owner, name, original in reversed(self._patches):
            setattr(owner, name, original)
        totals = Counter()
        for stage in self.stages:
            totals.update(stage["counts"])
        stage_sum = sum(stage["wall_seconds_including_load"] for stage in self.stages)
        pipeline = (self._pipeline_end - self._pipeline_start) if self._pipeline_start is not None else 0
        totals["logical_latent_messages"] = sum(x["sample_messages"] for x in self.transfers)
        totals["logical_latent_payload_bytes"] = sum(x["payload_bytes"] for x in self.transfers)
        totals["logical_text_messages"] = len(self.text_transfers)
        totals["logical_text_payload_utf8_bytes"] = sum(x["payload_utf8_bytes"] for x in self.text_transfers)
        totals["logical_transferred_latent_positions"] = sum(x["latent_positions"] for x in self.transfers)
        totals["model_load_calls"] = len(self.loads)
        totals["model_load_seconds"] = sum(x["seconds"] for x in self.loads)
        env = {"python": platform.python_version(), "platform": platform.platform(),
               "torch": self.torch.__version__, "cuda_runtime": self.torch.version.cuda}
        if self._cuda_enabled:
            env["gpu"] = self.torch.cuda.get_device_name(self._cuda_device)
        report = {"schema_version": 1, "status": "error" if exc_type else "ok",
                  "error": str(exc) if exc else None, "metadata": self.metadata,
                  "environment": env, "num_samples": self.dataset_samples, "metric": self.metric,
                  "module_wall_seconds": wall, "pipeline_wall_seconds_including_load": pipeline,
                  "stage_wall_seconds_sum_including_load": stage_sum,
                  "amortized_pipeline_seconds_per_sample": pipeline / self.dataset_samples if self.dataset_samples else None,
                  "totals": dict(totals), "stages": self.stages, "model_loads": self.loads,
                  "latent_transfers": self.transfers, "text_transfers": self.text_transfers,
                  "limitations": ["Synchronized instrumented timing includes profiler overhead.",
                                  "Input text tokens use each receiving agent's tokenizer; latent positions are separate.",
                                  "Logical payload bytes are not measured PCIe/NVLink/network traffic.",
                                  "Latent message counts measure mapped payload production; reused buffers in extra rollouts are not counted again.",
                                  "Padded decoder query positions are not FLOPs.",
                                  "Stage-order execution; amortized seconds/sample is not single-request latency.",
                                  "Single-beam generation without speculative/assisted decoding only.",
                                  "No cross-stage model residency or cache optimization is introduced."]}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        return False
