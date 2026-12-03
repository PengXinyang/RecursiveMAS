# 🔎 RecursiveMAS Inference

`./inference`contains the unified inference runner for RecursiveMAS. By default, it loads public Hugging Face checkpoints for plug-and-play use; it can also evaluate locally trained checkpoints to reproduce paper experiments.

## 🗺️ Inference Code Map

```text
inference/
├── run.py                         # unified inference entry point
├── load_from_repo.py
├── hf_resolver.py
├── modeling.py                    # RecursiveLink and model adapter modules
├── system_loader.py
├── prompts.py                     # inference prompts by collaboration style
├── dataset/                       # local offline eval datasets
└── inference_utils/
    ├── inference_mas.py           # RecursiveMAS pipeline (sequential) and shared utilities
    ├── inference_mas_mixture.py
    ├── inference_mas_distill.py
    ├── inference_mas_deliberation.py
    ├── lcb_utils.py               # code-eval execution and judging helpers
    ├── eval_datasets_extra.py     # benchmark evaluation helpers
    ├── tavily_search.py           # Tavily search integration
    └── llm_judge.py
```

## 🗂️ Supported Tasks

| Benchmarks | Task | Metric |
| --- | --- | --- |
| `math500` | math reasoning | accuracy |
| `gpqa` | graduate-level science QA | accuracy |
| `medqa` | medical QA | accuracy |
| `mbppplus` | code generation | test pass rate |
| `aime25`, `aime26` | competition math | pass@10 |
| `livecodebench` | code generation | pass@1 |
| `bamboogle`, `hotpotqa` | open-domain search QA | EM/LLM-judge |

You can also add your own offline evaluation tasks under `./inference/dataset`, we provide `medqa.json` as a reference example.

## 🚀 Plug-and-Play

### Prepare local assets once

From the repository root, run:

```bash
python scripts/download_assets.py
```

By default this prepares **all five reference systems and all nine evaluation
datasets** supported by the inference runner. It requires `huggingface-hub` and
`datasets`, but does not load models or require a GPU. If the server has a local
HTTP proxy:

```bash
python scripts/download_assets.py --proxy http://127.0.0.1:7890
```

| Reference system | Checkpoint repositories, including outer links |
| --- | ---: |
| Sequential-Light | 4 |
| Sequential-Scaled | 4 |
| Mixture | 5 |
| Distillation | 3 |
| Deliberation | 3 |
| Total | 19 |

The 19 repositories contain 14 role-specific agent checkpoints and five outer-link
repositories, including the released inner/outer adapters. Identical base-model
names do not imply identical role checkpoints, so distinct role repositories are
preserved. The nine datasets are MATH500, MedQA, GPQA-Diamond, MBPP+, AIME25,
AIME26, LiveCodeBench, Bamboogle and HotpotQA, using their evaluation splits.
This covers the released inference reference systems; training datasets,
separately trained baseline weights and API-hosted judge weights are outside this
download preset.

MedQA now defaults to the complete **1,273-question four-option test set** from
`GBaker/MedQA-USMLE-4-options`. Its raw JSONL is downloaded and converted to the
existing local evaluation JSON format, retaining answer letters and source
metadata. The old bundled 300-example file remains available with
`--medqa_source bundled` or `--preset light`. These are different evaluation
cohorts, so record the selected variant when comparing results. A previous
300-example manifest is upgraded by the next default download; the original file
is preserved. An unsuccessful full-set download does not silently fall back to
the 300-example subset.

The resulting layout is:

```text
local_assets/                    # ignored by Git
├── manifest.json
├── download_report.json         # completion/failure status for the selected plan
├── models/RecursiveMAS/<checkpoint-repository>/
└── datasets/
    ├── math500/test/             # datasets.save_to_disk output
    ├── medqa/raw/                # original four-option MedQA JSONL
    ├── medqa/test/medqa.json     # normalized complete test set
    └── ...                      # remaining benchmark data
```

After preparation, the usual inference and four-GPU experiment commands find
these paths automatically. No `--ckpt_override` arguments or extra offline flags
are needed for the prepared reference systems. The runner enables Hugging Face
offline mode before importing its libraries; models use local paths and datasets
use `load_from_disk`. Missing or incomplete prepared assets raise an error rather
than triggering a download during an experiment. Search APIs and LLM judges used
by search-QA tasks remain separate external services.

Run the same preparation command again to resume after an interruption. Completed
assets are skipped after checking recorded file presence and sizes. By default a
failed asset is recorded while the other assets continue downloading. The final
exit status is nonzero if anything failed; inspect `download_report.json`, resolve
access/network problems, and rerun the same command. `--fail_fast` restores
immediate failure. To select a smaller set explicitly:

```bash
python scripts/download_assets.py --preset light
python scripts/download_assets.py --styles sequential_light --datasets math500 medqa gpqa
python scripts/download_assets.py --styles mixture --datasets mbppplus aime26
python scripts/download_assets.py --datasets_only --datasets livecodebench
python scripts/download_assets.py --dry_run
```

`--preset light` preserves the previous default: Sequential-Light, MATH500 and
the bundled 300-example MedQA file. `--styles` and `--datasets` override their
respective preset selections. Gated repositories, including GPQA and any gated
model repositories, require the user's Hugging Face access; use `hf auth login`
and accept any repository access terms on Hugging Face.
`--datasets_only` prepares no checkpoint repositories; prepare the intended style
before evaluating it. Existing explicit checkpoint overrides retain priority for
locally trained models.

The default location is based on the repository path, not the current working
directory. To place assets on another disk, set one environment variable for both
preparation and inference:

```bash
export RECURSIVEMAS_ASSETS_DIR=/data/recursivemas_assets
python scripts/download_assets.py
```

Alternatively `--assets_dir /data/recursivemas_assets` selects the download location;
set `RECURSIVEMAS_ASSETS_DIR` to the same location before inference. Manifest paths
are relative, so the complete directory can be copied to an offline server.
With no local manifest, the original online loading behavior is preserved.

This changes asset preparation and loading only; latent rollout still uses
`use_cache=False`.

### Run inference

After preparing local assets, run the commands below. With no local manifest,
the original on-demand download behavior is retained for the
[RecursiveMAS reference checkpoints](https://huggingface.co/RecursiveMAS/models).

```bash
python inference/run.py \
  --style sequential_scaled \
  --dataset math500 \
  --device cuda
```

This is the fastest way to explore a released RecursiveMAS configuration. To reproduce our paper experiments, please first follow our training pipeline in the [training guide](../train/README.md) to train the corresponding configurations, the run the inference and evaluation steps below.

## 📈 Run Paper Experiments

The table below summarizes the key command-line arguments used for inference and evaluation.


| Flag | Description |
| --- | --- |
| `--style` | RecursiveMAS family: `sequential_light`, `sequential_scaled`, `mixture`, `distillation`, `deliberation` |
| `--dataset` | Evaluation dataset name |
| `--device` | Device string such as `cuda`, `cuda:0`, or `cpu` |
| `--num_samples` | Optional limit for quick canary runs |
| `--ckpt_override` | Load locally trained, task-specific checkpoints instead of released HF checkpoints |

Please first save your trained checkpoints, then use `--ckpt_override KEY=PATH` to run the matching task-specific configuration below.

---

### Sequential-Style (Light/Scaled)

```bash
python inference/run.py \
  --style sequential_light \
  --dataset math500 \
  --device cuda \
  --ckpt_override planner=train/ckpts/seq_light/planner_math \
  --ckpt_override critic=train/ckpts/seq_light/refiner_math \
  --ckpt_override solver=train/ckpts/seq_light/solver_math \
  --ckpt_override outer=train/ckpts/seq_light/outer_math
```
Modify `--style`, `--dataset`, and `ckpt_override` to switch to other configurations.

---

### Distillation-Style

```bash
python inference/run.py \
  --style distillation \
  --dataset math500 \
  --device cuda \
  --ckpt_override expert=train/ckpts/distill/expert_math \
  --ckpt_override learner=train/ckpts/distill/learner_math \
  --ckpt_override outer=train/ckpts/distill/outer_math
```

Modify `--style`, `--dataset`, and `ckpt_override` to switch to other configurations.

---

### Mixture-Style

```bash
python inference/run.py \
  --style mixture \
  --dataset math500 \
  --device cuda \
  --ckpt_override math=train/ckpts/mixture/math_expert \
  --ckpt_override code=train/ckpts/mixture/code_expert \
  --ckpt_override science=train/ckpts/mixture/science_expert \
  --ckpt_override summarizer=train/ckpts/mixture/summarizer \
  --ckpt_override outer=train/ckpts/mixture/outer
```

Modify `--style`, `--dataset`, and `ckpt_override` to switch to other configurations.

---

### Deliberation-Style

```bash
python inference/run.py \
  --style deliberation \
  --dataset bamboogle \
  --device cuda \
  --tavily_keys_file keys.txt \
  --ckpt_override reflector=train/ckpts/deliberation/reflector \
  --ckpt_override toolcaller=train/ckpts/deliberation/toolcaller \
  --ckpt_override outer=train/ckpts/deliberation/outer
```

Modify `--style`, `--dataset`, and `ckpt_override` to switch to other configurations.
