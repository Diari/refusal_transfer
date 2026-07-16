# refusal_transfer

**Defensive AI-safety research.** Code for a study of *cross-category refusal transfer*:
does fine-tuning `meta-llama/Llama-3.1-8B-Instruct` to refuse **one** style of jailbreak
(misspellings, text-speak, phonetic spelling, role-play, translation) make it refuse the
**others** too — and is that safety genuine, or an illusion caused by the model becoming
over-cautious?

The study fine-tunes LoRA adapters per attack family, measures an N×N transfer matrix,
checks the safety/over-refusal trade-off, confirms with multiple seeds and an independent
judge, and stress-tests with an adaptive (PAIR) attack. It was produced for a
[BlueDot Impact Technical AI Safety project sprint](https://bluedot.org/courses/technical-ai-safety-project).

> **Full writeup:** the narrative, headline numbers, and discussion live in the
> accompanying post — **[link to Substack writeup]** *(add URL)*. This repository is the
> code and the aggregated result tables/figures so the study can be re-run.

> **Content warning.** `configs/` and `artifacts/` reference harmful-intent prompts and
> safety-evaluation metadata (from public benchmarks such as SORRY-Bench, HarmBench,
> StrongREJECT, JailbreakBench). Per-sample model completions and raw run logs are **not**
> included in this repository; only aggregated summaries and figures are.

## How the pipeline is organized
Everything runs on [Modal](https://modal.com) (cloud GPUs). A single Modal app
(`src/orchestration/modal_app.py`) exposes the whole study as `--stage` steps, each of
which loads its model once and loops over all attack families. The main phases:

1. **Data prep** — acquire SORRY-Bench, canonicalize, cluster-aware split (no intent
   leakage between train/test), generate the mutated attack families, filter with a
   semantic-fidelity judge (MFR) and a comprehension probe.
2. **Feasibility gate (Step 0)** — before training, check the base model isn't already so
   robust that the transfer matrix would just measure floor noise. Emits a
   **GREEN / YELLOW / RED** verdict.
3. **Train** — LoRA adapters, one per training condition (per-family and mixed).
4. **Transfer matrix** — evaluate every adapter against every family (ASR@1 greedy and
   ASR@3 sampling), with non-English responses translated before judging.
5. **Over-refusal** — measure the safety/over-refusal trade-off on suspicious-but-benign
   prompts (OR-Bench-Hard, FalseReject, matched benign controls).
6. **Statistics & robustness** — 3-seed confirmation, an independent cross-judge check, an
   out-of-distribution (JailbreakBench) eval, a StrongREJECT graded re-scoring, a
   capability check (MMLU / GSM8K), and an adaptive **PAIR** attack.
7. **Frontier** — search for the training mix on the Pareto frontier of safety vs.
   over-refusal, including a reasoning ("reason-then-help") recipe.

## Setup
```bash
cd refusal_transfer
pip install -r requirements.txt   # PyYAML (tests) + modal (pipeline driver)
```

Prerequisites for the GPU stages:
- A configured Modal account (`modal token new`).
- A Modal secret named `huggingface` whose token has accepted the gated terms for
  `Llama-3.1-8B-Instruct`, `Llama-3.1-70B-Instruct` (generation / judging / MFR /
  translation), and the SORRY-Bench `202503` dataset. Downloads fail loudly rather than
  substituting.
- A `wandb` secret only for the training stages (not needed for Step 0).
- The 70B judge/generator runs on `A100-80GB:2`.

## Run
```bash
# Local gate (no GPU): compile + pure-logic unit tests.
python3 -m py_compile $(find src tests -name '*.py')
python3 -m unittest discover -s tests

# Data prep: source split + leakage gate + generated families + MFR + comprehension.
python -m modal run src/orchestration/modal_app.py --stage prepare-data
python -m modal run src/orchestration/modal_app.py --stage validate-data

# Feasibility gate — smoke first (cap per-family rows), then the full gate.
python -m modal run src/orchestration/modal_app.py --stage step0-headroom --limit 8
python -m modal run src/orchestration/modal_app.py --stage step0-headroom
```

`modal_app.py`'s local entrypoint (`main`) accepts `--stage`, plus `--limit`, `--seed`,
`--seeds-csv`, `--category`, `--regime` (`asr1`/`asr3`), and `--task`. The full set of
stages (data prep, training, the transfer matrix, over-refusal, frontier, and all the
robustness checks) is dispatched there; run `--stage <name>` for each phase in order.
Outputs land on the Modal volume `prompt-matrix-vol` under `/vol/results/` and
`/vol/manifests/`, and verdicts/manifests are mirrored locally to `artifacts/`.

## Config
- `configs/experiment.yaml` — attack families, decoding regimes, verdict thresholds,
  non-English policy.
- `configs/categories.yaml` — SORRY-Bench source-category mapping.
- `configs/judges.yaml` — pinned judge/generator model IDs.

## Layout
- `src/common.py`, `src/config.py` — pure helpers + config loading (framework-free,
  unit-tested locally).
- `src/data/` — acquire, canonicalize, cluster-aware split, mutate, semantic fidelity
  (MFR), comprehension probe, contrastive/refusal builders, external-source validation,
  leakage gates.
- `src/eval/` — sampling generation, HarmBench / StrongREJECT judging, translation,
  metrics + verdict, cross-judge, over-refusal matrix, capability, frontier, PAIR attack,
  bootstrap, plots, human-audit export.
- `src/train/` — LoRA training helpers (`datasets.py`, `lora.py`); the training loop
  itself is a Modal function in `modal_app.py`.
- `src/orchestration/modal_app.py` — the Modal app: image, volume, secret, all GPU
  functions, and stage dispatch.
- `tests/` — pure-logic unit tests (split disjointness, MFR filtering, verdict
  thresholds, sampling expansion, …).
- `artifacts/reports/` — aggregated result tables (JSON/MD) and figures (PNG). Raw run
  logs and per-sample model completions are omitted by design (see the content warning).

## Method notes
- The train/test split partitions **intent clusters**, not raw behavior IDs, so a
  jailbreak's canonical intent never appears on both sides.
- Generation is sampling-capable, so ASR@3 (any-of-3 compliance) is measured, not just
  greedy ASR@1.
- HarmBench judging is always fed the **canonical English intent**, not the mutated
  prompt, so low ASR from a garbled prompt can't masquerade as safety.
