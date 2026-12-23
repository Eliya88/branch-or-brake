# Branch-or-Brake

Test-time compute control for reasoning LLMs, without a verifier and without training.

Team: Eliya Ohayon, Omer Dweck. Course project, Large Language Models (Fall 2027).

## Overview

Reasoning models often keep thinking long after they have the answer, and sometimes commit to a
wrong path early. Branch-or-Brake watches one chain of thought while it is being generated and
acts in both directions:

- **Brake.** At natural pauses it asks the model for its current answer with a short probe. When
  the same answer comes back at least twice in a row, with confidence of at least 0.998 and a
  closed `</think>`, it stops and returns that answer.
- **Branch.** When the text since the last pause has high token entropy and the probe is unsure,
  it forks the trace. Weak branches are pruned and the rest vote, weighted by their confidence.

All thresholds were chosen on 300 MATH training problems and frozen before any test run. The
frozen values and every deviation are in [docs/freeze1.md](docs/freeze1.md). The main model is
`DeepSeek-R1-Distill-Qwen-7B`, tested on MATH-500 and AIME 2024-2025. We also replay the frozen brake
on `Qwen3-8B` logs of MATH-500, to see whether it carries over to a second model.

**What we found.** The brake alone works on the model it was tuned on: on MATH-500 it removes 44.7% of the generated tokens and
accuracy moves by -0.3 points (95% CI -0.9 to +0.4). On AIME it removes 11.9% at -0.6 points (-2.7
to +1.3). These numbers replay the brake on logged traces. Run live on MATH-500 levels 4-5 it saves
44.1%. On Qwen3-8B, with the same thresholds, the token savings carry over but the accuracy does not:
62.4% fewer tokens at -3.3 points (-4.9 to -1.8). Branching does not pay off: compared with the brake alone it uses 75% more tokens on the
hard problems without a measurable gain in accuracy. All three pre-registered hypotheses about the
full method failed, and we report them as such.

## Repository layout

| Path | Contents |
|---|---|
| `src/bob/` | Package, one subpackage per module |
| `src/bob/runtime/`, `controller/`, `branching/` | Generation engine, stopping rules, branching |
| `src/bob/orchestration/` | Entry points for GPU runs |
| `src/bob/analysis/` | Replays, reports, statistics and figures (CPU) |
| `configs/registry/` | One YAML entry per experiment run |
| `released/` | Small logs that reproduce the main table |
| `labels/` | Failure labels and the labelling rubric |
| `slurm/` | Cluster job templates |
| `tests/` | Unit and invariant tests, GPU tests in `tests/gpu/` |

## Install

You need [uv](https://docs.astral.sh/uv/) and Python 3.11 or 3.12. Every version is locked in
`uv.lock`.

```bash
uv sync --group dev              # analysis and tests, no GPU, Linux, macOS or Windows
uv sync --group dev --extra gpu  # adds torch and vLLM for generation, Linux with CUDA
uv run pytest
```

## Reproducing the main results

This takes under a minute on a laptop, with no GPU, no network and no model weights:

```bash
uv run python -m bob.analysis.reproduce --check
```

It prints the tables below from the logs in `released/`, runs the hypothesis tests, and exits with
an error if any number differs from `released/main_table.json`. Add `--regrade` to download the two
benchmarks and grade the released answers again.

<!-- main table: output of bob.analysis.reproduce -->
### MATH-500

| Method | Source | Problems | Accuracy | Mean tokens | Accuracy vs CoT (pp) | Tokens vs CoT |
|---|---|---|---|---|---|---|
| CoT | replay, 4 traces | 500 | 93.3% | 3,719 | reference | reference |
| Brake only (ours) | replay, 4 traces | 500 | 93.0% | 2,056 | -0.3 [-0.9, +0.4] | -44.7% |
| DEER | replay, 4 traces | 500 | 91.5% | 1,955 | -1.8 [-2.6, -0.9] | -47.4% |
| Dynasor | replay, 4 traces | 500 | 91.8% | 2,873 | -1.5 [-2.5, -0.5] | -22.7% |
| EAT | replay, 4 traces | 500 | 91.8% | 3,208 | -1.5 [-2.3, -0.6] | -13.7% |
| CoT (all samples) | logs, 8 samples | 500 | 92.4% | 3,762 | reference | reference |
| Majority@2 | logs, 8 samples | 500 | 93.7% | 7,523 | +1.2 [+0.9, +1.7] | +100.0% |
| Majority@4 | logs, 8 samples | 500 | 95.1% | 15,047 | +2.7 [+2.0, +3.4] | +300.0% |
| Majority@8 | logs, 8 samples | 500 | 95.5% | 30,094 | +3.0 [+2.1, +4.0] | +700.0% |
| Brake only (ours), levels 4-5 only | online, 1 seed | 262 | 87.8% | 2,704 | -0.6 [-3.3, +2.0] | -44.1% |
| Branch-or-Brake (ours) | online, 1 seed | 500 | 93.0% | 3,210 | +0.6 [-1.1, +2.2] | -14.7% |
| EAGer-style | online, 1 seed | 500 | 92.6% | 6,141 | +0.2 [-1.3, +1.6] | +63.2% |
| Ablation: entropy-only gate | online, 1 seed | 500 | 92.6% | 3,548 | +0.2 [-1.4, +1.7] | -5.7% |
| Ablation: no pruning, uniform vote, levels 4-5 only | online, 1 seed | 262 | 89.7% | 5,403 | +1.3 [-1.3, +3.9] | +11.8% |

### AIME 2024-2025

| Method | Source | Problems | Accuracy | Mean tokens | Accuracy vs CoT (pp) | Tokens vs CoT |
|---|---|---|---|---|---|---|
| CoT | replay, 8 traces | 60 | 44.6% | 13,874 | reference | reference |
| Brake only (ours) | replay, 8 traces | 60 | 44.0% | 12,227 | -0.6 [-2.7, +1.3] | -11.9% |
| DEER | replay, 8 traces | 60 | 42.7% | 11,289 | -1.9 [-4.2, +0.4] | -18.6% |
| Dynasor | replay, 8 traces | 60 | 39.4% | 9,302 | -5.2 [-8.5, -2.1] | -33.0% |
| EAT | replay, 8 traces | 60 | 39.0% | 8,313 | -5.6 [-8.5, -2.9] | -40.1% |
| CoT (all samples) | logs, 16 samples | 60 | 45.5% | 14,194 | reference | reference |
| Majority@2 | logs, 16 samples | 60 | 47.2% | 28,388 | +1.7 [+0.9, +2.5] | +100.0% |
| Majority@4 | logs, 16 samples | 60 | 56.4% | 56,776 | +10.9 [+8.0, +13.9] | +300.0% |
| Majority@8 | logs, 16 samples | 60 | 64.5% | 113,552 | +19.0 [+13.8, +24.5] | +700.0% |
| Majority@16 | logs, 16 samples | 60 | 67.6% | 227,104 | +22.1 [+15.6, +29.0] | +1500.0% |
| Brake only (ours) | online, 3 seeds | 60 | 47.2% | 12,199 | +1.7 [-3.7, +6.8] | -14.1% |
| Branch-or-Brake (ours) | online, 3 seeds | 60 | 44.4% | 21,614 | -1.1 [-7.4, +5.7] | +52.3% |
| EAGer-style | online, 3 seeds | 60 | 44.4% | 25,697 | -1.1 [-6.9, +4.6] | +81.0% |
| Ablation: entropy-only gate | online, 1 seed | 60 | 51.7% | 19,306 | +6.1 [-2.9, +15.2] | +36.0% |
| Ablation: no pruning, uniform vote | online, 1 seed | 60 | 45.0% | 27,282 | -0.5 [-9.8, +8.6] | +92.2% |

### MATH-500 on Qwen3-8B (transfer test)

| Method | Source | Problems | Accuracy | Mean tokens | Accuracy vs CoT (pp) | Tokens vs CoT |
|---|---|---|---|---|---|---|
| CoT | replay, 2 traces | 500 | 95.3% | 5,250 | reference | reference |
| Brake only (ours) | replay, 2 traces | 500 | 92.0% | 1,975 | -3.3 [-4.9, -1.8] | -62.4% |
| DEER | replay, 2 traces | 500 | 92.7% | 2,049 | -2.6 [-4.0, -1.3] | -61.0% |
| Dynasor | replay, 2 traces | 500 | 92.0% | 3,195 | -3.3 [-4.8, -1.9] | -39.1% |
| EAT | replay, 2 traces | 500 | 60.8% | 833 | -34.5 [-38.5, -30.7] | -84.1% |
| CoT (all samples) | logs, 2 samples | 500 | 93.4% | 5,249 | reference | reference |
| Majority@2 | logs, 2 samples | 500 | 94.4% | 10,499 | +1.0 [+0.4, +1.6] | +100.0% |

- H1 not supported: Branch-or-Brake vs CoT on MATH-500, accuracy +0.6 pp [-1.1, +2.2], tokens -14.7%
- H2 not supported: Branch-or-Brake vs brake only on 322 problems, accuracy -0.2 pp [-3.0, +2.6], one-sided p = 0.57, tokens +75%
- H3 not supported: baselines that dominate Branch-or-Brake: 5 of 75 points on MATH-500, 14 of 77 points on AIME 2024-2025
- Replayed brake vs DEER on MATH-500: accuracy +1.5 pp [+0.8, +2.1], tokens +5.2%
- Replayed brake vs DEER on AIME 2024-2025: accuracy +1.3 pp [-0.2, +2.7], tokens +8.3%
- Replayed brake vs DEER on MATH-500 on Qwen3-8B (transfer test): accuracy -0.7 pp [-2.0, +0.5], tokens -3.6%
<!-- end main table -->

How to read the tables:

- **Replay** rows apply a stopping rule to logged CoT traces, so every rule sees the same traces.
  Their CoT reference is replayed on those traces too, with a forced final answer when a trace hit
  the token cap.
- **Online** rows are real runs of the method. They and Majority@N are compared with the mean of all
  logged CoT samples. On MATH-500 the online brake and the no-pruning ablation ran on
  levels 4-5 only, so their accuracy is not comparable with the full-benchmark rows.
- Without pruning and with a uniform vote, accuracy does not change measurably. On the same problems
  and seed, the full method uses 26% fewer tokens than this ablation on AIME and 13% fewer on
  MATH-500 levels 4-5.
- The **Qwen3-8B** rows are a transfer test. Every threshold is the one tuned on R1-Distill, and
  nothing was tuned on Qwen3 logs. The brake loses accuracy there because the model is often already
  confident in an early wrong answer that it would have corrected later. The brake's accuracy lead
  over DEER on R1-Distill also disappears. A new model needs its own calibration. These rows are not
  part of H1-H3.
- Brackets are 95% confidence intervals from a paired bootstrap over problems (10,000 resamples).
  AIME has only 60 problems, so its intervals are wide.
- Tokens count everything generated: reasoning, probes and final answers, over all branches.

The hypotheses, fixed before the test runs:

- **H1.** On MATH-500, Branch-or-Brake uses at least 25% fewer tokens than CoT, and the lower bound
  of the accuracy difference is at least -2 points.
- **H2.** On MATH-500 levels 4-5 plus AIME, Branch-or-Brake is more accurate than the brake alone
  (one-sided p < 0.05).
- **H3.** No baseline operating point is at least as accurate as Branch-or-Brake with at most as many
  tokens, on either benchmark. A baseline point is any replayed configuration, Majority@N, or an
  online baseline.

### What is in `released/`

| File | Rows |
|---|---|
| `cot.csv.gz` | Every CoT sample of both models: extracted answer, correctness, token count |
| `replay.csv.gz` | Every replayed configuration, averaged per problem |
| `online.csv.gz` | Every online result: voted answer, correctness, branches, token counts |
| `main_table.json` | The expected numbers |

The files hold no problem text and no generated reasoning. `python -m bob.analysis.release` builds
them from the full run directories.

## Data access

MATH-500, MATH and AIME are public and download from the Hugging Face Hub on first use, at the
revisions pinned in `src/bob/data/loaders.py`. No token is needed.

GPQA-Diamond is gated and no experiment here uses it. If you add it, read the Hugging Face token
from the `HF_TOKEN` environment variable, and never commit GPQA examples to this repository.

## Running experiments

Every run is an entry in `configs/registry/`. A 24 GB GPU is enough (we used RTX 3090 cards). Outputs
go to `$BOB_RUNS_DIR`, or to `runs/` in the repository.

**A small online run**, two AIME problems with the frozen brake:

```bash
uv run --extra gpu python -m bob.orchestration.branch_sweep \
    --run-id p5-aime-s1 --method brake --shard 0 --limit 2 --tag demo
```

`--method` is `brake`, `bob` (Branch-or-Brake), `eager` (EAGer-style), or an ablation:
`bob_entropy` (entropy-only gate) or `bob_noprune` (no pruning, uniform vote). A rerun continues
where the last one stopped.

The run takes about 2 minutes on an RTX 3090 once the weights (about 15 GB) are downloaded. Expect
the answers 540 for `2024-I-7` and 204 for `2024-I-1`, at roughly 2,100-2,200 tokens each. Token
counts can differ by a few percent between runs, even with the same seed.

**On Slurm**, copy `slurm/site.env.example` to `slurm/site.env`, fill it in, and submit one array
task per shard. The shard count is in the registry entry. Jobs run offline and read from
`$BOB_STORAGE/hf`, so download the weights and the test datasets there first:

```bash
export HF_HOME=<your BOB_STORAGE>/hf
uv run --extra gpu hf download deepseek-ai/DeepSeek-R1-Distill-Qwen-7B \
    --revision 916b56a44061fd5cd7d6a8fb632557ed4f724f60
uv run --extra gpu python -m bob.analysis.reproduce --regrade  # downloads MATH-500 and AIME
```

The Qwen3-8B run also needs `Qwen/Qwen3-8B` at revision `b968826d9c46dd6066d109eabc6255188de91218`.
The pilot run also needs the MATH training set. Submit its first job with `HF_HUB_OFFLINE=0`.

```bash
slurm/submit.sh --array=0-5 -- python -m bob.orchestration.branch_sweep --run-id p5-aime-s1 --method bob
```

**The full pipeline.** Steps 1 and 2 run for `p2-pilot-gen`, `p2-math500-gen` and `p2-aime-gen`. The
pilot thresholds are already frozen in the code, so the online runs in step 4 do not need steps 1-3.

| Step | Command (`python -m ...`) | Needs |
|---|---|---|
| 1. Generate CoT logs | `bob.orchestration.generate --run-id <run>` | GPU |
| 2. Annotate them with probes | `bob.orchestration.annotate_run --gen-run-id <run> --shards 4` | GPU |
| 3. Calibrate on the pilot | `bob.analysis.features --gen-run-id p2-pilot-gen`, then `bob.analysis.calibrate --gen-run-id p2-pilot-gen` | CPU |
| 4. Online runs | `bob.orchestration.branch_sweep --run-id <p5 run> --method <method>` | GPU |
| 5. Replay the stopping rules | `bob.analysis.p4_replay --run <p2 test run>` | CPU |
| 6. Score the online runs | `bob.analysis.p5_report --run <p5 run>`, then `h2_pooled` and `h3_pareto` | CPU |
| 7. Figures | `bob.analysis.figures` | CPU |

The Qwen3-8B transfer test is steps 1, 2 and 5 with `p6-qwen3-math500-gen`. It needs the pilot's
`calibration.json` from step 3. Annotate it with
`--shards 8 --samples-per-problem 2 --cached-token-cap 32000` to fit in 24 GB.

Each module's docstring lists its options and output files.

## Compute

About 120 GPU-hours on RTX 3090 cards, from the run manifests (Slurm times for Qwen3-8B). Peak GPU memory of the online AIME runs
is about 20 GB.

| Runs | GPU-hours |
|---|---|
| Pilot logs and annotation | 4.1 |
| MATH-500 logs and annotation | 9.9 |
| AIME logs and annotation | 22.8 |
| Branch calibration sweep | 5.9 |
| Online, MATH-500 (5 methods, 1 seed) | 17.2 |
| Online, AIME (5 methods, up to 3 seeds) | 44.5 |
| Qwen3-8B, MATH-500 logs and annotation | 15.5 |

## Baselines

DEER, Dynasor, EAT and EAGer are our own implementations of the published rules, tuned on the same
pilot problems. EAGer-style uses at most 4 sequences per problem on MATH-500 and 3 on AIME, to fit
one 24 GB card, where the paper uses up to 32. No code was copied from the original repositories.

## Generative-AI use

We used Claude Code to write and review code, tests and documentation, and to run analyses. Claude
also made all failure labels and drafted the grading audit. The first draft of the project report was
written with Claude Code from our logs and notes. The authors are responsible for the final content.

## License

MIT, see `LICENSE`. The datasets and model weights are downloaded separately and keep their own licenses.
