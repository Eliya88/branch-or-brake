# Evaluation protocol: hypotheses, statistics and token accounting

`docs/freeze1.md` holds the frozen thresholds. This file holds the rest of the evaluation
protocol: what was tested, how, and what counts as a token.

**Where it comes from.** These rules were written in the project's internal plan before the
FREEZE-1 tag (`c7390bf`, Dec 17, 2026). The plan is not public, and `freeze1.md` cites its
sections as "spec E" (sections 1 to 3 here) and "spec B.6" (section 4 here). This file was
written on Dec 23, 2026, after the test runs, so the public history does not prove the
earlier date. Details that were fixed or changed later are listed in section 5.

## 1. Hypotheses

* **H1, brake efficiency.** On MATH-500, Branch-or-Brake uses at least 25% fewer total
  generated tokens than CoT, and the 95% confidence interval of the accuracy difference has a
  lower bound of at least -2.0 pp. The CoT value of each problem is its mean over the 8 logged
  samples.
* **H2, branch value.** On the hard subset (MATH-500 levels 4-5 plus AIME, pooled over seeds),
  Branch-or-Brake is more accurate than our brake alone (one-sided paired bootstrap clustered
  by problem, p < 0.05). The brake runs online with the same per-branch seeds. At matched
  tokens, Branch-or-Brake is also at least as accurate as Majority@N, interpolated linearly
  between values of N (the interval of the difference excludes 0).
* **H3, Pareto.** No baseline operating point dominates Branch-or-Brake on either benchmark.
* **"Better trade-off"** means that H1 holds and that H2 or H3 holds.

## 2. Statistics

* Paired bootstrap over problems with 10,000 resamples and 95% intervals. Results are first
  averaged per problem over seeds and samples, so the bootstrap is clustered by problem.
* McNemar's test is not used, because pairs from different seeds of one problem are not
  independent.
* AIME is reported per year and pooled.
* Every comparison states its number of problems and seeds.

## 3. Objective 2: do hidden states add information?

The unit is a checkpoint, and uncertainty is clustered by problem. There are two targets:

* **Y1, safe to stop:** the probe answer is correct now and at every later checkpoint.
* **Y2, unstable:** the answer at the next checkpoint differs.

| Logistic model | Features |
|---|---|
| M0 | Entropy features and position |
| M1 | M0 plus probe features (confidence, stability count) |
| M2 | M1 plus hidden-state drift (value, moving average, slope) |
| M0+D | M0 plus the same drift features |

The models are fitted on the pilot and evaluated frozen on the MATH-500 and AIME logs.

* Drift **adds information beyond token entropy** if the interval of AUROC(M0+D) - AUROC(M0)
  excludes 0 on the test logs. This is the primary statistic.
* Drift **helps the controller** if, in addition, the interval of AUROC(M2) - AUROC(M1)
  excludes 0 and a drift arm improves the controller.

## 4. Token accounting

1. **Reasoning tokens** are all tokens sampled on any branch, pruned branches included. A
   prefix shared by several branches counts once.
2. **Probe tokens** are the answer tokens generated inside every probe the policy ran. In a
   replay, a policy pays only for the probes its own schedule triggers before it stops, not
   for every probe in the log.
3. **Final tokens** are everything generated after `</think>`, and forced answers. A brake
   writes no conclusion, so it has none.
4. **Total generated** = reasoning + probe + final. This is the primary metric. **Total
   processed** adds the prompt tokens inserted for probes and for EAT's entropy check. It is
   the secondary metric.
5. The problem's own prompt is in neither total, because it is the same for every method.
6. Majority@N costs the sum of its N full traces. A trace stopped early counts only the tokens
   produced before the stop.
7. Work repeated for engineering reasons (a job that ran out of memory or was resumed) is not
   charged.
8. Wall-clock time is secondary, because the vLLM and Hugging Face runs are not comparable in
   speed.
9. **Caps.** Each branch may generate as many tokens as CoT (16,384 on MATH-500, 32,768 on
   AIME). Each problem may generate twice that, summed over all branches. Branch-or-Brake and
   the EAGer-style baseline have the same caps.
10. **Probe overhead** is probe tokens divided by total generated.

**When a cap is reached,** each active branch returns its last valid probe answer. A branch
without one gets a forced answer: `</think>`, the probe wording, and at most 32 generated
tokens, charged as final tokens. Replayed CoT traces that hit the length limit follow the
same rule.

## 5. Clarifications and deviations

* **H3, operating points.** The plan did not say which points count. The analysis
  (`bob.analysis.h3_pareto`) counts every replayed configuration on the test logs, our own
  brake included, replayed CoT, Majority@N, the online EAGer-style runs and the online brake.
  A point dominates if its accuracy is at least as high and its token count at most as large,
  with one of the two strictly better, on point estimates. Ablations of Branch-or-Brake do
  not count.
* **Majority@N on cut-off traces.** The plan gave these the forced answer too. The analysis
  uses the logged samples as they are, so a cut-off trace has no vote. For this reason the
  README compares Majority@N with the mean of the logged samples, not with the replayed CoT.
  *Correction, Dec 28, 2026:* a cut-off trace does vote if its text already contains a boxed
  answer. This happened in 9 of 4,000 samples on MATH-500 (4 correct), 3 of 960 on AIME
  2024-25 (none correct) and 8 on Qwen3-8B (5 correct). The reported numbers include these votes.
* **No online ablation without drift.** FREEZE-1 has no drift arm, so this ablation would
  equal the frozen method. It was dropped on the day of the freeze.
* **Runs added later.** The no-pruning ablation and the Qwen3-8B transfer test use the frozen
  thresholds and are not part of H1 to H3.

Deviations in the frozen configurations are in section 6 of `freeze1.md`.

## 6. Resuming a stopped run

Every run driver skips finished work when it is started again. `tests/test_resume.py` kills
each driver while it is saving and checks that the resumed run leaves the same results as an
uninterrupted one. It uses a fake model. On a GPU a resumed batch holds other rows, and
rounding in bf16 can then change a sampled token, so a resumed GPU run is complete but not
bit-identical.

## 7. Failure labels

The labels in `labels/` were made by Claude under the written rubric in `labels/RUBRIC.md`,
not by a person.
