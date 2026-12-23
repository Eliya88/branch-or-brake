# FREEZE-1 pre-registration note

Date: Dec 17, 2026. Code: `2533703` (picks in `src/bob/analysis/branch_grid.py`). Everything
below was chosen on the pilot (300 MATH-train problems, 60 per level, 4 samples each) and on
40 pilot level 4-5 problems for the online branch sweep. No MATH-500 or AIME result, label or
log statistic was used. The Objective 2 test stage, the P4 replays and the P5/P6 test runs
start only after the FREEZE-1 tag.

Note added Dec 23, 2026: "the spec" below is the project's internal plan, which is not public.
Its evaluation rules ("spec E" and "B.6") are in [protocol.md](protocol.md). Only this note and
the links to that file were added after the tag.

## 1. Shared settings

| Item | Frozen value |
|---|---|
| Model | `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B`, revision `916b56a44061fd5cd7d6a8fb632557ed4f724f60`, bf16, sdpa |
| Sampling | temperature 0.6, top-p 0.95, prompt template `r1-math-v1` |
| Per-branch cap | MATH-500 16,384, AIME 32,768 new tokens (the CoT caps) |
| Per-problem cap | 2 x the per-branch cap: 32,768 (MATH-500), 65,536 (AIME), all branches summed (B.6 rule 9, confirmed: no brake configuration reached it on the pilot, max 19,273) |
| Cached-token cap | 72,000 per GPU, probe prefix copies in micro-batches of at most 12,000 tokens. A problem must fit alone: rows x (prompt + per-branch cap + 512) + probe reserve <= 72,000 |
| Branching shape | MATH-500: Branch-or-Brake b_max 3, EAGer-style M 4. AIME: 2 sequences decoding at once and 3 in total for both methods (section 4) |
| Probe | DEER wording `\n\n**Final Answer**\n\boxed`, geometric-mean confidence over the answer tokens inside the braces |
| Checkpoints | detector checkpoints (paragraph break or transition word, min segment 32, interval fallback 256) |
| Accuracy floor rule | minimum mean total generated tokens subject to pilot accuracy >= CoT - 1 pp |

## 2. Brake side (replay, calibrated on 1,200 pilot traces)

CoT on the pilot: 95.00% (replayed, budget-forced answers included), 3,200 mean generated
tokens. Floor 94.00%.

| Method | Frozen configuration | Pilot accuracy | Mean generated | vs CoT | Spec-E false-brake rate |
|---|---|---|---|---|---|
| **Ours (brake)** | K 2, lambda_c 0.998, g 128, detector checkpoints, probe must close `</think>`, no drift arm | 94.67% | 1,749 | -45.3% | 1.17% |
| DEER | lambda 0.995 | 94.00% | 1,689 | -47.2% | 1.83% |
| Dynasor | patience 16 (none feasible, most accurate) | 93.75% | 2,548 | -20.4% | 1.75% |
| EAT | alpha 0.3, delta 7.2e-3 | 94.17% | 2,923 | -8.7% | 1.33% |
| Majority@N | no threshold | | | | |

**Override of the minimum-token rule for ours.** The rule picks `det+tc_K1_l0.998_g128`
(94.00%, exactly on the floor, 1,617 tokens). We freeze the K = 2 configuration instead
(8 traces of margin, 1,749 tokens). Reasons, fixed before any test data: H1 needs the
MATH-500 lower CI bound of Δaccuracy >= -2.0 pp with a half-width of about 2 pp, so a
zero-margin pick that loses 1 pp out of sample fails H1. Both K = 2 candidates clear the -25%
token target by about 20 points. K = 1 brakes on a single confident probe, which is risky on
AIME. K = 2 keeps stability a real part of the method. DEER's lambda follows the rule
unchanged (its rule pick is 94.00% at 1,689 tokens. At 94.67% DEER needs lambda 0.998 and
1,782 tokens, ours 1,749).

**Drift arm removed from the brake.** Every drift arm tried (drift stalled below p25 as the
spec first wrote it, drift above p75, drift EMA above p75) lowered pilot accuracy by 2-8 pp.
Drift stays in Objective 2 and is logged online.

**Search budget (brake).** Ours: 24 + 1 (pass 1), 24 + 1 (pass 2), 24 + 1 (pass 3), the +1
being a drift diagnostic that is never chosen. Passes 1-2 explored the grid range and the
drift arm, pass 3 is the final grid. DEER 12 + 12 (passes 1, 2), Dynasor 5 + 8, EAT 24.
Rerun of pass 3 with corrected metrics: same picks.

## 3. Objective 2

* Layer: centered drift at L = 18 (CV AUROC of M0+D on Y1 0.689), centered with the pilot
  mean hidden state `center.npz`.
* Models M0, M1, M2, M0+D refit on the whole pilot and frozen in `objective2_models.joblib`.
  Pilot design: detector checkpoints, deer template, checkpoints 0 and 1 of each trace
  dropped, standardized L2 logistic regression, causal covariates only.
* Pilot out-of-fold ΔAUROC(M0+D - M0): Y1 +0.079 [0.059, 0.098], Y2 +0.032 [0.017, 0.045].
  ΔAUROC(M2 - M1): Y1 +0.003, Y2 0.000.
* Test stage: `python -m bob.analysis.objective2 test --run p2-math500-gen --confirm-frozen`
  and the same for `p2-aime-gen`, 10,000 problem-clustered bootstrap resamples. The decision
  rules of spec E ([protocol.md](protocol.md), section 3) are unchanged.

## 4. Branch side (online sweep, row 6a)

Sweep: 40 pilot level 4-5 problems, 1 sample each, the same sample seed for every
configuration (paired), the frozen brake inside Branch-or-Brake. Grid placed label-free from
the pilot L4-5 logs: tau_H at quantiles of the segment entropy where the uncertainty arm
holds (q50 0.328, q75 0.507, q90 0.704 nats), EAGer theta rate-matched to the BoB firing
rate, prune threshold s = p10 of the per-trace lowest group confidence (window 512) = 9.16.
References on the same 40 problems from the pilot logs (4 samples each): CoT 86.88% at 4,990
tokens, brake alone 88.13% at 2,958. Floor 85.88%.

### Frozen configurations

**Branch-or-Brake** (`BRANCH_PICK`, `bob_tq90_l0.9_prune_cap3`): tau_H 0.7042 on the mean
segment entropy, lambda_low 0.9, b_max 3, n_new 2, max_total_branches 3, cooldown 2 probed
checkpoints with a root cooldown, R_min 2,048, prune when the 512-token group confidence
falls below 9.1623, vote weighted by group confidence. With max_total_branches 3 a problem
forks at most once, into three branches.

**EAGer-style baseline** (`EAGER_PICK`, `eager_rq90`): token entropy theta 3.3206 (rate-matched
to tau_H q90), at most M = 4 sequences per problem, unweighted majority vote, no brake, no
pruning.

**AIME rule.** At AIME's per-branch cap of 32,768 only two rows of one problem fit the
cached-token cap, so neither b_max 3 nor M 4 can run there. The per-branch cap stays 32,768
(problem cap 65,536) and both methods get the same shape, two sequences decoding at once and
three in total:

* Branch-or-Brake (`BRANCH_PICK_AIME`): `BRANCH_PICK` with b_max 2. max_total_branches stays
  3, so each fork adds one child while there is room.
* EAGer-style (`EAGER_PICK_AIME`): theta 3.3206, max_concurrent 2, max_sequences 3. A third
  sequence can start only after one of the first two has finished. Unweighted vote ties go
  to the answer with the larger summed group confidence of its supporters, then to the
  lowest branch id. With two or three ballots a lowest-id tie-break would hand most ties to
  the root. The group-confidence tie-break gives EAGer a slightly better vote than plain
  majority, which is conservative for H2/H3 comparisons, and the report says so.

MATH-500 uses `BRANCH_PICK` and `EAGER_PICK` unchanged (lowest-id tie-break, no concurrency
cap). Neither AIME shape was run in row 6a, which used MATH L4-5 at 16,384.

### Pass 1 and pass 2 (both reported)

| Pass | Configuration | Accuracy | Oracle | Mean generated | vs CoT | Branches | Branched | Problem-cap stops |
|---|---|---|---|---|---|---|---|---|
| 1 | bob_tq75_l0.9 | 82.5% | 95.0% | 7,391 | +48% | 2.73 | 57% | 4 |
| 1 | bob_tq50_l0.9 | 85.0% | 95.0% | 9,026 | +81% | 3.67 | 80% | 4 |
| 1 | bob_tq75_l0.99 | 82.5% | 87.5% | 8,187 | +64% | 3.00 | 57% | 3 |
| 1 | bob_tq75_l0.9_prune | 90.0% | 90.0% | 6,336 | +27% | 2.85 | 57% | 1 |
| 1 | eager_rq50 | 90.0% | 90.0% | 13,172 | +164% | 3.15 | 80% | 6 |
| 1 | eager_rq75 | 90.0% | 90.0% | 11,083 | +122% | 2.50 | 60% | 6 |
| 1 | **eager_rq90** | 87.5% | 92.5% | 9,533 | +91% | 2.30 | 55% | 2 |
| 1 | eager_th2.0 | 95.0% | 95.0% | 17,159 | +244% | 4.00 | 100% | 6 |
| 2 | bob_tq90_l0.9_prune | 90.0% | 90.0% | 4,754 | -4.7% | 1.68 | 23% | 1 |
| 2 | **bob_tq90_l0.9_prune_cap3** | 87.5% | 87.5% | 3,147 | -36.9% | 1.40 | 20% | 0 |

* **Pass 1** (4 + 4 configurations, the spec's budget) showed that pruning is required (the
  unpruned BoB configurations lose correct answers in the vote: oracle 87.5-95% against
  accuracy 82.5-85%) and that tau_H at q75 exceeds the MATH-500 H1 token budget. The
  rule's pass-1 pick was `bob_tq75_l0.9_prune`. The pre-set redundancy rule kept lambda_low
  0.99 (it raised firing by 36%), so tau_H q90 had not run.
* **Pass 2** (decided after reading pass 1, same 40 problems, no test data) added two
  sparser pruned configurations: tau_H q90 with pruning, and the same with
  max_total_branches 3. The rule's pick over both passes is the capped one, frozen above.
* **Search budget (branch).** Branch-or-Brake 4 + 2 online configurations, EAGer-style 4.
  The spec allows at most 4 each, so Branch-or-Brake exceeds it by two, and the report
  says so.
* **Caveat, recorded before the test runs.** On these 40 problems the frozen BoB
  configuration does not beat the brake alone (87.5% at 3,147 tokens against 88.1% at 2,958).
  One problem is 2.5 pp, so the pilot cannot separate them. H2 is tested as pre-registered
  and a negative result will be reported as such.

## 5. Hypotheses

H1, H2, H3, the statistics and the Objective 2 decision rules are those of spec E, unchanged
([protocol.md](protocol.md), sections 1 to 3).
For H1 the method is Branch-or-Brake with the frozen brake and branch configurations above.
H2's comparator is brake-only ours online with the same per-branch seeds (row 7b).

## 6. Deviations from the spec, all decided on pilot data

1. Brake: minimum-token rule overridden by a margin requirement (K 2 instead of K 1).
2. Brake: no drift arm. DEER's `</think>` condition added to our probe.
3. Branch: a root cooldown of 2 probed checkpoints (the spec gave the root none). Decided
   from L1-3 diagnostics: at q75 13% of L1-3 traces fired at the first probe, 61% at q50.
4. Branch: a forked child starts its own stability count, last answer and last valid probe.
5. Branch: max_total_branches 3 instead of the default 6 (pass 2).
6. Row 6a: two passes, 6 Branch-or-Brake configurations instead of at most 4.
7. Pruning: window 512 tokens, threshold at the pilot p10 (DeepConf uses 2,048 and 16
   warm-up traces per problem).
8. EAGer-style: M = 4 instead of 32 (memory), no reallocation of leftover budget across
   problems (jobs are sharded by problem).
9. EAT stops take the deer probe answer at that position.
10. AIME branching shape (memory): Branch-or-Brake b_max 2, EAGer-style 2 concurrent and 3
    total sequences with a group-confidence tie-break, instead of b_max 3 and M 4. This is
    the spec's first P5 fallback (B_max = 2), applied to both methods so they keep the same
    budget of rows.

## 7. Checks after the tag (engineering, no threshold changes)

* **AIME canary (P5, Gate G3).** With 2 rows at 32k the cache holds about 67.6k tokens. A
  probe at a prefix of about 30k exceeds the 12,000-token probe micro-batch cap and runs
  alone, so its copied prefix adds about 30k tokens (roughly 98k tokens, about 5.5 GB of
  cache next to 15.3 GB of weights). Run one AIME shard of each method first and check that
  peak memory stays under 24 GB with `expandable_segments:True`. If it does not, the fix is
  in the engine's memory handling, not in the frozen thresholds.

## 8. Frozen artifacts

Under `bob-storage/runs/p2-pilot-gen/main/analysis/` unless noted. SHA-256:

| File | SHA-256 |
|---|---|
| `center.npz` | `df44580e4bba62dab25c2af04365022fda8f01740fc4c30367561bed3cdacdce` |
| `objective2_models.joblib` | `0a2763fb9359327227dbe1a07fc25e64eab3e86fb1a0195070646a4978947793` |
| `objective2_pilot.json` | `d9807e37fc09754eb5a1c30497455b0714344cde3bfad5baa29d1e755417a9a3` |
| `calibration.json` | `0743166f524c031caa71fd9a67d26ed533ca687fceacdd2f70f5791580e5b245` |
| `calibration_traces.parquet` | `497d0c473faf63ab71e6cbee76039561be2759473353c190e2bc577a14a45db0` |
| `branch_grid.json` (grid commit `a386cfc`) | `99f5e6291c8f7656fd6454b499f7bd5fda7f606b3eb510ce376dcfebed429bb7` |
| `row6a-branch-sweep/main/analysis/row6a_report.json` | `507eff8bae38020f164607b87f609feec2fceef13e80e00dbbb8e1bc693003ed` |
