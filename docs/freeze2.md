# FREEZE-2: Brake + Restart

Date: Dec 27, 2026. Committed and tagged `FREEZE-2` before any sample of the test set below was
generated. The tag fixes the rule, the hypothesis and the analysis code
(`src/bob/analysis/restart.py`). H1 to H3 of FREEZE-1 stay not supported, whatever this
experiment shows.

## 1. Why a second rule

FREEZE-1 branching did not beat the brake alone. On AIME, 105 of 145 branched runs ended with no
two branches agreeing, so the vote had little to work with. Branches agreed about as often as
independent samples and shared only a short prefix. This rule therefore drops mid-trace forks and
spends the extra tokens on independent braked samples, only until two of them agree.

## 2. The rule

| Item | Frozen value |
|---|---|
| Model, prompt, sampling | As in FREEZE-1 (R1-Distill-Qwen-7B, temperature 0.6, top-p 0.95) |
| Brake inside each sample | FREEZE-1, unchanged (K 2, confidence 0.998, spacing 128, closed `</think>`) |
| Samples | At most 4, drawn one after another, independent |
| Per-sample cap | 12,000 generated tokens (reasoning, probes, conclusion). A longer sample is abandoned, costs 12,000 and has no vote |
| Stop | As soon as 2 samples give the same normalized answer |
| Answer | Most frequent answer. A tie goes to the answer of the shortest tied sample |
| No answer at all | The first sample's last valid probe answer before the cap, else wrong |

## 3. How it was chosen

On the logs of the pilot, MATH-500 and AIME 2024-25, so on data that had already been used as test
data. Many variants were tried: 1 to 8 samples, 2 or 3 agreeing answers, several caps, tie-breaks
and escalation rules. The results on those logs are therefore exploratory and too optimistic, and
only the new test set can confirm the rule:

| Log | Brake alone | Brake + Restart |
|---|---|---|
| MATH-500 | 93.0% at 0.55x CoT tokens | 94.8% at 1.29x |
| AIME 2024-25 | 44.0% at 0.88x | 55.1% at 2.03x |

## 4. Test set

Seven contests from MathArena, pinned in `src/bob/data/loaders.py` (dataset `contests`): AIME 2026,
HMMT February 2026, HMMT November 2025, HMMT February 2025, BRUMO 2025, CMIMC 2025 and SMT 2025.
They have 246 problems. Four are left out because their gold answer is not one exact value:
`hmmt_feb_2025/10`, `brumo_2025/23`, `smt_2025/32` and `cmimc_2025/30`. This was decided from the
gold answers, before any output was seen. **242 problems remain**, none with the text of a MATH or AIME 2024-25
problem. SHA-256 of the sorted ids:
`1e8e4bc0026379100abb637ea767cb81b168c50c5417d73cb5d07c895d417f76`.

All seven contests were held after the model was released (January 2025). A few problems refer to a
drawing that is given only as code or text. They stay in.

Run `p7-contests-gen`: 4 full CoT samples per problem, cap 32,768, all annotated with the FREEZE-1
probe. The rule is replayed on these logs. The samples are independent, so the replay is as faithful
as the replay of the brake.

## 5. Hypothesis H4

Brake + Restart is supported only if **both** parts hold on the 242 problems pooled:

* **H4a.** It is more accurate than one braked sample.
* **H4b.** It is more accurate than Majority@N over full CoT samples at the same number of generated
  tokens, interpolated linearly between values of N.

A part holds if the 95% interval of the accuracy difference is above 0 (paired bootstrap over
problems, 10,000 resamples, the interpolation redone in each). Both parts must hold, so there is no
correction for two tests. Majority@N follows `p4_replay`: ties are split evenly and a cut-off trace
has no vote. Each number is the mean over all 24 orders of a problem's 4 samples. Tokens are counted as in
[protocol.md](protocol.md), section 4.

If the rule uses more tokens than Majority@4 or fewer than Majority@1, the nearest N is used and the
report says so.

**Secondary, reported without a claim:** the rule against one full CoT sample, the rule against the
same rule on full CoT samples (what the brake adds inside it), the brake alone against CoT, and
accuracy per contest.

## 6. Conduct

* One run. No setting changes after the first output. All results are reported, in either
  direction.
* The first generation and annotation shards are an engineering check (memory, format, time). They
  are part of the final data. No accuracy decides whether to go on.
* A failed or stopped shard is resumed with the same command and seeds.
* Problems are not removed later. If a gold answer turns out to be wrong, the main result keeps it
  and a corrected number is given next to it.

## 7. Note added after the run (Dec 28, 2026)

The text above is unchanged. Section 5 says that a cut-off trace has no vote in Majority@N. The
frozen code (`p4_replay`) does give it a vote if its text already contains a boxed answer. This
happened in 6 of the 87 cut-off traces, and all 6 answers were wrong. The reported H4b result is
the output of the frozen code, +7.0 pp [+3.8, +10.1]. Without these six votes it is +6.9 pp
[+3.7, +10.1], so the conclusion is the same. `python -m bob.analysis.restart_breakdown` prints
both numbers and the other exploratory checks.
