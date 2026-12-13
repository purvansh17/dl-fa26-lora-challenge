# Experiment record

Validation is the 300 supplied questions (50 per pattern), scored with one greedy completion, at most 128 new tokens and the course parser. Per-evaluation counts are in [VALIDATION_RESULTS.json](VALIDATION_RESULTS.json), keyed by the original output path. All 26 sweep seeds are in [SEED_SWEEP.json](SEED_SWEEP.json). `N * N - N` was the hardest pattern throughout.

## Progression

| Step | Validation | Public |
|---|---:|---:|
| Frozen model, supplied prompt | 139 | |
| Supplied GRPO recipe, 150 steps | 143 | |
| Frozen model, two worked demonstrations in the prompt | 256 | |
| GRPO with the same two-demonstration prompt | 275 | 0.90000 |
| Split-product demonstration + GRPO step 50 | 280 | 0.92222 |
| Option B: SFT on answers, SFT on own verified traces, GRPO step 100 | 293 | 0.98333 |
| Curriculum SFT, combined targets, seed 42 | 298 | 0.98333 |
| Curriculum SFT, tens targets, seed 42 | 299 | 0.98888 |
| Curriculum SFT, tens targets, seed 123 (`final/sft_59581120`) | 297 | **0.99444** |
| + step-reward GRPO step 50 (`final/grpo_59615341`) | 298 | 0.98888 |
| 10 more seeds of the tens recipe that passed 297 | 297–299 | 0.97777–0.99444 |

Curriculum and later rows are fp16 scores.

## Worked-target formats (seed 42 curriculum, supervised only)

| Format | Change | Overall | `N * N - N` |
|---|---|---:|---:|
| split | tens/ones split; bare `N * N` | 296 | 48 |
| stepwise | every sum and difference also split | 291 | 41 |
| combined | split, plus small-step `N * N` | 298 | 48 |
| tens | combined, plus a small-step `a * (tens digit)` line | 298 | 49 |
| tens10 | also writes the tens product explicitly | 296 | |
| clean | combined, plus borrow-safe subtraction | 297 | 47 |
| reverse | `N * N - N` written least-significant digit first | 258 | 10 |

The first five formats ran on an A100 (bf16), the last two on a T4 (fp16).

## GRPO, reported separately

| Start | Reward, temperature | Before | 50 | 100 | 150 | 200 |
|---|---|---:|---:|---:|---:|---:|
| Option B self-trace SFT | split product, 0.9 | 283 | 286 | 293 | 291 | 291 |
| Curriculum, split targets | split product, 0.9 | 296 | 296 | 296 | 297 | 297 |
| Curriculum, combined targets | split product, 0.9 | 298 | 298 | 297 | 298 | 298 |
| Curriculum, tens, seed 42 | step, 1.2 | 299 | 296 | 296 | 296 | 296 |
| Curriculum, tens, seed 123 | step, 1.2 | 297 | **298** | 297 | 297 | 297 |

GRPO added 10 answers to a weak start and between −3 and +1 to a strong one. On the seed-123 SFT model, 92% of sampled groups had identical rewards at temperature 0.9, which leaves almost no gradient. The figure was 88% at 1.1 and 27% at 1.3, where malformed samples appear.

## What did not help

- Rank-14 attention-only LoRA: 298 and 295 on two seeds.
- A 600-step hard stage instead of 300: 297 (combined) and 295 (tens).
- Averaging the two tens adapters: 297.
- Worked solutions on one pattern only: 222, because the other multi-step patterns regressed.
- Distance-based partial credit: 275 at step 50.

## Lessons

1. Long curriculum SFT was the breakthrough. Earlier worked-solution runs covered about 0.2 epochs; the curriculum covers about 5.
2. Every extra line of working is another chance to slip. Add steps only where errors occur.
3. Seed noise is as large as most effects: 28 seeds of one recipe span 294–299 (mean 296.2, standard deviation 1.4).
4. Precision decides near-ties. bf16 and fp16 can differ by an answer, while Apple Metal and T4 (both fp16) agreed exactly.
5. The final SFT model solves 1,799 of 1,800 training questions, so the remaining gap is generalization to unseen digit combinations.

Validation was used for every selection above, so the 297–299 scores are slightly optimistic.
