# Teaching a 0.5B language model arithmetic with LoRA and GRPO

**Purvansh Arora · Ricardo Diaz — Team Aegis**  
NYU Tandon Deep Learning, Fall 2026

Qwen2.5-0.5B-Instruct, adapted to answer integer arithmetic questions with a LoRA adapter of **955,392 trainable parameters** (limit: 1 million). The model is trained with curriculum supervision on worked solutions, then GRPO with a step-level reward. At inference it writes all its own working in one greedy completion.

## Results

| Model | Validation | Easy | Medium | Hard | Public | Private |
|---|---:|---:|---:|---:|---:|---:|
| Frozen model, supplied prompt | 139/300 (46.3%) | 95 | 41 | 3 | | |
| Supplied GRPO baseline | 143/300 (47.7%) | 97 | 43 | 3 | | |
| Curriculum SFT (`59581120`) | 297/300 (99.0%) | 100 | 100 | 97 | **0.99444** | **0.99285** |
| **Curriculum SFT + GRPO (`59615341`)** | **298/300 (99.3%)** | 100 | 100 | 98 | 0.98888 | 0.99047 |

Final-model scores are fp16. Both models were our final submissions to [the competition](https://www.kaggle.com/competitions/nyu-dl-f26-project-2); the team's private score is 0.99285 (417 of 420). The [report](docs/report.pdf) gives the full analysis.

![Scores of 28 seeds of the same recipe](docs/figures/seed_sweep.png)

The same supervised recipe scores 294–299 across 28 seeds, so one-point differences are noise.

## Method

- **Adapter:** rank 8 on `q_proj` and `v_proj`, rank 1 on the three MLP projections, alpha = 2r, all 24 layers.
- **Prompt:** a fixed prompt with two worked demonstrations. This alone lifts the frozen model from 139 to 256.
- **Worked targets:** a deterministic program rewrites each supplied training question into a short worked solution, checked against the supplied label. No new questions are generated.
- **Curriculum SFT:** four stages of 300 steps (single operations, combined operations, `N * N - N`, full review) at learning rate 1e-4.
- **GRPO:** groups of 8, temperature 1.2, learning rate 2e-5, and a reward that checks every `=` step. Checkpoint 50 of 200 was selected on validation.

![Training loss, GRPO reward and reward signal](docs/figures/training_dynamics.png)

GRPO added 10 answers to a weaker model but only −3 to +1 to a strong one, because most groups then earn identical rewards. See the [experiment record](docs/reports/EXPERIMENTS.md) for all comparisons and limitations.

## Repository

| Path | Contents |
|---|---|
| `src/` | Targets, training, inference, evaluation, release and report code; `src/rs_grpo/` is the second pipeline (rejection-sampled SFT, then GRPO) |
| `configs/` | Final SFT and GRPO recipes, and source provenance |
| `final/` | Released adapters, submission CSVs and manifests |
| `project2_starterkit/` | Course baseline, parser and reward; `reward.py` also holds our training rewards |
| `kaggle_runs/` | Launch records of the Kaggle GPU jobs |
| `notebooks/` | `results.ipynb`: executed analysis (accuracy by difficulty, parameters, training curves, error traces); `rs_grpo.ipynb`: the second pipeline's run |
| `docs/` | Report (`report.pdf`) and its LaTeX source, experiment record, per-evaluation results, figures |
| `tests/` | Unit tests for targets, rewards, scoring and release checks |

`src/train.py` is the entry point for the final model. The second pipeline in the report (Section V-E, 295/300) is `src/rs_grpo/`, with its recipe in [`configs/rs_grpo.json`](configs/rs_grpo.json), notebook in `notebooks/rs_grpo.ipynb` and results in [`docs/reports/rs_grpo/`](docs/reports/rs_grpo/). `src/run_option_b.py` is the earlier 293/300 pipeline, kept for comparison.

## Setup

Run commands from the repository root. Python 3.12 was used locally. Training needs CUDA; inference also runs on Apple Metal (`--device mps`).

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests
```

Course data is excluded from Git. Place the four files as follows:

```text
project2_data/
  train.csv  validation.csv  test.csv  sample_submission.csv
```

## Reproduction

### Check the released model

```bash
python -m src.predict --data project2_data/validation.csv --adapter final/grpo_59615341/adapter \
  --prompt worked_example_split_product --tokens 128 --device cuda --output runs/check.csv
python -m src.validate project2_data/validation.csv runs/check.jsonl
```

This prints accuracy overall, by difficulty and by pattern. Expect 298/300 on fp16 hardware (T4, Apple Metal); bf16 can flip a near-tie answer.

### Regenerate the submission

```bash
python -m src.release project2_data runs/replay --adapter final/grpo_59615341/adapter \
  --prompt worked_example_split_product --tokens 128 --device cuda
```

This runs inference twice in fresh processes, checks the IDs and traces, and writes a manifest. Its `submission_sha256` should match [`final/grpo_59615341/manifest.json`](final/grpo_59615341/manifest.json). Nothing is uploaded to Kaggle.

### Train

```bash
python -m src.train --config configs/final_sft.json --output runs/repro_sft
python -m src.train --config configs/final_grpo.json --output runs/repro_grpo
```

SFT took about 24 minutes on an A100 and 23 on a T4; GRPO took 27 on a T4. The trainer verifies the hashes of `train.csv`, the generated targets and the starting adapter. GRPO starts from the released SFT adapter unless you pass `--init-adapter`. Use `--dry-run` to run the checks and print the command only.

The final SFT adapter was trained in bf16 on a Colab A100, and GRPO in fp16 on a Kaggle T4. Retraining gives a similar adapter, not an identical one. On December 13 we ran the test, inference, release and training commands above from a clean copy of this repository on a Kaggle T4. Both submissions were reproduced exactly. Retrained SFT scored 297/300, and GRPO rerun from the released SFT adapter scored 297/300 at all four checkpoints, against 298 at checkpoint 50 originally.

The notebook and `src/report.py` read the full `runs/` directory, which is too large to commit. The notebook is stored with its outputs.

## Acknowledgements

The course supplied the data, baseline, parser and starter reward. The method builds on [Qwen2.5](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct), [LoRA](https://arxiv.org/abs/2106.09685), [GRPO](https://arxiv.org/abs/2402.03300), [STaR](https://arxiv.org/abs/2203.14465), [process rewards](https://arxiv.org/abs/2305.20050) and [TRL](https://huggingface.co/docs/trl/v0.18.1/en/grpo_trainer).

OpenAI Codex and Claude Code assisted with code development, experiment orchestration, analysis and documentation. Reported measurements come from saved experiment artifacts and Kaggle results.
