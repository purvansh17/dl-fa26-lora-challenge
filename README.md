# Arithmetic reasoning with LoRA and GRPO

Adapt Qwen2.5-0.5B-Instruct on the NYU Fall 2026 course arithmetic data using a rank-8 LoRA adapter and group-relative policy optimization. The original training script and reward parser are in `project2_starterkit/`. Put the four official CSVs in `project2_data/`. Run from the repository root.

## Reproduce the experiments

Use one CUDA GPU and the course-pinned Hugging Face dependencies. Each GPU run records the installed environment. The starter selects FP16 on T4/V100 and BF16 on Ampere or later GPUs.

```sh
python -m pip install -r project2_starterkit/requirements.txt
python project2_starterkit/reward.py
python -m unittest discover -s tests
python scripts/experiment.py project2_data runs/opening
python scripts/coverage.py project2_data runs/extended --steps 900 --interval 150
```

The opening experiment runs the frozen model, a five-step training smoke test, and the independent 150-step supplied baseline. It compares the starter and equations prompts with an eight-example inference batch and a 64-token limit, and evaluates 128 tokens for a prompt when its validation misses include a length-limited completion. Every prediction includes the parsed integer and a trace with the raw completion and stopping reason. The validation reports give exact counts by difficulty and expression pattern and list paired fixes and regressions. Inspect the saved text to distinguish a genuinely wrong calculation from a correct result lost in formatting.

The coverage run starts from the same frozen base, seed 42, rank 8, alpha 16, and the supplied optimizer and GRPO settings. It uses a linear decay over the longer training horizon. Its 150-step checkpoint therefore has a different learning-rate history from the official 150-step baseline. It saves trainable adapters and resumable trainer state every 150 steps and evaluates steps 150, 450, and 900. Use `--prompt` and `--tokens` to carry the selected inference settings into this comparison. To recover a run, pass the checkpoint directory with `--resume` and keep the original total step count and seed.

## Test supervised initialization

The warm start runs one epoch of completion-only supervised training with the starter prompt and the supplied training answers. It evaluates that adapter before a separate 150-step GRPO run begins. This measures the supervised and GRPO contributions under the same decoder.

```sh
python scripts/warm_start.py project2_data runs/warm
python scripts/coverage.py project2_data runs/warm --steps 150 --interval 150 --init-adapter runs/warm/sft/adapter
```

Both commands accept `--device mps` for the separately measured Apple Metal workflow.

## Inspect and reproduce predictions

Open `notebooks/results.ipynb` to inspect measured validation accuracy, training rewards, mixed-reward groups, GPU time, memory, and saved error traces. It reads the downloaded results under `runs/`. The model gets only the expression via a fixed template. The shared parser reads the last line of the completion.

```sh
python scripts/predict.py --data project2_data/validation.csv --adapter runs/opening/baseline/adapter --prompt starter --tokens 64 --output runs/check.csv
python scripts/validate.py project2_data/validation.csv runs/check.jsonl --reference runs/opening/frozen.jsonl
```

After selecting the adapter and decoding settings from validation, use `scripts/release.py DATA OUTPUT --adapter PATH --prompt STYLE --tokens N`. This packages the exact inference code and adapter, generates the 600-row CSV, checks every integer against the model traces and all IDs against the sample submission, and verifies the CSV hash by repeating greedy inference in a fresh process. Kaggle receives only the selected CSV.

## Sources

The course supplies the data, baseline, reward function, parser, and starter notebook. The experiment code extends that baseline. OpenAI Codex assisted with implementation and analysis. [Qwen model card](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) · [LoRA](https://arxiv.org/abs/2106.09685) · [DeepSeekMath and GRPO](https://arxiv.org/abs/2402.03300) · [TRL v0.18.1](https://huggingface.co/docs/trl/v0.18.1/en/grpo_trainer)

## Candidate selection and release

Run `python scripts/select_adapter.py project2_data runs` after downloading the trained candidates. It recomputes their validation scores from the model traces and compares each against the supplied 150-step adapter on the same IDs. Ties go to the shorter decoding limit, then the shorter training run, then the starter prompt. The selected settings and paired changes are in `runs/selection.json`.

The competition closes December 13, 2026 at 11:59 p.m. Eastern. Each team member's report is due December 15 at 11:59 p.m. Eastern.
