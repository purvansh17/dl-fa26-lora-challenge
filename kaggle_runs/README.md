# Kaggle runs

Launch records for the Kaggle GPU (Tesla T4) jobs. `launch.json` has the entry script, its arguments, and SHA-256 hashes of the uploaded `run.py` and every source file embedded in it. `kernel-metadata.json` is the uploaded metadata. The bundles themselves are not committed because many embed worked targets derived from the course training data.

| Runs | Purpose |
|---|---|
| `opening_grpo` | Frozen model and supplied GRPO baseline |
| `option_b_grpo`, `step100_replay` | Earlier 293/300 pipeline and its replay |
| `focus_grpo` | Extra GRPO on the hardest rows, staged only |
| `combined_hard600`, `tens_hard600` | Longer hard stage |
| `r14_s42`, `r14_s123` | Rank-14 attention-only LoRA |
| `clean_s42`, `clean_s123` | Borrow-safe subtraction targets |
| `reverse_s42`, `reverse_s123` | Reversed-digit targets |
| `stepgrpo_s42`, `stepgrpo_s123` | Step-reward GRPO; `stepgrpo_s123` produced the final model |
| `sweep_a`, `sweep_b` | Seed sweep |
| `t4_replay` | Cross-hardware replay of the released adapters |

The scripts lived in `scripts/` when these jobs ran and are now in `src/`; `entry` uses the new path. `python -m src.package_kaggle` stages a new job. The curriculum runs not listed here used a Colab A100.
