# Second pipeline results

Outputs of `src/rs_grpo/baseline.py` (report Section V-E), run with the settings in [`configs/rs_grpo.json`](../../../configs/rs_grpo.json) on a Tesla T4.

| File | Contents |
|---|---|
| `base_validation.*` | Frozen model with this pipeline's prompt (0/300) |
| `sft_validation.*` | After rejection-sampled SFT (218/300) |
| `grpo_validation.*` | After 1,000 GRPO steps (295/300) |
| `submission.*` | Test predictions of the GRPO adapter (no Kaggle score reported) |
| `history.json`, `sft_history.json`, `stats.json` | Training logs and run statistics |
| `training_curves.*`, `accuracy_breakdown.png` | Plots (`baseline.py plot`) |
| `adapter_config.json`, `adapter_sft_config.json` | LoRA configurations; the weights are not committed |
