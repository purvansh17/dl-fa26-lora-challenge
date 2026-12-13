"""Long curriculum SFT on worked training targets, then GRPO, with validation after each phase.

Stages (each a separate supervised run with its own warmup and cosine schedule, i.e. a restart):
  1. single operations: N + N, N - N, N * N
  2. combined operations: N + N * N, (N - N) * N
  3. hardest pattern: N * N - N
  4. mixed review of all six patterns
The first stage creates a fresh adapter (q/v rank 8 + feed-forward rank 1, 955,392 parameters);
each later stage continues from the previous adapter. Targets come from src/worked_targets.py.
GRPO then starts from the final supervised adapter with the split-product reward.
"""
import argparse
import json
from pathlib import Path

from experiment import ROOT, evaluate, run

STAGES = [
    ("stage1_single", ["N + N", "N - N", "N * N"]),
    ("stage2_combined", ["N + N * N", "(N - N) * N"]),
    ("stage3_hardest", ["N * N - N"]),
    ("stage4_review", None),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--targets", type=Path, required=True, help="JSONL from src/worked_targets.py")
    parser.add_argument("--prompt", required=True, help="Prompt style for training and evaluation")
    parser.add_argument("--device", choices=["cuda", "mps"], default="cuda")
    parser.add_argument("--stage-steps", type=int, default=300)
    parser.add_argument("--rank", type=int, default=8, help="q/v LoRA rank of the fresh stage-1 adapter")
    parser.add_argument("--mlp-rank", type=int, choices=[0, 1, 2], default=1, help="Feed-forward LoRA rank (0 = q/v only)")
    parser.add_argument("--hard-steps", type=int, help="Steps for stage3_hardest (default: --stage-steps)")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--grpo-steps", type=int, default=200)
    parser.add_argument("--grpo-interval", type=int, default=50)
    parser.add_argument("--grpo-lr", type=float, default=2e-5)
    parser.add_argument("--generations", type=int, choices=[4, 8], default=8)
    parser.add_argument("--skip-grpo", action="store_true")
    parser.add_argument("--seed", type=int, default=42, help="Seed for the supervised stages; GRPO keeps seed 42.")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "curriculum.json").write_text(json.dumps(
        dict(vars(args), data=str(args.data), output=str(args.output), targets=str(args.targets),
             stages=STAGES), indent=2))

    adapter = None
    for name, patterns in STAGES:
        stage = args.output / name
        if (stage / "sft" / "adapter" / "adapter_model.safetensors").exists():
            print(f"Skipping finished {name}", flush=True)
        else:
            run(ROOT / "src/warm_start.py", args.data, stage, "--train-only", "--device", args.device,
                "--max-steps", args.hard_steps if name == "stage3_hardest" and args.hard_steps else args.stage_steps,
                "--lr", args.lr, "--scheduler", "cosine",
                "--train-prompt", args.prompt, "--traces-file", args.targets, "--seed", args.seed,
                *(["--init-adapter", adapter] if adapter else ["--rank", args.rank, "--mlp-rank", args.mlp_rank]),
                *(["--patterns", *patterns] if patterns else []))
        adapter = stage / "sft" / "adapter"

    sft = evaluate(args.data, args.output, f"sft_{args.prompt}_128", adapter, args.prompt, 128, device=args.device)
    print("SFT validation:", sft["groups"]["all"], flush=True)
    if args.skip_grpo:
        return
    run(ROOT / "src/coverage.py", args.data, args.output, "--device", args.device, "--init-adapter", adapter,
        "--train-prompt", args.prompt, "--prompt", args.prompt, "--reward-style", "split_product",
        "--train-tokens", 128, "--tokens", 128, "--generations", args.generations,
        "--multiply-subtract-weight", 6, "--retention-stride", 3, "--lr", args.grpo_lr,
        "--steps", args.grpo_steps, "--interval", args.grpo_interval)


if __name__ == "__main__":
    main()
