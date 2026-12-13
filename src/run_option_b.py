"""Option B pipeline: SFT warm start (q/v r=8 + MLP r=1), train.csv STaR self-sampling, and focused GRPO.

With the default arguments on CUDA this is the run that produced the submitted 293/300 adapter
(stage3_grpo/grpo_warm/checkpoint-100, Kaggle T4). On Apple Metal the sampling pass uses smaller batches
and a fifth of the retention rows, so its STaR traces differ from the CUDA run.
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

from experiment import ROOT, evaluate, run
from predict import load_predictor, prompt

sys.path.insert(0, str(ROOT / "project2_starterkit"))
from reward import _split_credit, parse_answer


def collect_star_traces(data, adapter, out_path, device, style="worked_example_split_product",
                        target_samples=16):
    """Sample model completions on train.csv and keep verified exact-answer traces."""
    import torch
    from peft import PeftModel
    from transformers import set_seed

    set_seed(42)
    with (data / "train.csv").open(newline="") as source:
        rows = list(csv.DictReader(source))
    target_rows = [r for r in rows if re.fullmatch(r"\d+ \* \d+ - \d+", r["expression"])]
    other_rows = [r for r in rows if not re.fullmatch(r"\d+ \* \d+ - \d+", r["expression"])]

    model, tokenizer = load_predictor(device)
    model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    model.config.use_cache = True
    stop = model.generation_config.eos_token_id
    eos = {stop} if isinstance(stop, int) else set(stop)

    kept = []
    split_hits = 0
    direct_hits = 0
    with torch.inference_mode():
        # Greedy pass on retention subset of non-target rows so SFT keeps step-by-step formatting
        retention_rows = other_rows[::5] if device == "mps" else other_rows
        g_batch = 8 if device == "mps" else 16
        for start in range(0, len(retention_rows), g_batch):
            batch = retention_rows[start:start + g_batch]
            prompts = [tokenizer.apply_chat_template(prompt(r["expression"], style),
                       tokenize=False, add_generation_prompt=True) for r in batch]
            inputs = tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to(device)
            out = model.generate(**inputs, max_new_tokens=128, do_sample=False,
                                 pad_token_id=tokenizer.pad_token_id, use_cache=True)
            for r, toks in zip(batch, out[:, inputs.input_ids.shape[1]:].tolist()):
                end = next((i + 1 for i, tok in enumerate(toks) if tok in eos), None)
                comp = tokenizer.decode(toks[:end], skip_special_tokens=True)
                if parse_answer(comp) == int(r["answer"]):
                    kept.append({"id": r["id"], "expression": r["expression"], "completion": comp})
        print(f"STaR retention pass: kept {len(kept)}/{len(retention_rows)} non-target traces", flush=True)

        # Temperature sampling on N * N - N rows, preferring verified partial-product splits
        t_batch = 2 if device == "mps" else 4
        for start in range(0, len(target_rows), t_batch):
            batch = target_rows[start:start + t_batch]
            prompts = [tokenizer.apply_chat_template(prompt(r["expression"], style),
                       tokenize=False, add_generation_prompt=True) for r in batch]
            inputs = tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to(device)
            out = model.generate(**inputs, max_new_tokens=128, do_sample=True,
                                 temperature=0.9, top_p=1.0, top_k=0,
                                 num_return_sequences=target_samples,
                                 pad_token_id=tokenizer.pad_token_id, use_cache=True)
            decoded = []
            for toks in out[:, inputs.input_ids.shape[1]:].tolist():
                end = next((i + 1 for i, tok in enumerate(toks) if tok in eos), None)
                decoded.append(tokenizer.decode(toks[:end], skip_special_tokens=True))
            for idx, r in enumerate(batch):
                samples = decoded[idx * target_samples:(idx + 1) * target_samples]
                exact_splits, exact_direct = [], []
                for comp in samples:
                    if parse_answer(comp) == int(r["answer"]):
                        credit = _split_credit(comp, r["expression"])
                        if credit and credit[0] and credit[2] and credit[3]:
                            exact_splits.append(comp)
                        else:
                            exact_direct.append(comp)
                if exact_splits:
                    kept.append({"id": r["id"], "expression": r["expression"], "completion": exact_splits[0]})
                    split_hits += 1
                elif exact_direct:
                    kept.append({"id": r["id"], "expression": r["expression"], "completion": exact_direct[0]})
                    direct_hits += 1
            if (start // t_batch + 1) % 15 == 0 or start + t_batch >= len(target_rows):
                print(f"STaR target progress: {min(start + t_batch, len(target_rows))}/{len(target_rows)} | split_hits={split_hits} direct_hits={direct_hits}", flush=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("".join(json.dumps(item) + "\n" for item in kept))
    summary = dict(total_kept=len(kept), target_rows=len(target_rows),
                   target_split_hits=split_hits, target_direct_hits=direct_hits,
                   other_kept=len(kept) - split_hits - direct_hits)
    out_path.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2))
    print("STaR self-sampling summary:", summary, flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", choices=["cuda", "mps"], default="cuda")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--interval", type=int, default=50)
    parser.add_argument("--generations", type=int, choices=[4, 8], default=8)
    parser.add_argument("--target-samples", type=int, default=16)
    parser.add_argument("--collect-only", action="store_true")
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--init-sft", type=Path, help="Reuse an existing Stage 1 SFT adapter.")
    args = parser.parse_args()

    if args.collect_only:
        collect_star_traces(args.data, args.adapter, args.output / "star_traces.jsonl",
                            args.device, style="worked_example_split_product",
                            target_samples=args.target_samples)
        return

    # Stage 1: SFT warm start (q/v r=8 + MLP r=1 = 955,392 trainable params)
    if args.init_sft:
        sft_adapter = args.init_sft
    else:
        sft_dir = args.output / "stage1_sft"
        run(ROOT / "src/warm_start.py", args.data, sft_dir,
            "--device", args.device, "--rank", 8, "--mlp-rank", 1,
            "--train-prompt", "starter", "--eval-prompt", "worked_example_split_product")
        sft_adapter = sft_dir / "sft" / "adapter"

    # Stage 2: STaR self-sampling on train.csv in a clean subprocess
    traces_path = args.output / "star_traces.jsonl"
    run(Path(__file__), args.data, args.output,
        "--device", args.device, "--target-samples", args.target_samples,
        "--collect-only", "--adapter", sft_adapter)
    summary = json.loads(traces_path.with_suffix(".summary.json").read_text())

    # Stage 3: STaR SFT polish on self-generated verified traces (if >= 25 split traces found)
    init_for_grpo = sft_adapter
    if summary["target_split_hits"] >= 25:
        star_dir = args.output / "stage2_star_sft"
        run(ROOT / "src/warm_start.py", args.data, star_dir,
            "--device", args.device, "--init-adapter", sft_adapter,
            "--train-prompt", "worked_example_split_product",
            "--eval-prompt", "worked_example_split_product",
            "--traces-file", traces_path, "--multiply-subtract-weight", 3)
        init_for_grpo = star_dir / "sft" / "adapter"

    # Stage 4: Focused GRPO (128 tokens, G=8, split_product reward, 6x target weight, retention stride 3)
    grpo_dir = args.output / "stage3_grpo"
    run(ROOT / "src/coverage.py", args.data, grpo_dir,
        "--device", args.device, "--init-adapter", init_for_grpo,
        "--train-prompt", "worked_example_split_product",
        "--prompt", "worked_example_split_product",
        "--reward-style", "split_product",
        "--train-tokens", 128, "--tokens", 128,
        "--generations", args.generations,
        "--multiply-subtract-weight", 6, "--retention-stride", 3,
        "--steps", args.steps, "--interval", args.interval)


if __name__ == "__main__":
    main()
