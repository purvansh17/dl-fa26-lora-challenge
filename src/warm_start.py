"""Supervise the adapter on provided training labels before a separate GRPO run."""
import argparse
import csv
import hashlib
import json
import re
import sys
import time
from pathlib import Path

from experiment import BASELINE, evaluate
from predict import PROMPT_STYLES, load_predictor, prompt

sys.path.insert(0, str(BASELINE.parent))
from baseline import CAP


def train(data, output, device, max_steps, rank=8, init_adapter=None,
          train_prompt="starter", multiply_subtract_weight=1, mlp_rank=0, traces_file=None,
          lr=2e-4, scheduler="linear", patterns=None, seed=42):
    import torch
    from datasets import Dataset
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import set_seed
    from trl import SFTConfig, SFTTrainer

    set_seed(seed)
    model, tokenizer = load_predictor(device)
    model.config.use_cache = False
    initial_weights = None
    if init_adapter:
        model = PeftModel.from_pretrained(model, init_adapter, is_trainable=True)
        rank = model.peft_config["default"].r
        initial_weights = hashlib.sha256((init_adapter / "adapter_model.safetensors").read_bytes()).hexdigest()
    else:
        mlp_projections = ["gate_proj", "up_proj", "down_proj"] if mlp_rank else []
        config = LoraConfig(task_type="CAUSAL_LM", r=rank, lora_alpha=2 * rank,
                            target_modules=["q_proj", "v_proj", *mlp_projections],
                            rank_pattern=dict.fromkeys(mlp_projections, mlp_rank),
                            alpha_pattern=dict.fromkeys(mlp_projections, 2 * mlp_rank),
                            lora_dropout=0.0, bias="none")
        model = get_peft_model(model, config)
    parameters = [p for p in model.parameters() if p.requires_grad]
    for parameter in parameters:
        parameter.data = parameter.data.float()
    n = sum(p.numel() for p in parameters)
    if not 0 < n <= CAP:
        raise RuntimeError(f"Unexpected adapter size {n}")

    self_traces = {}
    if traces_file:
        for line in traces_file.read_text().splitlines():
            rec = json.loads(line)
            self_traces[rec["id"]] = rec["completion"]
    with (data / "train.csv").open(newline="") as source:
        rows = list(csv.DictReader(source))
    if self_traces:
        rows = [row for row in rows if row["id"] in self_traces]
    if patterns:
        rows = [row for row in rows if re.sub(r"\d+", "N", row["expression"]) in patterns]
    if not rows:
        raise ValueError("No training rows selected")
    examples = []
    for row in rows:
        expression = row["expression"]
        completion = self_traces[row["id"]] if self_traces else f"FINAL: {int(row['answer'])}"
        example = {"prompt": prompt(expression, train_prompt),
                   "completion": [{"role": "assistant", "content": completion}]}
        weight = multiply_subtract_weight if re.fullmatch(r"\d+ \* \d+ - \d+", expression) else 1
        examples.extend([example] * weight)
    max_length = 128
    if train_prompt != "starter":
        max_length = max(max_length, max(
            len(tokenizer.apply_chat_template(row["prompt"] + row["completion"], tokenize=True))
            for row in examples
        ))
    train_set = Dataset.from_list(examples)
    cuda = device == "cuda"
    bf16 = cuda and torch.cuda.get_device_capability()[0] >= 8
    args = SFTConfig(
        output_dir=str(output), max_steps=max_steps, num_train_epochs=1,
        per_device_train_batch_size=2, gradient_accumulation_steps=4,
        max_length=max_length, completion_only_loss=True, learning_rate=lr, lr_scheduler_type=scheduler, warmup_ratio=.03,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        bf16=bf16, fp16=cuda and not bf16, dataloader_pin_memory=cuda, logging_steps=10,
        save_strategy="no", report_to="none", seed=seed,
    )
    trainer = SFTTrainer(model=model, args=args, processing_class=tokenizer, train_dataset=train_set)
    print(f"Trainable parameters: {n:,}", flush=True)
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    trainer.train()
    trainer.save_model(str(output / "adapter"))
    (output / "history.json").write_text(json.dumps(trainer.state.log_history, indent=2))
    (output / "stats.json").write_text(json.dumps(dict(
        steps=trainer.state.global_step, seed=seed, trainable_parameters=n, rank=rank,
        initial_adapter_sha256=initial_weights,
        training_prompt=train_prompt, training_rows=len(examples),
        multiply_subtract_weight=multiply_subtract_weight, max_length=max_length,
        learning_rate=lr, scheduler=scheduler, patterns=sorted(patterns) if patterns else None,
        rank_pattern=model.peft_config["default"].rank_pattern,
        seconds=time.monotonic() - start, gpu=torch.cuda.get_device_name() if cuda else "Apple Metal",
        peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30 if cuda else None,
    ), indent=2))


def main():
    from experiment import run

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", choices=["cuda", "mps"], default="cuda")
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--rank", type=int, choices=range(1, 15), default=8)
    parser.add_argument("--mlp-rank", type=int, choices=[0, 1, 2], default=0)
    parser.add_argument("--init-adapter", type=Path, help="Start a new supervised run from a saved LoRA adapter.")
    parser.add_argument("--train-prompt", choices=PROMPT_STYLES, default="starter")
    parser.add_argument("--eval-prompt", choices=PROMPT_STYLES, default="starter")
    parser.add_argument("--traces-file", type=Path, help="Optional JSONL of verified model completions for train.csv.")
    parser.add_argument("--multiply-subtract-weight", type=int, default=1)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--scheduler", choices=["linear", "cosine"], default="linear")
    parser.add_argument("--patterns", nargs="+", help="Train only on these expression patterns, e.g. 'N + N' 'N * N - N'.")
    parser.add_argument("--seed", type=int, default=42, help="Seed for adapter initialisation and data order.")
    parser.add_argument("--train-only", action="store_true")
    args = parser.parse_args()
    if args.multiply_subtract_weight < 1:
        parser.error("multiply-subtract weight must be positive")
    if args.init_adapter and args.mlp_rank:
        parser.error("a saved adapter already defines its projection ranks")
    if args.train_only:
        train(args.data, args.output / "sft", args.device, args.max_steps, args.rank, args.init_adapter,
              args.train_prompt, args.multiply_subtract_weight, args.mlp_rank, args.traces_file,
              args.lr, args.scheduler, set(args.patterns) if args.patterns else None, args.seed)
        return
    run(Path(__file__), args.data, args.output, "--device", args.device, "--max-steps", args.max_steps,
        "--rank", args.rank, "--train-only", "--train-prompt", args.train_prompt,
        "--multiply-subtract-weight", args.multiply_subtract_weight, "--mlp-rank", args.mlp_rank,
        "--lr", args.lr, "--scheduler", args.scheduler, "--seed", args.seed,
        *(["--patterns", *args.patterns] if args.patterns else []),
        *(["--traces-file", args.traces_file] if args.traces_file else []),
        *(["--init-adapter", args.init_adapter] if args.init_adapter else []))
    tokens = 128 if args.eval_prompt != "starter" else 64
    eval_name = f"sft_{args.eval_prompt}" if args.eval_prompt != "starter" else "sft_starter"
    evaluate(args.data, args.output, eval_name, args.output / "sft" / "adapter",
             style=args.eval_prompt, tokens=tokens, device=args.device)


if __name__ == "__main__":
    main()
