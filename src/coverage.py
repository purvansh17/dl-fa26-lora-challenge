"""Train a longer single-GPU GRPO run and evaluate its intermediate adapters."""
import argparse
import csv
import hashlib
import json
import os
import re
import time
import sys
from pathlib import Path

from experiment import BASELINE, evaluate
from predict import PROMPT_STYLES, prompt

sys.path.insert(0, str(BASELINE.parent))
from baseline import CAP, load_base
from reward import arithmetic_reward, distance_reward, split_product_reward, step_reward

REWARDS = {"exact": arithmetic_reward, "distance": distance_reward, "split_product": split_product_reward, "step": step_reward}
TARGET = re.compile(r"\d+ \* \d+ - \d+")


def is_focus(expression):
    """Rows like the remaining validation misses: a multiplication with a 9 digit or a round multiplier."""
    match = re.search(r"(\d+) \* (\d+)", expression)
    if not match:
        return False
    a, b = match.groups()
    return "9" in a + b or (int(b) >= 10 and int(b) % 10 == 0)


def training_examples(rows, make, multiply_subtract_weight=1, retention_stride=1, focus_factor=1):
    """Weighted GRPO prompt list. Focus rows get focus_factor times their usual copies and skip the retention stride."""
    examples = []
    other_idx = 0
    for row in rows:
        expression = row["expression"]
        example = make(row)
        focus = focus_factor > 1 and is_focus(expression)
        if TARGET.fullmatch(expression):
            examples.extend([example] * multiply_subtract_weight * (focus_factor if focus else 1))
        elif focus:
            examples.extend([example] * focus_factor)
        else:
            if other_idx % retention_stride == 0:
                examples.append(example)
            other_idx += 1
    return examples


def train(data, output, steps, interval, resume, device, init_adapter, train_prompt="starter",
          multiply_subtract_weight=1, reward_style="exact", stop_after=None, train_tokens=64,
          generations=4, rank=8, mlp_rank=0, lr=2e-5, beta=0.02, retention_stride=1, focus_factor=1, temperature=.9):
    import torch
    from datasets import Dataset
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import TrainerCallback, set_seed
    from trl import GRPOConfig, GRPOTrainer

    set_seed(42)
    if device == "cuda":
        model, tokenizer, bf16 = load_base()
    else:
        from predict import load_predictor
        model, tokenizer = load_predictor("mps")
        bf16 = False
    mlp_projections = ["gate_proj", "up_proj", "down_proj"] if mlp_rank else []
    lora = LoraConfig(task_type="CAUSAL_LM", r=rank, lora_alpha=2 * rank,
                      target_modules=["q_proj", "v_proj", *mlp_projections],
                      rank_pattern=dict.fromkeys(mlp_projections, mlp_rank),
                      alpha_pattern=dict.fromkeys(mlp_projections, 2 * mlp_rank),
                      lora_dropout=0.0, bias="none")
    if init_adapter:
        model = PeftModel.from_pretrained(model, init_adapter, is_trainable=True)
    else:
        model = get_peft_model(model, lora)
    for parameter in model.parameters():
        if parameter.requires_grad:
            parameter.data = parameter.data.float()
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if not 0 < n <= CAP:
        raise RuntimeError(f"Unexpected adapter size {n}")
    with (data / "train.csv").open(newline="") as source:
        rows = list(csv.DictReader(source))
    examples = training_examples(
        rows,
        lambda row: dict(prompt=prompt(row["expression"], train_prompt), answer=int(row["answer"]),
                         expression=row["expression"]),
        multiply_subtract_weight, retention_stride, focus_factor)
    focus_rows = sum(is_focus(row["expression"]) for row in rows) if focus_factor > 1 else 0
    prompt_limit = 128
    if train_prompt != "starter":
        prompt_limit = max(prompt_limit, max(
            len(tokenizer.apply_chat_template(row["prompt"], tokenize=True, add_generation_prompt=True))
            for row in examples
        ))
    train_set = Dataset.from_list(examples)
    config = GRPOConfig(output_dir=str(output), max_steps=steps, per_device_train_batch_size=2,
                        gradient_accumulation_steps=generations, num_generations=generations,
                        max_prompt_length=prompt_limit,
                        max_completion_length=train_tokens, learning_rate=lr, temperature=temperature, top_p=1.0,
                        top_k=None, beta=beta, loss_type="grpo", num_iterations=1, fp16=device == "cuda" and not bf16, bf16=bf16,
                        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
                        use_vllm=False, logging_steps=5, save_strategy="steps", save_steps=interval,
                        report_to="none", remove_unused_columns=False, seed=42)
    output.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    prior_seconds = 0.
    if resume:
        prior_seconds = json.loads((resume / "stats.json").read_text())["seconds"]
    initial_weights = hashlib.sha256((init_adapter / "adapter_model.safetensors").read_bytes()).hexdigest() if init_adapter else None

    def stats(step):
        return dict(steps=step, planned_steps=steps, seed=42, trainable_parameters=n,
                    initial_adapter_sha256=initial_weights, rank=model.peft_config["default"].r,
                    rank_pattern=model.peft_config["default"].rank_pattern,
                    training_prompt=train_prompt, max_prompt_length=prompt_limit,
                    multiply_subtract_weight=multiply_subtract_weight, retention_stride=retention_stride,
                    focus_factor=focus_factor, focus_rows=focus_rows,
                    training_rows=len(examples), reward_style=reward_style,
                    learning_rate=lr, beta=beta, temperature=temperature,
                    max_completion_length=train_tokens, num_generations=generations,
                    seconds=prior_seconds + time.monotonic() - start,
                    gpu=torch.cuda.get_device_name() if device == "cuda" else "Apple Metal",
                    peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30 if device == "cuda" else None)

    class RecordCompute(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            if stop_after == state.global_step:
                control.should_save = True
                control.should_training_stop = True

        def on_save(self, args, state, control, **kwargs):
            target = output / f"checkpoint-{state.global_step}" / "stats.json"
            target.write_text(json.dumps(stats(state.global_step), indent=2))

    trainer = GRPOTrainer(model=model, args=config, processing_class=tokenizer,
                          reward_funcs=REWARDS[reward_style], train_dataset=train_set, callbacks=[RecordCompute()])
    print(f"Trainable parameters: {n:,}", flush=True)
    trainer.train(resume_from_checkpoint=str(resume) if resume else None)
    (output / "history.json").write_text(json.dumps(trainer.state.log_history, indent=2))
    (output / "stats.json").write_text(json.dumps(stats(trainer.state.global_step), indent=2))


def main():
    from experiment import run

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, default=900)
    parser.add_argument("--interval", type=int, default=150)
    parser.add_argument("--device", choices=["cuda", "mps"], default="cuda")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--init-adapter", type=Path, help="Start GRPO from the trained SFT adapter.")
    parser.add_argument("--train-only", action="store_true")
    parser.add_argument("--prompt", choices=PROMPT_STYLES, default="starter")
    parser.add_argument("--train-prompt", choices=PROMPT_STYLES, default="starter")
    parser.add_argument("--multiply-subtract-weight", type=int, default=1)
    parser.add_argument("--reward-style", choices=REWARDS, default="exact")
    parser.add_argument("--stop-after", type=int)
    parser.add_argument("--train-tokens", type=int, choices=[64, 128], default=64)
    parser.add_argument("--generations", type=int, choices=[4, 8], default=4)
    parser.add_argument("--tokens", choices=[64, 128], type=int, default=64)
    parser.add_argument("--rank", type=int, choices=range(1, 15), default=8)
    parser.add_argument("--mlp-rank", type=int, choices=[0, 1, 2], default=0)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--beta", type=float, default=0.02)
    parser.add_argument("--retention-stride", type=int, default=1)
    parser.add_argument("--focus-factor", type=int, default=1,
                        help="Multiply the copies of training rows with a 9 digit or round multiplier (1 = off).")
    parser.add_argument("--temperature", type=float, default=.9, help="GRPO sampling temperature")
    args = parser.parse_args()
    if min(args.steps, args.interval, args.multiply_subtract_weight, args.retention_stride) <= 0:
        parser.error("steps, interval, multiply-subtract weight, and retention-stride must be positive")
    if args.focus_factor < 1:
        parser.error("focus-factor must be at least 1")
    if args.init_adapter and args.mlp_rank:
        parser.error("a saved adapter already defines its projection ranks")
    if args.stop_after is not None and not 1 <= args.stop_after <= args.steps:
        parser.error("stop-after must be between 1 and steps")
    os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    run_name = "grpo_warm" if args.init_adapter else "coverage"
    dest = args.output / run_name
    if args.train_only:
        train(args.data, dest, args.steps, args.interval, args.resume, args.device, args.init_adapter, args.train_prompt, args.multiply_subtract_weight,
              args.reward_style, args.stop_after, args.train_tokens, args.generations, args.rank, args.mlp_rank, args.lr, args.beta, args.retention_stride,
              args.focus_factor, args.temperature)
        return
    run(Path(__file__), args.data, args.output, "--steps", args.steps, "--interval", args.interval,
        "--train-only", "--device", args.device, "--train-prompt", args.train_prompt,
        "--multiply-subtract-weight", args.multiply_subtract_weight, "--reward-style", args.reward_style,
        "--train-tokens", args.train_tokens, "--generations", args.generations,
        "--rank", args.rank, "--mlp-rank", args.mlp_rank, "--lr", args.lr, "--beta", args.beta,
        "--retention-stride", args.retention_stride, "--focus-factor", args.focus_factor, "--temperature", args.temperature,
        *(["--stop-after", args.stop_after] if args.stop_after is not None else []), *(["--resume", args.resume] if args.resume else []),
        *(["--init-adapter", args.init_adapter] if args.init_adapter else []))
    evaluation_steps = [args.stop_after] if args.stop_after else sorted(
        {min(args.steps, step) for step in range(args.interval, args.steps + 1, args.interval)} | {args.steps}
    )
    for step in evaluation_steps:
        evaluate(args.data, args.output, f"{run_name}_{step}_{args.prompt}_{args.tokens}",
                 dest / f"checkpoint-{step}", args.prompt, args.tokens, device=args.device)


if __name__ == "__main__":
    main()
