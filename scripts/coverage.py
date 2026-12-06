"""Train a longer single-GPU GRPO run and evaluate its intermediate adapters."""
import argparse
import csv
import hashlib
import json
import os
import time
import sys
from pathlib import Path

from experiment import BASELINE, evaluate

sys.path.insert(0, str(BASELINE.parent))
from baseline import CAP, load_base
from reward import arithmetic_reward, messages


def train(data, output, steps, interval, resume, device, init_adapter):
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
    lora = LoraConfig(task_type="CAUSAL_LM", r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"],
                      lora_dropout=0.0, bias="none")
    if init_adapter:
        model = PeftModel.from_pretrained(model, init_adapter, is_trainable=True)
    else:
        model = get_peft_model(model, lora)
    for parameter in model.parameters():
        if parameter.requires_grad:
            parameter.data = parameter.data.float()
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if n != 540672 or n > CAP:
        raise RuntimeError(f"Unexpected adapter size {n}")
    with (data / "train.csv").open(newline="") as source:
        rows = list(csv.DictReader(source))
    train_set = Dataset.from_list([dict(prompt=messages(r["expression"]), answer=int(r["answer"])) for r in rows])
    config = GRPOConfig(output_dir=str(output), max_steps=steps, per_device_train_batch_size=2,
                        gradient_accumulation_steps=4, num_generations=4, max_prompt_length=128,
                        max_completion_length=64, learning_rate=2e-5, temperature=.9, top_p=1.0,
                        top_k=None, beta=.02, loss_type="grpo", num_iterations=1, fp16=device == "cuda" and not bf16, bf16=bf16,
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
                    initial_adapter_sha256=initial_weights,
                    seconds=prior_seconds + time.monotonic() - start,
                    gpu=torch.cuda.get_device_name() if device == "cuda" else "Apple Metal",
                    peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30 if device == "cuda" else None)

    class RecordCompute(TrainerCallback):
        def on_save(self, args, state, control, **kwargs):
            target = output / f"checkpoint-{state.global_step}" / "stats.json"
            target.write_text(json.dumps(stats(state.global_step), indent=2))

    trainer = GRPOTrainer(model=model, args=config, processing_class=tokenizer,
                          reward_funcs=arithmetic_reward, train_dataset=train_set, callbacks=[RecordCompute()])
    print(f"Trainable parameters: {n:,}", flush=True)
    trainer.train(resume_from_checkpoint=str(resume) if resume else None)
    (output / "history.json").write_text(json.dumps(trainer.state.log_history, indent=2))
    (output / "stats.json").write_text(json.dumps(stats(steps), indent=2))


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
    parser.add_argument("--prompt", choices=["starter", "equations"], default="starter")
    parser.add_argument("--tokens", choices=[64, 128], type=int, default=64)
    args = parser.parse_args()
    if args.steps <= 0 or args.interval <= 0:
        parser.error("steps and interval must be positive")
    os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    run_name = "grpo_warm" if args.init_adapter else "coverage"
    dest = args.output / run_name
    if args.train_only:
        train(args.data, dest, args.steps, args.interval, args.resume, args.device, args.init_adapter)
        return
    run(Path(__file__), args.data, args.output, "--steps", args.steps, "--interval", args.interval,
        "--train-only", "--device", args.device, *(["--resume", args.resume] if args.resume else []),
        *(["--init-adapter", args.init_adapter] if args.init_adapter else []))
    for step in sorted({min(args.steps, s) for s in (args.interval, 3*args.interval, args.steps)}):
        evaluate(args.data, args.output, f"{run_name}_{step}_{args.prompt}_{args.tokens}",
                 dest / f"checkpoint-{step}", args.prompt, args.tokens, device=args.device)


if __name__ == "__main__":
    main()
