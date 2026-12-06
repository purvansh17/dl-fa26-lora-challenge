"""Supervise the adapter on provided training labels before a separate GRPO run."""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

from experiment import BASELINE, evaluate
from predict import load_predictor

sys.path.insert(0, str(BASELINE.parent))
from reward import messages


def train(data, output, device, max_steps):
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import set_seed
    from trl import SFTConfig, SFTTrainer

    set_seed(42)
    model, tokenizer = load_predictor(device)
    model.config.use_cache = False
    config = LoraConfig(task_type="CAUSAL_LM", r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"],
                        lora_dropout=0.0, bias="none")
    model = get_peft_model(model, config)
    parameters = [p for p in model.parameters() if p.requires_grad]
    for parameter in parameters:
        parameter.data = parameter.data.float()
    n = sum(p.numel() for p in parameters)
    if n != 540_672:
        raise RuntimeError(f"Unexpected adapter size {n}")

    with (data / "train.csv").open(newline="") as source:
        rows = list(csv.DictReader(source))
    train_set = Dataset.from_list([
        {"prompt": messages(row["expression"]),
         "completion": [{"role": "assistant", "content": f"FINAL: {int(row['answer'])}"}]}
        for row in rows
    ])
    cuda = device == "cuda"
    bf16 = cuda and torch.cuda.get_device_capability()[0] >= 8
    args = SFTConfig(
        output_dir=str(output), max_steps=max_steps, num_train_epochs=1,
        per_device_train_batch_size=2, gradient_accumulation_steps=4,
        max_length=128, completion_only_loss=True, learning_rate=2e-4, warmup_ratio=.03,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        bf16=bf16, fp16=cuda and not bf16, dataloader_pin_memory=cuda, logging_steps=10,
        save_strategy="no", report_to="none", seed=42,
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
        steps=trainer.state.global_step, seed=42, trainable_parameters=n,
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
    parser.add_argument("--train-only", action="store_true")
    args = parser.parse_args()
    if args.train_only:
        train(args.data, args.output / "sft", args.device, args.max_steps)
        return
    run(Path(__file__), args.data, args.output, "--device", args.device, "--max-steps", args.max_steps, "--train-only")
    evaluate(args.data, args.output, "sft_starter", args.output / "sft" / "adapter", device=args.device)


if __name__ == "__main__":
    main()
