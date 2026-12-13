"""Estimate how much GRPO learning signal a reward gives: sample training rows at several temperatures.

For each temperature, reports the sampled accuracy and the share of groups whose rewards are all equal
(those groups give GRPO no gradient). Training rows only; analysis, not part of any submission.
"""
import argparse
import csv
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "project2_starterkit")]
from predict import PROMPT_STYLES, load_predictor, prompt  # noqa: E402
from reward import parse_answer, split_product_reward, step_reward  # noqa: E402

TARGET = re.compile(r"\d+ \* \d+ - \d+")


def main():
    import torch
    from peft import PeftModel

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("adapter", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--prompt", choices=PROMPT_STYLES, default="worked_example_split_product")
    parser.add_argument("--device", choices=["cuda", "mps"], default="mps")
    parser.add_argument("--rows", type=int, default=48)
    parser.add_argument("--generations", type=int, default=8)
    parser.add_argument("--temperatures", type=float, nargs="+", default=[0.9, 1.1, 1.3])
    args = parser.parse_args()
    with (args.data / "train.csv").open(newline="") as source:
        rows = [r for r in csv.DictReader(source) if TARGET.fullmatch(r["expression"])]
    rows = random.Random(0).sample(rows, args.rows)
    model, tokenizer = load_predictor(args.device)
    model = PeftModel.from_pretrained(model, args.adapter).eval()
    stop = model.generation_config.eos_token_id
    eos = {stop} if isinstance(stop, int) else set(stop)
    summary = {}
    args.output.mkdir(parents=True, exist_ok=True)
    for temperature in args.temperatures:
        torch.manual_seed(0)
        correct = flat_step = flat_split = 0
        records = []
        for row in rows:
            text = tokenizer.apply_chat_template(prompt(row["expression"], args.prompt), tokenize=False,
                                                 add_generation_prompt=True)
            inputs = tokenizer([text] * args.generations, return_tensors="pt", add_special_tokens=False).to(args.device)
            with torch.inference_mode():
                out = model.generate(**inputs, max_new_tokens=128, do_sample=True, temperature=temperature,
                                     top_p=1.0, top_k=0, pad_token_id=tokenizer.pad_token_id)
            completions = []
            for tokens in out[:, inputs.input_ids.shape[1]:].tolist():
                end = next((i + 1 for i, t in enumerate(tokens) if t in eos), None)
                completions.append(tokenizer.decode(tokens[:end], skip_special_tokens=True))
            answers = [int(row["answer"])] * len(completions)
            step = step_reward(completions, answers)
            split = split_product_reward(completions, answers, expression=[row["expression"]] * len(completions))
            correct += sum(parse_answer(c) == int(row["answer"]) for c in completions)
            flat_step += len(set(step)) == 1
            flat_split += len(set(split)) == 1
            records.append(dict(id=row["id"], completions=completions, step=step, split_product=split))
        total = len(rows) * args.generations
        summary[temperature] = dict(sampled_accuracy=correct / total, flat_groups_step=flat_step / len(rows),
                                    flat_groups_split_product=flat_split / len(rows))
        print(temperature, summary[temperature], flush=True)
        (args.output / f"samples_t{temperature}.json").write_text(json.dumps(records, indent=1))
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
