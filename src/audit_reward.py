"""Compare training rewards on the same sampled completions (Apple Metal, supplied training rows only)."""
import argparse
import csv
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

import torch
from peft import PeftModel
from transformers import set_seed

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "project2_starterkit"))
from predict import PROMPT_STYLES, load_predictor, parse_answer, prompt
from reward import arithmetic_reward, distance_reward

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--data", type=Path, default=Path("project2_data"))
parser.add_argument("--adapter", default="runs/metal-weighted-prompt/grpo_warm/checkpoint-150")
parser.add_argument("--prompt", choices=PROMPT_STYLES, default="worked_example_precedence")
parser.add_argument("--output", type=Path, default=Path("runs/metal-reward-audit"))
parser.add_argument("--pattern", help="Restrict sampling to one expression pattern, for example N * N - N.")
parser.add_argument("--tokens", type=int, choices=(64, 128), default=64)
parser.add_argument("--generations", type=int, choices=(4, 8), default=4)
args = parser.parse_args()

set_seed(42)
rng = random.Random(42)
patterns = defaultdict(list)
with (args.data / "train.csv").open(newline="") as source:
    for row in csv.DictReader(source):
        patterns[re.sub(r"\d+", "N", row["expression"])].append(row)

if args.pattern is not None and args.pattern not in patterns:
    parser.error(f"unknown training expression pattern: {args.pattern}")
output = args.output
output.mkdir(parents=True, exist_ok=True)
model, tokenizer = load_predictor("mps")
model = PeftModel.from_pretrained(model, args.adapter)
model.eval()
report = {}
with (output / "samples.jsonl").open("w") as traces, torch.inference_mode():
    for pattern, rows in patterns.items():
        if args.pattern is not None and pattern != args.pattern:
            continue
        counts = dict(groups=20, tied=0, distance_tied=0, all_wrong_ties_broken=0, exact_hit=0)
        if args.generations == 8:
            counts.update(exact_hit_first_four=0, rescued_by_extra_four=0)
        if pattern == "N * N - N":
            counts.update(split_attempts=0, correct_partial_pairs=0, exact_with_split=0)
        selected = rng.sample(rows, 20)
        for start in range(0, len(selected), 2):
            batch = selected[start:start + 2]
            messages = [tokenizer.apply_chat_template(
                prompt(row["expression"], args.prompt), tokenize=False, add_generation_prompt=True
            ) for row in batch]
            inputs = tokenizer(messages, padding=True, return_tensors="pt", add_special_tokens=False).to("mps")
            tokens = model.generate(**inputs, do_sample=True, temperature=0.9, top_p=1.0, top_k=0,
                                    max_new_tokens=args.tokens, num_return_sequences=args.generations,
                                    pad_token_id=tokenizer.pad_token_id)
            completions = tokenizer.batch_decode(tokens[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)
            for index, row in enumerate(batch):
                offset = index * args.generations
                samples = completions[offset:offset + args.generations]
                labels = [row["answer"]] * args.generations
                exact = arithmetic_reward(samples, labels)
                distance = distance_reward(samples, labels)
                tied = len(set(exact)) == 1
                distance_tied = len(set(distance)) == 1
                counts["tied"] += tied
                counts["distance_tied"] += distance_tied
                counts["all_wrong_ties_broken"] += tied and not distance_tied and max(exact) < 1
                counts["exact_hit"] += 1 in exact
                if args.generations == 8:
                    counts["exact_hit_first_four"] += 1 in exact[:4]
                    counts["rescued_by_extra_four"] += 1 not in exact[:4] and 1 in exact[4:]
                if pattern == "N * N - N":
                    a, b, _ = map(int, re.findall(r"\d+", row["expression"]))
                    tens, ones = divmod(b, 10)
                    for sample in samples:
                        attempt = ones != 0 and all(re.search(rf"\b{a}\s*\*\s*{factor}\b", sample)
                                                    for factor in (tens * 10, ones))
                        if attempt:
                            counts["split_attempts"] += 1
                            counts["exact_with_split"] += parse_answer(sample) == int(row["answer"])
                            if re.search(rf"\b{a * tens * 10}\s*\+\s*{a * ones}\b|\b{a * ones}\s*\+\s*{a * tens * 10}\b", sample):
                                counts["correct_partial_pairs"] += 1
                traces.write(json.dumps(dict(row=row, completions=samples, exact=exact, distance=distance)) + "\n")
        report[pattern] = counts
        print(pattern, counts, flush=True)
(output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
