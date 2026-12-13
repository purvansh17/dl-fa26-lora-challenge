"""Generate exactly one greedy completion per expression, retaining the stopping reason."""
import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "project2_starterkit"))
from baseline import MODEL, load_base
from reward import messages, parse_answer

PROMPT_STYLES = (
    "starter",
    "equations",
    "worked_example",
    "worked_example_precedence",
    "worked_example_partial_products",
    "worked_example_multiplication_check",
    "worked_example_product_then_subtract",
    "worked_example_split_product",
    "worked_example_tens_split",
    "worked_example_stepwise",
)

# Demonstration for worked_example_stepwise: split the product, then add and subtract in small steps.
STEPWISE_DEMO = (
    "76 * 92 = 76 * 90 + 76 * 2 = 6840 + 152\n"
    "6840 + 152 = 6840 + 100 + 52 = 6940 + 52 = 6992\n"
    "6992 - 36 = 6992 - 30 - 6 = 6962 - 6 = 6956\n"
    "FINAL: 6956"
)


def prompt(expression, style):
    if style == "starter":
        return messages(expression)
    instruction = (
        "Calculate {} using standard order of operations. "
        "Write one short equation per operation. On the last line write FINAL: "
        "followed by the integer result."
    )
    question = {"role": "user", "content": instruction.format(expression)}
    examples = []
    if style in ("worked_example", "worked_example_precedence", "worked_example_partial_products",
                 "worked_example_multiplication_check"):
        examples.extend([
            {"role": "user", "content": instruction.format("(43 - 17) * 6")},
            {"role": "assistant", "content": "43 - 17 = 26\n26 * 6 = 156\nFINAL: 156"},
        ])
    if style in ("worked_example_precedence", "worked_example_partial_products",
                 "worked_example_multiplication_check", "worked_example_product_then_subtract",
                 "worked_example_split_product", "worked_example_tens_split", "worked_example_stepwise"):
        examples.extend([
            {"role": "user", "content": instruction.format("54 + 5 * 9")},
            {"role": "assistant", "content": "5 * 9 = 45\n54 + 45 = 99\nFINAL: 99"},
        ])
    if style == "worked_example_stepwise":
        examples[:0] = [
            {"role": "user", "content": instruction.format("76 * 92 - 36")},
            {"role": "assistant", "content": STEPWISE_DEMO},
        ]
    if style in ("worked_example_product_then_subtract", "worked_example_split_product", "worked_example_tens_split"):
        if style == "worked_example_tens_split":
            product = "76 * 9 = 684\n76 * 90 = 6840\n76 * 2 = 152\n6840 + 152 = 6992"
        elif style == "worked_example_split_product":
            product = "76 * 92 = 76 * 90 + 76 * 2 = 6840 + 152 = 6992"
        else:
            product = "76 * 92 = 6992"
        examples[:0] = [
            {"role": "user", "content": instruction.format("76 * 92 - 36")},
            {"role": "assistant", "content": f"{product}\n6992 - 36 = 6956\nFINAL: 6956"},
        ]
    if style == "worked_example_partial_products":
        examples.extend([
            {"role": "user", "content": instruction.format("76 * 92 - 36")},
            {"role": "assistant", "content": (
                "76 * 9 = 684\n"
                "76 * 90 = 6840\n"
                "76 * 2 = 152\n"
                "6840 + 152 = 6992\n"
                "6992 - 36 = 6956\n"
                "FINAL: 6956"
            )},
        ])
    if style == "worked_example_multiplication_check":
        question["content"] += (
            " For two-digit multiplication, compute the ones and tens partial products separately. "
            "Add both partial products before continuing. End with the required FINAL line."
        )
    return [*examples, question]


def load_predictor(device):
    if device == "cuda":
        model, tokenizer, _ = load_base()
        return model, tokenizer
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.backends.mps.is_available():
        raise RuntimeError("Apple Metal is unavailable")
    revision = "7ae557604adf67be50417f59c2c2f167def9a775"
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=revision, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=revision, torch_dtype=torch.float16,
                                                 attn_implementation="sdpa").to(device)
    return model, tokenizer


def main():
    import torch
    from peft import PeftModel

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--device", choices=["cuda", "mps"], default="cuda")
    parser.add_argument("--prompt", choices=PROMPT_STYLES, default="starter")
    parser.add_argument("--tokens", choices=[64, 128], type=int, default=64)
    args = parser.parse_args()
    with args.data.open(newline="") as source:
        rows = list(csv.DictReader(source))
    model, tokenizer = load_predictor(args.device)
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    model.config.use_cache = True
    stop = model.generation_config.eos_token_id
    eos = {stop} if isinstance(stop, int) else set(stop)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as predictions, args.output.with_suffix(".jsonl").open("w") as traces:
        writer = csv.DictWriter(predictions, fieldnames=["id", "answer"])
        writer.writeheader()
        for start in range(0, len(rows), 8):
            batch = rows[start:start + 8]
            prompts = [tokenizer.apply_chat_template(prompt(r["expression"], args.prompt),
                       tokenize=False, add_generation_prompt=True) for r in batch]
            inputs = tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to(args.device)
            with torch.inference_mode():
                output = model.generate(**inputs, max_new_tokens=args.tokens, do_sample=False,
                                        num_beams=1, num_return_sequences=1,
                                        pad_token_id=tokenizer.pad_token_id, use_cache=True)
            for row, tokens in zip(batch, output[:, inputs.input_ids.shape[1]:].tolist()):
                end = next((i + 1 for i, token in enumerate(tokens) if token in eos), None)
                completion = tokenizer.decode(tokens[:end], skip_special_tokens=True)
                prediction = parse_answer(completion)
                writer.writerow({"id": row["id"], "answer": prediction})
                traces.write(json.dumps(dict(id=row["id"], completion=completion, prediction=prediction,
                                             tokens=end or len(tokens), stopped="eos" if end else "length")) + "\n")
    print(f"Saved {len(rows)} single greedy completions to {args.output}", flush=True)


if __name__ == "__main__":
    main()
