"""Select a trained candidate on paired validation outputs and record the comparison."""
import argparse
import json
from pathlib import Path

from validate import read_traces, score


def candidates(directory):
    for path in sorted(directory.rglob("*.metrics.json")):
        name = path.name.removesuffix(".metrics.json")
        if name.startswith("baseline_"):
            parts = name.split("_")
            adapter = path.parent / "baseline" / "adapter"
            prompt = parts[1]
            tokens = int(parts[2]) if len(parts) == 3 else 64
            steps = 150
        elif name.startswith("coverage_"):
            _, steps, prompt, tokens = name.split("_")
            steps, tokens = int(steps), int(tokens)
            adapter = path.parent / "coverage" / f"checkpoint-{steps}"
        elif name.startswith("grpo_warm_"):
            _, _, steps, prompt, tokens = name.split("_")
            steps, tokens = int(steps), int(tokens)
            adapter = path.parent / "grpo_warm" / f"checkpoint-{steps}"
        else:
            continue
        if not (adapter / "adapter_model.safetensors").is_file():
            raise FileNotFoundError(adapter)
        yield name, path.with_name(f"{name}.jsonl"), adapter, prompt, tokens, steps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("runs", type=Path)
    args = parser.parse_args()
    reference_files = list(args.runs.rglob("baseline_starter.jsonl"))
    if len(reference_files) != 1:
        raise ValueError("Expected a single official GRPO baseline in the experiment directory")
    ref = read_traces(reference_files[0])
    results = []
    for name, path, adapter, prompt, tokens, steps in candidates(args.runs):
        report = score(args.data / "validation.csv", read_traces(path), ref)
        g = report["groups"]
        results.append(dict(name=name, adapter=str(adapter), prompt=prompt, tokens=tokens,
                            steps=steps, correct=g["all"]["correct"], total=g["all"]["total"],
                            by_difficulty={k: g[k]["correct"] for k in ("easy", "medium", "hard")},
                            fixed=report["fixed"], lost=report["lost"]))
    if not results:
        raise ValueError("No trained candidates available")
    # Exact-match primary; ties prefer shorter decoding, fewer steps, then the starter prompt.
    results.sort(key=lambda r: (-r["correct"], r["tokens"], r["steps"], r["prompt"] != "starter", r["name"]))
    selected = dict(selected=results[0], compared=results)
    (args.runs/"selection.json").write_text(json.dumps(selected, indent=2))
    print(json.dumps(results[0], indent=2))


if __name__ == "__main__":
    main()
