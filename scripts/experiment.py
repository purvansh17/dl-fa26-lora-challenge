"""Execute the opening experiment from three official CSVs on one CUDA GPU."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "project2_starterkit" / "baseline.py"


def run(*args):
    print("+", *map(str, args), flush=True)
    subprocess.run([sys.executable, "-u", *map(str, args)], check=True)


def evaluate(data, output, name, adapter=None, style="starter", tokens=64, reference=None, device="cuda"):
    csv = output / f"{name}.csv"
    run(ROOT / "scripts/predict.py", "--data", data / "validation.csv", "--output", csv,
        "--prompt", style, "--tokens", tokens, "--device", device, *(["--adapter", adapter] if adapter else []))
    run(ROOT / "scripts/validate.py", data / "validation.csv", csv.with_suffix(".jsonl"),
        *(["--reference", output / f"{reference}.jsonl"] if reference else []))
    return json.loads(csv.with_suffix(".metrics.json").read_text())


def opening(data, output):
    evaluate(data, output, "frozen")
    for name, steps in [("smoke", 5), ("baseline", 150)]:
        run(BASELINE, "train", "--data", data / "train.csv", "--steps", steps, "--output", output / name)
    adapter = output / "baseline/adapter"
    starter = evaluate(data, output, "baseline_starter", adapter, reference="frozen")
    equations = evaluate(data, output, "baseline_equations", adapter, "equations", reference="baseline_starter")
    for name, report in [("starter", starter), ("equations", equations)]:
        if any(r["stopped"] == "length" for r in report["errors"]):
            evaluate(data, output, f"baseline_{name}_128", adapter, name, 128, f"baseline_{name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    opening(args.data, args.output)
