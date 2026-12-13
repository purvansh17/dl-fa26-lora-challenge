"""Produce and replay a selected adapter's test predictions in two fresh processes."""
import argparse
import csv
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

from experiment import ROOT, run
from predict import PROMPT_STYLES
from validate import read_traces


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(data, csv_path):
    with (data / "sample_submission.csv").open(newline="") as source:
        expected = [r["id"] for r in csv.DictReader(source)]
    with csv_path.open(newline="") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames != ["id", "answer"]:
            raise ValueError("Incorrect submission columns")
        rows = list(reader)
    ids = [r["id"] for r in rows]
    if ids != expected or len(ids) != 600 or len(set(ids)) != 600:
        raise ValueError("Submission IDs must match the 600 sample IDs in order")
    traces = read_traces(csv_path.with_suffix(".jsonl"))
    if set(ids) != traces.keys() or any(traces[r["id"]]["prediction"] != int(r["answer"]) for r in rows):
        raise ValueError("Submitted integers disagree with model completions")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--adapter", required=True, type=Path)
    parser.add_argument("--device", choices=["cuda", "mps"], default="cuda")
    parser.add_argument("--prompt", required=True, choices=PROMPT_STYLES)
    parser.add_argument("--tokens", required=True, type=int, choices=[64, 128])
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    dest = args.output / "release"
    if dest.exists():
        raise FileExistsError(dest)
    with tempfile.TemporaryDirectory(dir=args.output) as tmp:
        stage = Path(tmp)
        adapter = stage / "adapter"
        adapter.mkdir()
        for filename in ("adapter_config.json", "adapter_model.safetensors"):
            shutil.copy2(args.adapter / filename, adapter / filename)
        inference = stage / "inference"
        for src in ("src/predict.py", "project2_starterkit/baseline.py", "project2_starterkit/reward.py",
                    "project2_starterkit/requirements.txt"):
            target = inference / src
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / src, target)
        for name in ("submission", "replay"):
            run(inference / "src/predict.py", "--data", args.data / "test.csv", "--output", stage / f"{name}.csv",
                "--adapter", adapter, "--prompt", args.prompt, "--tokens", args.tokens, "--device", args.device)
            verify(args.data, stage / f"{name}.csv")
        if digest(stage / "submission.csv") != digest(stage / "replay.csv"):
            raise RuntimeError("Fresh-process replay differs")
        manifest = dict(prompt=args.prompt, tokens=args.tokens, device=args.device, selected_adapter=str(args.adapter),
                        submission_sha256=digest(stage/"submission.csv"), adapter_sha256=digest(adapter/"adapter_model.safetensors"),
                        replay_verified=True, rows=600)
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2))
        stage.rename(dest)


if __name__ == "__main__":
    main()
