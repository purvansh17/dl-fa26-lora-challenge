"""Reproduce a stage of the final model from a config in configs/.

    python -m src.train --config configs/final_sft.json --output runs/repro_sft
    python -m src.train --config configs/final_grpo.json --output runs/repro_grpo

final_sft.json builds the worked targets from train.csv and runs the four-stage curriculum (curriculum.py).
final_grpo.json runs step-reward GRPO (coverage.py) from the released supervised adapter, or from --init-adapter.
"""
import argparse
import hashlib
import json
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def flags(options):
    """{"lr": 1e-4, "skip_grpo": true, "worked": [..]} -> command-line arguments."""
    out = []
    for name, value in options.items():
        flag = "--" + name.replace("_", "-")
        if value is True:
            out.append(flag)
        elif isinstance(value, list):
            out += [flag, *map(str, value)]
        else:
            out += [flag, str(value)]
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("project2_data"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["cuda", "mps"], default="cuda")
    parser.add_argument("--init-adapter", type=Path, help="Start GRPO from this adapter instead of the released one")
    parser.add_argument("--dry-run", action="store_true", help="Check hashes and print the command without training")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    options = dict(config["options"], device=args.device)

    actual = digest(args.data / "train.csv")
    if actual != config["train_csv_sha256"]:
        raise ValueError(f"train.csv differs from the course file used for the final model: {actual}")

    if "targets" in config:
        targets = args.output / "training-targets.jsonl"
        targets.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([sys.executable, str(ROOT / "src/worked_targets.py"), str(args.data), str(targets),
                        *flags(config["targets"]["options"])], check=True)
        if digest(targets) != config["targets"]["sha256"]:
            raise ValueError("Generated targets differ from the ones used for the final model")
        options["targets"] = targets
    if "init_adapter" in config:
        adapter = args.init_adapter or ROOT / config["init_adapter"]["path"]
        found = digest(adapter / "adapter_model.safetensors")
        if args.init_adapter is None and found != config["init_adapter"]["sha256"]:
            raise ValueError(f"Released adapter has an unexpected hash: {found}")
        print(f"Starting adapter: {adapter} ({found[:12]})", flush=True)
        options["init_adapter"] = adapter

    command = [sys.executable, "-u", str(ROOT / config["script"]), str(args.data), str(args.output), *flags(options)]
    print(shlex.join(command), flush=True)
    if not args.dry_run:
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
