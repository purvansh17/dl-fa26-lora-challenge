"""Rerun saved adapters on the test and validation sets, to compare answers across machines.

Each adapter directory gets <output>/<name>/test.csv and validation.csv (plus their .jsonl traces) from
src/predict.py with the same prompt, token budget and decoding as a release. Compare the CSVs with
the ones built on another machine to find answers that depend on the hardware.
"""
import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("adapters", nargs="+", type=Path, help="Adapter directories; each one's name labels its outputs.")
    parser.add_argument("--prompt", default="worked_example_split_product")
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--device", choices=["cuda", "mps"], default="cuda")
    args = parser.parse_args()
    for adapter in args.adapters:
        for split in ("test", "validation"):
            out = args.output / adapter.name / f"{split}.csv"
            out.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run([sys.executable, "-u", str(HERE / "predict.py"), "--data", str(args.data / f"{split}.csv"),
                            "--adapter", str(adapter), "--prompt", args.prompt, "--tokens", str(args.tokens),
                            "--device", args.device, "--output", str(out)], check=True)
            print(f"{adapter.name} {split} done", flush=True)


if __name__ == "__main__":
    main()
