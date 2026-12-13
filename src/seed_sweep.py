"""Train the curriculum recipe over a list of seeds and release every seed that clears a validation bar.

For each seed: run `curriculum.py --skip-grpo --seed S`, read its validation metrics, and, if it scores at
least --min-score, build a replay-checked release with `release.py`. Stops after --passes passing seeds,
when the seed list runs out, or before a seed would overrun --hours. `sweep.json` is rewritten after every
seed, so a job that is stopped early still leaves a complete record of what finished.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DRY = os.environ.get("SWEEP_DRY") == "1"  # control-flow test: fake training and release, no model


def run(*args):
    command = [sys.executable, "-u", *map(str, args)]
    print("+", " ".join(command), flush=True)
    subprocess.run(command, check=True)


def train(data, seed_dir, targets, prompt, seed, extra):
    if DRY:
        score = 295 + seed % 5
        adapter = seed_dir / "stage4_review/sft/adapter"
        adapter.mkdir(parents=True, exist_ok=True)
        (adapter / "adapter_config.json").write_text("{}")
        groups = {"all": {"total": 300, "correct": score, "invalid": 0, "length_limited": 0},
                  "N * N - N": {"total": 50, "correct": 50 - (300 - score), "invalid": 0, "length_limited": 0}}
        (seed_dir / f"sft_{prompt}_128.metrics.json").write_text(json.dumps({"groups": groups}))
        return
    run(ROOT / "src/curriculum.py", data, seed_dir, "--targets", targets, "--prompt", prompt,
        "--seed", seed, "--skip-grpo", *extra)


def release(data, seed_dir, prompt):
    adapter = seed_dir / "stage4_review/sft/adapter"
    if DRY:
        (seed_dir / "release").mkdir()
        (seed_dir / "release/manifest.json").write_text(json.dumps({"submission_sha256": "dry", "replay_verified": True}))
    else:
        run(ROOT / "src/release.py", data, seed_dir, "--adapter", adapter, "--device", "cuda",
            "--prompt", prompt, "--tokens", 128)
    return json.loads((seed_dir / "release/manifest.json").read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--targets", type=Path, required=True)
    parser.add_argument("--prompt", default="worked_example_split_product")
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--passes", type=int, default=5)
    parser.add_argument("--min-score", type=int, default=297)
    parser.add_argument("--hours", type=float, default=11.0)
    parser.add_argument("--seed-minutes", type=float, default=50.0,
                        help="Budget for one seed including its release; no seed starts without this much time left")
    parser.add_argument("--curriculum-arg", action="append", default=[], help="Extra curriculum.py argument (smoke tests)")
    args = parser.parse_args()
    if {42, 123} & set(args.seeds):
        parser.error("seeds 42 and 123 were already trained")
    start = time.monotonic()
    args.output.mkdir(parents=True, exist_ok=True)
    record = dict(targets=str(args.targets), prompt=args.prompt, min_score=args.min_score, passes_wanted=args.passes,
                  seeds_planned=args.seeds, results=[], stopped=None)

    def save():
        (args.output / "sweep.json").write_text(json.dumps(record, indent=2))

    for seed in args.seeds:
        if (time.monotonic() - start) / 60 + args.seed_minutes > args.hours * 60:
            record["stopped"] = "time budget"
            break
        seed_start = time.monotonic()
        seed_dir = args.output / f"seed-{seed}"
        entry = dict(seed=seed)
        try:
            train(args.data, seed_dir, args.targets, args.prompt, seed, args.curriculum_arg)
            groups = json.loads((seed_dir / f"sft_{args.prompt}_128.metrics.json").read_text())["groups"]
            entry.update(score=groups["all"]["correct"], invalid=groups["all"]["invalid"],
                         by_pattern={k: v["correct"] for k, v in groups.items()},
                         passed=groups["all"]["correct"] >= args.min_score)
            for stage in ("stage1_single", "stage2_combined", "stage3_hardest"):  # keep only the final adapter
                shutil.rmtree(seed_dir / stage / "sft" / "adapter", ignore_errors=True)
            if entry["passed"]:
                manifest = release(args.data, seed_dir, args.prompt)
                entry.update(submission_sha256=manifest["submission_sha256"], replay_verified=manifest["replay_verified"])
        except Exception as error:  # one failed seed must not end the sweep
            entry.update(passed=False, error=repr(error))
        entry["minutes"] = round((time.monotonic() - seed_start) / 60, 1)
        record["results"].append(entry)
        save()
        print(f"seed {seed}: {entry.get('score')} passed={entry['passed']} ({entry['minutes']} min)", flush=True)
        if sum(r["passed"] for r in record["results"]) >= args.passes:
            record["stopped"] = "enough passing seeds"
            break
    else:
        record["stopped"] = record["stopped"] or "seed list exhausted"
    record["passing_seeds"] = [r["seed"] for r in record["results"] if r["passed"]]
    record["hours"] = round((time.monotonic() - start) / 3600, 2)
    save()
    print(json.dumps({k: record[k] for k in ("passing_seeds", "stopped", "hours")}), flush=True)


if __name__ == "__main__":
    main()
