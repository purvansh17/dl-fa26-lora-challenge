"""Score labeled validation traces and compare correct answers on matching question IDs."""
import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "project2_starterkit"))
from reward import INVALID, parse_answer


def read_traces(path):
    with path.open() as source:
        rows = [json.loads(line) for line in source]
    traces = {r["id"]: r for r in rows}
    if len(rows) != len(traces):
        raise ValueError(f"Repeated IDs in {path}")
    for row in rows:
        if parse_answer(row["completion"]) != row["prediction"]:
            raise ValueError(f"Parser disagreement on {row['id']}")
    return traces


def score(data, traces, reference=None):
    with data.open(newline="") as source:
        rows = list(csv.DictReader(source))
    ids = {r["id"] for r in rows}
    if len(ids) != len(rows) or ids != traces.keys() or (reference is not None and ids != reference.keys()):
        raise ValueError("Validation and trace IDs must match one-to-one")
    counts = defaultdict(Counter)
    fixed, lost, errors = [], [], []
    for row in rows:
        key = row["id"]
        trace = traces[key]
        expected = int(row["answer"])
        correct = trace["prediction"] == expected
        pattern = re.sub(r"\d+", "N", row["expression"])
        for group in ("all", row["difficulty"], pattern):
            counts[group]["total"] += 1
            counts[group]["correct"] += int(correct)
            counts[group]["invalid"] += int(trace["prediction"] == INVALID)
            counts[group]["length_limited"] += int(trace["stopped"] == "length")
        if reference is not None:
            before = reference[key]["prediction"] == expected
            if correct and not before:
                fixed.append(key)
            if before and not correct:
                lost.append(key)
        if not correct:
            kind = "wrong integer" if trace["prediction"] != INVALID else "invalid format"
            errors.append(dict(**row, **{k: v for k, v in trace.items() if k != "id"}, kind=kind))
    return dict(groups=counts, errors=errors, fixed=fixed, lost=lost)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("traces", type=Path)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    report = score(args.data, read_traces(args.traces), read_traces(args.reference) if args.reference else None)
    for group, stats in report["groups"].items():
        print(f"{group:16s} {stats['correct']}/{stats['total']} ({stats['correct']/stats['total']:.2%})")
    args.traces.with_suffix(".metrics.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
