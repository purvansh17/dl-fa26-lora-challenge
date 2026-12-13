"""Write supervised targets with worked steps for the supplied train.csv rows.

Each target is derived only from its own training expression and checked against the supplied label.
No new problems are created. Multi-step patterns get one equation per operation in the style of the
`worked_example_split_product` prompt; single-operation patterns get a bare FINAL line.
The output feeds `warm_start.py --traces-file`.
"""
import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "project2_starterkit"))
from reward import parse_answer

PATTERNS = ("N * N - N", "N + N * N", "(N - N) * N", "N + N", "N - N", "N * N")


def pattern(expression):
    return re.sub(r"\d+", "N", expression)


def stepwise_add(x, y):
    """x + y with y split into hundreds and the rest, e.g. 4410 + 189 = 4410 + 100 + 89 = 4510 + 89 = 4599."""
    hundreds, rest = y // 100 * 100, y % 100
    if hundreds and rest:
        return f"{x} + {y} = {x} + {hundreds} + {rest} = {x + hundreds} + {rest} = {x + y}"
    return f"{x} + {y} = {x + y}"


def stepwise_sub(x, y):
    """x - y with y split into tens and ones, e.g. 4503 - 22 = 4503 - 20 - 2 = 4483 - 2 = 4481."""
    tens, ones = y // 10 * 10, y % 10
    if tens and ones:
        return f"{x} - {y} = {x} - {tens} - {ones} = {x - tens} - {ones} = {x - y}"
    return f"{x} - {y} = {x - y}"


def stepwise(expression):
    """Small-step working for N * N - N and N * N; other patterns use the split style."""
    kind = pattern(expression)
    a, b, *rest = map(int, re.findall(r"\d+", expression))
    if kind == "N * N":
        tens, ones = divmod(a, 10)
        if a >= 10 and ones and b >= 2:
            return f"{a} * {b} = {tens * 10} * {b} + {ones} * {b} = {tens * 10 * b} + {ones * b} = {a * b}\nFINAL: {a * b}"
        return f"{a} * {b} = {a * b}\nFINAL: {a * b}"
    (c,) = rest
    tens, ones = divmod(b, 10)
    product = a * b
    if ones:
        first = f"{a} * {b} = {a} * {tens * 10} + {a} * {ones} = {a * tens * 10} + {a * ones}\n" + \
            stepwise_add(a * tens * 10, a * ones)
    else:
        first = f"{a} * {b} = {a} * {tens} * 10 = {a * tens} * 10 = {product}"
    return f"{first}\n{stepwise_sub(product, c)}\nFINAL: {product - c}"


def borrow_safe_sub(x, y):
    """x - y; when the ones digit would need a borrow, round y up to the next ten and add the difference back,
    e.g. 3072 - 67 = 3072 - 70 + 3 = 3002 + 3 = 3005."""
    if x % 10 < y % 10:
        up = (y // 10 + 1) * 10
        return f"{x} - {y} = {x} - {up} + {up - y} = {x - up} + {up - y} = {x - y}"
    return f"{x} - {y} = {x - y}"


def clean_product(a, b):
    """a * b for the N * N - N pattern without padding terms such as `+ a * 0` or `a * 0 +`."""
    tens, ones = divmod(b, 10)
    if not tens:  # one-digit multiplier: small-step form, as for N * N
        return stepwise(f"{a} * {b}").split("\n")[0]
    if not ones:  # round multiplier
        if tens == 1:
            return f"{a} * {b} = {a * b}"
        return f"{a} * {b} = {a} * {tens} * 10 = {a * tens} * 10 = {a * b}"
    return f"{a} * {b} = {a} * {tens * 10} + {a} * {ones} = {a * tens * 10} + {a * ones} = {a * b}"


def rev(n):
    """Digits of a non-negative integer, least-significant first, e.g. rev(3990) == 'rev 0993'."""
    return f"rev {str(n)[::-1]}"


def reversed_working(a, b, c):
    """a * b - c with every computed number written least-significant digit first; only FINAL is in normal order.

    57 * 79 - 22 gives: 57 * 7 = rev 993 / 57 * 9 = rev 315 / 57 * 79 = rev 0993 + rev 315 = rev 3054 /
    rev 3054 - rev 22 = rev 1844 / FINAL: 4481. Multiplying by ten is a leading zero in reversed form.
    """
    tens, ones = divmod(b, 10)
    product = a * b
    if tens and ones:
        lines = [f"{a} * {tens} = {rev(a * tens)}", f"{a} * {ones} = {rev(a * ones)}",
                 f"{a} * {b} = rev 0{str(a * tens)[::-1]} + {rev(a * ones)} = {rev(product)}"]
    elif tens:
        lines = [f"{a} * {tens} = {rev(a * tens)}", f"{a} * {b} = rev 0{str(a * tens)[::-1]}"]
    else:
        lines = [f"{a} * {b} = {rev(product)}"]
    lines.append(f"{rev(product)} - {rev(c)} = {rev(product - c)}")
    return "\n".join(lines) + f"\nFINAL: {product - c}"


def check_reversed(completion):
    """Read back a reversed working and confirm every step; raises ValueError on any wrong line."""
    def value(token):
        token = token.strip()
        return int(token[4:][::-1]) if token.startswith("rev ") else int(token)
    for line in completion.splitlines()[:-1]:
        parts = [p.strip() for p in line.split("=")]
        values = []
        for part in parts:
            terms = re.split(r"\s+([+*-])\s+", part)
            total = value(terms[0])
            for op, term in zip(terms[1::2], terms[2::2]):
                total = {"+": total + value(term), "-": total - value(term), "*": total * value(term)}[op]
            values.append(total)
        if len(set(values)) != 1:
            raise ValueError(f"wrong reversed step: {line!r}")


def worked(expression, multi_step=("N * N - N", "N + N * N", "(N - N) * N"), style="split"):
    """Return the worked completion for one expression, or None for a bare FINAL target."""
    kind = pattern(expression)
    a, b, *rest = map(int, re.findall(r"\d+", expression))
    if kind not in multi_step:
        return None
    if (style == "stepwise" and kind in ("N * N - N", "N * N")) or (style in ("combined", "tens", "tens10", "clean", "reverse") and kind == "N * N"):
        return stepwise(expression)
    if kind == "N * N - N":
        (c,) = rest
        tens, ones = divmod(b, 10)
        product = a * b
        split = (f"{a} * {b} = {a} * {tens * 10} + {a} * {ones} = {a * tens * 10} + {a * ones} = {product}\n"
                 f"{product} - {c} = {product - c}\nFINAL: {product - c}")
        if style == "tens" and tens and ones:
            # Work out a * tens in small steps first, so the tens product a * (10 * tens) is a copy plus a zero.
            return stepwise(f"{a} * {tens}").split("\n")[0] + "\n" + split
        if style == "tens10" and tens >= 2 and ones:
            # As tens, but also write the tens product out explicitly and reuse it in the split line.
            small = stepwise(f"{a} * {tens}").split("\n")[0]
            big = a * tens * 10
            return (f"{small}\n{a} * {tens * 10} = {a * tens} * 10 = {big}\n"
                    f"{a} * {b} = {big} + {a} * {ones} = {big} + {a * ones} = {product}\n"
                    f"{product} - {c} = {product - c}\nFINAL: {product - c}")
        if style == "reverse":
            return reversed_working(a, b, c)
        if style == "clean":
            return f"{clean_product(a, b)}\n{borrow_safe_sub(product, c)}\nFINAL: {product - c}"
        return split
    if kind == "N + N * N":
        (c,) = rest
        return f"{b} * {c} = {b * c}\n{a} + {b * c} = {a + b * c}\nFINAL: {a + b * c}"
    (c,) = rest
    return f"{a} - {b} = {a - b}\n{a - b} * {c} = {(a - b) * c}\nFINAL: {(a - b) * c}"


def build(rows, multi_step, style="split"):
    targets = []
    for row in rows:
        label = int(row["answer"])
        completion = worked(row["expression"], multi_step, style) or f"FINAL: {label}"
        if style == "reverse" and pattern(row["expression"]) == "N * N - N":
            check_reversed(completion)
        if parse_answer(completion) != label:
            raise ValueError(f"{row['id']}: target {completion!r} disagrees with label {label}")
        targets.append(dict(id=row["id"], expression=row["expression"], completion=completion))
    return targets


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--worked", nargs="+", choices=PATTERNS, default=["N * N - N", "N + N * N", "(N - N) * N"],
                        help="Patterns that get worked steps; every other pattern gets a bare FINAL line.")
    parser.add_argument("--style", choices=["split", "stepwise", "combined", "tens", "tens10", "clean", "reverse"], default="split",
                        help="stepwise also breaks the partial-product sum and the final subtraction into small steps; "
                             "combined uses split working for multi-step patterns and stepwise working for N * N; "
                             "tens is combined plus a small-step a * tens line before each N * N - N split; "
                             "tens10 also writes a * (10 * tens) explicitly and skips multipliers in the teens; "
                             "clean is combined with borrow-safe final subtraction and no padding terms; "
                             "reverse is combined with N * N - N worked in least-significant-digit-first numbers.")
    parser.add_argument("--match", type=Path, help="Existing targets file whose rows of these patterns must be identical.")
    parser.add_argument("--match-patterns", nargs="+", choices=PATTERNS, default=["N * N - N"])
    args = parser.parse_args()
    with (args.data / "train.csv").open(newline="") as source:
        rows = list(csv.DictReader(source))
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Repeated training IDs")
    targets = build(rows, tuple(args.worked), args.style)
    if args.match:
        previous = {r["id"]: r["completion"] for r in map(json.loads, args.match.read_text().splitlines())}
        checked = [t for t in targets if pattern(t["expression"]) in args.match_patterns]
        different = [t["id"] for t in checked if previous.get(t["id"]) != t["completion"]]
        if different:
            raise ValueError(f"{len(different)} targets differ from {args.match}, e.g. {different[:3]}")
        print(f"{len(checked)} targets identical to {args.match}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(t) + "\n" for t in targets))
    counts = Counter((pattern(t["expression"]), "FINAL only" if t["completion"].startswith("FINAL:") else "worked")
                     for t in targets)
    for (kind, style), n in sorted(counts.items()):
        print(f"{kind:12s} {style:10s} {n}")
    print(f"Wrote {len(targets)} verified targets to {args.output}")


if __name__ == "__main__":
    main()
