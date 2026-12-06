"""Build a compact course report from measured runs and a verified release."""
import argparse
import csv
import json
from pathlib import Path
from xml.sax.saxutils import escape

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle, PageBreak

from validate import read_traces, score


def load(path):
    return json.loads(path.read_text())


def single(paths):
    items = list(paths)
    if len(items) != 1:
        raise ValueError(f"Expected exactly one match, found {items}")
    return items[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("runs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--authors", required=True)
    parser.add_argument("--repository")
    parser.add_argument("--public-score")
    args = parser.parse_args()
    runs = args.runs
    selection = load(runs / "selection.json")
    best = selection["selected"]
    release = load(single(runs.rglob("release/manifest.json")))
    if not release["replay_verified"]:
        raise ValueError("Release replay is incomplete")
    validation = args.data / "validation.csv"
    selected_path = single(runs.rglob(best["name"] + ".jsonl"))
    selected_traces = read_traces(selected_path)
    reference = read_traces(single(runs.rglob("baseline_starter.jsonl")))
    selected = score(validation, selected_traces, reference)
    frozen = score(validation, read_traces(single(runs.rglob("frozen.jsonl"))))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    styles = getSampleStyleSheet()
    story = []

    def para(text, style="BodyText"):
        story.append(Paragraph(text, styles[style]))
        story.append(Spacer(1, 4))

    def table(rows):
        widget = Table(rows, repeatRows=1, hAlign="LEFT")
        widget.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#213c52")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"), ("FONTSIZE", (0, 0), (-1, -1), 9),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#eef3f5")]),
            ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
        story.extend([widget, Spacer(1, 6)])

    para("Learning integer arithmetic with a small LoRA adapter", "Title")
    para(escape(args.authors))
    if args.repository:
        para(f'<link href="{escape(args.repository)}" color="#175283">{escape(args.repository)}</link>')
    else:
        para("Working draft. The public repository link is pending.")
    para("Results", "Heading2")
    groups = ("all", "easy", "medium", "hard")
    values = [("Frozen model", frozen["groups"])]
    sft_reports = list(runs.rglob("sft_starter.metrics.json"))
    if sft_reports:
        values.append(("Supervised warm start", load(single(sft_reports))["groups"]))
    for result in sorted(selection["compared"], key=lambda r: (r["steps"], r["name"])):
        values.append((result["name"].replace("_", " "), load(single(runs.rglob(result["name"]+".metrics.json")))["groups"]))
    def cell(stats):
        return f"{stats['correct']}/{stats['total']} ({100*stats['correct']/stats['total']:.1f}%)"
    table([["Evaluation", "Overall", "Easy", "Medium", "Hard"]] +
          [[name, *(cell(results[g]) for g in groups)] for name, results in values])
    base_n = score(validation, reference)["groups"]["all"]["correct"]
    para(f"The selected configuration, {escape(best['name'].replace('_', ' '))}, answered "
         f"{best['correct']} of 300 questions correctly. Relative to the supplied GRPO baseline "
         f"({base_n}/300), it fixed {len(selected['fixed'])} answers and lost {len(selected['lost'])}. "
         "All configurations used the same 300 development questions. Repeated selection on these questions "
         "limits how precisely small differences estimate held-out accuracy.")
    para(("Public Kaggle accuracy: " + escape(args.public_score)) if args.public_score else
         "A public Kaggle score for this release is pending.")
    para("Method", "Heading2")
    para("We froze Qwen2.5-0.5B-Instruct and trained LoRA on query and value projections in all 24 layers "
         "(rank 8, alpha 16, dropout 0). This placement leaves the MLP and other attention projections frozen. "
         "We held placement and rank fixed to isolate the training and decoding comparisons.")
    para("GRPO sampled four completions per question at temperature 0.9. The supplied reward gave 1 for an "
         "exact parsed answer, 0.1 for a syntactically valid wrong integer and 0 otherwise. Centering and "
         "scaling rewards within a question gives a preference signal when completions differ in reward. "
         "We used KL coefficient 0.02, learning rate 0.00002, seed 42, two prompt groups per update and a "
         "64-token training limit. Only the 1,800 provided training rows entered optimization.")
    para("At evaluation we used a single greedy completion and the course parser. We compared the original "
         "instruction with a fixed instruction asking for one short equation per operation at the same token "
         "budget. The starter run used 150 updates. A longer horizon changes both prompt exposure and the "
         "linear learning-rate trajectory, so their effects cannot be distinguished by that comparison.")
    if sft_reports:
        para("The supervised warm start used one epoch of completion-only training on the supplied questions "
             "and integer labels. We measured its accuracy before applying GRPO.")
    story.append(PageBreak())
    para("Training dynamics and compute", "Heading1")
    histories = [p for p in sorted(runs.rglob("history.json")) if p.parent.name != "smoke"]
    fig, axes = plt.subplots(1, 2, figsize=(8, 2.7), constrained_layout=True)
    for hist in histories:
        rows = [r for r in load(hist) if "reward" in r]
        axes[0].plot([r["step"] for r in rows], [r["reward"] for r in rows], label=hist.parent.name)
        rows = [r for r in rows if "frac_reward_zero_std" in r]
        axes[1].plot([r["step"] for r in rows], [1-r["frac_reward_zero_std"] for r in rows], label=hist.parent.name)
    for ax, label in zip(axes, ["Mean sampled reward", "Fraction with mixed rewards"]):
        ax.set(xlabel="Optimizer step", ylabel=label)
        ax.legend(fontsize=8)
        ax.grid(alpha=.2)
    import io
    img = io.BytesIO()
    fig.savefig(img, format="png", dpi=150)
    plt.close(fig)
    img.seek(0)
    story.append(Image(img, width=6.8*inch, height=2.3*inch))
    measured = [p for p in sorted(runs.rglob("stats.json")) if not p.parent.name.startswith("checkpoint-")]
    stats_rows = [["Run", "GPU", "Trainable", "Steps", "Minutes", "Peak GiB"]]
    for path in measured:
        s = load(path)
        stats_rows.append([path.parent.name, s["gpu"], f"{s['trainable_parameters']:,}", s["steps"],
                           f"{s['seconds']/60:.1f}", f"{s['peak_allocated_gib']:.2f}" if s["peak_allocated_gib"] is not None else "n/a"])
    table(stats_rows)
    para("Validation examples", "Heading2")
    with validation.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    good = [r for r in rows if selected_traces[r["id"]]["prediction"] == int(r["answer"])]
    bad = selected["errors"]
    for title, examples in [("Correct", good[:2]), ("Miss", bad[:2])]:
        for row in examples:
            t = selected_traces[row["id"]]
            para(f"<b>{title}</b> &nbsp; {escape(row['expression'])}, label {row['answer']}, parsed "
                 f"{t['prediction']}. Model output:<br/>{escape(t['completion']).replace(chr(10), '<br/>')}")
    if not bad:
        para("The selected run made zero validation errors. Earlier configurations provide failure examples.")
        for r in frozen["errors"][:2]:
            para(f"Frozen-model miss on {escape(r['expression'])}, expected {r['answer']}: "
                 f"{escape(r['completion']).replace(chr(10), '<br/>')}")
    para("Reproducibility and sources", "Heading2")
    para(f"Both fresh-process evaluations reproduced the same 600-row submission. "
         f"Decoding used the {escape(best['prompt'])} prompt and {best['tokens']} new tokens at most. "
         "The release contains the exact inference script, final adapter, parser, submission and SHA-256 manifest.")
    para("NYU Deep Learning, Project 2 (Fall 2026), supplied starter kit and data. Qwen Team, "
         "<link href='https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct'>Qwen2.5-0.5B-Instruct</link>. "
         "Hu et al., <link href='https://arxiv.org/abs/2106.09685'>LoRA</link>. Shao et al., "
         "<link href='https://arxiv.org/abs/2402.03300'>DeepSeekMath</link>. Hugging Face, "
         "<link href='https://huggingface.co/docs/trl/v0.18.1/en/grpo_trainer'>TRL 0.18.1</link>. "
         "OpenAI Codex assisted with implementation, evaluation, and report preparation.")
    SimpleDocTemplate(str(args.output), title="Arithmetic reasoning with LoRA and GRPO",
                      author=args.authors, leftMargin=48, rightMargin=48, topMargin=40, bottomMargin=40).build(story)


if __name__ == "__main__":
    main()
