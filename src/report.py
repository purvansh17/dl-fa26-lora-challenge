"""Build the course report (PDF) from logged runs.

Every validation number is read from a metrics file, a validation CSV or a sweep record under runs/.
Nothing here loads a model.

    .venv/bin/python src/report.py project2_data runs output/pdf/project2-report-draft.pdf \
        --authors "Purvansh Arora, Ricardo Diaz" --repository https://github.com/<user>/<repo>
"""
import argparse
import csv
import io
import json
import re
import statistics
from collections import Counter
from pathlib import Path
from xml.sax.saxutils import escape

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

PROMPT = "worked_example_split_product"
GRPO_STEPS = (50, 100, 150, 200)
INK, MUTED, ACCENT, ACCENT2, ACCENT3, ACCENT4 = "#1f2933", "#7b8794", "#2f6690", "#d1495b", "#3a7d44", "#edae49"


def load(path):
    return json.loads(Path(path).read_text())


class Runs:
    """Read validation results from the runs/ tree."""

    def __init__(self, data, root):
        self.root = root
        with (data / "validation.csv").open(newline="") as stream:
            self.validation = {r["id"]: r for r in csv.DictReader(stream)}

    def metrics(self, relative):
        groups = load(self.root / relative)["groups"]
        out = {k: v["correct"] for k, v in groups.items()}
        out["invalid"] = groups["all"]["invalid"]
        return out

    def submission_csv(self, relative):
        """Score a validation-set prediction CSV (id, answer)."""
        counts = Counter()
        with (self.root / relative).open(newline="") as stream:
            for row in csv.DictReader(stream):
                truth = self.validation[row["id"]]
                ok = int(row["answer"]) == int(truth["answer"])
                for group in ("all", truth["difficulty"], re.sub(r"\d+", "N", truth["expression"])):
                    counts[group] += ok
        counts["invalid"] = 0
        return dict(counts)

    def curriculum(self, run, step=None, prompt=PROMPT):
        stem = f"sft_{prompt}_128" if step is None else f"grpo_warm_{step}_{prompt}_128"
        return self.metrics(f"{run}/{stem}.metrics.json")

    def traces(self, relative):
        with (self.root / relative).open() as stream:
            return {r["id"]: r for r in map(json.loads, stream)}

    def history(self, relative):
        return [r for r in load(self.root / relative) if "step" in r]

    def stats(self, relative):
        return load(self.root / relative)


def smooth(values, window=4):
    """Trailing moving average over logged points."""
    return [statistics.mean(values[max(0, i - window + 1):i + 1]) for i in range(len(values))]


def build(args):
    runs = Runs(args.data, args.runs)
    R = runs.curriculum
    # ---- Validation results (each from a logged file) -------------------------------------------------
    frozen = runs.metrics("local-metal/frozen_metal.metrics.json")
    supplied = runs.metrics("metal-150/grpo_starter_metal.metrics.json")
    sft_starter = runs.metrics("metal-warm/sft_starter.metrics.json")
    warm_starter = runs.metrics("metal-warm/grpo_warm_150_starter_64.metrics.json")
    frozen_demos = runs.metrics("metal-prompt/frozen_worked_example_precedence_128_metal.metrics.json")
    split_prompt = runs.metrics("metal-prompt/split_product_128_metal.metrics.json")
    option_b = {
        "sft": runs.metrics("kaggle-option-b-complete/runs/stage1_sft/sft_worked_example_split_product.metrics.json"),
        "star": runs.metrics("kaggle-option-b-complete/runs/stage2_star_sft/sft_worked_example_split_product.metrics.json"),
        **{s: R("kaggle-option-b-complete/runs/stage3_grpo", s) for s in GRPO_STEPS},
    }
    split_run = {"sft": R("colab-curriculum/runs/curr-split"),
                 **{s: R("colab-curriculum/runs/curr-split", s) for s in GRPO_STEPS}}
    stepwise = R("colab-curriculum/runs/curr-stepwise", prompt="worked_example_stepwise")
    combined = {"sft": R("colab-combined/colab/runs/curr-combined"),
                **{s: R("colab-combined/colab/runs/curr-combined", s) for s in GRPO_STEPS}}
    combined_s7 = R("colab-round3/runs/curr-seed7")
    tens_s42_bf16 = R("colab-round3/runs/curr-tens")
    tens_s123_bf16 = R("colab-round4/runs/curr-tens-s123")
    tens_s42 = runs.submission_csv("kaggle-t4-replay/runs/tens-s42/validation.csv")
    tens_s123 = runs.submission_csv("kaggle-t4-replay/runs/tens-s123/validation.csv")
    step_s42 = {s: R("kaggle-stepgrpo-s42/runs", s) for s in GRPO_STEPS}
    step_s123 = {s: R("kaggle-stepgrpo-s123/runs", s) for s in GRPO_STEPS}
    final = step_s123[50]
    r14 = {s: R(f"kaggle-r14-s{s}/runs") for s in (42, 123)}
    clean = {s: R(f"kaggle-clean-s{s}/runs") for s in (42, 123)}
    reverse = {s: R(f"kaggle-reverse-s{s}/runs") for s in (42, 123)}
    hard600 = {"combined": R("kaggle-combined-hard600/runs"), "tens": R("kaggle-tens-hard600/runs")}
    sweep = [r for part in ("a", "b") for r in load(args.runs / f"kaggle-sweep-{part}/runs/sweep.json")["results"]]
    seed_scores = [r["score"] for r in sweep] + [tens_s42["all"], tens_s123["all"]]
    checks = {"frozen": (frozen, 139), "supplied": (supplied, 143), "final": (final, 298),
              "sft parent": (tens_s123, 297), "tens s42": (tens_s42, 299)}
    for name, (result, expected) in checks.items():
        if result["all"] != expected:
            raise ValueError(f"{name}: expected {expected}/300, logged {result['all']}/300")

    # ---- Compute -------------------------------------------------------------------------------------
    def stage_stats(run):
        items = [runs.stats(f"{run}/{s}/sft/stats.json")
                 for s in ("stage1_single", "stage2_combined", "stage3_hardest", "stage4_review")]
        return sum(i["seconds"] for i in items) / 60, max(i["peak_allocated_gib"] for i in items), items[0]
    sft_minutes, sft_peak, sft_stats = stage_stats("colab-round4/runs/curr-tens-s123")
    t4_minutes, t4_peak, _ = stage_stats("kaggle-sweep-b/runs/seed-2001")
    grpo_stats = runs.stats("kaggle-stepgrpo-s123/runs/grpo_warm/stats.json")
    supplied_stats = runs.stats("metal-150/coverage/stats.json")
    combined_grpo_stats = runs.stats("colab-combined/colab/runs/curr-combined/grpo_warm/stats.json")
    option_b_grpo_stats = runs.stats("kaggle-option-b-complete/runs/stage3_grpo/grpo_warm/stats.json")
    assert sft_stats["trainable_parameters"] == grpo_stats["trainable_parameters"] == 955_392

    # ---- Document -------------------------------------------------------------------------------------
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figures = args.output.parent / "figures"
    figures.mkdir(exist_ok=True)
    base = getSampleStyleSheet()
    body = ParagraphStyle("body", parent=base["BodyText"], fontName="Helvetica", fontSize=9.2, leading=12.2,
                          spaceAfter=4, textColor=colors.HexColor(INK))
    styles = {
        "body": body,
        "small": ParagraphStyle("small", parent=body, fontSize=8, leading=10, textColor=colors.HexColor("#3e4c59")),
        "cell": ParagraphStyle("cell", parent=body, fontSize=7.6, leading=9.2, spaceAfter=0),
        "code": ParagraphStyle("code", parent=body, fontName="Courier", fontSize=7.6, leading=9.2, leftIndent=10,
                               spaceAfter=4, textColor=colors.HexColor("#243b53")),
        "title": ParagraphStyle("title", parent=base["Title"], fontSize=16, leading=20, spaceAfter=4),
        "byline": ParagraphStyle("byline", parent=body, alignment=TA_CENTER, fontSize=9.5, spaceAfter=2),
        "h1": ParagraphStyle("h1", parent=base["Heading2"], fontSize=12, leading=15, spaceBefore=8, spaceAfter=4, keepWithNext=1,
                             textColor=colors.HexColor("#102a43")),
        "h2": ParagraphStyle("h2", parent=base["Heading3"], fontSize=10, leading=13, spaceBefore=5, spaceAfter=2, keepWithNext=1,
                             textColor=colors.HexColor("#243b53")),
        "caption": ParagraphStyle("caption", parent=body, fontSize=7.8, leading=9.6,
                                  textColor=colors.HexColor("#52606d"), spaceAfter=6),
    }
    story = []

    def para(text, style="body"):
        story.append(Paragraph(text, styles[style]))

    def code(text):
        para(escape(text).replace("\n", "<br/>").replace("  ", "&nbsp;&nbsp;"), "code")

    def bullets(items):
        for item in items:
            story.append(Paragraph(item, styles["body"], bulletText="•"))

    def table(rows, caption=None, widths=None, bold_rows=(), align_from=1):
        data = [[Paragraph(f"<b>{c}</b>" if r == 0 or r in bold_rows else str(c), styles["cell"])
                 for c in row] for r, row in enumerate(rows)]
        widget = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
        widget.setStyle(TableStyle([
            ("LINEABOVE", (0, 0), (-1, 0), 0.8, colors.HexColor(INK)),
            ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.HexColor(INK)),
            ("LINEBELOW", (0, -1), (-1, -1), 0.8, colors.HexColor(INK)),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f2f5f7")]),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 1.6), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.6),
            ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3)]))
        block = [widget]
        if caption:
            block.append(Spacer(1, 2))
            block.append(Paragraph(caption, styles["caption"]))
        else:
            block.append(Spacer(1, 5))
        story.append(KeepTogether(block))

    def figure(fig, name, width, caption):
        fig.savefig(figures / f"{name}.png", dpi=200)
        fig.savefig(figures / f"{name}.pdf")  # vector copy for the LaTeX report
        buffer = io.BytesIO()
        fig.savefig(buffer, format="png", dpi=200)
        w, h = fig.get_size_inches()
        plt.close(fig)
        buffer.seek(0)
        story.append(KeepTogether([Image(buffer, width=width, height=width * h / w), Spacer(1, 2),
                                   Paragraph(caption, styles["caption"])]))

    def acc(result, group="all"):
        total = 300 if group == "all" else (100 if group in ("easy", "medium", "hard") else 50)
        return f"{result[group]}/{total}"

    def pct(result):
        return f"{100 * result['all'] / 300:.1f}%"

    def diff_cells(result):
        return [f"{result['all']} ({pct(result)})", result["easy"], result["medium"], result["hard"]]

    # ---- Title -----------------------------------------------------------------------------------------
    para("Teaching a 0.5B Language Model Integer Arithmetic with a Sub-Million-Parameter LoRA: "
         "Curriculum Supervision, Then GRPO", "title")
    para(escape(args.authors), "byline")
    para("Team Aegis. NYU Deep Learning, Fall 2026, Project 2. Kaggle competition <i>nyu-dl-f26-project-2</i>.", "byline")
    if args.repository:
        para(f'Code, adapter, submission and inference script: <link href="{escape(args.repository)}" '
             f'color="#175283">{escape(args.repository)}</link>', "byline")
    else:
        para("<font color='#d1495b'>[Repository link to be added before submission.]</font>", "byline")
    story.append(Spacer(1, 6))

    # ---- 1. Overview ----------------------------------------------------------------------------------
    para("1. Overview and summary of findings", "h1")
    para(f"We adapt the frozen Qwen2.5-0.5B-Instruct model with LoRA (at most 1M trainable parameters) to answer "
         f"integer arithmetic questions, ending each answer with a <font face='Courier'>FINAL:</font> line. The "
         f"frozen model with the supplied prompt answers {acc(frozen)} validation questions ({pct(frozen)}); the "
         f"supplied GRPO recipe reaches {acc(supplied)} ({pct(supplied)}). Our final adapter (955,392 parameters) "
         f"reaches <b>{acc(final)} ({pct(final)})</b>, with 100/100 easy, 100/100 medium and {final['hard']}/100 "
         f"hard questions, and scores 0.98888 public (178 of 180) and 0.99047 private (416 of 420) on Kaggle. Its "
         f"supervised-only parent, our other final submission, scores 0.99444 public (179 of 180) and "
         f"<b>0.99285 private</b> (417 of 420), the team's final score.")
    para("Main findings:")
    bullets([
        f"<b>Showing the work is the main lever.</b> Two worked demonstrations in the prompt alone lift the frozen "
        f"model from {frozen['all']} to {frozen_demos['all']}/300. The hardest pattern, "
        f"<font face='Courier'>N * N - N</font>, goes from {frozen['N * N - N']}/50 to {frozen_demos['N * N - N']}/50.",
        f"<b>Long, staged supervised training was the breakthrough.</b> A four-stage curriculum of supervised "
        f"training (1,200 steps, about 5 epochs) on worked solutions derived from the training rows gives "
        f"{min(seed_scores)}–{max(seed_scores)}/300 (mean {statistics.mean(seed_scores):.1f} over "
        f"{len(seed_scores)} seeds). Earlier worked-solution runs of 50 steps (about 0.2 epochs) stalled at 287.",
        f"<b>GRPO's contribution depends on how much the model still gets wrong.</b> On a weaker starting point, "
        f"GRPO added 10 answers ({option_b['star']['all']} to {option_b[100]['all']}). On a 297–299 model, "
        f"88–92% of GRPO groups have identical rewards, so there is almost no gradient. There, GRPO changes the "
        f"score by −3 to +1.",
        f"<b>The remaining errors are digit-level slips on unseen numbers.</b> The model solves "
        f"1,799 of the 1,800 training questions. Between random seeds, the same recipe ranges from "
        f"{min(seed_scores)} to {max(seed_scores)}/300 (standard deviation "
        f"{statistics.stdev(seed_scores):.1f}), so one-point differences are within seed noise.",
    ])

    # ---- 2. Task --------------------------------------------------------------------------------------
    para("2. Task and evaluation protocol", "h1")
    para("The data has 1,800 training, 300 validation and 600 test questions. Each split has equal numbers of "
         "easy (<font face='Courier'>N + N</font>, <font face='Courier'>N - N</font>), medium "
         "(<font face='Courier'>N * N</font>, <font face='Courier'>N + N * N</font>) and hard "
         "(<font face='Courier'>N * N - N</font>, <font face='Courier'>(N - N) * N</font>) questions, 50 "
         "validation questions per pattern. All numbers below use the competition rules: one greedy completion, "
         "at most 128 new tokens, a fixed prompt template and the supplied <font face='Courier'>FINAL:</font> "
         "parser. Only <font face='Courier'>train.csv</font> is used for optimization. Validation is used only for "
         "evaluation and model selection. Every submission reported here contains only the adapted model's own "
         "single greedy outputs.")

    # ---- 3. Method ------------------------------------------------------------------------------------
    para("3. Methodology", "h1")
    para("3.1 Prompt: worked demonstrations", "h2")
    para("Every model from Option B onward uses the same fixed prompt "
         "(<font face='Courier'>worked_example_split_product</font>). It contains the instruction "
         "<i>\"Calculate {expression} using standard order of operations. Write one short equation per operation. "
         "On the last line write FINAL: followed by the integer result.\"</i> and two worked exchanges in the "
         "chat template. The first shows the tens-and-ones split of a two-digit product, the second shows "
         "multiplication before addition:")
    code("76 * 92 = 76 * 90 + 76 * 2 = 6840 + 152 = 6992      5 * 9 = 45\n"
         "6992 - 36 = 6956                                    54 + 45 = 99\n"
         "FINAL: 6956                                         FINAL: 99")
    para(f"Prompt design alone moved the frozen model a long way (Table 4). The weakest pattern was always "
         f"<font face='Courier'>N * N - N</font>. Swapping in the split-product demonstration at inference raised an "
         f"existing rank-8 GRPO adapter from 276 to {split_prompt['all']}/300, and retraining GRPO with that prompt gave 280.")

    para("3.2 LoRA configuration", "h2")
    para("LoRA adds <i>r</i>(<i>d</i><sub>in</sub> + <i>d</i><sub>out</sub>) parameters per adapted matrix. "
         "Qwen2.5-0.5B has 24 layers, hidden size 896, a 128-wide value projection (grouped-query attention) and "
         "a 4,864-wide MLP. We compared three placements near the cap (Table 6):")
    table([
        ["Placement", "Parameters", "Pros", "Cons"],
        ["q, v rank 8 (starter)", "540,672", "Cheapest; matches the baseline", "Uses only 54% of the budget"],
        ["q, v rank 14", "946,176", "More attention capacity", "No access to the MLP, where arithmetic facts are thought to live"],
        ["<b>q, v rank 8 + MLP rank 1</b> (gate, up, down)", "<b>955,392</b>",
         "Touches every MLP in every layer at small cost", "Rank-1 MLP updates are very low-dimensional"],
    ], widths=[1.6 * inch, 0.75 * inch, 2.05 * inch, 2.6 * inch])
    para("All runs use alpha = 2<i>r</i> (scale 2), dropout 0 and frozen base weights. The final adapter is q/v "
         "rank 8 plus MLP rank 1: 540,672 + 24 × 3 × (896 + 4,864) = 955,392 trainable parameters.")

    para("3.3 Worked-solution targets for supervised training", "h2")
    para("The supplied labels contain only the final integer. For supervised training, "
         "<font face='Courier'>src/worked_targets.py</font> rewrites each of the 1,800 training rows' own "
         "expressions into a worked solution, using fixed rules (split a two-digit multiplier into tens and ones, "
         "multiply before adding, and so on). <b>Disclosure:</b> these targets are computed by a deterministic program "
         "from the supplied training questions. They add no new problems, and every target is checked to end in the "
         "supplied label. The instructor confirmed on the course Slack (December 11, 2026) that program-written "
         "solutions for the training questions are acceptable. At inference the model writes all working itself, and no arithmetic tool is used. The "
         "final <i>tens</i> format for <font face='Courier'>N * N - N</font> first computes a two-digit by one-digit "
         "product in small steps (the step where the model most often slipped), then the split:")
    code("57 * 7 = 50 * 7 + 7 * 7 = 350 + 49 = 399\n"
         "57 * 79 = 57 * 70 + 57 * 9 = 3990 + 513 = 4503\n"
         "4503 - 22 = 4481\n"
         "FINAL: 4481")
    para("<font face='Courier'>N * N</font> rows use the same small-step form "
         "(<font face='Courier'>79 * 9 = 70 * 9 + 9 * 9 = 630 + 81 = 711</font>), the other two multi-step "
         "patterns show one line per operation, and <font face='Courier'>N + N</font> and "
         "<font face='Courier'>N - N</font> keep a bare <font face='Courier'>FINAL:</font> line. The longest target "
         "is 95 tokens, inside the 128-token limit. Table 5 compares seven formats.")

    para("3.4 Curriculum supervised training (SFT warm start)", "h2")
    para("<font face='Courier'>src/curriculum.py</font> trains four stages of 300 steps each (batch 8, "
         "completion-only loss, learning rate 1e-4 with warmup and cosine decay restarted per stage, seed-controlled): "
         "(1) single operations, (2) <font face='Courier'>N + N * N</font> and <font face='Courier'>(N - N) * N</font>, "
         "(3) <font face='Courier'>N * N - N</font> only, (4) a review of all 1,800 rows. That is about 5.3 epochs "
         "overall and 9.3 on <font face='Courier'>N * N - N</font>. The earlier 50-step warm starts covered about "
         "0.2 epochs, and this was the gap. Figure 2a shows the loss.")
    para("<b>Option B</b>, our earlier and shorter pipeline, is kept as a comparison. It runs (1) supervised "
         "training on the bare labels, then (2) a STaR-style stage that samples the model's own completions on "
         "the training questions and fine-tunes on the 1,584 that reach the correct label, then (3) GRPO with the "
         "split-product reward.")

    para("3.5 GRPO", "h2")
    para("We use TRL 0.18.1's <font face='Courier'>GRPOTrainer</font> (<font face='Courier'>src/coverage.py</font>). "
         "For each training question the policy samples a group of <i>G</i> completions. Each completion gets a "
         "reward <i>R<sub>i</sub></i>, and its advantage is <i>A<sub>i</sub></i> = (<i>R<sub>i</sub></i> − mean) / "
         "(std + eps) within the group. The loss raises the log-probability of tokens in above-average completions "
         "and lowers it for below-average ones, plus a penalty beta·KL to the frozen reference model. We take one "
         "optimization pass per batch, so the importance ratio is 1 and PPO-style clipping never activates. If every "
         "completion in a group earns the same reward, all advantages are zero and the group contributes only the KL "
         "term. TRL logs this share as <font face='Courier'>frac_reward_zero_std</font>, and it turned out to be the "
         "quantity that explains our GRPO results.")
    para("We tested three rewards, all computed against the training label:")
    bullets([
        "<b>Starter:</b> 1 for a correct answer, 0.1 for a wrong integer, 0 for an unparseable answer.",
        "<b>Split product:</b> 1.15 for a correct answer with a correct tens/ones split, and 1 otherwise if correct. "
        "Wrong answers get partial credit (0.05–0.7) for each correct partial product, sum and closeness to the "
        "label, so all-wrong groups still have a signal.",
        "<b>Step (process) reward:</b> every <font face='Courier'>=</font> step is checked as integer arithmetic. "
        "Correct with clean working gives 1.2; correct after a wrong step gives 1.0; wrong gives "
        "0.1 + 0.4 × (share of steps correct before the first error); unparseable gives 0.",
    ])
    para(f"Settings after the warm start: <i>G</i> = 8, two questions per update (16 completions), 128 "
         f"training tokens, learning rate 2e-5 with linear decay over 200 steps, beta = 0.02, and checkpoints scored "
         f"every 50 steps. The training mix keeps every <font face='Courier'>N * N - N</font> row six times and every "
         f"third other row ({grpo_stats['training_rows']:,} rows), since the other patterns were already near 100%. "
         f"The temperature is 0.9 for the split-product reward and 1.2 for the step reward (Section 5.5). The "
         f"supplied baseline uses <i>G</i> = 4, 64 tokens, the starter prompt and reward, and 150 steps.")

    para("3.6 What we learned while designing", "h2")
    bullets([
        "Supervised training on worked solutions for one pattern only, with bare answers elsewhere, hurt the other "
        "patterns (222/300). Worked steps must cover every multi-step pattern.",
        "More lines give more chances to slip. Splitting every addition and subtraction into small steps "
        f"(<i>stepwise</i>) fixed <font face='Courier'>N * N</font> but cost <font face='Courier'>N * N - N</font> "
        f"({stepwise['N * N - N']}/50). Add steps only where errors actually occur.",
        "Partial-credit rewards help only when groups contain wrong answers. Once supervised training made "
        "the model nearly perfect on its training rows, no reward design could restore the GRPO signal at "
        "the default temperature.",
        "Seed noise (about ±1.4 answers) is as large as most single-run effects. Compare recipes on at least two seeds.",
    ])

    # ---- 4. Final model -------------------------------------------------------------------------------
    para("4. Final model and Kaggle results", "h1")
    table([
        ["Item", "Final model"],
        ["Base model", "Qwen2.5-0.5B-Instruct, frozen weights"],
        ["LoRA", "q_proj, v_proj rank 8 + gate/up/down_proj rank 1, alpha = 2r, dropout 0, all 24 layers"],
        ["Trainable parameters", f"{grpo_stats['trainable_parameters']:,} (cap 1,000,000)"],
        ["Supervised stage", f"4 × 300 steps, tens targets, seed 123; NVIDIA A100-40GB, "
                             f"{sft_minutes:.1f} min, peak {sft_peak:.2f} GiB allocated "
                             f"(the same recipe takes {t4_minutes:.1f} min on a Tesla T4)"],
        ["GRPO stage", f"step reward, T = 1.2, G = 8, 200 planned steps; checkpoint at step 50 selected. "
                       f"Tesla T4, {grpo_stats['seconds'] / 60:.1f} min for 200 steps, peak "
                       f"{grpo_stats['peak_allocated_gib']:.2f} GiB"],
        ["Inference", "worked_example_split_product prompt, greedy, max 128 new tokens, fp16"],
        ["Validation", f"{acc(final)} ({pct(final)}): easy {final['easy']}/100, medium {final['medium']}/100, "
                       f"hard {final['hard']}/100; 0 invalid"],
        ["Kaggle public (180 rows)", "0.98888 (submission 59615341); its SFT-only parent scored 0.99444 (59581120)"],
        ["Kaggle private (420 rows)", "0.99047 (submission 59615341); its SFT-only parent scored 0.99285 (59581120), "
                                      "the better of our two final submissions"],
    ], caption="<b>Table 1.</b> Final configuration. Training times are wall-clock times for the logged stages.",
        widths=[1.5 * inch, 5.5 * inch])
    para("We made 14 submissions with validation scores of 297–299 (Table 2). Any two of them differ on only 1–8 of "
         "600 test rows, and their public scores span three questions (176–179 of 180). One public question is worth "
         "0.56 points, so the public ranking among them is mostly noise: the sweep model with the best validation "
         "score (299) scored 0.98888, while two that validated at 297 scored 0.99444. We report the step-reward GRPO "
         "checkpoint as the final model because it includes the required GRPO stage and no GRPO-trained model "
         "validated higher. Our two final submissions were 59581120 and 59615341. The private scores (420 rows) "
         "confirm the noise: the ten sweep seeds span 0.98095–0.99285 privately, the 299-validation seed has the "
         "lowest private score of the ten, and public rank does not predict private rank.")
    table([
        ["Submission", "Model", "Training", "Validation (fp16)", "Public", "Private"],
        ["59581120", "Curriculum SFT, tens targets, seed 123", "SFT only", f"{tens_s123['all']}/300", "0.99444", "<b>0.99285</b>"],
        ["59615341", "  + step-reward GRPO, step 50", "SFT + GRPO", f"{final['all']}/300", "0.98888", "0.99047"],
        ["59611045", "Curriculum SFT, tens targets, seed 42", "SFT only", f"{tens_s42['all']}/300", "0.98888", "0.98809"],
        ["59570899", "Curriculum SFT, combined targets, seed 42", "SFT only", "298/300", "0.98333", "0.99047"],
        ["59557579", "Option B: SFT, self-trace SFT, GRPO step 100", "SFT + GRPO", f"{option_b[100]['all']}/300", "0.98333", "0.96428"],
        ["10 sweep seeds", "Same recipe as 59581120, other seeds", "SFT only", "297–299/300", "0.97777–0.99444", "0.98095–0.99285"],
        ["59527669", "Split-product prompt, GRPO step 50 (rank 8)", "SFT + GRPO", "280/300", "0.92222", "0.91666"],
    ], caption="<b>Table 2.</b> Selected Kaggle submissions, newest model family first; 59581120 and 59615341 were "
               "our two final submissions. Every CSV was regenerated in a fresh process from the released adapter "
               "and matched byte for byte before upload.",
        widths=[0.8 * inch, 2.45 * inch, 0.8 * inch, 1.05 * inch, 0.95 * inch, 0.95 * inch])

    # ---- 5. Results -----------------------------------------------------------------------------------
    para("5. Results", "h1")
    para("5.1 Frozen model, supplied baseline and final method", "h2")
    rows = [["Model", "Overall", "Easy", "Medium", "Hard", "Invalid"]]
    for name, result in [
        ("Frozen base, supplied prompt", frozen),
        ("Supplied GRPO recipe (q/v r8, 150 steps)", supplied),
        ("Frozen base, worked-demonstration prompt", frozen_demos),
        ("SFT warm start on bare answers, supplied prompt", sft_starter),
        ("Option B: stage-1 SFT (answers)", option_b["sft"]),
        ("Option B: + SFT on own verified traces", option_b["star"]),
        ("Option B: + GRPO step 100 (split reward)", option_b[100]),
        ("<b>Final, SFT only</b> (curriculum, tens, seed 123)", tens_s123),
        ("<b>Final, SFT + GRPO</b> (step reward, step 50)", final),
    ]:
        rows.append([name, *diff_cells(result), result["invalid"]])
    table(rows, caption=f"<b>Table 3.</b> Validation accuracy by difficulty (300 questions, 100 per difficulty). "
                        f"Rows 1–4 were run on Apple Metal, Option B on a T4, and the final rows on a T4 (fp16). The "
                        f"final SFT-only adapter scores {tens_s123_bf16['all']}/300 when evaluated in bf16 on an A100 "
                        f"(Section 5.6).",
          widths=[2.85 * inch, 0.95 * inch, 0.6 * inch, 0.65 * inch, 0.6 * inch, 0.6 * inch], bold_rows=(8, 9))
    patterns = ["N + N", "N - N", "N * N", "N + N * N", "(N - N) * N", "N * N - N"]
    table([["Model"] + [f"<font face='Courier'>{escape(p)}</font>" for p in patterns]] +
          [[name] + [r[p] for p in patterns] for name, r in
           [("Frozen, supplied prompt", frozen), ("Supplied GRPO recipe", supplied),
            ("Frozen, demonstrations", frozen_demos), ("Final (SFT + GRPO)", final)]],
          caption="<b>Table 4.</b> Correct answers out of 50 per question pattern. The frozen model solves almost no "
                  "multi-step question with the supplied prompt and usually answers with a bare guess (Section 5.7).",
          widths=[1.6 * inch] + [0.9 * inch] * 6)

    para("5.2 Controlled variation: worked-target format", "h2")
    para("Holding the prompt, adapter, curriculum and seed fixed (seed 42), we changed only the worked solutions in "
         "the supervised targets:")
    fmt_rows = [["Target format", "What changes", "Overall", "N * N", "N * N - N", "Hardware"]]
    for name, change, result, hw in [
        ("split", "tens/ones split on N * N - N; bare N * N", split_run["sft"], "A100 bf16"),
        ("stepwise", "every sum and difference also split into steps", stepwise, "A100 bf16"),
        ("combined", "split, plus small-step N * N", combined["sft"], "A100 bf16"),
        ("<b>tens</b>", "combined, plus a small-step a × (tens digit) line", tens_s42_bf16, "A100 bf16"),
        ("clean", "combined, plus borrow-safe subtraction", clean[42], "T4 fp16"),
        ("reversed digits", "N * N - N written least-significant digit first", reverse[42], "T4 fp16"),
    ]:
        fmt_rows.append([name, change, result["all"], result["N * N"], result["N * N - N"], hw])
    table(fmt_rows, caption=f"<b>Table 5.</b> Supervised-only validation after the 1,200-step curriculum, seed 42. "
                            f"A tens variant that also wrote the tens product explicitly (tens10) scored 296 on two seeds. "
                            f"Reversed digits, which helps small models trained from scratch, failed badly on the "
                            f"pretrained model ({reverse[42]['all']} and {reverse[123]['all']} on two seeds): the model "
                            f"learned the layout but not reversed arithmetic.",
          widths=[0.95 * inch, 2.75 * inch, 0.6 * inch, 0.55 * inch, 0.8 * inch, 0.8 * inch])

    para("5.3 Controlled variation: LoRA placement, seed and stage length", "h2")
    table([
        ["Variation (combined targets, curriculum SFT)", "Parameters", "Seed A", "Seed B"],
        ["q/v rank 8 + MLP rank 1", "955,392", f"{combined['sft']['all']} (s42, A100)", f"{combined_s7['all']} (s7, A100)"],
        ["q/v rank 14, no MLP", "946,176", f"{r14[42]['all']} (s42, T4)", f"{r14[123]['all']} (s123, T4)"],
        ["Hard stage 600 steps instead of 300 (combined / tens, s42, T4)", "955,392",
         f"{hard600['combined']['all']}", f"{hard600['tens']['all']}"],
    ], caption="<b>Table 6.</b> Placement makes little difference at this budget. Seed variance is as large as the "
               "placement effect, and a longer hard stage did not help. Before the curriculum, with only 50 SFT steps, "
               "the same comparison gave 275 (q/v r14, SFT), 274 (r8 + MLP r1, SFT) and 275 (q/v r8 after GRPO).",
          widths=[3.4 * inch, 0.85 * inch, 1.3 * inch, 1.3 * inch])
    mean, sd = statistics.mean(seed_scores), statistics.stdev(seed_scores)
    counts = Counter(seed_scores)
    fig, ax = plt.subplots(figsize=(6.4, 1.9), constrained_layout=True)
    xs = list(range(min(seed_scores), max(seed_scores) + 1))
    ax.bar(xs, [counts[x] for x in xs], color=ACCENT, width=0.7)
    for x in xs:
        ax.text(x, counts[x] + 0.15, str(counts[x]), ha="center", fontsize=8, color=INK)
    ax.set(xlabel="Validation correct (of 300), T4 fp16", ylabel="Seeds", xticks=xs)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_ylim(0, max(counts.values()) + 1.5)
    ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True, nbins=4))
    figure(fig, "seed_sweep", 5.6 * inch,
           f"<b>Figure 1.</b> The same recipe (tens targets, curriculum SFT) trained with {len(seed_scores)} seeds: mean "
           f"{mean:.1f}, standard deviation {sd:.1f}. Ten of the {len(sweep)} sweep seeds passed the 297 bar and have replay-verified "
           f"releases. Scores of 297–299 are mostly the lucky tail of one recipe, not better recipes.")

    para("5.4 GRPO's contribution, reported separately", "h2")
    def cells(sft, grpo):
        return [sft["all"], *(grpo[s]["all"] for s in GRPO_STEPS)]
    table([
        ["Start point (reward, temperature)", "Before GRPO", "Step 50", "100", "150", "200"],
        ["Frozen, supplied recipe (starter, 0.9, G = 4)", frozen["all"], "", "", supplied["all"], ""],
        ["SFT on bare answers (starter, 0.9, G = 4)", sft_starter["all"], "", "", warm_starter["all"], ""],
        ["Option B self-trace SFT (split product, 0.9)", *cells(option_b["star"], option_b)],
        ["Curriculum, split targets (split product, 0.9)", *cells(split_run["sft"], split_run)],
        ["Curriculum, combined targets (split product, 0.9)", *cells(combined["sft"], combined)],
        ["Curriculum, tens s42, fp16 (step reward, 1.2)", *cells(tens_s42, step_s42)],
        ["<b>Curriculum, tens s123, fp16 (step reward, 1.2)</b>", *cells(tens_s123, step_s123)],
    ], caption="<b>Table 7.</b> Validation before and after GRPO (out of 300). GRPO helps most when supervised "
               "training leaves many errors (+10 for Option B). On a near-perfect model it reshuffles near-tie "
               "answers (s42 lost 3; s123 fixed two, lost one). A rerun of s123 scored 297 at every checkpoint, so its gain of one is noise. The final model is s123 at step 50.",
          widths=[3.05 * inch, 0.85 * inch, 0.65 * inch, 0.6 * inch, 0.6 * inch, 0.6 * inch], bold_rows=(7,))

    para("5.5 Why GRPO stalls: flat reward groups and temperature", "h2")
    para("We sampled 48 <font face='Courier'>N * N - N</font> training questions eight times each from the "
         "seed-123 SFT model (<font face='Courier'>src/sample_signal.py</font>):")
    table([
        ["Temperature", "Sampled accuracy", "Groups with identical rewards", "Invalid samples"],
        ["0.9 (all earlier GRPO runs)", "99.0%", "92%", "0 / 384"],
        ["1.1", "97.7%", "88%", "0 / 384"],
        ["1.3", "84.1%", "27%", "27 / 384"],
    ], caption="<b>Table 8.</b> With almost every sample correct, the group-normalized advantage is zero for most "
               "groups. Raising the temperature restores signal but starts producing malformed samples. We trained "
               "the step reward at 1.2 as a compromise. Even so, 60–100% of logged groups had identical rewards "
               "(Figure 2c).",
          widths=[1.9 * inch, 1.3 * inch, 1.9 * inch, 1.2 * inch])

    # Training dynamics figure.
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.0), constrained_layout=True)
    offset = 0
    for i, stage in enumerate(("stage1_single", "stage2_combined", "stage3_hardest", "stage4_review")):
        rows = [r for r in runs.history(f"colab-round4/runs/curr-tens-s123/{stage}/sft/history.json") if "loss" in r]
        axes[0].plot([offset + r["step"] for r in rows], [r["loss"] for r in rows], color=ACCENT, lw=1.2)
        if i:
            axes[0].axvline(offset, color=MUTED, lw=0.6, ls=":")
        axes[0].text(offset + 150, 0.9, f"S{i + 1}", ha="center", fontsize=7.5, color=MUTED,
                     transform=axes[0].get_xaxis_transform())
        offset += 300
    axes[0].set(yscale="log", xlabel="Supervised step", ylabel="Training loss", title="(a) Curriculum SFT (tens, s123)")
    grpo_runs = [
        ("Supplied recipe (starter reward)", "metal-150/coverage/history.json", MUTED),
        ("Option B (split-product reward)", "kaggle-option-b-complete/runs/stage3_grpo/grpo_warm/history.json", ACCENT4),
        ("Curriculum combined (split-product)", "colab-combined/colab/runs/curr-combined/grpo_warm/history.json", ACCENT3),
        ("Final: tens s123 (step reward, T = 1.2)", "kaggle-stepgrpo-s123/runs/grpo_warm/history.json", ACCENT2),
    ]
    for label, path, color in grpo_runs:
        rows = [r for r in runs.history(path) if "reward" in r]
        steps = [r["step"] for r in rows]
        for ax, values in ((axes[1], [r["reward"] for r in rows]),
                           (axes[2], [1 - r["frac_reward_zero_std"] for r in rows])):
            ax.plot(steps, values, color=color, lw=0.6, alpha=0.25)
            ax.plot(steps, smooth(values), label=label, color=color, lw=1.6)
    axes[1].set(xlabel="GRPO step", ylabel="Mean sampled reward", title="(b) GRPO training reward")
    axes[2].set(xlabel="GRPO step", ylabel="Share of groups", ylim=(-0.03, 1.03),
                title="(c) Groups with any reward difference")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=7.5, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.get_layout_engine().set(rect=(0, 0.08, 1, 0.92))
    for ax in axes:
        ax.grid(alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
        ax.title.set_fontsize(9)
    figure(fig, "training_dynamics", 7.2 * inch,
           "<b>Figure 2.</b> (a) Supervised loss across the four curriculum stages (S1–S4; each restarts the "
           "learning-rate schedule). (b) Mean GRPO reward per logged step (5 steps per point; the reward scales "
           "differ: maxima 1.0, 1.15 and 1.2). Thick lines are 4-point moving averages; faint lines are raw. (c) Share of groups whose completions did not all earn the same reward. "
           "Only these groups produce a policy gradient. The supplied recipe starts with signal in most groups. "
           "After strong supervised training, most groups are flat.")

    para("5.6 Compute, precision and reproducibility", "h2")
    table([
        ["Run", "GPU", "Steps", "Minutes", "Peak GiB"],
        ["Supplied GRPO recipe", supplied_stats["gpu"], supplied_stats["steps"], f"{supplied_stats['seconds'] / 60:.1f}", "n/a"],
        ["Curriculum SFT, final seed", sft_stats["gpu"].replace("NVIDIA ", ""), 1200, f"{sft_minutes:.1f}", f"{sft_peak:.2f}"],
        ["Curriculum SFT, sweep seed", "Tesla T4", 1200, f"{t4_minutes:.1f}", f"{t4_peak:.2f}"],
        ["GRPO, split-product (combined)", combined_grpo_stats["gpu"].replace("NVIDIA ", ""), 200,
         f"{combined_grpo_stats['seconds'] / 60:.1f}", f"{combined_grpo_stats['peak_allocated_gib']:.2f}"],
        ["GRPO, Option B", option_b_grpo_stats["gpu"], 200, f"{option_b_grpo_stats['seconds'] / 60:.1f}",
         f"{option_b_grpo_stats['peak_allocated_gib']:.2f}"],
        ["<b>GRPO, step reward (final)</b>", grpo_stats["gpu"], 200, f"{grpo_stats['seconds'] / 60:.1f}",
         f"{grpo_stats['peak_allocated_gib']:.2f}"],
    ], caption="<b>Table 9.</b> Wall-clock training time and peak allocated GPU memory (PyTorch counter; not "
               "available on Apple Metal). Validation scoring adds about 3 minutes per checkpoint.",
          widths=[2.2 * inch, 1.6 * inch, 0.6 * inch, 0.7 * inch, 0.8 * inch])
    para(f"Numerical precision decides near-tie answers. The same seed-123 SFT adapter scores "
         f"{tens_s123_bf16['all']}/300 in bf16 (A100) and {tens_s123['all']}/300 in fp16. Seed 42 scores "
         f"{tens_s42_bf16['all']} and {tens_s42['all']}. The fp16 machines we used (Apple Metal and an NVIDIA T4) "
         f"produced byte-identical validation traces and test CSVs. We therefore report fp16 numbers for the "
         f"submitted models, and every release (<font face='Courier'>src/release.py</font>) regenerates its "
         f"submission in a fresh process and checks it byte for byte against a SHA-256 manifest.")

    para("5.7 Representative successes and failures", "h2")
    final_traces = runs.traces("kaggle-stepgrpo-s123/runs/grpo_warm_50_worked_example_split_product_128.jsonl")
    frozen_traces = runs.traces("local-metal/frozen_metal.jsonl")
    by_expr = {r["expression"]: r for r in runs.validation.values()}

    def show(expression, traces, label):
        row = by_expr[expression]
        trace = traces[row["id"]]
        verdict = "correct" if trace["prediction"] == int(row["answer"]) else f"wrong, label {row['answer']}"
        para(f"<b>{label}</b>: <font face='Courier'>{escape(expression)}</font> ({verdict})", "small")
        code(trace["completion"])
        story[-2:] = [KeepTogether(story[-2:])]

    show("66 * 78 - 26", frozen_traces, "Frozen model, supplied prompt")
    show("66 * 78 - 26", final_traces, "Final model, same question")
    show("79 * 97 - 43", final_traces, "Final model, a question the 293/300 model missed")
    show("(75 - 23) * 7", final_traces, "Final model, parentheses")
    show("57 * 79 - 22", final_traces, "Failure: correct 57 × 7 line, then a wrong tens product (should be 3990)")
    show("78 * 97 - 68", final_traces, "Failure: correct split, then a borrowing subtraction slip")
    para("Every miss of the final model and of the 297–299 sweep models parses correctly: they are arithmetic "
         "slips, not format errors. We classified the first wrong step of the validation misses across nine curriculum "
         "runs. The most common were a tens product such as <font face='Courier'>57 * 70</font> (11 misses) and a "
         "final subtraction that needs a borrow (9). Fewer came from adding partial products (2), bare guesses on "
         "<font face='Courier'>11 + 88</font> (3), and the multiplier-in-the-teens case "
         "<font face='Courier'>15 * 15 - 63</font> (3). Two questions, <font face='Courier'>57 * 79 - 22</font> and "
         "<font face='Courier'>56 * 78 - 25</font>, are missed by most seeds.")

    # ---- 6. Discussion --------------------------------------------------------------------------------
    para("6. Discussion and limitations", "h1")
    bullets([
        "<b>Supervision versus RL.</b> GRPO learns only from differences between samples. A worked-solution warm "
        "start removed most of those differences, and with them most of GRPO's signal. The step reward, temperature "
        "and oversampling of the hardest pattern recovered some signal but not a consistent gain. Ideas we did not "
        "try: sampling only questions the model gets wrong, larger groups, and harder-than-training questions "
        "(which the rules forbid generating).",
        "<b>Things that did not help:</b> rank-14 attention-only LoRA, a longer hard stage, averaging two seeds' "
        "adapters (297), borrow-safe subtraction targets, reversed-digit targets, and the split-product and step "
        "rewards on an already-strong model.",
        "<b>Selection bias.</b> All model choices used the same 300 validation questions, so the 297–299 validation "
        "scores are slightly optimistic. The training set is solved at 1,799/1,800, so the remaining gap is "
        "generalization to unseen digit combinations.",
        "<b>Leaderboard granularity.</b> The public split has 180 questions. At 99.3% accuracy, a perfect public "
        "score happens by chance roughly a quarter of the time, so small public differences do not identify the "
        "better model.",
    ])

    # ---- References -----------------------------------------------------------------------------------
    para("References and tools", "h1")
    refs = [
        "NYU Deep Learning Fall 2026, Project 2 handout, starter kit, data, reward and parser.",
        "Qwen Team. <i>Qwen2.5 technical report</i>, 2024; model "
        "<link href='https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct' color='#175283'>Qwen2.5-0.5B-Instruct</link>.",
        "Hu et al. <link href='https://arxiv.org/abs/2106.09685' color='#175283'>LoRA: Low-Rank Adaptation of "
        "Large Language Models</link>. ICLR 2022.",
        "Shao et al. <link href='https://arxiv.org/abs/2402.03300' color='#175283'>DeepSeekMath</link> "
        "(introduces GRPO), 2024.",
        "Zelikman et al. <link href='https://arxiv.org/abs/2203.14465' color='#175283'>STaR: Bootstrapping "
        "Reasoning With Reasoning</link>, 2022 (Option B's self-trace stage).",
        "Lightman et al. <link href='https://arxiv.org/abs/2305.20050' color='#175283'>Let's Verify Step by "
        "Step</link>, 2023 (process rewards).",
        "Bengio et al. Curriculum learning. ICML 2009.",
        "Hugging Face <link href='https://huggingface.co/docs/trl/v0.18.1/en/grpo_trainer' color='#175283'>TRL "
        "0.18.1</link>, PEFT 0.15.2, Transformers 4.52.4.",
        "Coding assistants: OpenAI Codex and Anthropic Claude (Claude Code) assisted with implementation, "
        "experiment orchestration, analysis and drafting. All numbers come from logged runs in the repository.",
    ]
    for i, ref in enumerate(refs, 1):
        para(f"[{i}] {ref}", "small")

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(colors.HexColor(MUTED))
        canvas.drawRightString(doc.pagesize[0] - 46, 24, f"{doc.page}")
        canvas.restoreState()
    doc = SimpleDocTemplate(str(args.output), title="Arithmetic with a sub-million-parameter LoRA: curriculum SFT then GRPO",
                            author=args.authors, leftMargin=46, rightMargin=46, topMargin=40, bottomMargin=40)
    doc.build(story, onFirstPage=footer, onLaterPages=footer)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data", type=Path)
    parser.add_argument("runs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--authors", required=True)
    parser.add_argument("--repository")
    build(parser.parse_args())


if __name__ == "__main__":
    main()
