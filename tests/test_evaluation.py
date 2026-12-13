import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "project2_starterkit"))
from coverage import is_focus, training_examples
from predict import prompt
from release import verify
from reward import split_product_reward
from select_adapter import candidates
from validate import read_traces, score
from worked_targets import build


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.dest = Path(self.temp.name)

    def traces(self, rows, name="model"):
        path = self.dest / f"{name}.jsonl"
        with path.open("w") as stream:
            for key, completion, prediction, stopped in rows:
                stream.write(json.dumps(dict(id=key, completion=completion, prediction=prediction, stopped=stopped)) + "\n")
        return path

    def test_validation_reports_paired_fixes_losses_and_truncation(self):
        data = self.dest / "validation.csv"
        data.write_text("id,expression,difficulty,answer\na,2 + 3,easy,5\nb,2 * 4,medium,8\n")
        before = read_traces(self.traces([("b","FINAL: 8",8,"eos"), ("a","FINAL: 4",4,"eos")], "before"))
        now = read_traces(self.traces([("a","FINAL: 5",5,"eos"), ("b","unfinished",-999999,"length")]))
        report = score(data, now, before)
        self.assertEqual((report["fixed"], report["lost"]), (["a"], ["b"]))
        self.assertEqual(report["groups"]["all"], dict(total=2, correct=1, invalid=1, length_limited=1))
        self.assertEqual(report["groups"]["N * N"]["total"], 1)
        self.assertEqual(report["errors"][0]["kind"], "invalid format")
        with self.assertRaises(ValueError):
            score(data, {"a":now["a"]})

    def test_parser_and_id_integrity(self):
        row = ("a", "FINAL: 2", 2, "eos")
        with self.assertRaises(ValueError):
            read_traces(self.traces([row, row]))
        with self.assertRaises(ValueError):
            read_traces(self.traces([("a","FINAL: 2",3,"eos")]))

    def test_release_rejects_reordering(self):
        ids = [f"fixture_{i}" for i in range(600)]
        submission = self.dest / "submission.csv"
        template = self.dest / "sample_submission.csv"
        def write(path, sequence):
            with path.open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["id", "answer"])
                writer.writerows((key, 1) for key in sequence)
        write(template, ids)
        write(submission, ids)
        self.traces([(key,"FINAL: 1",1,"eos") for key in ids], "submission")
        verify(self.dest, submission)
        write(submission, reversed(ids))
        with self.assertRaises(ValueError):
            verify(self.dest, submission)

    def test_worked_targets_match_labels(self):
        rows = [dict(id="a", expression="76 * 92 - 36", answer="6956"),
                dict(id="b", expression="33 * 50 - 83", answer="1567"),
                dict(id="c", expression="54 + 5 * 9", answer="99"),
                dict(id="d", expression="(43 - 17) * 6", answer="156"),
                dict(id="e", expression="47 * 4", answer="188")]
        targets = {t["id"]: t["completion"] for t in build(rows, ("N * N - N", "N + N * N", "(N - N) * N"))}
        self.assertEqual(targets["a"], "76 * 92 = 76 * 90 + 76 * 2 = 6840 + 152 = 6992\n6992 - 36 = 6956\nFINAL: 6956")
        self.assertEqual(targets["b"], "33 * 50 = 33 * 50 + 33 * 0 = 1650 + 0 = 1650\n1650 - 83 = 1567\nFINAL: 1567")
        self.assertEqual(targets["c"], "5 * 9 = 45\n54 + 45 = 99\nFINAL: 99")
        self.assertEqual(targets["d"], "43 - 17 = 26\n26 * 6 = 156\nFINAL: 156")
        self.assertEqual(targets["e"], "FINAL: 188")
        with self.assertRaises(ValueError):
            build([dict(id="x", expression="2 + 3 * 4", answer="20")], ("N + N * N",))

    def test_tens_targets(self):
        rows = [dict(id="a", expression="57 * 79 - 22", answer="4481"),
                dict(id="b", expression="33 * 50 - 83", answer="1567"),
                dict(id="c", expression="79 * 9", answer="711"),
                dict(id="d", expression="54 + 5 * 9", answer="99")]
        everything = ("N * N - N", "N * N", "N + N * N", "(N - N) * N")
        tens = {t["id"]: t["completion"] for t in build(rows, everything, style="tens")}
        combined = {t["id"]: t["completion"] for t in build(rows, everything, style="combined")}
        self.assertEqual(tens["a"], "57 * 7 = 50 * 7 + 7 * 7 = 350 + 49 = 399\n"
                                    "57 * 79 = 57 * 70 + 57 * 9 = 3990 + 513 = 4503\n4503 - 22 = 4481\nFINAL: 4481")
        self.assertEqual(tens["a"].split("\n", 1)[1], combined["a"])
        for key in "bcd":  # round multipliers and the other patterns keep the combined format
            self.assertEqual(tens[key], combined[key])
        train = ROOT / "project2_data" / "train.csv"
        if not train.exists():
            self.skipTest("course data not in project2_data/ (see README)")
        with train.open(newline="") as source:
            self.assertEqual(len(build(list(csv.DictReader(source)), everything, style="tens")), 1800)

    def test_tens10_targets(self):
        rows = [dict(id="a", expression="57 * 79 - 22", answer="4481"),
                dict(id="b", expression="15 * 15 - 63", answer="162"),
                dict(id="c", expression="33 * 50 - 83", answer="1567")]
        everything = ("N * N - N", "N * N", "N + N * N", "(N - N) * N")
        tens10 = {t["id"]: t["completion"] for t in build(rows, everything, style="tens10")}
        combined = {t["id"]: t["completion"] for t in build(rows, everything, style="combined")}
        self.assertEqual(tens10["a"], "57 * 7 = 50 * 7 + 7 * 7 = 350 + 49 = 399\n57 * 70 = 399 * 10 = 3990\n"
                                      "57 * 79 = 3990 + 57 * 9 = 3990 + 513 = 4503\n4503 - 22 = 4481\nFINAL: 4481")
        self.assertEqual(tens10["b"], combined["b"])  # multipliers in the teens keep the split format
        self.assertEqual(tens10["c"], combined["c"])  # round multipliers too

    def test_reverse_targets(self):
        from worked_targets import check_reversed
        rows = [dict(id="a", expression="57 * 79 - 22", answer="4481"),
                dict(id="b", expression="33 * 50 - 83", answer="1567"),
                dict(id="c", expression="79 * 9", answer="711"),
                dict(id="d", expression="54 + 5 * 9", answer="99")]
        everything = ("N * N - N", "N * N", "N + N * N", "(N - N) * N")
        reverse = {t["id"]: t["completion"] for t in build(rows, everything, style="reverse")}
        combined = {t["id"]: t["completion"] for t in build(rows, everything, style="combined")}
        self.assertEqual(reverse["a"], "57 * 7 = rev 993\n57 * 9 = rev 315\n57 * 79 = rev 0993 + rev 315 = rev 3054\n"
                                       "rev 3054 - rev 22 = rev 1844\nFINAL: 4481")
        self.assertEqual(reverse["b"], "33 * 5 = rev 561\n33 * 50 = rev 0561\nrev 0561 - rev 38 = rev 7651\nFINAL: 1567")
        self.assertEqual(reverse["c"], combined["c"])  # other patterns keep the combined targets
        self.assertEqual(reverse["d"], combined["d"])
        with self.assertRaises(ValueError):
            check_reversed("57 * 7 = rev 994\nFINAL: 1")

    def test_clean_targets(self):
        rows = [dict(id="a", expression="76 * 92 - 36", answer="6956"),
                dict(id="b", expression="43 * 73 - 39", answer="3100"),
                dict(id="c", expression="33 * 50 - 83", answer="1567"),
                dict(id="d", expression="12 * 10 - 5", answer="115"),
                dict(id="e", expression="79 * 9", answer="711")]
        everything = ("N * N - N", "N * N", "N + N * N", "(N - N) * N")
        clean = {t["id"]: t["completion"] for t in build(rows, everything, style="clean")}
        combined = {t["id"]: t["completion"] for t in build(rows, everything, style="combined")}
        self.assertEqual(clean["a"], "76 * 92 = 76 * 90 + 76 * 2 = 6840 + 152 = 6992\n"
                                     "6992 - 36 = 6992 - 40 + 4 = 6952 + 4 = 6956\nFINAL: 6956")
        self.assertEqual(clean["b"], combined["b"])  # no borrow: unchanged
        self.assertEqual(clean["c"], "33 * 50 = 33 * 5 * 10 = 165 * 10 = 1650\n"
                                     "1650 - 83 = 1650 - 90 + 7 = 1560 + 7 = 1567\nFINAL: 1567")
        self.assertEqual(clean["d"], "12 * 10 = 120\n120 - 5 = 120 - 10 + 5 = 110 + 5 = 115\nFINAL: 115")
        self.assertEqual(clean["e"], combined["e"])

    def test_stepwise_targets_and_prompt_demo(self):
        from predict import STEPWISE_DEMO
        from worked_targets import stepwise
        self.assertEqual(stepwise("76 * 92 - 36"), STEPWISE_DEMO)
        self.assertEqual(stepwise("59 * 80 - 82"),
                         "59 * 80 = 59 * 8 * 10 = 472 * 10 = 4720\n4720 - 82 = 4720 - 80 - 2 = 4640 - 2 = 4638\nFINAL: 4638")
        self.assertEqual(stepwise("79 * 9"), "79 * 9 = 70 * 9 + 9 * 9 = 630 + 81 = 711\nFINAL: 711")
        rows = [dict(id=str(i), expression=e, answer=str(eval(e))) for i, e in
                enumerate(["63 * 73 - 16", "30 * 41 - 7", "50 * 2", "54 + 5 * 9", "85 + 94"])]
        built = build(rows, ("N * N - N", "N * N", "N + N * N"), "stepwise")
        self.assertEqual(built[4]["completion"], "FINAL: 179")
        self.assertIn("4410 + 189 = 4410 + 100 + 89 = 4510 + 89 = 4599", built[0]["completion"])
        msgs = prompt("63 * 73 - 16", "worked_example_stepwise")
        self.assertEqual(msgs[1]["content"], STEPWISE_DEMO)

    def test_round_multiplier_split_reward(self):
        scores = split_product_reward(
            ["59 * 80 = 4720\n4720 - 82 = 4638\nFINAL: 4638",
             "59 * 80 = 4720\n4720 - 82 = 4648\nFINAL: 4648",
             "59 * 80 = 4520\n4520 - 82 = 4438\nFINAL: 4438",
             "59 * 80 = 59 * (80 / 1) = 59 * 80 / 1"],
            [4638] * 4,
            expression=["59 * 80 - 82"] * 4,
        )
        self.assertGreater(scores[0], 1.0)
        self.assertGreater(1.0, scores[1])
        self.assertGreater(scores[1], scores[2])
        self.assertGreater(scores[2], scores[3])
        self.assertEqual(scores[3], 0.0)

    def test_focus_rows_and_training_mix(self):
        self.assertTrue(is_focus("79 * 9"))
        self.assertTrue(is_focus("78 * 97 - 68"))
        self.assertTrue(is_focus("59 * 80 - 82"))
        self.assertFalse(is_focus("63 * 73 - 16"))
        self.assertFalse(is_focus("12 + 34"))
        rows = [{"expression": e} for e in
                ("78 * 97 - 68", "63 * 73 - 16", "79 * 9", "12 + 34", "13 + 35", "14 + 36")]
        expressions = lambda mix: [r["expression"] for r in mix]
        default = training_examples(rows, lambda r: r, multiply_subtract_weight=6, retention_stride=3)
        self.assertEqual(expressions(default),
                         ["78 * 97 - 68"] * 6 + ["63 * 73 - 16"] * 6 + ["79 * 9"] + ["14 + 36"])
        focused = training_examples(rows, lambda r: r, 6, 3, focus_factor=2)
        self.assertEqual(expressions(focused),
                         ["78 * 97 - 68"] * 12 + ["63 * 73 - 16"] * 6 + ["79 * 9"] * 2 + ["12 + 34"])

    def test_candidate_names_with_multiword_prompts(self):
        for adapter in ("baseline/adapter", "grpo_warm/checkpoint-100", "coverage/checkpoint-50"):
            (self.dest / adapter).mkdir(parents=True)
            (self.dest / adapter / "adapter_model.safetensors").write_bytes(b"")
        for name in ("baseline_starter_128", "grpo_warm_100_worked_example_split_product_128",
                     "coverage_50_starter_64", "sft_worked_example_split_product"):
            (self.dest / f"{name}.metrics.json").write_text("{}")
        found = {name: (adapter.relative_to(self.dest).as_posix(), prompt, tokens, steps)
                 for name, _, adapter, prompt, tokens, steps in candidates(self.dest)}
        self.assertEqual(found, {
            "baseline_starter_128": ("baseline/adapter", "starter", 128, 150),
            "grpo_warm_100_worked_example_split_product_128":
                ("grpo_warm/checkpoint-100", "worked_example_split_product", 128, 100),
            "coverage_50_starter_64": ("coverage/checkpoint-50", "starter", 64, 50),
        })

    def test_tens_split_prompt_and_reward_ranking(self):
        msgs = prompt("66 * 78 - 26", "worked_example_tens_split")
        self.assertEqual(len(msgs), 5)
        self.assertIn("76 * 9 = 684\n76 * 90 = 6840", msgs[1]["content"])
        exact_split = "66 * 7 = 462\n66 * 70 = 4620\n66 * 8 = 528\n4620 + 528 = 5148\n5148 - 26 = 5122\nFINAL: 5122"
        exact_direct = "66 * 78 = 5148\n5148 - 26 = 5122\nFINAL: 5122"
        partial_split = "66 * 7 = 462\n66 * 70 = 4620\n66 * 8 = 528\n4620 + 528 = 5148\n5148 - 26 = 5120\nFINAL: 5120"
        wrong_direct = "66 * 78 = 5308\n5308 - 26 = 5282\nFINAL: 5282"
        invalid = "66 * 7 = 462"
        scores = split_product_reward(
            [exact_split, exact_direct, partial_split, wrong_direct, invalid],
            [5122] * 5,
            expression=["66 * 78 - 26"] * 5,
        )
        self.assertGreater(scores[0], scores[1])
        self.assertEqual(scores[1], 1.0)
        self.assertGreater(scores[1], scores[2])
        self.assertGreater(scores[2], scores[3])
        self.assertGreater(scores[3], scores[4])
        self.assertEqual(scores[4], 0.0)


if __name__ == "__main__":
    unittest.main()
