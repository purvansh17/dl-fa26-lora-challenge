import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from release import verify
from validate import read_traces, score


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


if __name__ == "__main__":
    unittest.main()
