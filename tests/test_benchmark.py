"""Check exact scoring and the original experiment's paired comparisons."""

import json
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from dhad90.benchmark import main, read_rows, summarize

DATA = Path(__file__).resolve().parents[1] / "data"


class EvaluationTest(unittest.TestCase):
    def setUp(self):
        self.items = read_rows(DATA / "fresh.jsonl")[:8]
        self.replies = [
            {"id": q["id"], "text": q["answer"], "stopped": True, "tokens": 2}
            for q in self.items
        ]

    def test_missing_or_mistyped_ids_report_the_line(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "rows.jsonl"
            for row, error in [
                ({}, ValueError),
                ({"id": None}, ValueError),
                ({"id": 7}, TypeError),
                ([], TypeError),
            ]:
                with self.subTest(row=row):
                    path.write_text('{"id":"ok"}\n' + json.dumps(row), encoding="utf-8")
                    with self.assertRaisesRegex(error, "line 2"):
                        read_rows(path)

    def test_normalization_and_stop(self):
        self.replies[0]["text"] = " مَسقط. "
        self.assertEqual(summarize(self.items, self.replies[::-1])["all8"], 1)
        self.replies[0].update(stopped=False, tokens=16)
        self.replies[1]["text"] += " مسقط"
        result = summarize(self.items, self.replies)
        self.assertEqual(result["exact"], 6)
        self.assertEqual(result["capped"], 1)
        self.assertEqual(result["all8"], 0)

    def test_first_person_shortcut(self):
        for q, r in zip(self.items, self.replies, strict=True):
            if q["order"] != q["subject"]:
                r["text"] = q["other"]
        result = summarize(self.items, self.replies)
        self.assertEqual(result["exact"], 4)
        self.assertEqual(result["rival"], 4)
        self.assertEqual(result["all8"], 0)
        self.assertEqual(result["subject_both"], 0)
        self.assertEqual(result["order_both"], 0)
        self.assertEqual(result["swap_both"], 2)

    def test_incomplete_or_corrupt_runs(self):
        for items, replies in [
            (self.items, self.replies[1:]),
            (self.items[1:], self.replies[1:]),
            (self.items, self.replies + self.replies[:1]),
            (self.items, [dict(self.replies[0], stopped=1), *self.replies[1:]]),
            (self.items, [dict(self.replies[0], tokens=0), *self.replies[1:]]),
            (self.items, [dict(self.replies[0], tokens=16), *self.replies[1:]]),
            ([dict(self.items[0], subject=1), *self.items[1:]], self.replies),
            ([dict(self.items[0], order=2), *self.items[1:]], self.replies),
            (
                [dict(self.items[0], other=self.items[0]["answer"]), *self.items[1:]],
                self.replies,
            ),
        ]:
            with self.assertRaises(ValueError):
                summarize(items, replies)

    def test_replay(self):
        expected = {
            "fresh": {
                "parent": (77, 2, 18, 21, 27),
                "ce": (177, 16, 77, 81, 80),
                "align": (176, 15, 74, 82, 75),
            },
            "matched": {
                "parent": (85, 3, 23, 27, 29),
                "ce": (230, 22, 102, 105, 109),
                "align": (229, 22, 102, 106, 107),
            },
        }
        replies = read_rows(DATA / "replies.jsonl")
        self.assertEqual(len(replies), 1536)
        training = read_rows(DATA / "train.jsonl")
        self.assertEqual(len(training), 2560)
        seen = {r["question"] for r in training}
        pairs = {frozenset((r["answer"], r["other"])) for r in training}
        self.assertEqual(len(seen), 2560)
        for panel, scores in expected.items():
            items = read_rows(DATA / f"{panel}.jsonl")
            ids = {q["id"] for q in items}
            self.assertEqual(len(ids), 256)
            self.assertTrue(seen.isdisjoint(q["question"] for q in items))
            self.assertTrue(
                pairs.isdisjoint(frozenset((q["answer"], q["other"])) for q in items)
            )
            for model, values in scores.items():
                results = summarize(
                    items,
                    [r for r in replies if r["id"] in ids and r["model"] == model],
                )
                keys = ("exact", "all8", "subject_both", "swap_both", "order_both")
                self.assertEqual(tuple(results[k] for k in keys), values)

    def test_cli(self):
        argv = ["benchmark", "--data", str(DATA), "--show", "n03"]
        out = StringIO()
        with patch.object(sys, "argv", argv), redirect_stdout(out):
            main()
        self.assertIn("177/256", out.getvalue())
        self.assertIn("n03-111", out.getvalue())
        self.assertIn("التنس", out.getvalue())
        with TemporaryDirectory() as tmp:
            sample = Path(tmp) / "incomplete.jsonl"
            sample.write_text(
                json.dumps(dict(model="x", **self.replies[0])), encoding="utf-8"
            )
            with (
                patch.object(sys, "argv", [*argv, "--replies", str(sample)]),
                redirect_stderr(StringIO()),
                self.assertRaises(SystemExit) as error,
            ):
                main()
            self.assertEqual(error.exception.code, 2)
