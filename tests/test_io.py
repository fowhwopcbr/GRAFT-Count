"""Experiment records retain late diagnostic fields and reject invalid JSON."""

import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from graftcount.io import write_csv, write_json


class RecordChecks(unittest.TestCase):
    def test_later_calibration_fields_are_retained(self):
        rows = [
            {"epoch": 1, "reason.0": "accepted"},
            {"epoch": 2, "reason.0": "shrunk", "reason.1": "foreground_check"},
        ]
        with TemporaryDirectory() as directory:
            path = Path(directory) / "epochs.csv"
            write_csv(path, rows)
            with path.open(encoding="utf-8", newline="") as stream:
                loaded = list(csv.DictReader(stream))
            self.assertEqual(loaded[0]["reason.1"], "")
            self.assertEqual(loaded[1]["reason.1"], "foreground_check")

    def test_nonfinite_json_does_not_replace_the_previous_record(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "history.json"
            write_json(path, {"epoch": 1})
            with self.assertRaises(ValueError):
                write_json(path, {"epoch": 2, "mae": float("nan")})
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), {"epoch": 1})
