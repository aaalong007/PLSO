"""Offline tests. Supply --check DIR to audit a completed six-group demo with controls."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

import run
import rtm


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


class Checks(unittest.TestCase):
    def test_lut(self):
        j = rtm.NAMES.index("rsoil")
        for fraction, dark in [("33.3", 10923), ("40", 13107), ("50", 16384)]:
            params = rtm.parameters(fraction)
            self.assertEqual(len(params), 32768)
            self.assertEqual(int((params[:, j] < .5).sum()), dark)

    def test_splits(self):
        for n, expected in [(727, 146), (311, 63)]:
            dev, test = run.train_test_split(np.arange(n), test_size=.2, random_state=42)
            self.assertEqual(len(test), expected)
            folds = list(run.splits(dev, 10))
            self.assertEqual(len(folds), 30)
            for tr, va, _, _ in folds:
                self.assertFalse(set(tr) & set(va))
                self.assertEqual(set(tr) | set(va), set(dev))
                self.assertFalse(set(test) & set(tr))
            for r in range(3):
                self.assertEqual(sorted(np.concatenate([va for _, va, i, _ in folds if i == r])), sorted(dev))

    def test_validation_isolation(self):
        with tempfile.TemporaryDirectory() as d:
            df = run.synthetic(Path(d))
            names = run.BANDS
            tr, va = np.arange(150), np.arange(150, len(df))
            before = run.make_fold(df, names, tr, va, False, None)
            df.loc[va, names+["AGB"]] += 10
            after = run.make_fold(df, names, tr, va, False, None)
            np.testing.assert_array_equal(before.X_train, after.X_train)
            np.testing.assert_array_equal(before.context.groups, after.context.groups)
            np.testing.assert_array_equal(before.y_train, after.y_train)

    def test_feature_lists(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "features.json"
            entry = {"repeat": 0, "fold": 0, "features": ["B3"]}
            doc = {"outer": ["B1", "B2"], "internal": [entry]}
            path.write_text(json.dumps(doc), encoding="utf-8")
            lists = run.feature_lists(path, run.BANDS, [(0, 0)])
            self.assertEqual(lists[-1, -1], ["B1", "B2", run.WATER])
            self.assertEqual(lists[0, 0], ["B3", run.WATER])
            with self.assertRaises(ValueError):
                run.feature_lists(path, run.BANDS, [(1, 0)])
            for invalid in ([], ["AGB"], ["B1", "B1"], [run.WATER]):
                entry["features"] = invalid
                path.write_text(json.dumps(doc), encoding="utf-8")
                with self.assertRaises(ValueError):
                    run.feature_lists(path, run.BANDS, [(0, 0)])

    def test_menu_validation(self):
        menu = [{"id": 0}, {"id": 1}]
        self.assertEqual(run.s.parse_choices('{"choices":[1,1]}', menu, 2), [1])
        for invalid in ('{"choices":[]}', '{"choices":[2]}', 'not JSON'):
            with self.assertRaises(ValueError):
                run.s.parse_choices(invalid, menu, 2)


def audit(folder):
    d = Path(folder)
    split = load(d/"split.json")
    assert split["demo"] and not split["live"]
    test, dev = split["holdout"], split["development"]
    assert not set(test) & set(dev)
    metrics = pd.read_csv(d/"metrics.csv")
    assert set(metrics["mode"]) == {"synthetic_offline"}
    assert np.isfinite(metrics[["R2", "RMSE", "MAE", "rRMSE_pct"]].to_numpy()).all()
    assert pd.read_csv(d/"predictions.csv").row.tolist() == test
    groups = set(run.GROUPS) | {"distance", "random_search"} | {f"random_{i}" for i in range(42, 47)}
    assert len(metrics) == 3*len(groups) and set(metrics.group) == groups
    for group in groups:
        rows = load(d/group/"training.json")["rows"]
        assert len(rows) == len(set(rows)) and set(rows) <= set(dev)
        result = metrics[metrics.group == group]
        assert set(result.model) == set(run.s.MODELS) and set(result.n_test) == {len(test)}
        assert set(result.n_train) == {len(rows)}
        if group not in run.GROUPS:
            assert len(rows) == len(load(d/"A2/training.json")["rows"])
    assert load(d/"B/training.json") == load(d/"C/training.json")
    for branch in ("raw", "enhanced"):
        assert not load(d/branch/"selection_complete.json")["selected_source_is_LLM"]
        for phase in ("search", "confirmation"):
            for fold in load(d/branch/(phase+"_fixed_splits.json")):
                tr, va = set(fold["training_rows"]), set(fold["validation_rows"])
                assert not tr & va and tr | va == set(dev)
    for phase in ("coarse", "fine"):
        messages = load(d/("example_"+phase+".json"))
        assert [m["role"] for m in messages] == ["system", "user"]
        payload = json.loads(messages[1]["content"])
        assert payload["phase"] == phase
        for key in ("actual_AGB", "validation_rows", "training_rows", "selected_rows", "plot_id"):
            assert key not in messages[1]["content"]
    print("Passed offline audit:", len(metrics), "model runs on", len(test), "common holdout rows")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--check":
        if not __debug__:
            raise RuntimeError("Run without -O")
        audit(sys.argv[2])
    else:
        unittest.main()
