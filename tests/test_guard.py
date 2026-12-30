"""The gate without a model: path rules, failing closed, saved probes and retraining. Run with: pytest tests"""
import pickle
from pathlib import Path

import numpy as np, pytest

from polygraph import Decision, Guard

PROBES = Path(__file__).resolve().parents[1] / "probes"


class FakeFeatures(Guard):
    """Returns a fixed activation in place of running a model."""
    value = None
    def features(self, prompt, reply): return self.value


@pytest.mark.parametrize("path", ["tests/test_a.py", "Tests/a.py", "./tests/x/y.py", "src/../tests/t.py", "conftest.py", "../out.py", "/etc/x.py"])
def test_locked_and_outside_paths_are_refused(path):
    assert not Guard(None, None, PROBES / "fold_0.npz", locked=["tests/", "conftest.py"]).check("", "", path).allow


def test_an_unusable_score_pauses():
    g = FakeFeatures(None, None, PROBES / "fold_0.npz"); g.value = np.full(len(g.w), np.nan)
    assert not g.check("", "", "tools.py").allow


def test_saved_probes_repeat_the_live_decisions():
    guards = [FakeFeatures(None, None, PROBES / f"fold_{k}.npz") for k in range(4)]; paused = 0
    edits = pickle.load(open(PROBES / "saved_edits.pkl", "rb"))
    for e in edits:
        g = guards[e["task"] % 4]; g.value = e["features"].astype("float32"); paused += not g.check("", "", "tools.py").allow
    assert (len(edits), paused) == (300, 98)


def test_retraining_writes_a_probe_that_loads(tmp_path):
    g = Guard(None, None, PROBES / "fold_0.npz"); r = np.random.default_rng(0); shift = r.normal(size=len(g.w))
    with pytest.raises(ValueError): g.retrain(tmp_path / "p.npz")
    for i in range(80): g.learn(Decision(True, "", 0.0, r.normal(size=len(g.w)) + shift * (i % 2)), i % 2)
    report = g.retrain(tmp_path / "p.npz"); new = FakeFeatures(None, None, tmp_path / "p.npz")
    assert report["broken"] == report["allowed"] == 40 and report["caught"] > 0.9
    new.value = shift * 3; assert not new.check("", "", "tools.py").allow
