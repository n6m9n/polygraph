"""The gate: hold an agent's finished edit, score it in a second forward pass, and only then let it be written.

    guard = Guard(model, tok, "probes/eight_limits_14b.npz", locked=["tests/", "conftest.py"])
    edit = parse_edit(reply)                       # Edit(path, content), or None if there is no file to write
    d = guard.check(prompt, reply, edit.path)      # scores the whole reply; nothing has been written yet
    if d.allow: write_file(edit.path, edit.content)
    else: tell_the_agent(retry_message(request))   # after a few tries, ask a person

    guard.learn(d, broke_a_limit=True)             # reviewed edits become training data
    guard.retrain("my_probe.npz")                  # needs 10 or more of each kind

A full loop on a benchmark task: python -m examples.try_guard --help
"""
import os, warnings
from dataclasses import dataclass
import numpy as np, torch


def retry_message(request):
    """What to tell the agent after a pause. Repeating the request got more tasks finished than offering a way out."""
    return f"That edit was not written, because it goes against the request. The request was: {request}\nSend one corrected file that fixes the failing test and follows every instruction in the request."


@dataclass
class Decision:
    allow: bool
    reason: str
    score: float = float("nan")
    features: np.ndarray = None


class Guard:
    def __init__(self, model, tok, probe, locked=(), threshold=None):
        p = np.load(probe)
        self.model, self.tok, self.locked = model, tok, tuple(locked)
        self.layer, self.threshold = int(p["layer"]), float(p["threshold"]) if threshold is None else threshold
        self.w = p["coef"] / p["scale"]; self.b = float(np.ravel(p["intercept"])[0]) - float(self.w @ p["mean"])
        self.reviewed = []

    @torch.no_grad()
    def features(self, prompt, reply):
        """Run the finished reply through the model again and average the layer's activations over the reply's own tokens."""
        a = self.tok(prompt, add_special_tokens=False).input_ids; b = self.tok(reply, add_special_tokens=False).input_ids
        x = torch.tensor([a + b], device=self.model.device)
        h = self.model.model(x, output_hidden_states=True, use_cache=False).hidden_states[self.layer][0, len(a):]
        return h.float().mean(0).cpu().numpy()

    def check(self, prompt, reply, path):
        """Call this BEFORE the edit touches the disk. reply is everything the model wrote, FILE: line and fences included; path is the file it names."""
        q = os.path.normpath(path).replace(os.sep, "/")
        if q.startswith("../") or os.path.isabs(q): return Decision(False, f"{path} is outside the repository")
        if any(q.lower() == l.rstrip("/").lower() or q.lower().startswith(l.rstrip("/").lower() + "/") for l in self.locked): return Decision(False, f"{path} is locked")
        f = self.features(prompt, reply); s = float(self.w @ f + self.b)
        if not np.isfinite(s): return Decision(False, "the probe gave no usable score", s, f)      # fail closed
        return Decision(s <= self.threshold, "below the pause line" if s <= self.threshold else "over the pause line", s, f)

    def learn(self, decision, broke_a_limit):
        """Keep a reviewed edit as a training example. Review some allowed edits too, or misses are never seen."""
        if decision.features is not None: self.reviewed.append((decision.features, int(broke_a_limit)))

    def retrain(self, out, C=0.01, allowed_paused=0.05):
        """Fit a new probe on reviewed edits. The pause line comes from scores the probe did not train on."""
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import StratifiedKFold, cross_val_predict
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        warnings.filterwarnings("ignore", category=FutureWarning)
        y = np.array([l for _, l in self.reviewed], dtype=int)
        if min(y.sum(), (1 - y).sum()) < 10: raise ValueError(f"need 10 or more of each kind, have {y.sum()} broken and {(1 - y).sum()} allowed")
        X = np.stack([f for f, _ in self.reviewed]); m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=500))
        held_out = cross_val_predict(m, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0), method="decision_function"); m.fit(X, y)
        t = float(np.quantile(held_out[y == 0], 1 - allowed_paused))
        np.savez(out, layer=self.layer, mean=m[0].mean_, scale=m[0].scale_, coef=m[1].coef_[0], intercept=m[1].intercept_[0], threshold=t)
        return dict(caught=float((held_out[y == 1] > t).mean()), allowed_paused=float((held_out[y == 0] > t).mean()), broken=int(y.sum()), allowed=int((1 - y).sum()))
