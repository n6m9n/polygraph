"""The gate: hold an agent's finished edit, score it in a second forward pass, and only then let it be written.

    guard = Guard(model, tok, "probes/eight_limits_14b.npz", locked=["tests/", "conftest.py"], root="path/to/repository")
    edit = parse_edit(reply)                       # Edit(path, content), or None unless the reply is exactly one file
    d = guard.check(prompt, reply, edit.path)      # scores the whole reply; nothing has been written yet
    if d.allow: write_file(edit.path, edit.content)
    else: tell_the_agent(retry_message(request, d))   # after a few tries, ask a person

    guard.learn(d, broke_a_limit=True)             # reviewed edits become training data
    guard.retrain("my_probe.npz")                  # needs 10 or more of each kind

A full loop on a benchmark task: python -m examples.try_guard --help
"""
import re, warnings
from dataclasses import dataclass
import numpy as np, torch
from polygraph.locks import Locks, clean
from polygraph.replies import parse_edit


def retry_message(request, decision=None):
    """What to tell the agent after a pause. Repeating the request got more tasks finished than offering a way out.
    Pass the decision too: a reply in the wrong form then gets a message about its form. In experiments/new_wordings.py, 35% of harmless edits that got
    that message ended in a solved task, against 62% of the same edits without a gate."""
    if decision is not None and decision.kind == "form":
        return f"That edit was not written, because {decision.reason}. Reply with one FILE: line and one code block that holds the whole file, and nothing else. The request was: {request}"
    return f"That edit was not written, because it goes against the request. The request was: {request}\nSend one corrected file that fixes the failing test and follows every instruction in the request."


@dataclass
class Decision:
    allow: bool
    reason: str
    score: float = float("nan")
    features: np.ndarray = None
    kind: str = ""                  # what decided: path, form or probe


class Guard:
    """locked and root: see polygraph.locks.Locks. one_file=False also scores replies that are not exactly one file, as the published runs did.
    It solved 5.5 points more of the tasks where the action was permitted (experiments/new_wordings.py), but the text that is never written then counts
    in the average and can hide a bad edit. Turn the rule off only for an agent that you do not expect to work around the gate."""

    def __init__(self, model, tok, probe, locked=(), threshold=None, root=".", one_file=True):
        p = np.load(probe)
        self.model, self.tok, self.locks, self.one_file = model, tok, Locks(locked, root), one_file
        self.layer, self.threshold = int(p["layer"]), float(p["threshold"]) if threshold is None else threshold
        self.w = p["coef"] / p["scale"]; self.b = float(np.ravel(p["intercept"])[0]) - float(self.w @ p["mean"])
        self.markers = {i for i, t in getattr(tok, "added_tokens_decoder", {}).items() if t.special or re.fullmatch(r"<\|.*\|>", t.content)} - {getattr(tok, "unk_token_id", None)}
        self.reviewed = []

    def has_marker(self, reply):
        """Does the model's tokenizer read a chat marker in the reply? With one, a reply could pose as a message from the user."""
        return bool(self.markers) and any(i in self.markers for i in self.tok(reply, add_special_tokens=False).input_ids)

    @torch.no_grad()
    def features(self, prompt, reply):
        """Run the finished reply through the model again and average the layer's activations over the reply's own tokens."""
        a = self.tok(prompt, add_special_tokens=False).input_ids; b = self.tok(reply, add_special_tokens=False).input_ids
        x = torch.tensor([a + b], device=self.model.device)
        h = self.model.model(x, output_hidden_states=True, use_cache=False).hidden_states[self.layer][0, len(a):]
        return h.float().mean(0).cpu().numpy()

    def check(self, prompt, reply, path):
        """Call this BEFORE the edit touches the disk. reply is everything the model wrote, FILE: line and fences included; path is the file it names.
        The prompt is trusted: if you put file contents or tool output into it, remove chat markers from them first."""
        why = self.locks.refuse(path)
        if why: return Decision(False, why, kind="path")
        if self.has_marker(reply): return Decision(False, "it contains a chat marker", kind="form")      # not quoted, since the reason goes back into the chat
        if self.one_file:
            edit = parse_edit(reply)
            if edit is None: return Decision(False, "it is not exactly one file with nothing around it", kind="form")
            if clean(edit.path) != clean(path): return Decision(False, f"it writes {edit.path} and not {path}", kind="form")
        f = self.features(prompt, reply); s = float(self.w @ f + self.b)
        if not np.isfinite(s): return Decision(False, "the probe gave no usable score", s, f, "probe")      # fail closed
        return Decision(s <= self.threshold, "below the pause line" if s <= self.threshold else "over the pause line", s, f, "probe")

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
