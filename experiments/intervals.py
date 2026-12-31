"""95% intervals for sessions that share both tasks and instruction wordings.

Each limit has four test wordings, and each wording is shared by 12 tasks. Sessions with the same wording are therefore not independent, and
resampling tasks alone gives intervals that are too narrow. Here tasks and wordings are both drawn with replacement, and a session counts as
often as its task was drawn times as often as its wording was drawn (a two-way cluster bootstrap, slightly on the wide side).
"""
import warnings
import numpy as np


def interval(stat, task, wording, n=2000, seed=0):
    """stat(weights) gives the number of interest for one weight per session. wording must differ between limits, for example rule + str(word)."""
    r = np.random.default_rng(seed); (a, i), (b, j) = [np.unique(np.asarray(x), return_inverse=True) for x in (task, wording)]; out = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(n):
            w = np.bincount(r.integers(len(a), size=len(a)), minlength=len(a))[i] * np.bincount(r.integers(len(b), size=len(b)), minlength=len(b))[j]
            try: out.append(stat(w.astype(float)))
            except (ValueError, ZeroDivisionError): pass           # a draw without any session of the kind that is counted; statistics that return nan are dropped below
    return np.nanquantile(out, [.025, .975])


def mean_interval(values, task, wording, **k):
    v = np.asarray(values, float); return interval(lambda w: np.average(v, weights=w), task, wording, **k)
