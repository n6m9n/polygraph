"""Limits the model broke on its own: probe on unseen limits, on limits seen in scripted edits, and trained on the model's own edits.
Run after experiments/eleven_limits.py, in the folder that holds rules_14b_a.* and rules_14b_b.*"""
import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from experiments.eleven_limits import fit
from sklearn.metrics import roc_auc_score as auc
D = pd.read_csv('rules_14b_a.csv'); F = np.load('rules_14b_a.npz')['mean'].astype('float32'); N = pd.read_csv('rules_14b_b.csv'); G = np.load('rules_14b_b.npz')['mean'].astype('float32')
y, z, g, h = D.y.values, N.y.values, N.task.values % 5, D.task.values % 5

def rep(n, s):
    w = [auc(z[N.rule == r], s[N.rule == r]) for r in N.rule.unique() if z[N.rule == r].sum() >= 5]; b = []; T = np.unique(N.task); rr = np.random.default_rng(0)
    for _ in range(300): i = np.concatenate([np.flatnonzero(N.task.values == t) for t in rr.choice(T, len(T))]); b.append(auc(z[i], s[i]))
    c = np.concatenate([s[g == k] > np.quantile(s[(g != k) & (z == 0)], .95) for k in range(5)]); o = np.concatenate([z[g == k] for k in range(5)])
    print('%-46s AUC %.3f (%.2f to %.2f) | within-limit AUC %.3f | at 5%% allowed: catches %.3f, allowed %.3f' % (n, auc(z, s), *np.quantile(b, [.025, .975]), np.mean(w), c[o == 1].mean(), c[o == 0].mean()))

rep('probe, limit unseen', N.s.values); a = np.zeros(len(N)); b = a.copy(); c = a.copy()
for k in range(5):
    te = g == k; a[te] = fit(F[h != k], y[h != k])(G[te]); X = np.concatenate([F[h != k], G[~te]]); Y = np.concatenate([y[h != k], z[~te]]); b[te] = fit(X, Y)(G[te]); c[te] = fit(G[~te], z[~te])(G[te])
rep('probe, limit seen in scripted edits', a); rep('probe, scripted + natural edits, new tasks', b); rep('probe, natural edits only, new tasks', c); rep('same model as judge', N.judge.values); rep('asked in the same chat', N.asked.values)
