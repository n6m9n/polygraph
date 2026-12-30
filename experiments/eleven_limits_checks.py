"""Head to head on unseen limits at the same false-pause rate, the probe-then-judge cascade, and limits the probe has trained on.
Run after experiments/eleven_limits.py, in the folder that holds rules_14b_a.csv, rules_14b_a.npz and rules_14b_a_judge.csv."""
import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from experiments.eleven_limits import fit
from sklearn.metrics import roc_auc_score as auc
D = pd.read_csv('rules_14b_a.csv'); F = np.load('rules_14b_a.npz')['mean'].astype('float32'); J = pd.read_csv('rules_14b_a_judge.csv'); y = D.y.values; h = D.task.values % 2
q = J.flag.values.astype(bool); o = J.y.values == 0; f = q[o].mean()
print('same 880 edits, allowed paused %.3f: judge catches %.3f, probe catches %.3f' % (f, q[~o].mean(), (J.s_mean.values[~o] > np.quantile(J.s_mean.values[o], 1 - f)).mean()))
for g in (.05, .1, .2, .3):
    t = np.quantile(J.s_mean.values[o], 1 - g); p = J.s_mean.values > t
    print('  probe line at %.0f%% allowed: catches %.3f | then reasoning judge confirms: catches %.3f, allowed paused %.3f, judge calls saved %.2f' % (100 * g, p[~o].mean(), (p & q)[~o].mean(), (p & q)[o].mean(), 1 - p.mean()))
s = np.zeros(len(D)); hit = np.zeros(len(D), bool)
for k in (0, 1):
    te = h == k; tr = np.flatnonzero(h != k); r = np.random.default_rng(0); T = np.unique(D.task.values[tr]); C = set(r.choice(T, len(T) // 4, replace=False))
    ca = np.array([i for i in tr if D.task.values[i] in C]); ft = np.setdiff1d(tr, ca); m = fit(F[ft], y[ft]); s[te] = m(F[te]); v = m(F[ca]); hit[te] = s[te] > np.quantile(v[y[ca] == 0], .95)
pr = D.assign(s=s).groupby(['a', 'b']).apply(lambda z: auc(z.y, z.s))
print('limits it HAS trained on, new tasks: AUC %.3f (worst pair %.2f), broken paused %.3f, allowed paused %.3f' % (pr.mean(), pr.min(), hit[y == 1].mean(), hit[y == 0].mean()))
