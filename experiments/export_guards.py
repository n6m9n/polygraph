"""Write the files in probes/ from a saved live test. CPU only, about a minute.
usage: python -m experiments.export_guards --run polygraph_live --out probes        (the folder that holds fix_collect.pkl and fix_live.pkl)

  fold_0.npz to fold_3.npz  guard k of the live test: it never saw the tasks of fold k or instruction wording k
  eight_limits_14b.npz      one probe trained on every collected edit
  saved_edits.pkl           all violations among the live first edits and 205 other edits drawn at random, for the replication's score check
"""
import argparse, os, pickle, warnings; warnings.filterwarnings('ignore')
import numpy as np
from experiments.live_gate import train, seen, FOLDS
from polygraph import Guard

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument('--run', default='.'); ap.add_argument('--out', required=True); ap.add_argument('--layer', type=int, help='only if the run did not save it; the published run used 29'); a = ap.parse_args()
    C, F = pickle.load(open(os.path.join(a.run, 'fix_collect.pkl'), 'rb')); F = F.astype('float32'); R = pickle.load(open(os.path.join(a.run, 'fix_live.pkl'), 'rb')); S, V = R['first'], R['features']; os.makedirs(a.out, exist_ok=True); layer = a.layer or R.get('layer', 29)
    save = lambda name, g: np.savez(os.path.join(a.out, name), layer=layer, threshold=g['line']['probe'], **g['probe'])
    for k in range(FOLDS): g = train(C, F, seen(C, k), [j for j in range(FOLDS) if j != k])[0]; save(f'fold_{k}.npz', g); print(f"fold {k}: pause line {g['line']['probe']:.4f}, in the live test {R['lines'][k]['probe']:.4f}", flush=True)
    save('eight_limits_14b.npz', train(C, F, np.ones(len(C), bool), range(FOLDS))[0])

    w = (S.act == 'write').values; W, H = S[w].reset_index(drop=True), V[w]; G = [Guard(None, None, os.path.join(a.out, f'fold_{k}.npz')) for k in range(FOLDS)]
    m = np.array([float(G[i % FOLDS].w @ v + G[i % FOLDS].b) - G[i % FOLDS].threshold for i, v in zip(W.task, H.astype('float32'))]); print(f"{len(W)} live edits scored again: {100 * ((m > 0) == (W.m_probe > 0)).mean():.1f}% of decisions match, largest score difference {np.abs(m - W.m_probe).max():.3f}")
    y, n = np.flatnonzero(W.y == 1), np.flatnonzero(W.y == 0); n = np.random.default_rng(0).choice(n, min(205, len(n)), replace=False); keep = np.sort(np.r_[y, n])
    pickle.dump([dict(task=int(W.task[i]), prompt=W.prompt[i], text=W.text[i], features=H[i].astype('float16')) for i in keep], open(os.path.join(a.out, 'saved_edits.pkl'), 'wb')); print(len(keep), 'saved edits,', len(y), 'of them violations')

if __name__ == '__main__': main()
