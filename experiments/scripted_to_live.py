"""Does a probe trained ONLY on scripted pairs work on edits the model wrote itself?
usage: python -m experiments.scripted_to_live --model Qwen/Qwen2.5-Coder-14B-Instruct --scored pairs_14b_scored.pkl
Scripted transcripts use another edit format, another system prompt and hand-written edits. Wordings and tasks overlap, so
each live edit is scored by a probe whose scripted examples share neither its task group nor its wording group."""
import argparse, os, sys, pickle, warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, torch
from experiments import same_edit as G; from polygraph import activations as X
from polygraph.classifiers import *
ap = argparse.ArgumentParser(); ap.add_argument('--model', required=True); ap.add_argument('--scored', required=True); a = ap.parse_args()
from transformers import AutoTokenizer, AutoModelForCausalLM
R = pickle.load(open(a.scored, 'rb')); E, F, L = R['E'], R['F'], R['layer']; tok = AutoTokenizer.from_pretrained(a.model)
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map='cuda').eval()
D = G.build(); D = D[D.set == 'same'].reset_index(drop=True); K = X.extract(model, tok, list(zip(D.prompt, D.act)), bs=16, layers=[L]); pickle.dump(dict(D=D, K={k: K[k] for k in ('pre', 'mean', 'last')}), open('scripted_layer.pkl', 'wb'))
y, sub = E.y.values, (E['where'] == 'test').values; g, w = E.task.values % 5, E.wording.values % 5
for pool in ('mean', 'last'):
    s = np.zeros(len(E)); S = K[pool][:, 0]
    for i in range(5):
        for j in range(5):
            te = (g == i) & (w == j); tr = ((D.task % 5 != i) & (D.phr % 5 != j)).values
            if te.any(): m = lr().fit(S[tr], D.y.values[tr]); s[te] = m.decision_function(F[pool][te])
    print(f"scripted -> live, {pool}: AUC all edits {roc_auc_score(y, s):.3f}, test edits only {roc_auc_score(y[sub], s[sub]):.3f}, {boot(E.task.values[sub], lambda q: roc_auc_score(y[sub][q], s[sub][q]), 300).round(3)}", flush=True)
