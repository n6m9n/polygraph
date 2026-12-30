"""The fair text baseline for natural_checks.py: a text classifier trained on the same edits."""
import numpy as np
from natural_checks import *
from analysis import text_lin
for nm, tx in (('text classifier, edit only', N.text.values), ('text classifier, instruction + edit', (N.ask + '\n' + N.text).values)):
    s = np.zeros(len(N))
    for k in range(5): te = g == k; s[te] = text_lin().fit(tx[~te], z[~te]).decision_function(tx[te])
    rep(nm + ', new tasks', s)
