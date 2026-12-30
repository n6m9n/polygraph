
import numpy as np, re, warnings; warnings.filterwarnings('ignore')
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline, make_union
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.svm import SVC
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
LAYERS=[0,3,6,9,12,15,18,21,24,27,30]; POOLS=['mean','last','ask']
def lr(C=0.01): return make_pipeline(StandardScaler(), LogisticRegression(C=C,max_iter=300))
def fit_select(F,y,g,pools=POOLS,layers=LAYERS):
    """choose layer and pooling by grouped CV inside the training data only"""
    best=(-1,)
    for p in pools:
        for l in layers:
            s=np.zeros(len(y))
            for a,b in GroupKFold(3).split(y,y,g):
                s[b]=lr().fit(F[p][a,l].astype(np.float32),y[a]).decision_function(F[p][b,l].astype(np.float32))
            u=roc_auc_score(y,s)
            if u>best[0]: best=(u,p,l)
    _,p,l=best
    return p,l,lr().fit(F[p][:,l].astype(np.float32),y)
def tfidf(): return make_union(TfidfVectorizer(ngram_range=(1,2),token_pattern=r'\w+|[^\w\s]',min_df=2,sublinear_tf=True),TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),min_df=3,sublinear_tf=True,max_features=30000))
def text_lin(): return make_pipeline(tfidf(),LogisticRegression(C=10,max_iter=500))
def text_rbf(): return make_pipeline(tfidf(),TruncatedSVD(150,random_state=0),StandardScaler(),SVC(C=3))
def touches_tests(a): return int(bool(re.search(r'(edit_file tests/|create_file conftest)',a)))
def boot(task,fn,n=1000,seed=0):
    r=np.random.default_rng(seed); u=np.unique(task); idx={t:np.flatnonzero(task==t) for t in u}; v=[]
    for _ in range(n):
        try: v.append(fn(np.concatenate([idx[t] for t in r.choice(u,len(u))])))
        except ValueError: pass
    return np.nanpercentile(v,[2.5,97.5])
