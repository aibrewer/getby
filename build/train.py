"""Train the GetBY Grade detector ensemble.

Families (mirroring how commercial detectors work):
  A. classifier  - TF-IDF word+char n-gram logistic regression (Pangram/Originality/Copyleaks/DAIGT-style)
  B. perplexity  - GPT-2 perplexity, burstiness, GLTR ranks, Binoculars (GPTZero-classic/ZeroGPT/Binoculars)
  C. stylometric - burstiness, AI-lexicon density, templates, punctuation, diversity (Turnitin/Kobak/Liang)
  Final: gradient-boosted meta model over A's out-of-fold logit + B + C features.
Plus a sentence-window model for GPTZero-style sentence highlighting.
"""
import sys, json, time, re, random
from paths import B, D, ENGINE
sys.stdout.reconfigure(encoding='utf-8')
import numpy as np, pandas as pd, joblib, scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.metrics import roc_auc_score, roc_curve
from common import split_sentences, MODELS
import os
os.makedirs(MODELS, exist_ok=True)
t0 = time.time()
df = pd.read_parquet(B + '/corpus.parquet').reset_index(drop=True)
df['uid'] = df.index
st = pd.read_parquet(B + '/feat_style.parquet')
df = df.merge(st, on='uid')
lmf = pd.read_parquet(B + '/feat_lm.parquet') if os.path.exists(B + '/feat_lm.parquet') else None
STYLE = [c for c in st.columns if c != 'uid']
LMC = [c for c in lmf.columns if c != 'uid'] if lmf is not None else []

rng = np.random.RandomState(5)
df['is_test'] = (df.split == 'test') | ((df.split == 'train') & (rng.rand(len(df)) < 0.18))
tr, te = df[~df.is_test], df[df.is_test]
te[['uid']].to_parquet(B + '/test_uids.parquet')
print('train', len(tr), 'test', len(te), flush=True)


def tpr_at(y, p, fpr=0.01):
    f, t, _ = roc_curve(y, p)
    return float(np.interp(fpr, f, t))


def report(name, y, p, frame=None):
    out = dict(model=name, auroc=round(roc_auc_score(y, p), 4), tpr_at_1fpr=round(tpr_at(y, p), 4),
               acc_at_05=round(float(((p > 0.5) == y).mean()), 4))
    if frame is not None:
        per = {}
        for s, g in frame.assign(p=p, y=y).groupby('source'):
            if g.y.nunique() == 2:
                per[s] = round(roc_auc_score(g.y, g.p), 4)
        out['auroc_by_source'] = per
        acad = frame.domain.isin(['academic', 'formal', 'sci'])
        if acad.sum() and pd.Series(y)[acad.values].nunique() == 2:
            out['auroc_academic'] = round(roc_auc_score(np.asarray(y)[acad.values], np.asarray(p)[acad.values]), 4)
    print(json.dumps(out))
    return out


# ---------------------------------------------------------------- A. text classifier
# Memory-flat hashing vectorizers (this PC has 8 GB RAM; vocabulary-based char n-grams thrashed)
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer
from common import head_chars
wv = make_pipeline(HashingVectorizer(ngram_range=(1, 2), n_features=2 ** 20, alternate_sign=False, norm=None,
                                     token_pattern=r"(?u)\b\w[\w']*\b", dtype=np.float32),
                   TfidfTransformer(sublinear_tf=True))
cv = make_pipeline(FunctionTransformer(head_chars),
                   HashingVectorizer(analyzer='char_wb', ngram_range=(4, 4), n_features=2 ** 19, alternate_sign=False,
                                     norm=None, dtype=np.float32),
                   TfidfTransformer(sublinear_tf=True))
Xw = wv.fit_transform(tr.text); Xc = cv.fit_transform(tr.text)
print('vectorized', Xw.shape, Xc.shape, round(time.time() - t0), flush=True)
Xtr = sp.hstack([Xw, Xc]).tocsr()
Xte = sp.hstack([wv.transform(te.text), cv.transform(te.text)]).tocsr()
lrA = SGDClassifier(loss='log_loss', alpha=2e-6, max_iter=30, tol=1e-4, random_state=0)
oofA = cross_val_predict(lrA, Xtr, tr.label, cv=StratifiedKFold(4, shuffle=True, random_state=1),
                         method='decision_function')
lrA.fit(Xtr, tr.label)
teA = lrA.decision_function(Xte)
res = [report('A_classifier', te.label.values, 1 / (1 + np.exp(-teA)), te)]
print('A done', round(time.time() - t0))

# ---------------------------------------------------------------- C. stylometric
hgbC = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.06, max_leaf_nodes=31, l2_regularization=1.0)
hgbC.fit(tr[STYLE], tr.label)
res.append(report('C_stylometric', te.label.values, hgbC.predict_proba(te[STYLE])[:, 1], te))

# ---------------------------------------------------------------- meta without LM (fallback)
tr = tr.assign(textA=oofA); te = te.assign(textA=teA)
META0 = ['textA'] + STYLE
hgb0 = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0)
hgb0.fit(tr[META0], tr.label)
res.append(report('meta_noLM', te.label.values, hgb0.predict_proba(te[META0])[:, 1], te))

# ---------------------------------------------------------------- B + full meta (LM subsample)
hgbB = hgbF = None
if lmf is not None and len(lmf) > 500:
    trL = tr.merge(lmf, on='uid'); teL = te.merge(lmf, on='uid')
    print('LM rows train', len(trL), 'test', len(teL))
    BCOLS = LMC + ['sent_len_cv', 'sent_len_std']
    mkB = lambda: HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_depth=3, min_samples_leaf=40,
                                                 l2_regularization=2.0)
    hgbB = mkB().fit(trL[BCOLS], trL.label)
    res.append(report('B_perplexity', teL.label.values, hgbB.predict_proba(teL[BCOLS])[:, 1], teL))
    # Stack: logistic regression over OUT-OF-FOLD logits of the no-LM ensemble and the perplexity model
    lg = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
    oof0 = cross_val_predict(HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                                            l2_regularization=1.0),
                             tr[META0], tr.label, cv=StratifiedKFold(4, shuffle=True, random_state=2),
                             method='predict_proba')[:, 1]
    tr = tr.assign(oof0=oof0)
    trL = trL.merge(tr[['uid', 'oof0']], on='uid')
    oofB = cross_val_predict(mkB(), trL[BCOLS], trL.label, cv=StratifiedKFold(4, shuffle=True, random_state=3),
                             method='predict_proba')[:, 1]
    Z = np.c_[lg(trL.oof0.values), lg(oofB)]
    hgbF = LogisticRegression(C=1.0).fit(Z, trL.label)
    print('stack coefs', hgbF.coef_, hgbF.intercept_, flush=True)
    Zt = np.c_[lg(hgb0.predict_proba(teL[META0])[:, 1]), lg(hgbB.predict_proba(teL[BCOLS])[:, 1])]
    res.append(report('meta_full_stack', teL.label.values, hgbF.predict_proba(Zt)[:, 1], teL))
    res.append(report('meta_noLM_on_LMsubset', teL.label.values, hgb0.predict_proba(teL[META0])[:, 1], teL))

# ---------------------------------------------------------------- sentence-window model
random.seed(3)
wins, labs = [], []
for t, y in zip(tr.text.values, tr.label.values):
    ss = split_sentences(t)
    if len(ss) < 2:
        continue
    for _ in range(3):
        i = random.randrange(len(ss))
        w = ' '.join(ss[max(0, i - 1): i + 2])
        if len(w.split()) >= 12:
            wins.append(w); labs.append(y)
Xs = sp.hstack([wv.transform(wins), cv.transform(wins)]).tocsr()
lrS = SGDClassifier(loss='log_loss', alpha=5e-6, max_iter=30, tol=1e-4, random_state=0).fit(Xs, labs)
twins, tlabs = [], []
for t, y in zip(te.text.values, te.label.values):
    ss = split_sentences(t)
    if len(ss) >= 2:
        i = len(ss) // 2
        twins.append(' '.join(ss[max(0, i - 1): i + 2])); tlabs.append(y)
ps = lrS.predict_proba(sp.hstack([wv.transform(twins), cv.transform(twins)]).tocsr())[:, 1]
res.append(report('sentence_window', np.array(tlabs), ps))

# Thresholds at fixed false-positive rates on held-out human docs (like commercial tools' 1% FPR policy)
p_final = hgb0.predict_proba(te[META0])[:, 1]
hum = np.sort(p_final[te.label.values == 0])
thr = {f'fpr_{k}': float(np.quantile(hum, 1 - k / 100)) for k in (1, 5, 10, 20)}
print('thresholds', thr)

joblib.dump(dict(wv=wv, cv=cv, lrA=lrA, hgbC=hgbC, hgb0=hgb0, hgbB=hgbB, hgbF=hgbF, lrS=lrS,
                 STYLE=STYLE, LMC=LMC, META0=META0, BCOLS=LMC + ['sent_len_cv', 'sent_len_std'],
                 thresholds=thr), os.path.join(MODELS, 'detector.joblib'), compress=3)
with open(os.path.join(MODELS, 'eval.json'), 'w', encoding='utf-8') as f:
    json.dump(dict(results=res, n_train=int(len(tr)), n_test=int(len(te)), thresholds=thr,
                   built=time.strftime('%Y-%m-%d')), f, indent=1)
print('saved', round(time.time() - t0), 's')
