import sys, warnings; sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), ".."))
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from finance_eval import *
rng = np.random.default_rng(3)
N, T = 1000, 10
dates = pd.bdate_range("2018-01-01", periods=N)
r = rng.normal(0.0004, 0.018, (N, T))
# --- 1. off-by-one: target leaks into features; does audit notice?
X, y, d, g = [], [], [], []
for t in range(T):
    for i in range(20, N-1):
        X.append(r[i-18:i+2, t]); y.append(r[i+1, t]); d.append(dates[i]); g.append(t)
X, y, d, g = np.array(X), np.array(y), pd.Series(d), np.array(g)
sp = SplitSpec(horizon=1, embargo=5)
tr, te = chronological_split(d, sp)
Xtr, Xte, sc = fit_scaler_on_train(X, tr, te)
p = np.where(LogisticRegression(max_iter=500).fit(Xtr, y[tr] > 0).predict(Xte), 1., -1.)
v = benchmark_verdict(benchmark_table(d.iloc[te], y[te], p, pred_kind="direction", n_boot=200))
rep = audit(d.iloc[tr], d.iloc[te], y[te], sp, target_groups=g[te], scaler=sc, X=X, train_idx=tr)
print("1. off-by-one leak: acc=%.3f beats_strongest=%s  audit verified_passed=%s" % (v["model_acc"], v["beats_strongest"], rep.verified_passed))
# --- 2. PCA fitted on all data: scaler check can't see it
pipe = make_pipeline(StandardScaler(), PCA(5)).fit(X)       # leaky fit
ok, why = verify_scaler_fitted_on_train(pipe, X, tr)
print("2. Pipeline(StandardScaler,PCA) fit on ALL data ->", ok, "|", why)
pca = PCA(5).fit(X)
print("   bare PCA fit on ALL data ->", verify_scaler_fitted_on_train(pca, X, tr))
# --- 3. minimal audit: nothing optional passed
rep = audit(d.iloc[tr], d.iloc[te], y[te], sp)
print("3. minimal audit:", len(rep.checks), "checks, verified_passed =", rep.verified_passed, "(scaler/universe/cross-section silently skipped)")
# --- 4. legit overlapping-horizon target flagged as price level
for h in (5, 20, 40, 60):
    s = np.convolve(rng.normal(0, .01, 600), np.ones(h), "valid")[:500]
    print(f"4. legit {h}-day forward return target -> level flagged = {level_warning(s)['flagged']} (ac1={level_warning(s)['median_ac1']:.3f})")
# --- 5. unsorted panel target -> level check computed on scrambled order
lev = np.concatenate([100*np.exp(np.cumsum(rng.normal(0,.02,300))) for _ in range(3)])
grp = np.repeat(list("ABC"), 300); perm = rng.permutation(900)
print("5. price levels, rows shuffled -> flagged =", level_warning(lev[perm], grp[perm])["flagged"])
# --- 6. length mismatch silently accepted?
try:
    rep = audit(d.iloc[tr], d.iloc[te], y[te][:50], sp); print("6. audit with y_target 50 rows vs", len(te), "test dates: accepted")
except Exception as e: print("6. raised", e)
try:
    bootstrap_edge(d.iloc[te][:-5], y[te], p, np.ones_like(p), pred_kind="direction"); print("6b. bootstrap length mismatch accepted")
except Exception as e: print("6b. bootstrap raised:", type(e).__name__, str(e)[:80])
# --- 7. duplicate (group,date) rows in to_returns
print("7. to_returns with duplicated date:", to_returns([100,101,99,102], dates=["2020-01-01","2020-01-02","2020-01-02","2020-01-03"]).round(4).tolist())
# --- 8. abstentions scored
print("8. pred all zeros acc:", directional_accuracy([.01,-.01,.02],[0,0,0],"direction").accuracy)
