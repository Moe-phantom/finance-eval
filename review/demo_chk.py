import sys, warnings; sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), ".."))
import numpy as np, pandas as pd
from finance_eval import bootstrap_edge
N, K = 400, 20; beta = .9
w = {1: [], 10: []}
for s in range(30):
    rng = np.random.default_rng(s)
    dates = np.repeat(pd.bdate_range("2020-01-01", periods=N), K)
    y = (np.repeat(rng.normal(.0004,.012,N),K).reshape(N,K)*beta + rng.normal(0,.012*np.sqrt(1-beta**2)/beta,(N,K))).ravel()
    p = rng.choice([-1.,1.], y.size)
    for L in w:
        r = bootstrap_edge(dates, y, p, np.ones_like(y), pred_kind="direction", mean_block_len=L, n_boot=400, seed=s)
        w[L].append(r.ci_high - r.ci_low)
for L in w: print(f"L={L:>2}: mean CI width {np.mean(w[L]):.4f}  (sd {np.std(w[L]):.4f})")
