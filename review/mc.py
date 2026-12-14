import sys, warnings; sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), ".."))
import numpy as np, pandas as pd
from multiprocessing import Pool
from finance_eval import bootstrap_edge
warnings.filterwarnings("ignore")
D = pd.bdate_range("2000-01-01", periods=3000)

def persistent_sign(rng, n, mean_len):
    flip = rng.random(n) < 1/mean_len; flip[0] = True
    s = rng.choice([-1., 1.], size=flip.sum())
    return s[np.cumsum(flip) - 1]

def scen(name, seed):
    rng = np.random.default_rng(seed)
    h, L = 1, None
    if name == "A iid series, n=250":
        n = 250; y = rng.normal(0, .01, n); dates = D[:n]; p = rng.choice([-1.,1.], n)
    elif name == "B panel 20 tkr, mkt factor":
        n, k = 250, 20; m = rng.normal(0, .012, n)
        y = (np.repeat(m, k) + rng.normal(0, .005, n*k)); dates = np.repeat(D[:n], k); p = rng.choice([-1.,1.], n*k)
    elif name == "C panel, market-timing model":
        n, k = 250, 20; m = rng.normal(0, .012, n)
        y = (np.repeat(m, k) + rng.normal(0, .005, n*k)); dates = np.repeat(D[:n], k); p = np.repeat(rng.choice([-1.,1.], n), k)
    elif name == "D overlap h=20, persistent model":
        n, h = 500, 20; r = rng.normal(0, .01, n+h); y = np.convolve(r, np.ones(h), "valid")[1:n+1]
        dates = D[:n]; p = persistent_sign(rng, n, 20)
    elif name == "E regime drift, persistent model":
        n = 500; mu = 0.004 * persistent_sign(rng, n, 60); y = mu + rng.normal(0, .01, n)
        dates = D[:n]; p = persistent_sign(rng, n, 60)
    elif name == "F tiny sample n=25":
        n = 25; y = rng.normal(0, .01, n); dates = D[:n]; p = rng.choice([-1.,1.], n)
    r = bootstrap_edge(dates, y, p, np.ones_like(y), pred_kind="direction", horizon=h, n_boot=300, seed=seed)
    return r.ci_low > 0, r.ci_high < 0

NAMES = ["A iid series, n=250","B panel 20 tkr, mkt factor","C panel, market-timing model",
         "D overlap h=20, persistent model","E regime drift, persistent model","F tiny sample n=25"]
R = 400
if __name__ == "__main__":
    with Pool() as pool:
        for nm in NAMES:
            out = np.array(pool.starmap(scen, [(nm, s) for s in range(R)]))
            up, dn = out.mean(0)
            print(f"{nm:<36} false 'beats' rate={up:.3f}  two-sided reject={up+dn:.3f}   (nominal 0.025 / 0.05)")
