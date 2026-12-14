"""Monte Carlo calibration of bootstrap_edge after the v4 fixes.

False 'beats' rate under six no-skill scenarios (nominal 0.025), for the
bootstrap alone and for the gated verdict (bootstrap AND grouped t-test),
plus power against genuinely skilled models.  python review/calibration.py
"""
import os, sys, warnings
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np, pandas as pd
from multiprocessing import Pool
from finance_eval import bootstrap_edge
warnings.filterwarnings("ignore")
D = pd.bdate_range("2000-01-01", periods=3000)

def persistent_sign(rng, n, mean_len):
    flip = rng.random(n) < 1 / mean_len; flip[0] = True
    s = rng.choice([-1., 1.], size=flip.sum()); return s[np.cumsum(flip) - 1]

def make(name, rng, skill=0.0):
    h = 1
    if name == "A iid series, n=250":
        n = 250; y = rng.normal(0, .01, n); dates = D[:n]; p = rng.choice([-1., 1.], n)
    elif name == "B panel 20 tkr, mkt factor":
        n, k = 250, 20; y = np.repeat(rng.normal(0, .012, n), k) + rng.normal(0, .005, n*k)
        dates = np.repeat(D[:n], k); p = rng.choice([-1., 1.], n*k)
    elif name == "C panel, market-timing model":
        n, k = 250, 20; y = np.repeat(rng.normal(0, .012, n), k) + rng.normal(0, .005, n*k)
        dates = np.repeat(D[:n], k); p = np.repeat(rng.choice([-1., 1.], n), k)
    elif name == "D overlap h=20, persistent model":
        n, h = 500, 20; y = np.convolve(rng.normal(0, .01, n+h), np.ones(h), "valid")[1:n+1]
        dates = D[:n]; p = persistent_sign(rng, n, 20)
    elif name == "E regime drift, persistent model":
        n = 500; y = 0.004*persistent_sign(rng, n, 60) + rng.normal(0, .01, n)
        dates = D[:n]; p = persistent_sign(rng, n, 60)
    elif name == "F tiny sample n=25":
        n = 25; y = rng.normal(0, .01, n); dates = D[:n]; p = rng.choice([-1., 1.], n)
    elif name.startswith("POWER"):
        n = int(name.split("n=")[1]); y = rng.normal(0, .01, n); dates = D[:n]
        p = np.where(rng.random(n) < 0.5 + skill, np.sign(y), -np.sign(y))
    return dates, y, p, h

def run(name, seed, skill):
    rng = np.random.default_rng(seed); d, y, p, h = make(name, rng, skill)
    r = bootstrap_edge(d, y, p, np.ones_like(y), pred_kind="direction", horizon=h,
                       n_boot=300, seed=seed)
    return r.ci_excludes_zero, r.significant

NULLS = ["A iid series, n=250", "B panel 20 tkr, mkt factor", "C panel, market-timing model",
         "D overlap h=20, persistent model", "E regime drift, persistent model", "F tiny sample n=25"]
POWER = [("POWER n=250", .05), ("POWER n=250", .10), ("POWER n=750", .05), ("POWER n=750", .10)]
R = 400
if __name__ == "__main__":
    with Pool() as pool:
        print(f"{'no-skill scenario':<36} {'bootstrap only':>15} {'gated (v4)':>11}   nominal 0.025")
        for nm in NULLS:
            o = np.array(pool.starmap(run, [(nm, s, 0.0) for s in range(R)]))
            print(f"{nm:<36} {o[:,0].mean():>15.3f} {o[:,1].mean():>11.3f}")
        print(f"\n{'power (skilled model)':<36} {'bootstrap only':>15} {'gated (v4)':>11}")
        for nm, sk in POWER:
            o = np.array(pool.starmap(run, [(nm, s, sk) for s in range(R)]))
            print(f"{nm + f', true acc {0.5+sk:.2f}':<36} {o[:,0].mean():>15.3f} {o[:,1].mean():>11.3f}")
