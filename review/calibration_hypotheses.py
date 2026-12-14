"""False-positive rates of signal_return_test and event_reaction_test under
no-effect nulls (nominal 0.025 one-sided, 0.05 two-sided).
python review/calibration_hypotheses.py"""
import os, sys, warnings
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np, pandas as pd
from multiprocessing import Pool
from finance_eval.hypotheses import signal_return_test, event_reaction_test
warnings.filterwarnings("ignore")

def ic_null(seed, h):
    rng = np.random.default_rng(seed); n, k = 500, 25
    daily = rng.normal(0, .01, (n + h, 1)) + rng.normal(0, .02, (n + h, k))
    fwd = np.stack([daily[i + 1:i + 1 + h].sum(0) for i in range(n)])
    # persistent signal (AR(1) 0.95 per ticker): the hard case for overlapping labels
    s = np.zeros((n, k)); e = rng.normal(size=(n, k))
    for t in range(1, n): s[t] = .95 * s[t - 1] + e[t]
    d = np.repeat(pd.bdate_range("2018-01-01", periods=n), k)
    r = signal_return_test(d, s.ravel(), fwd.ravel(), np.tile(np.arange(k), n),
                           horizon=h, n_boot=200, seed=seed)
    return r["inference"]["significant"]

def dir_null(seed):
    rng = np.random.default_rng(seed); n = 1000
    mu = 0.004 * np.repeat(rng.choice([-1, 1], n // 50 + 1), 50)[:n]   # regime drift
    y = mu + rng.normal(0, .01, n)
    s = np.zeros(n); e = rng.normal(size=n)
    for t in range(1, n): s[t] = .98 * s[t - 1] + e[t]                 # persistent signal
    r = signal_return_test(pd.bdate_range("2015-01-01", periods=n), s, y, n_boot=200, seed=seed)
    return r["inference"]["significant"]

def ev_null(seed, market_wide):
    rng = np.random.default_rng(seed); n, k = 800, 20
    days = pd.bdate_range("2016-01-01", periods=n)
    R = rng.normal(0, .01, (n, 1)) + rng.normal(0, .015, (n, k))
    d, g = np.repeat(days, k), np.tile(np.arange(k), n)
    if market_wide:
        ev = np.sort(rng.choice(np.arange(80, n - 80), 60, replace=False))
        r = event_reaction_test(d, g, R.ravel(), days[ev], window=(1, 5), n_boot=200, seed=seed)
    else:
        r = event_reaction_test(d, g, R.ravel(), days[rng.integers(80, n - 80, 150)],
                                rng.integers(0, k, 150), window=(1, 5), n_boot=200, seed=seed)
    return r["inference"]["significant"]

if __name__ == "__main__":
    R = 200
    with Pool() as pool:
        for h in (1, 5):
            print(f"signal IC, noise signal (AR .95), h={h}:       "
                  f"{np.mean(pool.starmap(ic_null, [(s, h) for s in range(R)])):.3f}  (nominal 0.025)")
        print(f"signal directional, regime drift + AR .98 signal: "
              f"{np.mean(pool.map(dir_null, range(R))):.3f}  (nominal 0.025)")
        print(f"event study, placebo stock events (two-sided):    "
              f"{np.mean(pool.starmap(ev_null, [(s, False) for s in range(R)])):.3f}  (nominal 0.05)")
        print(f"event study, placebo market-wide events:          "
              f"{np.mean(pool.starmap(ev_null, [(s, True) for s in range(R)])):.3f}  (nominal 0.05)")
