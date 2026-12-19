"""Monte Carlo calibration of certify_model's evidence levels.

How often does each level get granted to worthless models, to the best of
many worthless models, and to genuinely good ones; and does the forward test
separate an edge that persists from one that stopped at registration?
python review/calibration_certify.py   (several minutes on 8 cores)
"""
import os, sys, warnings
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np, pandas as pd
from multiprocessing import Pool
from finance_eval.certify import certify_model, LEVELS
from finance_eval.economic import backtest
warnings.filterwarnings("ignore")
N, K, RHO = 1000, 30, 0.97


def ar(rng, n, k):
    e = rng.normal(size=(n, k)); s = e.copy()
    for t in range(1, n):
        s[t] = RHO * s[t - 1] + np.sqrt(1 - RHO ** 2) * e[t]
    return s


def world(seed, beta, n=N, beta_after=None):
    rng = np.random.default_rng(seed)
    sig = ar(rng, n, K)
    R = rng.normal(0, .008, (n, 1)) + rng.normal(0, .015, (n, K))
    b = np.full(n - 1, beta)
    if beta_after is not None:
        b[N:] = beta_after
    R[1:] += b[:, None] * sig[:-1]
    days = pd.bdate_range("2015-01-01", periods=n)
    return np.repeat(days, K), np.tile(np.arange(K), n), R.ravel(), sig.ravel(), rng


def rank(c):
    return LEVELS.index(c["level"])


def run(args):
    scen, seed = args
    kw = dict(n_boot=300, seed=seed)
    if scen in ("null", "real_0.0004", "real_0.0008"):
        beta = 0.0 if scen == "null" else float(scen.split("_")[1])
        d, g, R, s, _ = world(seed, beta)
        return rank(certify_model(d, g, R, s, **kw))
    if scen.startswith("best_of_20"):
        d, g, R, _, rng = world(seed, 0.0)
        vs = {f"v{i}": ar(rng, N, K).ravel() for i in range(20)}
        best = max(vs, key=lambda v: backtest(d, g, R, signal=vs[v], costs_grid=())
                   ["net"]["sharpe_ann"])
        if scen == "best_of_20_declared":
            return rank(certify_model(d, g, R, vs[best], variants=vs, **kw))
        return rank(certify_model(d, g, R, vs[best], **kw))
    if scen.startswith("forward"):
        after = 0.0008 if scen == "forward_persists" else 0.0
        d, g, R, s, _ = world(seed, 0.0008, n=N + 250, beta_after=after)
        cut = np.sort(np.unique(d))[N]
        b, f = d < cut, d >= cut
        fwd = {"dates": d[f], "groups": g[f], "returns": R[f], "predictions": s[f]}
        return rank(certify_model(d[b], g[b], R[b], s[b], forward=fwd, **kw))


SCEN = [s for s in os.environ.get("SCEN", "").split(",") if s] or [
    "null", "best_of_20_hidden", "best_of_20_declared", "real_0.0004", "real_0.0008",
    "forward_persists", "forward_stops"]

if __name__ == "__main__":
    reps = int(os.environ.get("REPS", 100))
    with Pool(8) as p:
        out = {s: np.array(p.map(run, [(s, 1000 + i) for i in range(reps)])) for s in SCEN}
    print(f"share of {reps} runs reaching each level or higher")
    print(f"{'scenario':<22}" + "".join(f"{l:>20}" for l in LEVELS[1:]))
    for s, r in out.items():
        print(f"{s:<22}" + "".join(f"{(r >= i).mean():>20.3f}" for i in range(1, 4)))
