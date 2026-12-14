import sys, warnings; sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "..")); sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np, pandas as pd
from multiprocessing import Pool
from finance_eval import bootstrap_edge
from mc import scen as _unused, persistent_sign, D
warnings.filterwarnings("ignore")

def pw_block(x):
    """Politis & White (2004) w/ Patton-Politis-White (2009) correction, stationary bootstrap."""
    x = np.asarray(x, float) - np.mean(x); n = len(x)
    if np.allclose(x, 0): return 1.0
    kn = max(5, int(np.sqrt(np.log10(n)))); mmax = int(np.ceil(np.sqrt(n))) + kn
    acov = np.array([x[:n-k] @ x[k:] / n for k in range(mmax + 1)])
    rho = acov / acov[0]; thr = 2 * np.sqrt(np.log10(n) / n)
    mhat = 1
    for m in range(1, mmax - kn + 1):
        if np.all(np.abs(rho[m:m+kn]) < thr): mhat = m; break
    else: mhat = mmax - kn
    M = min(2 * mhat, mmax); k = np.arange(-M, M + 1)
    lam = np.where(np.abs(k/M) <= .5, 1, 2*(1-np.abs(k/M))); lam[np.abs(k/M) > 1] = 0
    ac = acov[np.abs(k)]
    G = np.sum(lam * np.abs(k) * ac); g0 = np.sum(lam * ac)
    if g0 <= 0: return 1.0
    b = (2 * G**2 / g0**2) ** (1/3) * n ** (1/3)
    return float(np.clip(b, 1, n / 3))

def data(name, rng):
    h = 1
    if name == "A":
        n=250; y=rng.normal(0,.01,n); p=rng.choice([-1.,1.],n)
    elif name == "D":
        n,h=500,20; r=rng.normal(0,.01,n+h); y=np.convolve(r,np.ones(h),"valid")[1:n+1]; p=persistent_sign(rng,n,20)
    elif name == "E":
        n=500; y=0.004*persistent_sign(rng,n,60)+rng.normal(0,.01,n); p=persistent_sign(rng,n,60)
    return D[:n], y, p, h

def run(name, mode, seed):
    rng = np.random.default_rng(seed); d, y, p, h = data(name, rng)
    if mode == "default": L = None
    elif mode == "PW": L = max(pw_block((np.sign(y)==p).astype(float)-(np.sign(y)==1).astype(float)), 2*h)
    else: L = float(mode)
    r = bootstrap_edge(d, y, p, np.ones_like(y), pred_kind="direction", horizon=h, mean_block_len=L, n_boot=300, seed=seed)
    return r.ci_low > 0, r.mean_block_len

if __name__ == "__main__":
    with Pool() as pool:
        for nm in "ADE":
            for mode in ["default", "20", "60", "PW"]:
                out = pool.starmap(run, [(nm, mode, s) for s in range(400)])
                fp = np.mean([o[0] for o in out]); L = np.median([o[1] for o in out])
                print(f"scenario {nm}  L={mode:<8} median L={L:6.1f}  false 'beats' rate={fp:.3f}")
