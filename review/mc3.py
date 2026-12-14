import sys, warnings; sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "..")); sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
from scipy import stats
from multiprocessing import Pool
from mc2 import data
from mc import persistent_sign, D
def im_test(diff, K):
    g = np.array_split(diff, K); m = np.array([x.mean() for x in g])
    t = m.mean() / (m.std(ddof=1) / np.sqrt(K)); return t > stats.t.ppf(0.975, K-1)
def run(name, K, seed):
    rng = np.random.default_rng(seed); d, y, p, h = data(name, rng)
    diff = (np.sign(y)==p).astype(float) - (np.sign(y)==1).astype(float)
    return im_test(diff, K)
def power(K, seed, skill):
    # genuinely skilled model on scenario A: correct with prob 0.5+skill
    rng = np.random.default_rng(seed); n=250; y = rng.normal(0,.01,n)
    p = np.where(rng.random(n) < .5+skill, np.sign(y), -np.sign(y))
    diff = (np.sign(y)==p).astype(float) - (np.sign(y)==1).astype(float); return im_test(diff, K)
if __name__ == "__main__":
    with Pool() as pool:
        for nm in "ADE":
            print(nm, "  ".join(f"K={K}: {np.mean(pool.starmap(run, [(nm,K,s) for s in range(1000)])):.3f}" for K in (4,8,16)))
        print("power, n=250, true acc 0.60:", "  ".join(f"K={K}: {np.mean(pool.starmap(power, [(K,s,.10) for s in range(1000)])):.3f}" for K in (4,8,16)))
