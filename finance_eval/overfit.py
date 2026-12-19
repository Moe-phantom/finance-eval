"""Was the strategy picked from many? Tests that account for the search.

When a model is chosen as the best of many variants (features, lookbacks,
hyperparameters), its backtest is biased upward. Two standard remedies:

  pbo()       Probability of Backtest Overfitting by combinatorially symmetric
              cross-validation (Bailey, Borwein, Lopez de Prado & Zhu 2017).
              Split time into S blocks; for every half/half split, pick the
              variant that was best in-sample and see where it ranks out of
              sample. PBO is how often that winner falls in the bottom half.
  spa_test()  Hansen's (2005) Superior Predictive Ability test, with White's
              (2000) Reality Check alongside: is the BEST variant better than
              a benchmark once the search over all variants is allowed for?
              Stationary bootstrap over time.

Both need every variant that was tried, not just the winner.

Measured size of spa_test at nominal 5% (20 variants, 500 periods, all true
means 0): iid 4.3%, AR(0.1) returns 5.3%, AR(0.3) returns 11.5% (7.5% with
2000 periods). Strongly autocorrelated strategy returns make it liberal, so
it is one gate among several in certify, never the only one.
"""
from __future__ import annotations

import itertools
import math

import numpy as np
import pandas as pd

from .core import _date_block_indices, optimal_block_length

__all__ = ["pbo", "spa_test"]


def _as_matrix(variant_returns) -> tuple[np.ndarray, list]:
    if isinstance(variant_returns, pd.DataFrame):
        names = [str(c) for c in variant_returns.columns]
        X = variant_returns.to_numpy(dtype=float)
    else:
        X = np.asarray(variant_returns, dtype=float)
        if X.ndim != 2:
            raise ValueError("variant_returns must be 2-D: periods x variants")
        names = [f"v{i}" for i in range(X.shape[1])]
    ok = np.isfinite(X).all(axis=1)
    X = X[ok]
    if X.shape[1] < 2:
        raise ValueError("need at least 2 variants")
    return X, names


def pbo(variant_returns, n_blocks: int = 16) -> dict:
    """Probability of Backtest Overfitting (CSCV), with Sharpe as the metric.

    Returns pbo (share of splits where the in-sample winner ranks at or below
    the out-of-sample median), prob_oos_loss (winner loses money out of
    sample), and the slope of out-of-sample on in-sample Sharpe.
    """
    X, names = _as_matrix(variant_returns)
    T, N = X.shape
    S = int(n_blocks) - int(n_blocks) % 2
    if S < 4 or T < S * 10:
        raise ValueError(f"need an even n_blocks >= 4 and >= 10 periods per block "
                         f"(have {T} periods for {S} blocks)")
    X = X[T % S:]
    blk = X.reshape(S, -1, N)
    s1, s2 = blk.sum(axis=1), (blk ** 2).sum(axis=1)
    cnt = blk.shape[1]
    combos = np.array(list(itertools.combinations(range(S), S // 2)))
    C = np.zeros((len(combos), S))
    C[np.arange(len(combos))[:, None], combos] = 1.0

    def sharpe(M):
        n = M.sum(axis=1, keepdims=True) * cnt
        mu = (M @ s1) / n
        var = (M @ s2) / n - mu ** 2
        return mu / np.sqrt(np.maximum(var * n / (n - 1), 1e-18))

    sr_is, sr_oos = sharpe(C), sharpe(1.0 - C)
    best = sr_is.argmax(axis=1)
    rows = np.arange(len(combos))
    oos_best = sr_oos[rows, best]
    rank = (sr_oos < oos_best[:, None]).sum(axis=1) + 1        # 1 = worst
    omega = rank / (N + 1)
    logit = np.log(omega / (1 - omega))
    slope = float(np.polyfit(sr_is[rows, best], oos_best, 1)[0]) if len(combos) > 2 else float("nan")
    return {"pbo": float((logit <= 0).mean()),
            "prob_oos_loss": float((oos_best < 0).mean()),
            "median_logit": float(np.median(logit)),
            "degradation_slope": slope,
            "n_splits": int(len(combos)), "n_blocks": S, "n_variants": N,
            "most_chosen": names[int(np.bincount(best, minlength=N).argmax())]}


def spa_test(variant_returns, benchmark_returns=None, *, n_boot: int = 1000,
             mean_block: float | None = None, seed: int = 0) -> dict:
    """Hansen SPA (consistent p-value) and White Reality Check.

    H0: no variant beats the benchmark in expected return. Small p means the
    best variant's edge survives the search over all variants.
    benchmark_returns : per-period benchmark (default 0, i.e. cash).
    """
    X, names = _as_matrix(variant_returns)
    n, N = X.shape
    b = np.zeros(n) if benchmark_returns is None else np.asarray(benchmark_returns, float)
    if b.shape[0] != np.asarray(variant_returns).shape[0]:
        raise ValueError("benchmark_returns must have one value per period")
    if benchmark_returns is not None:
        vr = np.asarray(variant_returns, dtype=float)
        b = b[np.isfinite(vr).all(axis=1)]
    d = X - b[:, None]
    dbar = d.mean(axis=0)
    L = mean_block or max(optimal_block_length(d.mean(axis=1)), 1.0)
    rng = np.random.default_rng(seed)
    boot = np.empty((n_boot, N))
    for i in range(n_boot):
        boot[i] = d[_date_block_indices(n, L, rng)].mean(axis=0)
    rt = math.sqrt(n)
    omega = np.maximum(rt * boot.std(axis=0, ddof=1), 1e-12)
    t_stat = rt * dbar / omega
    stat = max(0.0, float(t_stat.max()))
    thresh = -math.sqrt(2 * math.log(math.log(n))) if n > 15 else -np.inf
    mu_c = np.where(t_stat <= thresh, dbar, 0.0)
    z = boot - dbar                                   # centred bootstrap means
    t_c = np.maximum(0.0, (rt * (z + mu_c) / omega).max(axis=1))
    rc_stat = rt * float(dbar.max())
    rc = (rt * z).max(axis=1)
    k = int(t_stat.argmax())
    return {"p_spa": float((t_c >= stat).mean()), "p_reality_check": float((rc >= rc_stat).mean()),
            "best_variant": names[k], "best_mean_excess": float(dbar[k]),
            "best_t": float(t_stat[k]), "n_variants": N, "n_periods": n,
            "mean_block": float(L), "n_boot": int(n_boot)}
