"""Scoring a model's forecasts against honest, point-in-time benchmarks.

  probability_scores()      probabilities of an up move (or any 0/1 event):
                            Brier and log loss, Brier skill against the
                            base rate known at the time, calibration error
                            and a reliability table.
  return_forecast_scores()  forecasts of returns: out-of-sample R^2 against
                            the historical mean (Campbell & Thompson 2008),
                            the Clark & West (2007) test for nested models
                            and a mean-squared-error comparison.
  loss_comparison()         the engine for both: is the model's loss lower
                            than the benchmark's? Rows on one date are
                            dependent (one market), so inference is by date
                            with the same block bootstrap and grouped t-test
                            used everywhere else (a Diebold-Mariano test made
                            robust to cross-sectional and serial dependence).

The benchmark is always built from information available before each date:
an expanding mean, lagged one period, never the full-sample mean.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .core import _check_lengths, _clean_dates, dependent_mean_test

__all__ = ["probability_scores", "return_forecast_scores", "loss_comparison"]


def _codes(dates, market_tz=None):
    d = _clean_dates(dates, market_tz=market_tz)
    u, codes = np.unique(d.to_numpy(), return_inverse=True)
    return d, codes, u


def loss_comparison(dates, loss_model, loss_benchmark, *, horizon: int = 1,
                    n_boot: int = 1000, alpha: float = 0.05, seed: int = 0,
                    market_tz: str | None = None) -> dict:
    """Is E[loss_benchmark - loss_model] > 0? (positive = model better)."""
    _check_lengths(dates=dates, loss_model=loss_model, loss_benchmark=loss_benchmark)
    lm, lb = np.asarray(loss_model, float), np.asarray(loss_benchmark, float)
    ok = np.isfinite(lm) & np.isfinite(lb)
    _, codes, _ = _codes(np.asarray(dates)[ok] if not isinstance(dates, pd.Series)
                         else dates[ok], market_tz)
    t = dependent_mean_test(codes, (lb - lm)[ok], horizon=horizon, n_boot=n_boot,
                            alpha=alpha, seed=seed)
    return {"mean_improvement": t["estimate"], "ci_low": t["ci_low"], "ci_high": t["ci_high"],
            "robust_ci_low": t["robust_ci_low"], "robust_ci_high": t["robust_ci_high"],
            "p_value": t["robust_p_one_sided"], "model_better": t["significant_positive"],
            "n_obs": t["n_obs"], "n_dates": t["n_dates"], "notes": t["notes"]}


def _expanding_lagged_mean(values, dates, groups=None, market_tz=None,
                           min_history: int = 20) -> np.ndarray:
    """Mean of values on all earlier dates (per group if given): point in time.

    NaN until min_history earlier dates exist: a benchmark built from a
    handful of points is noisy, and its early errors would flatter the model.
    """
    d = _clean_dates(dates, market_tz=market_tz)
    g = np.asarray(groups) if groups is not None else np.zeros(len(d), dtype=int)
    df = pd.DataFrame({"d": d.to_numpy(), "g": g, "v": np.asarray(values, float)})
    daily = df.groupby(["g", "d"])["v"].agg(["sum", "count"]).sort_index()
    cs = daily.groupby(level=0).cumsum()
    prev = cs.groupby(level=0).shift(1)               # strictly earlier dates
    n_prev = daily["count"].groupby(level=0).cumcount()       # earlier dates
    mean = (prev["sum"] / prev["count"]).where(n_prev >= min_history).rename("m")
    return df.join(mean, on=["g", "d"])["m"].to_numpy()


def probability_scores(dates, outcome, prob, *, groups=None, base_rate=None,
                       n_bins: int = 10, horizon: int = 1, n_boot: int = 1000,
                       alpha: float = 0.05, seed: int = 0,
                       market_tz: str | None = None) -> dict:
    """Score probabilities of a 0/1 outcome (e.g. 'return over the horizon > 0').

    base_rate : the benchmark probability per row. Default: the share of
                positive outcomes on all earlier dates (point in time).
    """
    _check_lengths(dates=dates, outcome=outcome, prob=prob, groups=groups)
    y = np.asarray(outcome, float)
    p = np.clip(np.asarray(prob, float), 1e-6, 1 - 1e-6)
    if np.nanmin(p) < 0 or np.nanmax(np.asarray(prob, float)) > 1:
        raise ValueError("prob must lie in [0, 1]")
    if not set(np.unique(y[np.isfinite(y)])) <= {0.0, 1.0}:
        raise ValueError("outcome must be 0/1")
    b = (np.asarray(base_rate, float) if base_rate is not None
         else _expanding_lagged_mean(y, dates, None, market_tz))
    b = np.clip(b, 1e-6, 1 - 1e-6)
    ok = np.isfinite(y) & np.isfinite(p) & np.isfinite(b)
    bs_m, bs_b = (p - y) ** 2, (b - y) ** 2
    ll_m = -(y * np.log(p) + (1 - y) * np.log(1 - p))
    cmp = loss_comparison(np.asarray(_clean_dates(dates, market_tz=market_tz))[ok],
                          bs_m[ok], bs_b[ok], horizon=horizon, n_boot=n_boot,
                          alpha=alpha, seed=seed)
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p[ok], edges) - 1, 0, n_bins - 1)
    table, ece = [], 0.0
    for k in range(n_bins):
        m = idx == k
        if m.any():
            mp, fy = float(p[ok][m].mean()), float(y[ok][m].mean())
            ece += m.mean() * abs(mp - fy)
            table.append({"bin": f"{edges[k]:.1f}-{edges[k + 1]:.1f}", "n": int(m.sum()),
                          "mean_prob": mp, "observed_freq": fy})
    brier_m, brier_b = float(bs_m[ok].mean()), float(bs_b[ok].mean())
    return {"brier": brier_m, "brier_base_rate": brier_b,
            "brier_skill": float(1 - brier_m / brier_b) if brier_b > 0 else 0.0,
            "log_loss": float(ll_m[ok].mean()), "calibration_error": float(ece),
            "reliability": table, "n_obs": int(ok.sum()), "test": cmp,
            "beats_base_rate": bool(cmp["model_better"])}


def return_forecast_scores(dates, actual, forecast, *, groups=None, benchmark=None,
                           horizon: int = 1, n_boot: int = 1000, alpha: float = 0.05,
                           seed: int = 0, market_tz: str | None = None) -> dict:
    """Score return forecasts against the point-in-time historical mean.

    benchmark : per-row benchmark forecast. Default: each group's mean return
                on all earlier dates; "zero" uses 0 (a random walk).
    """
    _check_lengths(dates=dates, actual=actual, forecast=forecast, groups=groups)
    y, f = np.asarray(actual, float), np.asarray(forecast, float)
    if isinstance(benchmark, str) and benchmark == "zero":
        b = np.zeros_like(y)
    elif benchmark is None:
        b = _expanding_lagged_mean(y, dates, groups, market_tz)
    else:
        b = np.asarray(benchmark, float)
    ok = np.isfinite(y) & np.isfinite(f) & np.isfinite(b)
    d = np.asarray(_clean_dates(dates, market_tz=market_tz))[ok]
    y, f, b = y[ok], f[ok], b[ok]
    e_m, e_b = (y - f) ** 2, (y - b) ** 2
    cw_adj = e_b - (e_m - (b - f) ** 2)              # Clark-West adjusted difference
    cw = dependent_mean_test(_codes(d)[1], cw_adj, horizon=horizon, n_boot=n_boot,
                             alpha=alpha, seed=seed)
    mse = loss_comparison(d, e_m, e_b, horizon=horizon, n_boot=n_boot, alpha=alpha,
                          seed=seed)
    hit = np.sign(f) == np.sign(y)
    return {"oos_r2": float(1 - e_m.sum() / e_b.sum()) if e_b.sum() > 0 else 0.0,
            "mse": float(e_m.mean()), "mse_benchmark": float(e_b.mean()),
            "direction_hit_rate": float(hit[y != 0].mean()),
            "clark_west": {"mean": cw["estimate"], "p_value": cw["robust_p_one_sided"],
                           "significant": cw["significant_positive"], "notes": cw["notes"]},
            "mse_test": mse, "n_obs": int(ok.sum()),
            "beats_benchmark": bool(cw["significant_positive"])}
