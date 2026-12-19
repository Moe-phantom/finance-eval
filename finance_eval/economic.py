"""Economic value of a signal or a model's positions, net of costs.

A statistically real edge can still lose money after costs, or be a known
factor in disguise. This module answers three questions:

  backtest()       What does trading it earn, net of costs and turnover?
  sharpe_stats()   Is the Sharpe ratio distinguishable from zero once its
                   skew, fat tails, autocorrelation and the number of
                   strategies tried are allowed for? (Probabilistic and
                   Deflated Sharpe ratio, Bailey & Lopez de Prado 2012, 2014.)
  factor_alpha()   Is anything left after regressing on point-in-time
                   factors built from the same data (market, momentum,
                   short-term reversal, low volatility)? Newey-West t-stat.

Conventions (as in hypotheses.py): returns[t] is the return INTO date t
(close t-1 to close t). A position decided with information at date t earns
returns[t + 1 + delay]. Weights are per (date, group); a single series uses
group 0.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats

from .core import _check_lengths, _clean_dates

__all__ = ["backtest", "signal_weights", "sharpe_stats", "expected_max_sharpe",
           "effective_n", "factor_alpha", "panel_factors", "newey_west_ols",
           "periods_per_year", "max_drawdown"]

EULER_GAMMA = 0.5772156649015329
DEFAULT_COSTS_BPS = (0.0, 5.0, 10.0, 25.0, 50.0)


# ----------------------------------------------------------------------------
# panel helpers
# ----------------------------------------------------------------------------

def _wide(dates, groups, values, market_tz=None) -> pd.DataFrame:
    """Long arrays -> date x group frame (NaN where missing)."""
    d = _clean_dates(dates, market_tz=market_tz)
    g = np.asarray(groups) if groups is not None else np.zeros(len(d), dtype=int)
    df = pd.DataFrame({"d": d.to_numpy(), "g": g, "v": np.asarray(values, dtype=float)})
    if df.duplicated(["d", "g"]).any():
        raise ValueError("duplicate (date, group) rows")
    return df.pivot(index="d", columns="g", values="v").sort_index()


def periods_per_year(index) -> int:
    """252 for daily, 52 weekly, 12 monthly, 4 quarterly (from the median gap)."""
    idx = pd.DatetimeIndex(index)
    if len(idx) < 3:
        return 252
    gap = float(np.median(np.diff(idx.values).astype("timedelta64[D]").astype(float)))
    if gap <= 1.6:
        return 252
    if gap <= 8:
        return 52
    if gap <= 35:
        return 12
    return 4


def signal_weights(signal_wide: pd.DataFrame, *, direction=1, min_cross_section: int = 5,
                   gross: float = 1.0) -> pd.DataFrame:
    """Turn a signal into dollar-neutral weights, decided per date.

    Panel (>= min_cross_section names that day): demeaned cross-sectional rank,
    scaled so the absolute weights sum to `gross` (long gross/2, short gross/2).
    Thin cross-section or a single series: sign of the signal, split equally.
    Only the signal on that date is used, so the weights are point in time.
    """
    sign = 1 if direction in (1, "positive", None) else -1
    s = signal_wide * sign
    n = s.notna().sum(axis=1)
    rank = s.rank(axis=1)
    dm = rank.sub(rank.mean(axis=1), axis=0)
    w_rank = dm.div(dm.abs().sum(axis=1).replace(0, np.nan), axis=0) * gross
    w_sign = np.sign(s).div(n.replace(0, np.nan), axis=0) * gross
    use_rank = (n >= min_cross_section).to_numpy()[:, None]
    return pd.DataFrame(np.where(use_rank, w_rank, w_sign), index=s.index,
                        columns=s.columns).fillna(0.0)


# ----------------------------------------------------------------------------
# backtest
# ----------------------------------------------------------------------------

def _run(weights: pd.DataFrame, rets: pd.DataFrame, cost_bps: float, delay: int,
         holding: int) -> pd.DataFrame:
    w = weights.reindex(index=rets.index, columns=rets.columns).fillna(0.0)
    if holding > 1:                                   # overlapping portfolios
        w = w.rolling(holding, min_periods=1).mean()
    w = w.shift(delay).fillna(0.0)                   # execution delay
    r = rets.fillna(0.0)                             # missing return: earns 0
    gross = (w.shift(1) * r).sum(axis=1)              # weights at t earn r[t+1]
    turnover = w.diff().abs().sum(axis=1)
    turnover.iloc[0] = w.iloc[0].abs().sum()
    cost = turnover.shift(1).fillna(0.0) * cost_bps / 1e4
    out = pd.DataFrame({"gross": gross, "cost": cost, "net": gross - cost,
                        "turnover": turnover.shift(1).fillna(0.0)})
    live = w.shift(1).abs().sum(axis=1) > 0
    first = np.flatnonzero(live.to_numpy())
    return out.iloc[first[0]:] if first.size else out.iloc[0:0]


def backtest(dates, groups, returns, *, signal=None, weights=None, direction="positive",
             cost_bps: float = 10.0, delay: int = 0, holding: int = 1,
             min_cross_section: int = 5, market_tz: str | None = None,
             costs_grid=DEFAULT_COSTS_BPS) -> dict:
    """Trade a signal (or given weights) and report what it earns.

    signal     : score per (date, group), known at that date's close.
    weights    : alternatively, the model's own target weights per row.
    cost_bps   : one-way cost per unit of turnover, in basis points.
    delay      : extra periods between the signal and the trade (0 = trade
                 at the close of the signal date; 1 = next period).
    holding    : hold each day's portfolio for this many periods (overlapping).
    """
    if (signal is None) == (weights is None):
        raise ValueError("pass exactly one of signal or weights")
    _check_lengths(dates=dates, groups=groups, returns=returns, signal=signal, weights=weights)
    rets = _wide(dates, groups, returns, market_tz)
    if signal is not None:
        w = signal_weights(_wide(dates, groups, signal, market_tz), direction=direction,
                           min_cross_section=min_cross_section)
    else:
        w = _wide(dates, groups, weights, market_tz).fillna(0.0)
    ppy = periods_per_year(rets.index)
    path = _run(w, rets, cost_bps, delay, holding)
    if len(path) < 30:
        raise ValueError(f"only {len(path)} trading periods; need >= 30")
    gross_mean = float(path["gross"].mean())
    to = float(path["turnover"].mean())
    grid = []
    for c in costs_grid:
        p = _run(w, rets, c, delay, holding)["net"]
        grid.append({"cost_bps": float(c), "sharpe_ann": _ann_sharpe(p, ppy),
                     "return_ann": float(p.mean() * ppy)})
    return {
        "periods_per_year": ppy,
        "n_periods": int(len(path)),
        "first_date": str(path.index[0].date()),
        "last_date": str(path.index[-1].date()),
        "cost_bps": float(cost_bps),
        "delay": int(delay),
        "holding": int(holding),
        "gross": summarize(path["gross"], ppy),
        "net": summarize(path["net"], ppy),
        "turnover_per_period": to,
        "break_even_cost_bps": float(gross_mean / to * 1e4) if to > 0 else float("inf"),
        "cost_grid": grid,
        "path": path,
        "weights": w,
    }


def _ann_sharpe(r, ppy) -> float:
    r = np.asarray(r, dtype=float)
    sd = r.std(ddof=1) if r.size > 1 else 0.0
    return float(r.mean() / sd * math.sqrt(ppy)) if sd > 0 else 0.0


def max_drawdown(r) -> float:
    eq = np.cumprod(1.0 + np.asarray(r, dtype=float))
    peak = np.maximum.accumulate(eq)
    return float((eq / peak - 1.0).min()) if eq.size else 0.0


def summarize(r, ppy: int) -> dict:
    r = np.asarray(r, dtype=float)
    return {"return_ann": float(r.mean() * ppy),
            "vol_ann": float(r.std(ddof=1) * math.sqrt(ppy)),
            "sharpe_ann": _ann_sharpe(r, ppy),
            "max_drawdown": max_drawdown(r),
            "hit_rate": float((r > 0).mean())}


# ----------------------------------------------------------------------------
# Sharpe inference
# ----------------------------------------------------------------------------

def effective_n(r) -> float:
    """Sample size discounted for positive autocorrelation (Bartlett weights).

    Negative autocorrelation is not allowed to inflate it beyond n.
    """
    r = np.asarray(r, dtype=float)
    n = r.size
    if n < 10:
        return float(n)
    L = max(1, int(4 * (n / 100) ** (2 / 9)))
    x = r - r.mean()
    v = x @ x
    if v == 0:
        return float(n)
    s = sum((1 - k / (L + 1)) * (x[k:] @ x[:-k]) / v for k in range(1, L + 1))
    return float(n / max(1.0 + 2.0 * s, 1.0))


def expected_max_sharpe(n_trials: int, sr_var: float) -> float:
    """Expected maximum of n_trials Sharpe estimates when all true Sharpes are 0."""
    if n_trials <= 1:
        return 0.0
    z1 = stats.norm.ppf(1 - 1 / n_trials)
    z2 = stats.norm.ppf(1 - 1 / (n_trials * math.e))
    return float(math.sqrt(sr_var) * ((1 - EULER_GAMMA) * z1 + EULER_GAMMA * z2))


def sharpe_stats(r, periods_per_year: int = 252, *, n_trials: int = 1,
                 trial_sharpes=None, benchmark_sr_ann: float = 0.0) -> dict:
    """Probabilistic and Deflated Sharpe ratio for a return series.

    n_trials       : how many strategies or variants were tried to find this
                     one (from the ledger or the variant set). 1 = no search.
    trial_sharpes  : per-period Sharpe of each variant tried, if known; their
                     variance sets the deflation. Otherwise the sampling
                     variance of one Sharpe estimate is used.
    PSR = P(true Sharpe > benchmark); DSR = P(true Sharpe > the best Sharpe
    expected from n_trials worthless strategies). Both allow for skew, fat
    tails and autocorrelation.
    """
    r = np.asarray(r, dtype=float)
    r = r[np.isfinite(r)]
    n = r.size
    if n < 30:
        raise ValueError(f"need >= 30 periods, got {n}")
    sd = r.std(ddof=1)
    sr = float(r.mean() / sd) if sd > 0 else 0.0
    skew = float(stats.skew(r)) if sd > 0 else 0.0
    kurt = float(stats.kurtosis(r, fisher=False)) if sd > 0 else 3.0
    n_eff = effective_n(r)
    var_sr = max((1 - skew * sr + (kurt - 1) / 4 * sr ** 2) / max(n_eff - 1, 1), 1e-12)
    se = math.sqrt(var_sr)
    bench = benchmark_sr_ann / math.sqrt(periods_per_year)
    psr = float(stats.norm.cdf((sr - bench) / se))
    m = max(int(n_trials), 1)
    if trial_sharpes is not None and len(trial_sharpes) > 1:
        tv = float(np.var(np.asarray(trial_sharpes, dtype=float), ddof=1))
        m = max(m, len(trial_sharpes))
    else:
        tv = var_sr
    sr0 = expected_max_sharpe(m, tv)
    dsr = float(stats.norm.cdf((sr - sr0) / se))
    return {"sharpe_ann": sr * math.sqrt(periods_per_year),
            "sharpe_se_ann": se * math.sqrt(periods_per_year),
            "n_periods": int(n), "effective_n": n_eff,
            "skew": skew, "kurtosis": kurt,
            "psr": psr, "n_trials": m,
            "deflation_hurdle_ann": sr0 * math.sqrt(periods_per_year),
            "dsr": dsr}


# ----------------------------------------------------------------------------
# factor alpha
# ----------------------------------------------------------------------------

def newey_west_ols(y, X, lags: int | None = None) -> dict:
    """OLS with an intercept and Newey-West (Bartlett) standard errors."""
    y = np.asarray(y, dtype=float)
    X = np.column_stack([np.ones(len(y)), np.asarray(X, dtype=float).reshape(len(y), -1)])
    ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
    y, X = y[ok], X[ok]
    n, k = X.shape
    if n <= k + 10:
        raise ValueError("too few observations for the regression")
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    e = y - X @ beta
    L = lags if lags is not None else max(1, int(4 * (n / 100) ** (2 / 9)))
    u = X * e[:, None]
    S = u.T @ u
    for j in range(1, L + 1):
        G = u[j:].T @ u[:-j]
        S += (1 - j / (L + 1)) * (G + G.T)
    cov = XtX_inv @ S @ XtX_inv * n / (n - k)
    se = np.sqrt(np.maximum(np.diag(cov), 0))
    ss_tot = ((y - y.mean()) ** 2).sum()
    return {"beta": beta, "se": se, "t": beta / np.where(se > 0, se, np.nan),
            "r2": float(1 - (e @ e) / ss_tot) if ss_tot > 0 else 0.0, "n": int(n), "lags": L}


def panel_factors(dates, groups, returns, *, market_tz: str | None = None,
                  min_cross_section: int = 5) -> pd.DataFrame:
    """Point-in-time factor returns built from the panel itself.

    market     equal-weighted average return
    momentum   long past winners, short losers (lookback up to 252 periods,
               skipping the most recent 21; shorter when the history is short)
    reversal   long last week's losers, short its winners (5 periods)
    low_vol    long low trailing volatility (60 periods), short high
    Each factor portfolio is formed only from returns up to date t and earns
    returns[t + 1], like the strategy itself. A single series gets market only.
    """
    rets = _wide(dates, groups, returns, market_tz)
    out = pd.DataFrame(index=rets.index)
    out["market"] = rets.mean(axis=1)
    if rets.shape[1] < min_cross_section:
        return out
    T = len(rets)
    look = min(252, max(20, T // 4))
    skip = min(21, max(1, look // 12))
    logr = np.log1p(rets.fillna(0.0))
    sigs = {
        "momentum": logr.rolling(look - skip, min_periods=(look - skip) // 2).sum().shift(skip),
        "reversal": -logr.rolling(5, min_periods=3).sum(),
        "low_vol": -rets.rolling(60, min_periods=30).std(),
    }
    for name, s in sigs.items():
        w = signal_weights(s.where(rets.notna()), direction=1,
                           min_cross_section=min_cross_section)
        out[name] = (w.shift(1) * rets.fillna(0.0)).sum(axis=1)
    return out


def factor_alpha(strategy: pd.Series, factors: pd.DataFrame, periods_per_year: int = 252,
                 lags: int | None = None) -> dict:
    """Regress strategy returns on factor returns; is the intercept positive?"""
    df = pd.concat([strategy.rename("_y"), factors], axis=1, join="inner").dropna()
    names = [c for c in df.columns if c != "_y" and df[c].std() > 0]
    reg = newey_west_ols(df["_y"].to_numpy(), df[names].to_numpy(), lags=lags)
    a, se, t = float(reg["beta"][0]), float(reg["se"][0]), float(reg["t"][0])
    return {"alpha_ann": a * periods_per_year, "alpha_t": t,
            "alpha_p_one_sided": float(stats.norm.sf(t)) if np.isfinite(t) else 1.0,
            "betas": {n: float(b) for n, b in zip(names, reg["beta"][1:])},
            "beta_t": {n: float(x) for n, x in zip(names, reg["t"][1:])},
            "r2": reg["r2"], "n_periods": reg["n"], "nw_lags": reg["lags"],
            "factors": names, "se_ann": se * periods_per_year}
