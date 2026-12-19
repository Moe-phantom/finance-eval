"""
finance_eval.hypotheses — statistical tests for two kinds of finance hypothesis.

signal_return_test   "Signal S predicts returns over the next h periods."
event_reaction_test  "Returns after event E are abnormal."

Both return a dict with the same inference block (see _inference_block), so
the verdict layer can treat them alike:

    estimate, ci_low, ci_high            stationary block bootstrap
    robust_ci_low, robust_ci_high        grouped t-test (Ibragimov-Mueller)
    p_value                              from the grouped t-test, in the
                                         hypothesised direction
    significant                          both intervals exclude zero on the
                                         hypothesised side
    consistency                          share of time periods agreeing in sign

Conventions
    Dates are observation dates (normalized to midnight). The signal at date
    t must be known by the close of t; use signal_lag if it is published
    later. Forward returns at t cover (t, t + horizon].
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .core import _check_lengths, _clean_dates, dependent_mean_test
from .walkforward import (WalkForwardSpec, walk_forward_evaluate,
                          walk_forward_predict, walk_forward_splits)

__all__ = ["forward_returns", "signal_return_test", "event_reaction_test"]

MIN_CROSS_SECTION = 5           # groups per date needed for a cross-sectional IC


def forward_returns(prices, dates, groups=None, horizon: int = 1) -> np.ndarray:
    """Simple forward return over (t, t + horizon] within each group.

    Rows are matched by position in the group's date order, so a missing date
    makes the 'horizon' span longer in calendar time (data checks flag gaps).
    """
    _check_lengths(prices=prices, dates=dates, groups=groups)
    df = pd.DataFrame({"px": np.asarray(prices, dtype=float),
                       "d": _clean_dates(dates),
                       "g": np.asarray(groups) if groups is not None else 0})
    df["_row"] = np.arange(len(df))
    df = df.sort_values(["g", "d"], kind="mergesort")
    fut = df.groupby("g", sort=False)["px"].shift(-horizon)
    out = np.full(len(df), np.nan)
    out[df["_row"].to_numpy()] = (fut / df["px"] - 1.0).to_numpy()
    return out


def _orient(direction) -> int | None:
    if direction in (None, "auto", 0):
        return None
    if direction in (1, "+", "positive", "up", "higher"):
        return 1
    if direction in (-1, "-", "negative", "down", "lower"):
        return -1
    raise ValueError("direction must be +1/'positive', -1/'negative' or None")


def _pre_event_significant(codes, pre, pre_window, n_boot, alpha, seed, robust_groups):
    """Is the pre-event drift distinguishable from zero (both tests, either side)?

    None when too few event dates have a usable pre-event window to tell.
    """
    ok = np.isfinite(pre)
    if not ok.any():
        return None
    c = np.searchsorted(np.unique(codes[ok]), codes[ok])
    if c.max() + 1 < 20:
        return None
    t = dependent_mean_test(c, pre[ok], horizon=int(pre_window[1]) - int(pre_window[0]) + 1,
                            n_boot=n_boot, alpha=alpha, seed=seed + 1,
                            robust_groups=robust_groups)
    return bool(t["significant_positive"] or t["significant_negative"])


def _inference_block(t: dict, sign: int | None) -> dict:
    """Map dependent_mean_test output onto the shared result schema."""
    p_pos = t["robust_p_one_sided"]
    if sign == 1:
        sig, p = t["significant_positive"], p_pos
    elif sign == -1:
        sig, p = t["significant_negative"], 1.0 - p_pos
    else:
        sig = t["significant_positive"] or t["significant_negative"]
        p = min(1.0, 2.0 * min(p_pos, 1.0 - p_pos))
    keep = ("estimate", "ci_low", "ci_high", "robust_ci_low", "robust_ci_high",
            "mean_block_len", "effective_blocks", "n_obs", "n_dates", "alpha")
    out = {k: t[k] for k in keep}
    out.update(p_value=float(p), significant=bool(sig), notes=list(t["notes"]))
    return out


def _signed_consistency(period_values, sign: int | None) -> float:
    v = np.asarray(period_values, dtype=float)
    v = v[np.isfinite(v)]
    if not v.size:
        return float("nan")
    s = sign if sign is not None else (1 if v.mean() >= 0 else -1)
    return float((s * v > 0).mean())


def _lag_within_group(x, dates, groups, lag: int) -> np.ndarray:
    if lag == 0:
        return np.asarray(x, dtype=float)
    df = pd.DataFrame({"x": np.asarray(x, dtype=float), "d": _clean_dates(dates),
                       "g": np.asarray(groups) if groups is not None else 0})
    df["_row"] = np.arange(len(df))
    df = df.sort_values(["g", "d"], kind="mergesort")
    lagged = df.groupby("g", sort=False)["x"].shift(lag)
    out = np.full(len(df), np.nan)
    out[df["_row"].to_numpy()] = lagged.to_numpy()
    return out


# =============================================================================
# Signal -> return
# =============================================================================

def signal_return_test(dates, signal, fwd_return, groups=None, *,
                       horizon: int = 1, direction=None, signal_lag: int = 0,
                       wf_spec: WalkForwardSpec | None = None,
                       n_boot: int = 1000, alpha: float = 0.05, seed: int = 0,
                       market_tz: str | None = None) -> dict:
    """Does `signal` predict `fwd_return` out of sample?

    Two modes, chosen from the data:

    cross_sectional_ic  (panel, >= 5 groups on a typical date)
        Daily Spearman rank IC between signal and forward return across the
        cross-section. The tested quantity is the mean out-of-sample IC,
        oriented by `direction` (or, if None, by the sign of the mean IC on
        each fold's training dates: the orientation is learned, never peeked).

    directional  (single series or a thin panel)
        Each fold predicts up when the signal is above its training median
        (oriented as above), and the walk-forward benchmark verdict tests
        that against the strongest naive baseline. The tested quantity is the
        accuracy edge over that baseline.

    direction : +1 ("higher signal, higher return"), -1, or None (learned).
    signal_lag: periods to delay the signal within each group, for data
                published after the close of its stamped date.
    """
    _check_lengths(dates=dates, signal=signal, fwd_return=fwd_return, groups=groups)
    sign = _orient(direction)
    d = _clean_dates(dates, market_tz=market_tz)
    s = _lag_within_group(signal, d, groups, signal_lag)
    y = np.asarray(fwd_return, dtype=float)
    g = np.asarray(groups) if groups is not None else np.zeros(len(d), dtype=int)
    spec = wf_spec or WalkForwardSpec(n_folds=5, horizon=horizon,
                                      min_train_dates=max(60, 3 * horizon))
    if spec.horizon != horizon:
        raise ValueError("wf_spec.horizon must equal horizon")

    valid = np.isfinite(s) & np.isfinite(y)
    per_date = pd.Series(valid).groupby(d.to_numpy()).sum()
    typical_cs = float(per_date.median()) if len(per_date) else 0.0
    base = {"test": "signal_return", "horizon": horizon, "signal_lag": signal_lag,
            "direction": {1: "positive", -1: "negative", None: "learned"}[sign],
            "n_rows": int(valid.sum()), "typical_cross_section": typical_cs}

    if typical_cs >= MIN_CROSS_SECTION:
        return {**base, **_ic_mode(d, s, y, valid, sign, spec, horizon, n_boot, alpha, seed)}
    return {**base, **_directional_mode(d, s, y, g, valid, sign, spec, horizon,
                                        n_boot, alpha, seed)}


def _daily_rank_ic(d, s, y, valid) -> pd.Series:
    df = pd.DataFrame({"d": d.to_numpy()[valid], "s": s[valid], "y": y[valid]})
    df["rs"] = df.groupby("d")["s"].rank()
    df["ry"] = df.groupby("d")["y"].rank()
    n = df.groupby("d").size()
    df = df[df["d"].map(n) >= MIN_CROSS_SECTION]
    ic = df.groupby("d")[["rs", "ry"]].apply(lambda x: x["rs"].corr(x["ry"]))
    return ic.dropna().sort_index()


def _ic_mode(d, s, y, valid, sign, spec, horizon, n_boot, alpha, seed) -> dict:
    ic = _daily_rank_ic(d, s, y, valid)
    ic_dates = pd.Series(ic.index)
    folds = walk_forward_splits(ic_dates, spec)
    ic_vals = ic.to_numpy()
    oos_vals, oos_codes, per_fold = [], [], []
    for f in folds:
        o = sign if sign is not None else (1 if ic_vals[f.train_idx].mean() >= 0 else -1)
        oriented = o * ic_vals[f.test_idx]
        oos_vals.append(oriented)
        oos_codes.append(f.test_idx)
        per_fold.append({"fold": f.index, "test": f"{f.test_start.date()} .. {f.test_end.date()}",
                         "orientation": o, "mean_ic": round(float(oriented.mean()), 4),
                         "n_dates": int(f.test_idx.size)})
    v = np.concatenate(oos_vals)
    codes_raw = np.concatenate(oos_codes)
    codes = np.searchsorted(np.unique(codes_raw), codes_raw)
    t = dependent_mean_test(codes, v, horizon=horizon, n_boot=n_boot, alpha=alpha, seed=seed)
    # the oriented IC is tested one-sided (> 0) whether the orientation was
    # given or learned out of sample
    inf = _inference_block(t, 1)
    pf = pd.DataFrame(per_fold)
    sd = float(v.std(ddof=1)) if v.size > 1 else float("nan")
    return {
        "mode": "cross_sectional_ic",
        "metric": "mean out-of-sample rank IC (oriented)",
        "inference": inf,
        "effect": {"mean_ic": float(v.mean()), "ic_ir": float(v.mean() / sd) if sd else float("nan"),
                   "share_dates_ic_positive": float((v > 0).mean()),
                   "orientations": pf["orientation"].tolist()},
        "consistency": _signed_consistency(pf["mean_ic"], 1),
        "per_period": pf.to_dict("records"),
    }


def _directional_mode(d, s, y, g, valid, sign, spec, horizon, n_boot, alpha, seed) -> dict:
    s_f = np.where(valid, s, np.nan)

    def fit_predict(tr, te):
        tr = tr[valid[tr]]
        if tr.size < 10:
            return np.full(te.size, np.nan)
        thr = np.median(s_f[tr])
        if sign is not None:
            o = sign
        else:
            rho = pd.Series(s_f[tr]).corr(pd.Series(y[tr]), method="spearman")
            o = 1 if not np.isfinite(rho) or rho >= 0 else -1
        return o * np.sign(s_f[te] - thr)

    wf = walk_forward_predict(d, fit_predict, spec)
    wf.oos_pred[~valid] = np.nan
    ev = walk_forward_evaluate(d, y, wf, pred_kind="direction", horizon=horizon,
                               n_boot=n_boot, alpha=alpha, seed=seed)
    v, tbl = ev["verdict"], ev["table"]
    row = tbl.loc[tbl["strongest"]].iloc[0]
    sig = bool(row["excludes_0"])
    inf = {"estimate": float(row["edge"]), "ci_low": float(row["ci_low"]),
           "ci_high": float(row["ci_high"]),
           "robust_ci_low": float(row["robust_ci_low"]),
           "robust_ci_high": float(row["robust_ci_high"]),
           "p_value": float(row["robust_p"]), "significant": sig,
           "alpha": alpha, "notes": list(v["reliability_notes"])}
    pf = ev["per_fold"]
    return {
        "mode": "directional",
        "metric": f"accuracy edge over strongest baseline ({v['strongest_baseline']})",
        "inference": inf,
        "effect": {"model_accuracy": v["model_acc"],
                   "strongest_baseline": v["strongest_baseline"],
                   "strongest_baseline_accuracy": v["strongest_baseline_acc"],
                   "edge": v["edge_vs_strongest"]},
        "consistency": ev["fold_consistency"],
        "per_period": pf.to_dict("records"),
        "benchmark_table": tbl.drop(columns=["strongest"]).to_dict("records"),
    }


# =============================================================================
# Event -> reaction (event study with matched non-event controls)
# =============================================================================

def event_reaction_test(dates, groups, returns, event_dates, event_groups=None, *,
                        window: tuple[int, int] = (1, 5), direction=None,
                        event_sign=None, benchmark: str = "auto",
                        match_radius: int = 60, min_controls: int = 5,
                        pre_window: tuple[int, int] = (-5, -1),
                        n_boot: int = 1000, alpha: float = 0.05, seed: int = 0,
                        robust_groups: int = 4,
                        market_tz: str | None = None) -> dict:
    """Are returns after events abnormal, relative to matched non-event dates?

    dates, groups, returns : long-format per-period returns; returns[t] is the
                             return INTO date t (close t-1 to close t).
    event_dates            : one date per event. A non-trading date maps to the
                             next trading date.
    event_groups           : the group each event concerns; None for market-
                             wide events (applied to every group).
    window                 : event-time window (start, end), inclusive, in
                             observation dates. (1, 5) sums returns over the
                             five periods after the event date, so an event
                             released after the close is not credited with
                             that day's move.
    event_sign             : optional +1/-1 per event (e.g. surprise sign);
                             reactions are multiplied by it before averaging.
    benchmark              : "market" subtracts the equal-weighted return of the
                             other groups that day; "raw" uses returns as is;
                             "auto" picks "market" for group-specific events on
                             a panel of >= 5 groups, else "raw".

    Each event's effect is its window return minus the mean window return of
    the same group on matched control dates: dates within +/- match_radius
    whose window overlaps no event window of that group. Matching on group
    and time removes the group's drift and the local market regime.

    Inference is over event DATES (events on the same day move together):
    stationary block bootstrap with blocks at least the window length, plus
    the grouped t-test. A pre-event window effect is reported as a
    diagnostic: a large one suggests anticipation, leakage or mis-dated events.
    """
    _check_lengths(dates=dates, groups=groups, returns=returns)
    if event_groups is not None:
        _check_lengths(event_dates=event_dates, event_groups=event_groups)
    if event_sign is not None:
        _check_lengths(event_dates=event_dates, event_sign=event_sign)
    w0, w1 = int(window[0]), int(window[1])
    if w1 < w0:
        raise ValueError("window end must be >= start")
    sign = _orient(direction)

    d = _clean_dates(dates, market_tz=market_tz)
    wide = (pd.DataFrame({"d": d, "g": np.asarray(groups),
                          "r": np.asarray(returns, dtype=float)})
            .pivot_table(index="d", columns="g", values="r", aggfunc="first")
            .sort_index())
    u = wide.index.to_numpy()
    cols = list(wide.columns)
    R = wide.to_numpy(dtype=float)
    T, G = R.shape
    market_wide = event_groups is None

    if benchmark == "auto":
        benchmark = "market" if (not market_wide and G >= MIN_CROSS_SECTION) else "raw"
    if benchmark == "market":
        if market_wide:
            raise ValueError("benchmark='market' would subtract a market-wide event's "
                             "own effect; use benchmark='raw' for market-wide events")
        if G < 2:
            raise ValueError("benchmark='market' needs at least 2 groups")
        tot = np.nansum(R, axis=1, keepdims=True)
        cnt = np.isfinite(R).sum(axis=1, keepdims=True)
        loo = (tot - np.nan_to_num(R)) / np.maximum(cnt - np.isfinite(R), 1)
        AR = R - loo
    elif benchmark == "raw":
        AR = R
    else:
        raise ValueError("benchmark must be 'auto', 'market' or 'raw'")

    # O(1) window sums that are invalid if any value in the window is missing
    cs = np.vstack([np.zeros((1, G)), np.cumsum(np.nan_to_num(AR), axis=0)])
    cn = np.vstack([np.zeros((1, G)), np.cumsum(~np.isfinite(AR), axis=0)])

    def window_sum(t_idx, gj, a, b):
        lo, hi = t_idx + a, t_idx + b
        if lo < 0 or hi >= T:
            return np.nan
        if cn[hi + 1, gj] - cn[lo, gj] > 0:
            return np.nan
        return cs[hi + 1, gj] - cs[lo, gj]

    ev_d = _clean_dates(event_dates, market_tz=market_tz).to_numpy()
    ev_t = np.searchsorted(u, ev_d, side="left")           # next trading date
    n_events_in = len(ev_t)
    if market_wide:
        ev_g = np.repeat(np.arange(G), n_events_in)
        ev_t = np.tile(ev_t, G)
        ev_s = np.tile(np.ones(n_events_in) if event_sign is None
                       else np.asarray(event_sign, dtype=float), G)
    else:
        col_pos = {c: j for j, c in enumerate(cols)}
        eg = list(event_groups)
        unknown = sorted({str(x) for x in eg if x not in col_pos})
        if unknown:
            raise ValueError(f"event groups not in the returns data: {unknown[:5]}")
        ev_g = np.array([col_pos[x] for x in eg])
        ev_s = (np.ones(n_events_in) if event_sign is None
                else np.asarray(event_sign, dtype=float))

    # A control date c (window [c+w0, c+w1]) is blocked if its window overlaps
    # the event's window [t+w0, t+w1] or pre-window [t+p0, t+p1], or c == t.
    p0, p1 = int(pre_window[0]), int(pre_window[1])
    lo_off = min(-(w1 - w0), p0 - w1, 0)
    hi_off = max(w1 - w0, p1 - w0, 0)
    blocked = np.zeros((T, G), dtype=bool)
    for t_idx, gj in zip(ev_t, ev_g):
        if t_idx >= T:
            continue
        blocked[max(0, t_idx + lo_off):min(T, t_idx + hi_off + 1), gj] = True

    effects, pre_effects, eff_codes = [], [], []
    raw_car, ctrl_car = [], []
    dropped = {"outside_data": 0, "missing_returns": 0, "too_few_controls": 0}
    for t_idx, gj, sg in zip(ev_t, ev_g, ev_s):
        if t_idx >= T:
            dropped["outside_data"] += 1
            continue
        car = window_sum(t_idx, gj, w0, w1)
        if not np.isfinite(car):
            dropped["missing_returns"] += 1
            continue
        lo_c, hi_c = max(0, t_idx - match_radius), min(T - 1, t_idx + match_radius)
        ctrl = []
        for c in range(lo_c, hi_c + 1):
            if blocked[c, gj]:
                continue
            x = window_sum(c, gj, w0, w1)
            if np.isfinite(x):
                ctrl.append(x)
        if len(ctrl) < min_controls:
            dropped["too_few_controls"] += 1
            continue
        cm = float(np.mean(ctrl))
        effects.append(sg * (car - cm))
        raw_car.append(sg * car)
        ctrl_car.append(sg * cm)
        pre = window_sum(t_idx, gj, pre_window[0], pre_window[1])
        pre_effects.append(sg * pre if np.isfinite(pre) else np.nan)
        eff_codes.append(t_idx)

    n_used = len(effects)
    base = {"test": "event_reaction", "window": [w0, w1], "benchmark": benchmark,
            "market_wide_events": market_wide,
            "direction": {1: "positive", -1: "negative", None: "two-sided"}[sign],
            "n_events_input": n_events_in, "n_event_rows": len(ev_t),
            "n_used": n_used, "dropped": dropped}
    codes_raw = np.asarray(eff_codes)
    n_dates = len(np.unique(codes_raw)) if n_used else 0
    if n_dates < 20:
        raise ValueError(
            f"only {n_dates} distinct usable event dates ({n_used} event rows); "
            f"need >= 20 for inference. Dropped: {dropped}")
    codes = np.searchsorted(np.unique(codes_raw), codes_raw)
    t = dependent_mean_test(codes, np.asarray(effects), horizon=w1 - w0 + 1,
                            n_boot=n_boot, alpha=alpha, seed=seed,
                            robust_groups=robust_groups)
    inf = _inference_block(t, sign)
    pre = np.asarray(pre_effects, dtype=float)
    per_events = pd.Series(codes).value_counts()
    notes = list(inf["notes"])
    if per_events.max() > 1:
        notes.append(f"events cluster on dates (up to {int(per_events.max())} per date); "
                     "inference is by event date, so clustered events count once per date")
    inf["notes"] = notes
    pre_sig = _pre_event_significant(codes, pre, pre_window, n_boot, alpha, seed, robust_groups)
    return {
        **base,
        "metric": "mean abnormal window return vs matched control dates",
        "inference": inf,
        "effect": {"mean_effect": float(np.mean(effects)),
                   "mean_event_window_return": float(np.mean(raw_car)),
                   "mean_control_window_return": float(np.mean(ctrl_car)),
                   "pre_event_effect": float(np.nanmean(pre)) if np.isfinite(pre).any() else float("nan"),
                   "pre_event_significant": pre_sig,
                   "share_events_in_direction": float(
                       (np.asarray(effects) * (sign or np.sign(np.mean(effects)) or 1) > 0).mean())},
        "consistency": _signed_consistency(t["group_means"], sign if sign is not None else
                                           (1 if t["estimate"] >= 0 else -1)),
        "per_period": [{"period": i, "mean_effect": round(m, 6)}
                       for i, m in enumerate(t["group_means"])],
    }
