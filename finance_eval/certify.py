"""How good is this model, really? A graded case, pillar by pillar.

No test proves a model will keep working. What can be shown is a ladder of
evidence, each rung harder to fake than the last:

  not_established      the data failed its checks, or no out-of-sample edge
  statistical_edge     the predictions beat honest benchmarks out of sample,
                       robust to dependence (pillar 1)
  backtest_validated   ... and the edge makes money after costs, survives the
                       search that found it, is not a known factor, and holds
                       across subperiods and higher costs (pillars 2-4)
  forward_confirmed    ... and it held on data that arrived after the model
                       was frozen and registered (pillar 5). The strongest
                       claim this package makes, and still not a guarantee.

Pillars
  1 predictive   out-of-sample IC or directional edge (walk-forward, block
                 bootstrap and grouped t-test, plausibility cap); probability
                 and return forecasts must also beat point-in-time benchmarks
  2 economic     Deflated Sharpe ratio of NET returns >= 0.95 given every
                 strategy tried; break-even cost >= 2x the assumed cost
  3 novelty      alpha t-stat >= 3 (Harvey, Liu & Zhu 2016) after point-in-
                 time market, momentum, reversal and low-vol factors (plus
                 any the caller adds); a single series is judged against
                 buying and holding it
  4 robustness   positive net Sharpe in >= 3 of 4 subperiods and at 2x cost;
                 when the variants tried are given, PBO < 0.5 and Hansen's
                 SPA p < alpha
  5 forward      on registered, time-stamped predictions (or rows after the
                 registration date): the predictive test passes and net
                 returns are positive with PSR >= 0.95, over >= 60 periods

Returns are per period, returns[t] = return INTO date t. Predictions at
date t use information up to t's close.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .core import _check_lengths, _clean_dates, dependent_mean_test
from .economic import _wide, backtest, factor_alpha, panel_factors, sharpe_stats
from .forecast import probability_scores, return_forecast_scores
from .hypotheses import signal_return_test
from .overfit import pbo, spa_test
from .verdict import PLAUSIBILITY

__all__ = ["certify_model", "LEVELS", "CLAIMS"]

KINDS = ("signal", "direction", "probability", "return_forecast", "weights")
LEVELS = ("not_established", "statistical_edge", "backtest_validated", "forward_confirmed")

CLAIMS = {
    "not_established": "Do not claim the model works. Fix the data or the model first.",
    "statistical_edge": ("The predictions carry real out-of-sample information. It is "
                         "not shown that trading them makes money after costs."),
    "backtest_validated": ("In a careful backtest the model earns money after costs, beyond "
                           "known factors and the search that found it. Every backtest is "
                           "run by someone who has seen the data: freeze and register the "
                           "model, then forward-test it."),
    "forward_confirmed": ("The model kept its edge on data that arrived after it was frozen. "
                          "This is the strongest evidence available; markets change, so keep "
                          "monitoring it."),
}


def _fwd_returns(dates, groups, returns, horizon, market_tz=None) -> np.ndarray:
    """Compounded return over the next `horizon` periods, per row."""
    R = _wide(dates, groups, returns, market_tz)
    growth = np.log1p(R)
    fwd = np.expm1(growth[::-1].rolling(horizon, min_periods=horizon).sum()[::-1].shift(-1))
    d = _clean_dates(dates, market_tz=market_tz)
    g = np.asarray(groups) if groups is not None else np.zeros(len(d), dtype=int)
    st = fwd.stack(future_stack=True)
    return st.reindex(pd.MultiIndex.from_arrays([d.to_numpy(), g])).to_numpy()


def _score(pred, kind):
    p = np.asarray(pred, dtype=float)
    if kind == "probability":
        return p - 0.5
    if kind == "direction":
        vals = set(np.unique(p[np.isfinite(p)]))
        return np.where(p == 0, -1.0, p) if vals <= {0.0, 1.0} else p
    return p


def _predictive(dates, groups, returns, pred, kind, *, direction, horizon, n_boot, alpha,
                seed, market_tz, n_trials=1):
    """Pillar 1. Returns (passed, details). The bar is alpha / n_trials (Bonferroni)."""
    bar = alpha / max(int(n_trials), 1)
    if kind == "weights":
        bt = backtest(dates, groups, returns, weights=pred, cost_bps=0, holding=1,
                      market_tz=market_tz)
        r = bt["path"]["gross"].to_numpy()
        t = dependent_mean_test(np.arange(len(r)), r, horizon=1, n_boot=n_boot, alpha=alpha,
                                seed=seed)
        ok = bool(t["significant_positive"]) and t["robust_p_one_sided"] <= bar
        return ok, {"test": "mean gross return of the model's positions",
                    "estimate": t["estimate"], "p_value": t["robust_p_one_sided"],
                    "bar": bar, "significant": ok, "notes": t["notes"], "passed": ok}
    fwd = _fwd_returns(dates, groups, returns, horizon, market_tz)
    score = _score(pred, kind)
    res = signal_return_test(dates, score, fwd, groups, horizon=horizon, direction=direction,
                             n_boot=n_boot, alpha=alpha, seed=seed, market_tz=market_tz)
    inf = res["inference"]
    cap = PLAUSIBILITY.get(res["mode"])
    plausible = cap is None or abs(inf["estimate"]) <= cap
    consistent = (res.get("consistency") or 0) >= 0.6
    clears = inf["p_value"] <= bar
    ok = bool(inf["significant"]) and clears and plausible and consistent
    out = {"test": res["metric"], "mode": res["mode"], "estimate": inf["estimate"],
           "ci": [inf["ci_low"], inf["ci_high"]], "p_value": inf["p_value"], "bar": bar,
           "significant": bool(inf["significant"]), "consistency": res.get("consistency"),
           "plausible": plausible, "notes": inf.get("notes", [])}
    if not plausible:
        out["notes"] = out["notes"] + [f"estimate {inf['estimate']:+.3f} exceeds the "
                                       f"plausibility cap {cap}; audit for look-ahead"]
    sign = -1.0 if direction in (-1, "negative") else 1.0
    if kind == "probability":
        p = np.asarray(pred, float) if sign > 0 else 1 - np.asarray(pred, float)
        y = np.where(np.isfinite(fwd), (fwd > 0).astype(float), np.nan)
        ok_rows = np.isfinite(y) & np.isfinite(p)
        ps = probability_scores(np.asarray(_clean_dates(dates, market_tz=market_tz))[ok_rows],
                                y[ok_rows], p[ok_rows], horizon=horizon, n_boot=n_boot,
                                alpha=alpha, seed=seed)
        out["probability"] = {k: ps[k] for k in ("brier", "brier_base_rate", "brier_skill",
                                                  "calibration_error", "beats_base_rate")}
        ok = ok and ps["beats_base_rate"]
    elif kind == "return_forecast":
        rf = return_forecast_scores(dates, fwd, np.asarray(pred, float), groups=groups,
                                    horizon=horizon, n_boot=n_boot, alpha=alpha, seed=seed,
                                    market_tz=market_tz)
        out["return_forecast"] = {"oos_r2": rf["oos_r2"],
                                  "clark_west_p": rf["clark_west"]["p_value"],
                                  "beats_benchmark": rf["beats_benchmark"]}
        ok = ok and rf["beats_benchmark"]
    out["passed"] = ok
    return ok, out


def _positions(kind, pred):
    """(signal, weights) arguments for backtest()."""
    return (None, pred) if kind == "weights" else (_score(pred, kind), None)


def _variant_matrix(variants, dates, groups, returns, kind, direction, cost_bps, delay,
                    holding, market_tz):
    if variants is None:
        return None
    if isinstance(variants, pd.DataFrame):
        return variants
    cols = {}
    for name, pred in variants.items():
        sig, w = _positions(kind, pred)
        bt = backtest(dates, groups, returns, signal=sig, weights=w, direction=direction,
                      cost_bps=cost_bps, delay=delay, holding=holding, market_tz=market_tz,
                      costs_grid=())
        cols[str(name)] = bt["path"]["net"]
    return pd.DataFrame(cols)


def _subperiod_sharpes(net: pd.Series, ppy: int, k: int = 4) -> list:
    chunks = np.array_split(net.to_numpy(), k)
    return [float(c.mean() / c.std(ddof=1) * math.sqrt(ppy)) if c.std(ddof=1) > 0 else 0.0
            for c in chunks]


def certify_model(dates, groups, returns, predictions, *, kind: str = "signal",
                  direction="positive", horizon: int = 1, cost_bps: float = 10.0,
                  delay: int = 0, holding: int | None = None, n_trials: int = 1,
                  variants=None, factors: pd.DataFrame | None = None,
                  forward: dict | None = None, min_forward_periods: int = 60,
                  data_status: str | None = None, data_issues: list | None = None,
                  alpha: float = 0.05, alpha_t_hurdle: float = 3.0, dsr_hurdle: float = 0.95,
                  n_boot: int = 1000, seed: int = 0, market_tz: str | None = None) -> dict:
    """Grade the evidence that a model is good. See the module docstring.

    predictions : the model's OUT-OF-SAMPLE output per row (walk-forward or
                  otherwise never trained on that date). The harness cannot
                  verify this for backtest rows: it is recorded as asserted.
                  Forward rows (pillar 5) are verified by the registry.
    kind        : signal | direction | probability | return_forecast | weights
    n_trials    : strategies or variants tried before this one (>= 1).
    variants    : every variant tried: {name: predictions} on the same rows,
                  or a DataFrame of their per-period net returns.
    forward     : {"dates", "groups", "returns", "predictions"} for the
                  forward period only (from Registry.forward_rows joined to
                  returns, or rows after forward_from re-scored by the
                  registered, hash-verified model).
    """
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    _check_lengths(dates=dates, groups=groups, returns=returns, predictions=predictions)
    holding = int(holding or horizon)
    pillars: dict = {}
    blockers: list = []
    warnings: list = []

    if data_status == "FAIL":
        pillars["data"] = {"passed": False, "issues": data_issues or []}
        blockers.append("data failed its checks: " + "; ".join(data_issues or []))
    else:
        pillars["data"] = {"passed": True, "status": data_status or "NOT RUN",
                           "issues": data_issues or []}

    vm = _variant_matrix(variants, dates, groups, returns, kind, direction, cost_bps, delay,
                         holding, market_tz)
    trial_sr = None
    m = max(int(n_trials), 1)
    if vm is not None:
        vm = vm.dropna()
        trial_sr = (vm.mean() / vm.std(ddof=1)).to_numpy()
        m = max(m, vm.shape[1])

    # pillar 1: predictive ---------------------------------------------------
    p1, det1 = _predictive(dates, groups, returns, predictions, kind, direction=direction,
                           horizon=horizon, n_boot=n_boot, alpha=alpha, seed=seed,
                           market_tz=market_tz, n_trials=m)
    pillars["predictive"] = det1
    if not p1:
        blockers.append("no robust out-of-sample predictive edge" +
                        (f" at the bar p < {alpha / m:.2g} for {m} trials" if m > 1 else ""))

    # pillar 2: economic -----------------------------------------------------
    sig, w = _positions(kind, predictions)
    bt = backtest(dates, groups, returns, signal=sig, weights=w, direction=direction,
                  cost_bps=cost_bps, delay=delay, holding=holding, market_tz=market_tz)
    net = bt["path"]["net"]
    ss = sharpe_stats(net.to_numpy(), bt["periods_per_year"], n_trials=m,
                      trial_sharpes=trial_sr)
    be_ok = bt["break_even_cost_bps"] >= 2 * cost_bps
    p2 = ss["dsr"] >= dsr_hurdle and be_ok and ss["sharpe_ann"] > 0
    pillars["economic"] = {
        "passed": bool(p2), "cost_bps": cost_bps, "net": bt["net"], "gross": bt["gross"],
        "turnover_per_period": bt["turnover_per_period"],
        "break_even_cost_bps": bt["break_even_cost_bps"], "cost_grid": bt["cost_grid"],
        "sharpe": ss, "n_trials": m,
        "first_date": bt["first_date"], "last_date": bt["last_date"]}
    if not p2:
        why = []
        if ss["dsr"] < dsr_hurdle:
            why.append(f"deflated Sharpe {ss['dsr']:.2f} < {dsr_hurdle} with {m} "
                       f"trial{'s' if m > 1 else ''}")
        if not be_ok:
            why.append(f"break-even cost {bt['break_even_cost_bps']:.1f} bps < 2x the "
                       f"assumed {cost_bps:g} bps")
        blockers.append("not shown to make money after costs (" + "; ".join(why or
                        ["net Sharpe not positive"]) + ")")

    # pillar 3: novelty ------------------------------------------------------
    fac = panel_factors(dates, groups, returns, market_tz=market_tz)
    if factors is not None:
        fac = fac.join(factors, how="left")
    fa = factor_alpha(net, fac, bt["periods_per_year"])
    p3 = fa["alpha_t"] >= alpha_t_hurdle
    pillars["novelty"] = {"passed": bool(p3), "hurdle_t": alpha_t_hurdle, **fa}
    if not p3:
        big = [n for n, t in fa["beta_t"].items() if abs(t) >= 3]
        blockers.append(f"alpha t-stat {fa['alpha_t']:.2f} after factors is below "
                        f"{alpha_t_hurdle:g}" + (f"; loads on {', '.join(big)}" if big else ""))

    # pillar 4: robustness ---------------------------------------------------
    subs = _subperiod_sharpes(net, bt["periods_per_year"])
    two_x = backtest(dates, groups, returns, signal=sig, weights=w, direction=direction,
                     cost_bps=2 * cost_bps, delay=delay, holding=holding,
                     market_tz=market_tz, costs_grid=())["net"]["sharpe_ann"]
    late = backtest(dates, groups, returns, signal=sig, weights=w, direction=direction,
                    cost_bps=cost_bps, delay=delay + 1, holding=holding,
                    market_tz=market_tz, costs_grid=())["net"]["sharpe_ann"]
    rob = {"subperiod_sharpes": subs, "positive_subperiods": int(sum(s > 0 for s in subs)),
           "sharpe_at_2x_cost": two_x, "sharpe_with_one_more_period_delay": late}
    p4 = rob["positive_subperiods"] >= 3 and two_x > 0
    if vm is not None and vm.shape[1] >= 2:
        try:
            rob["pbo"] = pbo(vm, n_blocks=16 if len(vm) >= 160 else 8)
            p4 = p4 and rob["pbo"]["pbo"] < 0.5
        except ValueError as exc:
            rob["pbo"] = {"error": str(exc)}
        rob["spa"] = spa_test(vm, n_boot=n_boot, seed=seed)
        p4 = p4 and rob["spa"]["p_spa"] < alpha
    elif m > 1:
        warnings.append(f"{m} trials declared but the variants were not given: PBO and SPA "
                        "not run (the Deflated Sharpe still allows for the trials)")
    if late <= 0:
        warnings.append("the edge disappears if trades are one period late: fragile to "
                        "execution timing")
    rob["passed"] = bool(p4)
    pillars["robustness"] = rob
    if not p4:
        blockers.append("not robust (subperiods, 2x cost, or overfitting across variants)")

    # pillar 5: forward ------------------------------------------------------
    p5 = None
    if forward is not None:
        fd = forward
        n_fwd = len(np.unique(_clean_dates(fd["dates"], market_tz=market_tz)))
        if n_fwd < min_forward_periods:
            pillars["forward"] = {"passed": False, "pending": True, "n_periods": int(n_fwd),
                                  "needed": min_forward_periods}
            warnings.append(f"forward record has {n_fwd} periods; {min_forward_periods} "
                            "needed before it counts")
        else:
            f1, fdet = _predictive(fd["dates"], fd.get("groups"), fd["returns"],
                                   fd["predictions"], kind, direction=direction,
                                   horizon=horizon, n_boot=n_boot, alpha=alpha, seed=seed,
                                   market_tz=market_tz)
            fs, fw = _positions(kind, fd["predictions"])
            fbt = backtest(fd["dates"], fd.get("groups"), fd["returns"], signal=fs, weights=fw,
                           direction=direction, cost_bps=cost_bps, delay=delay,
                           holding=holding, market_tz=market_tz, costs_grid=())
            fss = sharpe_stats(fbt["path"]["net"].to_numpy(), fbt["periods_per_year"])
            p5 = bool(f1 and fss["psr"] >= dsr_hurdle)
            pillars["forward"] = {"passed": p5, "n_periods": int(n_fwd), "predictive": fdet,
                                  "net": fbt["net"], "psr": fss["psr"],
                                  "first_date": fbt["first_date"],
                                  "last_date": fbt["last_date"]}
            if not p5:
                blockers.append("the edge did not hold on the forward record")
    else:
        pillars["forward"] = {"passed": False, "pending": True,
                              "note": "no forward record: register the model and log "
                                      "predictions as they are made"}

    # level ------------------------------------------------------------------
    if not pillars["data"]["passed"] or not p1:
        level = "not_established"
    elif not (p2 and p3 and p4):
        level = "statistical_edge"
    elif not p5:
        level = "backtest_validated"
    else:
        level = "forward_confirmed"
    asserted = ["backtest predictions are out of sample (not verifiable from the data; use "
                "walk_forward_predict or the registry)"]
    return {"level": level, "rank": LEVELS.index(level), "levels": list(LEVELS),
            "claim": CLAIMS[level], "summary": _summary(level, pillars, blockers),
            "blockers": blockers, "warnings": warnings, "asserted": asserted,
            "pillars": pillars,
            "params": {"kind": kind, "direction": str(direction), "horizon": horizon,
                       "holding": holding, "cost_bps": cost_bps, "delay": delay,
                       "n_trials": m, "alpha": alpha, "alpha_t_hurdle": alpha_t_hurdle,
                       "dsr_hurdle": dsr_hurdle}}


def _summary(level, pillars, blockers) -> str:
    name = {"not_established": "Not established", "statistical_edge": "Statistical edge only",
            "backtest_validated": "Validated in backtest",
            "forward_confirmed": "Confirmed forward"}[level]
    parts = []
    pr = pillars.get("predictive", {})
    if "estimate" in pr:
        parts.append(f"{pr.get('test', 'out-of-sample edge')} {pr['estimate']:+.4f}")
    ec = pillars.get("economic", {})
    if ec:
        parts.append(f"net Sharpe {ec['net']['sharpe_ann']:.2f} at {ec['cost_bps']:g} bps "
                     f"(deflated {ec['sharpe']['dsr']:.2f}, {ec['n_trials']} "
                     f"trial{'s' if ec['n_trials'] > 1 else ''})")
    nv = pillars.get("novelty", {})
    if nv:
        parts.append(f"alpha t {nv['alpha_t']:.2f} after factors")
    fw = pillars.get("forward", {})
    if fw.get("n_periods") and not fw.get("pending"):
        parts.append(f"forward {fw['n_periods']} periods, net Sharpe "
                     f"{fw['net']['sharpe_ann']:.2f}")
    text = f"{name}: " + "; ".join(parts) + "."
    if blockers:
        text += " Stopped by: " + blockers[0] + "."
    return text
