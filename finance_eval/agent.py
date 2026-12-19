"""
finance_eval.agent — one call for agents: test a hypothesis, get a verdict.

    from finance_eval.agent import test_hypothesis
    out = test_hypothesis(df, hypothesis="High insider buying predicts 20-day returns",
                          test="signal_return", signal_col="insider_buy", horizon=20,
                          direction="positive", ledger="mantis_ledger.sqlite")
    out["verdict"]["tier"]      # "supported" | "weak" | "not_supported"
    out["verdict"]["summary"]   # one sentence, safe to quote to a user

Pipeline: load -> check_data -> build the outcome -> run the test -> count
earlier tests on the same outcome data (ledger) -> verdict -> record -> JSON.

The output is JSON-safe (no NaN, no numpy types). `agent_guidance` states
what an agent may and may not claim from it.
"""

from __future__ import annotations

import json
import math
import os

import numpy as np
import pandas as pd

from .core import _clean_dates
from .data_checks import check_data
from .hypotheses import event_reaction_test, forward_returns, signal_return_test
from .ledger import Ledger, dataset_fingerprint
from .verdict import make_verdict

__all__ = ["test_hypothesis", "check_dataset", "review_family", "load_table",
           "certify", "register_model", "log_predictions", "AGENT_GUIDANCE",
           "CERTIFY_GUIDANCE"]

AGENT_GUIDANCE = (
    "Describe this hypothesis as supported by the data ONLY if verdict.tier is "
    "'supported'. For 'weak', say the evidence is suggestive but not reliable and give "
    "the first reason. For 'not_supported', say the data does not support it. Quote "
    "verdict.summary rather than restating numbers. Never cite the effect size without "
    "its confidence interval. Every test you run is counted; testing many variants of "
    "an idea raises the bar for all of them, so do not retry with small changes to get "
    "a better tier."
)

TEST_TYPES = ("signal_return", "event_reaction")


def load_table(source) -> pd.DataFrame:
    """DataFrame, or a path to .csv / .parquet / .json."""
    if isinstance(source, pd.DataFrame):
        return source
    path = os.fspath(source)
    ext = os.path.splitext(path)[1].lower()
    if ext in (".csv", ".txt"):
        return pd.read_csv(path)
    if ext in (".parquet", ".pq"):
        return pd.read_parquet(path)
    if ext == ".json":
        return pd.read_json(path)
    raise ValueError(f"unsupported file type {ext!r}; use .csv, .parquet or .json")


def _open_ledger(ledger) -> Ledger | None:
    if ledger is None or isinstance(ledger, Ledger):
        return ledger
    return Ledger(os.fspath(ledger))


def _clean_json(obj):
    """Round-trip through JSON: numpy -> python, NaN/inf -> None, tuples -> lists."""
    def default(o):
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.bool_):
            return bool(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)

    def scrub(x):
        if isinstance(x, float) and not math.isfinite(x):
            return None
        if isinstance(x, dict):
            return {str(k): scrub(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [scrub(v) for v in x]
        return x
    return scrub(json.loads(json.dumps(obj, default=default)))


def _period_returns(df, schema) -> np.ndarray:
    """Per-period simple return INTO each row's date, within group."""
    d = _clean_dates(df[schema["date"]])
    g = df[schema["group"]].astype(str).to_numpy() if schema["group"] else np.zeros(len(df))
    frame = pd.DataFrame({"d": d.to_numpy(), "g": g, "_row": np.arange(len(df))})
    if schema["price"]:
        frame["v"] = pd.to_numeric(df[schema["price"]], errors="coerce").to_numpy()
        frame = frame.sort_values(["g", "d"], kind="mergesort")
        r = frame.groupby("g", sort=False)["v"].pct_change()
    elif schema["return"]:
        r = pd.Series(pd.to_numeric(df[schema["return"]], errors="coerce").to_numpy())
        frame = frame.assign(v=r.to_numpy())
        r = frame["v"]
    else:
        raise ValueError("data needs a price column or a per-period return column")
    out = np.full(len(df), np.nan)
    out[frame["_row"].to_numpy()] = r.to_numpy()
    return out


def _forward_from_period(ret, df, schema, horizon) -> np.ndarray:
    d = _clean_dates(df[schema["date"]])
    g = df[schema["group"]].astype(str).to_numpy() if schema["group"] else np.zeros(len(df))
    frame = pd.DataFrame({"d": d.to_numpy(), "g": g, "r": ret, "_row": np.arange(len(df))})
    frame = frame.sort_values(["g", "d"], kind="mergesort")
    logr = np.log1p(frame["r"])
    fwd = (logr.groupby(frame["g"], sort=False)
               .transform(lambda s: s[::-1].rolling(horizon, min_periods=horizon).sum()[::-1]
                          .shift(-1)))
    out = np.full(len(df), np.nan)
    out[frame["_row"].to_numpy()] = np.expm1(fwd.to_numpy())
    return out


def check_dataset(data, **kw) -> dict:
    """Data checks only (no test is recorded)."""
    return _clean_json(check_data(load_table(data), **kw).to_dict())


def test_hypothesis(
    data, *, hypothesis: str, test: str,
    date_col=None, group_col=None, price_col=None, return_col=None, published_col=None,
    signal_col=None, horizon: int = 1, direction=None, signal_lag: int | None = None,
    events=None, event_date_col: str | None = None, event_group_col: str | None = None,
    event_sign_col: str | None = None, window=(1, 5), benchmark: str = "auto",
    ledger=None, session: str | None = None, alpha: float = 0.05,
    n_boot: int = 1000, seed: int = 0, market_tz: str | None = None,
) -> dict:
    """Test one hypothesis end to end. See module docstring.

    test="signal_return"  needs signal_col; horizon in observation dates;
                          direction "positive", "negative" or None (learned).
    test="event_reaction" needs events: a table (or path) with a date column
                          and, for stock-specific events, a group column.
    signal_lag=None uses the publication delay found by the data checks
    (0 if there is no publication-date column).
    """
    if test not in TEST_TYPES:
        raise ValueError(f"test must be one of {TEST_TYPES}")
    df = load_table(data)
    if test == "signal_return" and not signal_col:
        raise ValueError("signal_return needs signal_col")
    signals = [signal_col] if signal_col else []
    rep = check_data(df, date_col=date_col, group_col=group_col, price_col=price_col,
                     return_col=return_col, signal_cols=signals,
                     published_col=published_col, market_tz=market_tz)
    report = rep.to_dict()
    schema = rep.schema
    lag_used = rep.suggested_signal_lag if signal_lag is None else int(signal_lag)
    failures, warnings, resolved = [], [], []
    for c in rep.checks:
        text = f"{c['check']}: {c['detail']}"
        if (c["status"] == "FAIL" and test == "signal_return"
                and c.get("suggested_signal_lag") and lag_used >= c["suggested_signal_lag"]):
            # the publication delay is handled by lagging the signal
            resolved.append(f"{c['check']}: publication delay of {c['suggested_signal_lag']} "
                            f"observation dates handled by testing with signal_lag={lag_used}")
        elif c["status"] == "FAIL":
            failures.append(text)
        elif c["status"] == "WARN":
            warnings.append(text)
    data_status = "FAIL" if failures else ("WARN" if warnings or resolved else "PASS")
    issues = failures + warnings
    data_block = {"status": data_status, "raw_status": rep.status, "schema": schema,
                  "summary": rep.summary, "issues": issues, "resolved": resolved}
    dates_ok = any(c["check"].startswith("Dates parse") and c["status"] == "PASS"
                   for c in rep.checks)
    if not dates_ok:
        return _clean_json({"status": "error", "error": "dates could not be read",
                            "data_check": report})

    ret = _period_returns(df, schema)
    g = df[schema["group"]].astype(str).to_numpy() if schema["group"] else None
    dates = df[schema["date"]]
    dataset_id = dataset_fingerprint(dates, np.nan_to_num(ret, nan=0.0), g)
    led = _open_ledger(ledger)
    m = (led.family_size(dataset_id) if led else 0) + 1

    params = {"horizon": horizon, "direction": direction, "signal_col": signal_col,
              "signal_lag": lag_used, "window": list(window), "benchmark": benchmark,
              "alpha": alpha}
    try:
        if test == "signal_return":
            if schema["price"]:
                fwd = forward_returns(df[schema["price"]], dates, g, horizon=horizon)
            else:
                fwd = _forward_from_period(ret, df, schema, horizon)
            result = signal_return_test(dates, pd.to_numeric(df[signal_col], errors="coerce"),
                                        fwd, g, horizon=horizon, direction=direction,
                                        signal_lag=lag_used, n_boot=n_boot, alpha=alpha,
                                        seed=seed, market_tz=market_tz)
        else:
            if events is None:
                raise ValueError("event_reaction needs events")
            ev = load_table(events)
            ecol = event_date_col or next(
                (c for c in ev.columns if str(c).lower() in ("date", "event_date", "datetime")),
                ev.columns[0])
            gcol = event_group_col or (schema["group"] if schema["group"] in ev.columns else None)
            if g is None and gcol is not None:
                raise ValueError("events name a group but the data has no group column")
            result = event_reaction_test(
                dates, g if g is not None else np.zeros(len(df), dtype=int), ret,
                ev[ecol], ev[gcol].astype(str) if gcol else None, window=tuple(window),
                direction=direction, benchmark=benchmark,
                event_sign=ev[event_sign_col] if event_sign_col else None,
                n_boot=n_boot, alpha=alpha, seed=seed, market_tz=market_tz)
    except ValueError as exc:
        return _clean_json({"status": "error", "error": str(exc), "dataset_id": dataset_id,
                            "data_check": data_block,
                            "note": "nothing was recorded; fix the input and retry"})

    if data_status == "FAIL":
        verdict = make_verdict(result, family_size=m, alpha=alpha, data_status="FAIL",
                               data_issues=failures, data_warnings=warnings + resolved)
    else:
        verdict = make_verdict(result, family_size=m, alpha=alpha, data_status=data_status,
                               data_issues=warnings + resolved)
    test_id = None
    if led:
        test_id = led.record(dataset_id=dataset_id, test_type=test, result=_clean_json(result),
                             verdict=_clean_json(verdict), hypothesis=hypothesis,
                             params=params, session=session)
    return _clean_json({
        "status": "ok",
        "test_id": test_id,
        "dataset_id": dataset_id,
        "hypothesis": hypothesis,
        "test": test,
        "params": params,
        "verdict": verdict,
        "result": result,
        "data_check": data_block,
        "agent_guidance": AGENT_GUIDANCE,
    })


def review_family(dataset_id: str, ledger, alpha: float = 0.05) -> dict:
    """Every hypothesis tested on this data, re-checked with Holm."""
    led = _open_ledger(ledger)
    rev = led.family_review(dataset_id, alpha=alpha)
    return _clean_json({"dataset_id": dataset_id, "n_tests": int(len(rev)),
                        "still_supported": int(rev["holds_now"].sum()) if len(rev) else 0,
                        "tests": rev.to_dict("records")})


# ----------------------------------------------------------------------------
# model certification and forward testing
# ----------------------------------------------------------------------------

CERTIFY_GUIDANCE = (
    "Report the model's evidence as certification.level and quote certification.summary "
    "and certification.claim. 'forward_confirmed' is the only level that supports saying "
    "the model has held up on new data; 'backtest_validated' means promising in a careful "
    "backtest, not proven; 'statistical_edge' means it predicts but is not shown to make "
    "money; 'not_established' means do not claim it works. Never quote a backtest Sharpe "
    "without its deflated Sharpe and the number of trials."
)


def _registry(registry):
    from .registry import Registry
    if registry is None or isinstance(registry, Registry):
        return registry
    return Registry(os.fspath(registry))


def certify(data, *, prediction_col: str | None = None, kind: str = "signal",
            direction="positive", horizon: int = 1, cost_bps: float = 10.0,
            delay: int = 0, n_trials: int = 1, variant_cols=None,
            registry=None, model_id: int | None = None, artifact=None,
            date_col=None, group_col=None, price_col=None, return_col=None,
            ledger=None, session: str | None = None, min_forward_periods: int = 60,
            n_boot: int = 1000, seed: int = 0, market_tz: str | None = None) -> dict:
    """Grade the evidence that a model is good (finance_eval.certify), as JSON.

    prediction_col : the model's out-of-sample predictions for the backtest.
    registry, model_id : a registered model; its time-stamped predictions on
                     dates from forward_from on are the forward record, and the
                     backtest uses only earlier rows.
    artifact       : the model file now in use; checked against the registered
                     hash.
    variant_cols   : columns holding the predictions of every other variant
                     tried (for PBO, SPA and the Deflated Sharpe).
    """
    from .certify import certify_model
    df = load_table(data)
    if prediction_col is None and registry is None:
        raise ValueError("pass prediction_col, or a registry and model_id")
    variant_cols = ([c.strip() for c in variant_cols.split(",") if c.strip()]
                    if isinstance(variant_cols, str) else list(variant_cols or []))
    sigs = [prediction_col] if prediction_col and kind != "weights" else []
    rep = check_data(df, date_col=date_col, group_col=group_col, price_col=price_col,
                     return_col=return_col, signal_cols=sigs, market_tz=market_tz)
    schema = rep.schema
    if schema["date"] is None:
        return _clean_json({"status": "error", "error": "no date column found",
                            "data_check": rep.to_dict()})
    failures = [f"{c['check']}: {c['detail']}" for c in rep.checks if c["status"] == "FAIL"]
    warnings = [f"{c['check']}: {c['detail']}" for c in rep.checks if c["status"] == "WARN"]
    ret = _period_returns(df, schema)
    dates = pd.Series(_clean_dates(df[schema["date"]], market_tz=market_tz).to_numpy())
    g = df[schema["group"]].astype(str).to_numpy() if schema["group"] else None
    dataset_id = dataset_fingerprint(dates, np.nan_to_num(ret, nan=0.0), g)

    reg = _registry(registry)
    forward, reg_info = None, None
    back = np.ones(len(df), dtype=bool)
    if reg is not None:
        if model_id is None:
            raise ValueError("a registry needs model_id")
        m = reg.get(int(model_id))
        reg_info = {"model_id": m["id"], "name": m["name"], "registered_at": m["registered_at"],
                    "forward_from": m["forward_from"], "kind": m["kind"]}
        if artifact is not None:
            reg_info["artifact_verified"] = bool(reg.verify_artifact(int(model_id), artifact))
        kind = m["kind"] if kind == "signal" and m["kind"] != "signal" else kind
        start = pd.Timestamp(m["forward_from"])
        back = (dates < start).to_numpy()
        rows = reg.forward_rows(int(model_id))
        key = pd.DataFrame({"as_of": dates, "grp": g if g is not None else "0"})
        fwd_pred = key.merge(rows[["as_of", "grp", "value"]], on=["as_of", "grp"],
                             how="left")["value"].to_numpy()
        fmask = (~back) & np.isfinite(ret)
        reg_info["forward_predictions_logged"] = int(len(rows))
        if fmask.any() and np.isfinite(fwd_pred[fmask]).any():
            forward = {"dates": dates[fmask].to_numpy(),
                       "groups": None if g is None else g[fmask],
                       "returns": ret[fmask], "predictions": fwd_pred[fmask]}
    pred = (pd.to_numeric(df[prediction_col], errors="coerce").to_numpy()
            if prediction_col else np.full(len(df), np.nan))
    keep = back & np.isfinite(ret)
    variants = ({c: pd.to_numeric(df[c], errors="coerce").to_numpy()[keep]
                 for c in variant_cols} if variant_cols else None)
    led = _open_ledger(ledger)
    if led:
        n_trials = max(int(n_trials), led.family_size(dataset_id) + 1)
    try:
        cert = certify_model(dates[keep].to_numpy(), None if g is None else g[keep], ret[keep],
                             pred[keep], kind=kind, direction=direction, horizon=horizon,
                             cost_bps=cost_bps, delay=delay, n_trials=n_trials,
                             variants=variants, forward=forward,
                             min_forward_periods=min_forward_periods,
                             data_status="FAIL" if failures else ("WARN" if warnings else "PASS"),
                             data_issues=failures or warnings, n_boot=n_boot, seed=seed,
                             market_tz=market_tz)
    except ValueError as exc:
        return _clean_json({"status": "error", "error": str(exc), "dataset_id": dataset_id,
                            "data_check": {"status": rep.status, "issues": failures + warnings}})
    if reg_info and reg_info.get("artifact_verified") is False:
        cert["warnings"].insert(0, "the model file does not match the registered hash: "
                                   "the forward record belongs to a different model")
        if cert["level"] == "forward_confirmed":
            cert["level"] = "backtest_validated"
            cert["claim"] = "Model file changed since registration; forward evidence void."
    test_id = None
    if led:
        ec = cert["pillars"]["economic"]
        test_id = led.record(
            dataset_id=dataset_id, test_type="certify",
            result={"inference": {"estimate": ec["net"]["sharpe_ann"],
                                  "p_value": 1 - ec["sharpe"]["dsr"]}},
            verdict={"tier": cert["level"], "family_size": n_trials},
            hypothesis=f"model {prediction_col or reg_info['name']} is good",
            params=cert["params"], session=session)
    return _clean_json({"status": "ok", "test_id": test_id, "dataset_id": dataset_id,
                        "registry": reg_info, "certification": cert,
                        "data_check": {"status": rep.status, "issues": failures + warnings},
                        "agent_guidance": CERTIFY_GUIDANCE})


def register_model(registry, name: str, *, spec: dict | None = None, artifact=None,
                   kind: str = "signal", notes: str = "") -> dict:
    """Freeze a model for forward testing. Forward evidence starts tomorrow."""
    reg = _registry(registry)
    mid = reg.register(name, spec=spec, artifact=artifact, kind=kind, notes=notes)
    return _clean_json({"status": "ok", **reg.get(mid)})


def log_predictions(registry, model_id: int, data, *, prediction_col: str,
                    date_col=None, group_col=None) -> dict:
    """Append a registered model's predictions (time-stamped now; late ones never count)."""
    reg = _registry(registry)
    df = load_table(data)
    dcol = date_col or next((c for c in df.columns if str(c).lower() in
                             ("date", "as_of", "datetime", "timestamp")), df.columns[0])
    gcol = group_col if group_col is not None else next(
        (c for c in df.columns if str(c).lower() in ("ticker", "symbol", "group", "asset",
                                                     "permno", "isin")), None)
    out = reg.log_predictions(int(model_id), df[dcol], df[gcol] if gcol else None,
                              pd.to_numeric(df[prediction_col], errors="coerce"))
    return _clean_json({"status": "ok", "model_id": int(model_id), **out})
