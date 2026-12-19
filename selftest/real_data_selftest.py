"""Self-test finance_eval on real prices and on outside models.

Three kinds of check, all on the SAME real price panel:

1. Known-answer controls. The right verdict is known in advance, so a wrong one
   is a bug in the tool, not a fact about markets:
     noise_signal    random numbers                 -> must be not_supported
     leak_next_day   tomorrow's return as "signal"  -> must be caught (data FAIL)
     planted_effect  real prices with a small known
                     effect added to the returns    -> should be supported or weak
     placebo_events  random market-wide event dates -> must be not_supported
   Controls are not written to the ledger, so they do not raise the bar for
   the real hypotheses.

2. Real hypotheses (answer unknown): short-term reversal, 12-1 momentum, low
   volatility. Recorded in a fresh ledger, so each one raises the bar for the
   next, as it would for an agent.

3. Outside models, graded with certify:
     - two scikit-learn models trained walk-forward inside this script
     - any model you bring: a CSV of its out-of-sample predictions
       (--predictions FILE --prediction-col COL), keyed by date and ticker.

Usage
    pip install -e . yfinance
    python selftest/real_data_selftest.py --yahoo                  # 30 US large caps
    python selftest/real_data_selftest.py --csv my_prices.csv      # your own panel
    python selftest/real_data_selftest.py --yahoo \\
        --predictions my_model_preds.csv --prediction-col score    # your model
    python selftest/real_data_selftest.py --synthetic --fast       # offline smoke test

Price CSV: long format, one row per (date, ticker), with an adjusted close
column (names are auto-detected: date / ticker / adj_close or close).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile

import numpy as np
import pandas as pd

from finance_eval.agent import certify, test_hypothesis
from finance_eval.walkforward import WalkForwardSpec, walk_forward_predict

DEFAULT_TICKERS = ("AAPL MSFT AMZN GOOGL JPM JNJ XOM PG V UNH HD KO PEP MRK CVX "
                   "WMT BAC PFE CSCO ORCL INTC T VZ MCD NKE DIS IBM CAT MMM GS").split()

TIER_RANK = {"not_supported": 0, "weak": 1, "supported": 2}


# --------------------------------------------------------------------------- data
def load_yahoo(tickers, start, end) -> pd.DataFrame:
    try:
        import yfinance as yf
    except ImportError:
        sys.exit("yfinance is not installed: pip install yfinance (or use --csv)")
    raw = yf.download(list(tickers), start=start, end=end, auto_adjust=True,
                      progress=False, group_by="column")
    close = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]]
    df = (close.stack().rename("close").reset_index()
          .rename(columns={"Date": "date", "Ticker": "ticker", "level_1": "ticker"}))
    return df[["date", "ticker", "close"]]


def load_csv(path) -> pd.DataFrame:
    df = pd.read_csv(path)
    low = {c.lower(): c for c in df.columns}
    d = next(low[c] for c in ("date", "datetime", "timestamp", "as_of") if c in low)
    g = next(low[c] for c in ("ticker", "symbol", "asset", "permno", "isin") if c in low)
    p = next(low[c] for c in ("adj_close", "adjclose", "adjusted_close", "close", "price")
             if c in low)
    return df.rename(columns={d: "date", g: "ticker", p: "close"})[["date", "ticker", "close"]]


def load_synthetic(n_days=1500, n_names=30, seed=0) -> pd.DataFrame:
    r = np.random.default_rng(seed)
    days = pd.bdate_range("2015-01-02", periods=n_days)
    ret = r.normal(0.0003, 0.01, (n_days, 1)) + r.normal(0, 0.015, (n_days, n_names))
    px = 100 * np.exp(np.cumsum(ret, axis=0))
    return pd.DataFrame({"date": np.repeat(days, n_names),
                         "ticker": np.tile([f"S{i:02d}" for i in range(n_names)], n_days),
                         "close": px.ravel()})


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna(subset=["close"]).copy()
    df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None).dt.normalize()
    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)
    g = df.groupby("ticker")["close"]
    df["r1"] = g.pct_change()
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("ticker")
    lc = np.log(df["close"])
    df["past_5d"] = lc - g["close"].shift(5).pipe(np.log)
    df["past_21d"] = lc - g["close"].shift(21).pipe(np.log)
    df["mom_12_1"] = g["close"].shift(21).pipe(np.log) - g["close"].shift(252).pipe(np.log)
    df["vol_60d"] = g["r1"].transform(lambda s: s.rolling(60, min_periods=40).std())
    df["reversal_5d"] = -df["past_5d"]
    df["low_vol"] = -df["vol_60d"]
    return df


def forward_ret(df: pd.DataFrame, h: int) -> pd.Series:
    return df.groupby("ticker")["close"].shift(-h) / df["close"] - 1


# --------------------------------------------------------------------------- controls
def planted_prices(df: pd.DataFrame, beta: float, seed: int, rho: float = 0.97):
    """Real returns plus beta * yesterday's persistent random signal, re-priced.

    The effect size is known (beta per unit of signal per day), so the tool
    should find it; the noise is the market's own.
    """
    r = np.random.default_rng(seed)
    out = df[["date", "ticker", "close", "r1"]].copy()
    sig = np.empty(len(out))
    for _, idx in out.groupby("ticker").indices.items():
        e = r.normal(size=idx.size)
        s = np.empty(idx.size)
        s[0] = e[0]
        for t in range(1, idx.size):
            s[t] = rho * s[t - 1] + np.sqrt(1 - rho ** 2) * e[t]
        sig[idx] = s
    out["planted"] = sig
    prev = out.groupby("ticker")["planted"].shift(1)
    new_r = out["r1"].fillna(0) + beta * prev.fillna(0)
    out["close"] = out.groupby("ticker")["close"].transform("first") * \
        (1 + new_r).groupby(out["ticker"]).cumprod()
    return out[["date", "ticker", "close", "planted"]]


def run_controls(df: pd.DataFrame, n_boot: int, beta: float, seed: int) -> list[dict]:
    rows = []
    rng = np.random.default_rng(seed)
    base = df[["date", "ticker", "close"]].copy()

    noise = base.assign(noise=rng.normal(size=len(base)))
    out = test_hypothesis(noise, hypothesis="random numbers predict returns",
                          test="signal_return", signal_col="noise", horizon=1,
                          direction="positive", n_boot=n_boot, seed=seed)
    rows.append(_control("noise_signal", out, ok=lambda o: _tier(o) == "not_supported",
                         expect="not_supported"))

    leak = base.assign(peek=forward_ret(df, 1))
    out = test_hypothesis(leak, hypothesis="tomorrow's return predicts tomorrow's return",
                          test="signal_return", signal_col="peek", horizon=1,
                          direction="positive", n_boot=n_boot, seed=seed)
    rows.append(_control(
        "leak_next_day", out, expect="not_supported, data FAIL",
        ok=lambda o: _tier(o) == "not_supported" and o["data_check"]["status"] == "FAIL"))

    planted = planted_prices(df, beta=beta, seed=seed)
    out = test_hypothesis(planted, hypothesis=f"planted effect beta={beta}",
                          test="signal_return", signal_col="planted", horizon=1,
                          direction="positive", n_boot=n_boot, seed=seed)
    rows.append(_control("planted_effect", out, expect="supported (weak = low power)",
                         ok=lambda o: TIER_RANK.get(_tier(o), -1) >= 1))

    dates = np.sort(base["date"].unique())
    ev = pd.DataFrame({"date": rng.choice(dates[100:-100], size=40, replace=False)})
    out = test_hypothesis(base, hypothesis="random dates move the market",
                          test="event_reaction", events=ev, window=(1, 5),
                          direction="negative", n_boot=n_boot, seed=seed)
    rows.append(_control("placebo_events", out, ok=lambda o: _tier(o) == "not_supported",
                         expect="not_supported"))
    return rows


# --------------------------------------------------------------------------- real tests
REAL_HYPOTHESES = [
    ("reversal_5d", 5, "Last week's losers beat last week's winners over the next week"),
    ("mom_12_1", 21, "12-1 month winners beat losers over the next month"),
    ("low_vol", 21, "Low-volatility stocks beat high-volatility stocks over the next month"),
]


def run_real(df: pd.DataFrame, ledger: str, n_boot: int, seed: int) -> list[dict]:
    rows = []
    for col, h, text in REAL_HYPOTHESES:
        data = df[["date", "ticker", "close", col]]
        out = test_hypothesis(data, hypothesis=text, test="signal_return", signal_col=col,
                              horizon=h, direction="positive", ledger=ledger,
                              session="selftest", n_boot=n_boot, seed=seed)
        rows.append(_summary(col, out))
    return rows


# --------------------------------------------------------------------------- models
FEATURES = ["past_5d", "past_21d", "mom_12_1", "vol_60d"]


def sklearn_models(df: pd.DataFrame, horizon: int):
    """Two outside models trained walk-forward; returns {name: oos predictions}."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    X = df[FEATURES].to_numpy()
    y = forward_ret(df, horizon).to_numpy()
    spec = WalkForwardSpec(n_folds=5, min_train_dates=300, horizon=horizon, embargo=5)
    makers = {
        "ridge": lambda: make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
        "gbm": lambda: HistGradientBoostingRegressor(max_iter=150, max_depth=3,
                                                     learning_rate=0.05, random_state=0),
    }
    preds = {}
    for name, make in makers.items():
        def fit_predict(tr, te, make=make):
            ok = np.isfinite(X[tr]).all(1) & np.isfinite(y[tr])
            m = make().fit(X[tr][ok], y[tr][ok])
            p = np.full(te.size, np.nan)
            fin = np.isfinite(X[te]).all(1)
            p[fin] = m.predict(X[te][fin])
            return p
        preds[name] = walk_forward_predict(df["date"], fit_predict, spec).oos_pred
    return preds


def run_models(df: pd.DataFrame, ledger: str, n_boot: int, seed: int, cost_bps: float,
               ext_path: str | None, ext_col: str | None, ext_horizon: int) -> list[dict]:
    rows = []
    h = 5
    preds = sklearn_models(df, h)
    data = df[["date", "ticker", "close"]].copy()
    for k, v in preds.items():
        data[f"model_{k}"] = v
    variants = ",".join(f"model_{k}" for k in preds)
    for k in preds:
        out = certify(data.dropna(subset=[f"model_{k}"]), prediction_col=f"model_{k}",
                      kind="signal", horizon=h, cost_bps=cost_bps, n_trials=len(preds),
                      variant_cols=variants, ledger=ledger, session="selftest",
                      n_boot=n_boot, seed=seed)
        rows.append(_cert(f"sklearn_{k}", out))

    if ext_path:
        ext = pd.read_csv(ext_path)
        low = {c.lower(): c for c in ext.columns}
        d = next(low[c] for c in ("date", "as_of", "datetime") if c in low)
        g = next(low[c] for c in ("ticker", "symbol", "asset", "permno", "isin") if c in low)
        ext = ext.rename(columns={d: "date", g: "ticker"})
        ext["date"] = pd.to_datetime(ext["date"]).dt.tz_localize(None).dt.normalize()
        ext["ticker"] = ext["ticker"].astype(str)
        merged = df[["date", "ticker", "close"]].merge(
            ext[["date", "ticker", ext_col]], on=["date", "ticker"], how="inner")
        if merged.empty:
            sys.exit(f"{ext_path}: no (date, ticker) rows match the price data")
        out = certify(merged, prediction_col=ext_col, kind="signal", horizon=ext_horizon,
                      cost_bps=cost_bps, ledger=ledger, session="selftest",
                      n_boot=n_boot, seed=seed)
        rows.append(_cert(f"external:{ext_col}", out))
    return rows


# --------------------------------------------------------------------------- reporting
def _tier(o):
    return o.get("verdict", {}).get("tier") if o.get("status") == "ok" else "error"


def _summary(name, o):
    if o.get("status") != "ok":
        return {"name": name, "tier": "error", "summary": o.get("error"),
                "data": o.get("data_check", {}).get("status")}
    return {"name": name, "tier": o["verdict"]["tier"], "summary": o["verdict"]["summary"],
            "data": o["data_check"]["status"], "issues": o["data_check"]["issues"][:3]}


def _control(name, o, *, ok, expect):
    row = _summary(name, o)
    row["expect"] = expect
    row["pass"] = bool(ok(o)) if o.get("status") == "ok" else False
    return row


def _cert(name, o):
    if o.get("status") != "ok":
        return {"name": name, "level": "error", "summary": o.get("error")}
    c = o["certification"]
    return {"name": name, "level": c["level"], "summary": c["summary"],
            "blockers": c.get("blockers", [])[:3]}


def print_report(controls, real, models, ledger):
    print("\n=== 1. Known-answer controls (a FAIL here is a bug in the tool) ===")
    for r in controls:
        flag = "PASS" if r["pass"] else "FAIL"
        print(f"[{flag}] {r['name']:<16} got {r['tier']:<14} expected {r['expect']}")
        print(f"       data={r['data']}  {r['summary']}")
    print("\n=== 2. Real hypotheses (answer unknown; ledger raises the bar each time) ===")
    for r in real:
        print(f"{r['name']:<14} {r['tier']:<14} data={r['data']}")
        print(f"       {r['summary']}")
    print("\n=== 3. Outside models (certify) ===")
    for r in models:
        print(f"{r['name']:<22} {r['level']}")
        print(f"       {r['summary']}")
        for b in r.get("blockers", []):
            print(f"       - {b}")
    print(f"\nLedger: {ledger}")
    n_fail = sum(not r["pass"] for r in controls)
    print("Controls: all passed." if n_fail == 0 else f"Controls: {n_fail} FAILED.")
    return n_fail


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--yahoo", action="store_true", help="download prices with yfinance")
    src.add_argument("--csv", help="long-format price CSV (date, ticker, close)")
    src.add_argument("--synthetic", action="store_true", help="offline random-walk panel")
    ap.add_argument("--tickers", default=" ".join(DEFAULT_TICKERS))
    ap.add_argument("--start", default="2014-01-01")
    ap.add_argument("--end", default="2025-01-01")
    ap.add_argument("--predictions", help="CSV of an outside model's out-of-sample "
                                          "predictions: date, ticker, <prediction-col>")
    ap.add_argument("--prediction-col")
    ap.add_argument("--prediction-horizon", type=int, default=1,
                    help="days ahead the outside model predicts")
    ap.add_argument("--planted-beta", type=float, default=0.0015,
                    help="size of the planted effect (daily return per unit signal)")
    ap.add_argument("--cost-bps", type=float, default=10.0)
    ap.add_argument("--ledger", help="SQLite ledger path (default: a fresh temp file)")
    ap.add_argument("--fast", action="store_true", help="300 bootstrap draws, not 1000")
    ap.add_argument("--json", help="also write the full report as JSON here")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    if a.predictions and not a.prediction_col:
        ap.error("--predictions needs --prediction-col")

    if a.yahoo:
        raw = load_yahoo(a.tickers.split(), a.start, a.end)
    elif a.csv:
        raw = load_csv(a.csv)
    else:
        raw = load_synthetic(seed=a.seed)
    df = add_features(prepare(raw))
    print(f"Panel: {df['ticker'].nunique()} tickers, {df['date'].nunique()} dates, "
          f"{df['date'].min().date()} to {df['date'].max().date()}")

    ledger = a.ledger or os.path.join(tempfile.mkdtemp(prefix="fe_selftest_"), "ledger.sqlite")
    n_boot = 300 if a.fast else 1000
    controls = run_controls(df, n_boot, a.planted_beta, a.seed)
    real = run_real(df, ledger, n_boot, a.seed)
    models = run_models(df, ledger, n_boot, a.seed, a.cost_bps, a.predictions,
                        a.prediction_col, a.prediction_horizon)
    n_fail = print_report(controls, real, models, ledger)
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"controls": controls, "real": real, "models": models}, f,
                      indent=2, default=str)
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
