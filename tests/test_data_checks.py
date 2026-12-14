import numpy as np
import pandas as pd
import pytest

from finance_eval.data_checks import check_data, detect_schema


def status(rep, needle):
    return next(c for c in rep.checks if needle in c["check"])["status"]


@pytest.fixture
def clean():
    rng = np.random.default_rng(0)
    n, k = 800, 15
    days = pd.bdate_range("2016-01-01", periods=n)
    rows = []
    for j in range(k):
        end = n if j % 3 else n - 200 - 10 * j          # a third of names delist
        px = 50 * np.exp(np.cumsum(rng.normal(0, .015, end)))
        rows.append(pd.DataFrame({"Date": days[:end], "Ticker": f"T{j}", "Close": px,
                                  "momentum": rng.normal(size=end)}))
    return pd.concat(rows, ignore_index=True)


def test_schema_detected(clean):
    s = detect_schema(clean)
    assert s == {"date": "Date", "group": "Ticker", "price": "Close", "return": None,
                 "signals": ["momentum"], "published": None}


def test_clean_data_passes(clean):
    rep = check_data(clean)
    assert rep.status == "PASS", str(rep)
    assert rep.summary["frequency"] == "daily" and rep.summary["groups_leaving"] == 5


def test_duplicates_fail(clean):
    rep = check_data(pd.concat([clean, clean.iloc[:3]]))
    assert status(rep, "duplicate") == "FAIL" and rep.status == "FAIL"


def test_unadjusted_split_warns(clean):
    df = clean.copy()
    m = (df["Ticker"] == "T1") & (df["Date"] >= "2018-01-02")
    df.loc[m, "Close"] /= 2.0
    rep = check_data(df)
    assert status(rep, "split") == "WARN"
    assert "T1 2018-01-02 (2-for-1 split)" in next(c for c in rep.checks if "split" in c["check"])["detail"]


def test_survivorship_warns():
    rng = np.random.default_rng(1)
    days = pd.bdate_range("2015-01-01", periods=1000)
    df = pd.concat([pd.DataFrame({"date": days, "ticker": f"T{j}",
                                  "close": 10 * np.exp(np.cumsum(rng.normal(0, .01, 1000)))})
                    for j in range(12)])
    assert status(check_data(df), "survivorship") == "WARN"


def test_forward_shifted_return_column_fails(clean):
    df = clean.sort_values(["Ticker", "Date"]).copy()
    own = df.groupby("Ticker")["Close"].pct_change()
    df["ret"] = df.groupby("Ticker")["Close"].pct_change().groupby(df["Ticker"]).shift(-1)
    rep = check_data(df, signal_cols=["momentum"])
    assert status(rep, "forward-shifted") == "FAIL"
    df["ret"] = own
    assert status(check_data(df, signal_cols=["momentum"]), "forward-shifted") == "PASS"


def test_signal_with_future_return_fails_and_strong_signal_warns(clean):
    df = clean.sort_values(["Ticker", "Date"]).copy()
    fut = df.groupby("Ticker")["Close"].pct_change().groupby(df["Ticker"]).shift(-1)
    df["leaky"] = fut
    assert status(check_data(df), "near-copies") == "FAIL"
    df = df.drop(columns="leaky")
    df["too_good"] = fut + np.random.default_rng(0).normal(0, fut.std() * 1.5, len(df))
    rep = check_data(df)
    assert status(rep, "near-copies") == "WARN"


def test_publication_lag_detected():
    days = pd.bdate_range("2020-01-01", periods=300)
    df = pd.DataFrame({"date": days, "eps": np.arange(300.0),
                       "release_date": days + pd.offsets.BDay(3)})
    rep = check_data(df)
    assert status(rep, "as-of") == "FAIL" and rep.suggested_signal_lag == 3


def test_gaps_stale_and_tz():
    days = pd.bdate_range("2020-01-01", periods=300)
    keep = np.r_[0:100, 130:300]                          # a 6-week hole
    px = np.r_[np.linspace(10, 20, 150), np.full(20, 20.0), np.linspace(20, 25, 130)][keep]
    df = pd.DataFrame({"date": days[keep], "close": px})
    rep = check_data(df)
    assert status(rep, "gaps") == "WARN" and status(rep, "stale") == "WARN"
    tz = pd.DataFrame({"date": pd.date_range("2020-01-01", periods=50, tz="UTC"),
                       "close": np.linspace(1, 2, 50)})
    assert check_data(tz).status == "FAIL"
    assert check_data(tz, market_tz="UTC").status in ("PASS", "WARN")


def test_no_date_column():
    assert check_data(pd.DataFrame({"a": [1, 2]})).status == "FAIL"


def test_to_dict_is_json_serialisable(clean):
    import json
    json.dumps(check_data(clean).to_dict())
