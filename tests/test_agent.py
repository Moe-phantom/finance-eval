import asyncio
import json

import numpy as np
import pandas as pd
import pytest

from finance_eval import agent
from finance_eval.ledger import Ledger


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    """A 30-stock daily panel with one real signal, one noise signal and real events."""
    rng = np.random.default_rng(0)
    root = tmp_path_factory.mktemp("data")
    n, k = 700, 30
    days = pd.bdate_range("2017-01-01", periods=n)
    good = rng.normal(size=(n, k))
    R = rng.normal(0, .01, (n, 1)) + rng.normal(0, .018, (n, k))
    R[1:] += 0.004 * good[:-1]                    # good signal predicts next-day return
    ev_t = rng.integers(60, n - 60, 150)
    ev_g = rng.integers(0, k, 150)
    for t, j in zip(ev_t, ev_g):
        R[t + 1:t + 4, j] += 0.004
    px = 40 * np.exp(np.cumsum(R, axis=0))
    df = pd.DataFrame({"date": np.repeat(days, k), "ticker": np.tile([f"S{j}" for j in range(k)], n),
                       "close": px.ravel(), "good_signal": good.ravel(),
                       "noise_signal": rng.normal(size=n * k)})
    df.to_csv(root / "panel.csv", index=False)
    pd.DataFrame({"date": days[ev_t], "ticker": [f"S{j}" for j in ev_g]}).to_csv(
        root / "events.csv", index=False)
    bad = pd.concat([df, df.iloc[:5]])
    bad.to_csv(root / "dupes.csv", index=False)
    return root


def run(files, ledger, **kw):
    return agent.test_hypothesis(files / "panel.csv", ledger=ledger, n_boot=300, **kw)


def test_real_signal_supported_noise_not(files, tmp_path):
    led = str(tmp_path / "l.sqlite")
    out = run(files, led, hypothesis="good predicts", test="signal_return",
              signal_col="good_signal", direction="positive")
    assert out["status"] == "ok" and out["verdict"]["tier"] == "supported", out["verdict"]
    assert out["result"]["mode"] == "cross_sectional_ic"
    json.dumps(out)                                       # strict JSON, no NaN
    out2 = run(files, led, hypothesis="noise predicts", test="signal_return",
               signal_col="noise_signal")
    assert out2["verdict"]["tier"] == "not_supported"
    assert out2["verdict"]["family_size"] == 2 and out2["dataset_id"] == out["dataset_id"]


def test_event_hypothesis(files, tmp_path):
    out = run(files, str(tmp_path / "l.sqlite"), hypothesis="events lift returns",
              test="event_reaction", events=files / "events.csv", window=(1, 3),
              direction="positive")
    assert out["status"] == "ok", out
    assert out["result"]["benchmark"] == "market"
    assert out["verdict"]["tier"] in ("supported", "weak")
    assert out["result"]["effect"]["mean_effect"] > 0.005


def test_family_grows_across_test_types_and_review(files, tmp_path):
    led = str(tmp_path / "l.sqlite")
    ids = set()
    for col in ("good_signal", "noise_signal"):
        ids.add(run(files, led, hypothesis=col, test="signal_return", signal_col=col)["dataset_id"])
    ev = run(files, led, hypothesis="ev", test="event_reaction", events=files / "events.csv")
    ids.add(ev["dataset_id"])
    assert len(ids) == 1 and ev["verdict"]["family_size"] == 3
    rev = agent.review_family(ev["dataset_id"], led)
    assert rev["n_tests"] == 3


def test_bad_data_blocks_and_errors_are_not_recorded(files, tmp_path):
    led = str(tmp_path / "l.sqlite")
    out = agent.test_hypothesis(files / "dupes.csv", hypothesis="x", test="signal_return",
                                signal_col="good_signal", ledger=led, n_boot=200)
    assert out["verdict"]["tier"] == "not_supported"
    assert "data failed checks" in out["verdict"]["reasons"][0]
    err = run(files, led, hypothesis="x", test="event_reaction", events=None)
    assert err["status"] == "error"
    assert Ledger(led).family_size(err["dataset_id"]) == 0


def test_check_dataset(files):
    rep = agent.check_dataset(files / "panel.csv")
    assert rep["schema"]["group"] == "ticker" and rep["status"] in ("PASS", "WARN")


def test_mcp_server_lists_and_calls_tools(files, tmp_path, monkeypatch):
    pytest.importorskip("mcp")
    monkeypatch.setenv("FINANCE_EVAL_LEDGER", str(tmp_path / "mcp.sqlite"))
    monkeypatch.setenv("FINANCE_EVAL_DATA_DIR", str(files))
    from finance_eval import mcp_server

    async def go():
        tools = {t.name for t in await mcp_server.mcp.list_tools()}
        assert tools == {"check_dataset", "test_signal_hypothesis",
                         "test_event_hypothesis", "review_hypothesis_family",
                         "certify_model", "register_model", "log_predictions"}
        res = await mcp_server.mcp.call_tool("test_signal_hypothesis", {
            "path": "panel.csv", "hypothesis": "good predicts", "signal_col": "good_signal",
            "direction": "positive"})
        return res
    res = asyncio.run(go())
    text = json.dumps(res, default=str)
    assert "supported" in text
    with pytest.raises(ValueError, match="outside"):
        mcp_server._resolve("/etc/passwd")


@pytest.fixture(scope="module")
def lagged(tmp_path_factory):
    """Quarterly scores stamped at period end but published 30 trading days later."""
    rng = np.random.default_rng(3)
    n, k = 600, 20
    days = pd.bdate_range("2018-01-01", periods=n)
    R = rng.normal(0, .01, (n, 1)) + rng.normal(0, .015, (n, k))
    score, filed = np.zeros((n, k)), np.empty(n, dtype=object)
    for s in range(0, n, 63):
        score[s:s + 63] = R[s + 1:s + 31].sum(0) if s + 31 <= n else rng.normal(0, .05, k)
        filed[s:s + 63] = days[min(s + 30, n - 1)]
    filed = [max(days[t], filed[t]) for t in range(n)]
    df = pd.DataFrame({"date": np.repeat(days, k), "ticker": np.tile([f"S{j}" for j in range(k)], n),
                       "close": (40 * np.exp(np.cumsum(R, 0))).ravel(), "score": score.ravel(),
                       "filed": np.repeat(filed, k)})
    path = tmp_path_factory.mktemp("lag") / "lagged.csv"
    df.to_csv(path, index=False)
    return path


def test_applied_publication_lag_resolves_the_check(lagged):
    out = agent.test_hypothesis(lagged, hypothesis="score predicts", test="signal_return",
                                signal_col="score", direction="positive", published_col="filed",
                                n_boot=200)
    assert out["params"]["signal_lag"] >= 30
    dc = out["data_check"]
    assert dc["raw_status"] == "FAIL" and dc["status"] != "FAIL" and dc["resolved"]
    assert not any("data failed checks" in r for r in out["verdict"]["reasons"])
    assert out["verdict"]["tier"] == "not_supported"        # no effect once lagged


def test_publication_lag_not_applied_still_blocks(lagged):
    out = agent.test_hypothesis(lagged, hypothesis="score predicts, as stamped",
                                test="signal_return", signal_col="score", direction="positive",
                                published_col="filed", signal_lag=0, n_boot=200)
    assert out["data_check"]["status"] == "FAIL"
    assert out["verdict"]["tier"] == "not_supported"
    assert "data failed checks" in out["verdict"]["reasons"][0]


# ---------------------------------------------------------------- certification
from datetime import datetime, timezone  # noqa: E402

from finance_eval.registry import Registry  # noqa: E402


@pytest.fixture(scope="module")
def model_panel(tmp_path_factory):
    """1,300 days x 30 stocks; a persistent model score that genuinely predicts."""
    rng = np.random.default_rng(11)
    n, k = 1300, 30
    days = pd.bdate_range("2021-01-04", periods=n)
    e = rng.normal(size=(n, k))
    sig = e.copy()
    for t in range(1, n):
        sig[t] = 0.97 * sig[t - 1] + np.sqrt(1 - .97 ** 2) * e[t]
    R = rng.normal(0, .008, (n, 1)) + rng.normal(0, .015, (n, k))
    R[1:] += 0.001 * sig[:-1]
    df = pd.DataFrame({"date": np.repeat(days, k), "ticker": np.tile([f"S{j}" for j in range(k)], n),
                       "close": (50 * np.exp(np.cumsum(R, 0))).ravel(), "score": sig.ravel(),
                       "noise": rng.normal(size=n * k)})
    path = tmp_path_factory.mktemp("model") / "model.csv"
    df.to_csv(path, index=False)
    return path, df, days


def test_certify_backtest_only(model_panel, tmp_path):
    path, df, days = model_panel
    out = agent.certify(path, prediction_col="score", ledger=str(tmp_path / "l.sqlite"),
                        n_boot=300)
    assert out["status"] == "ok", out
    c = out["certification"]
    assert c["level"] == "backtest_validated", c["blockers"]
    assert out["test_id"] is not None
    json.dumps(out)
    bad = agent.certify(path, prediction_col="noise", n_boot=300)
    assert bad["certification"]["level"] == "not_established"


def test_certify_with_registered_forward_record(model_panel, tmp_path):
    path, df, days = model_panel
    reg = Registry(str(tmp_path / "r.sqlite"))
    cut = days[1000]
    reg_day = days[999]
    blob = b"frozen model weights"
    mid = reg.register("score-model", artifact=blob,
                       _now=datetime(reg_day.year, reg_day.month, reg_day.day, 22,
                                     tzinfo=timezone.utc))
    fwd = df[df["date"] >= cut]
    for day, rows in fwd.groupby("date"):
        reg.log_predictions(mid, rows["date"], rows["ticker"], rows["score"],
                            _now=datetime(day.year, day.month, day.day, 21, tzinfo=timezone.utc))
    out = agent.certify(path, prediction_col="score", registry=reg, model_id=mid,
                        artifact=blob, n_boot=300)
    c = out["certification"]
    assert out["registry"]["artifact_verified"] is True
    assert c["level"] == "forward_confirmed", c["blockers"]
    assert c["pillars"]["forward"]["n_periods"] >= 290
    assert c["pillars"]["economic"]["last_date"] < str(cut.date())
    changed = agent.certify(path, prediction_col="score", registry=reg, model_id=mid,
                            artifact=b"retrained weights", n_boot=300)
    assert changed["certification"]["level"] == "backtest_validated"
    assert "registered hash" in changed["certification"]["warnings"][0]


def test_register_and_log_through_agent(model_panel, tmp_path):
    path, df, days = model_panel
    led = str(tmp_path / "r.sqlite")
    m = agent.register_model(led, "m1", spec={"lookback": 20}, kind="signal")
    assert m["status"] == "ok" and m["spec"] == {"lookback": 20}
    out = agent.log_predictions(led, m["id"], path, prediction_col="score")
    assert out["stored"] == len(df) and out["late"] == len(df)    # all in the past
