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
                         "test_event_hypothesis", "review_hypothesis_family"}
        res = await mcp_server.mcp.call_tool("test_signal_hypothesis", {
            "path": "panel.csv", "hypothesis": "good predicts", "signal_col": "good_signal",
            "direction": "positive"})
        return res
    res = asyncio.run(go())
    text = json.dumps(res, default=str)
    assert "supported" in text
    with pytest.raises(ValueError, match="outside"):
        mcp_server._resolve("/etc/passwd")
