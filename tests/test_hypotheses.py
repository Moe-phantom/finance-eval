import numpy as np
import pandas as pd
import pytest

from finance_eval.hypotheses import (event_reaction_test, forward_returns,
                                     signal_return_test)


def test_forward_returns_within_group_and_order():
    px = [100, 110, 121, 50, 55]
    d = ["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-02", "2020-01-01"]
    g = ["A", "A", "A", "B", "B"]
    fr = forward_returns(px, d, g, horizon=1)
    assert np.allclose(fr[:2], [0.1, 0.1]) and np.isnan(fr[2])
    assert np.isnan(fr[3]) and np.isclose(fr[4], 50 / 55 - 1)


# --- signal -> return ---------------------------------------------------------

def make_panel(n_days=600, k=40, beta=0.0, seed=0, h=1):
    rng = np.random.default_rng(seed)
    dates = np.repeat(pd.bdate_range("2018-01-01", periods=n_days), k)
    groups = np.tile(np.arange(k), n_days)
    sig = rng.normal(size=n_days * k)
    mkt = np.repeat(rng.normal(0, .01, n_days), k)
    y = mkt + beta * 0.01 * sig + rng.normal(0, .02, n_days * k)
    return dates, groups, sig, y


def test_ic_mode_detects_real_signal():
    d, g, s, y = make_panel(beta=0.25)
    r = signal_return_test(d, s, y, g, n_boot=300)
    assert r["mode"] == "cross_sectional_ic"
    assert r["inference"]["significant"] and r["effect"]["mean_ic"] > 0.05
    assert r["consistency"] == 1.0


def test_ic_mode_noise_not_significant():
    d, g, s, y = make_panel(beta=0.0)
    r = signal_return_test(d, s, y, g, n_boot=300)
    assert not r["inference"]["significant"]


def test_ic_mode_orientation_learned_and_given():
    d, g, s, y = make_panel(beta=-0.25)
    learned = signal_return_test(d, s, y, g, n_boot=200)
    assert learned["inference"]["significant"]
    assert set(learned["effect"]["orientations"]) == {-1}
    wrong = signal_return_test(d, s, y, g, direction="positive", n_boot=200)
    assert not wrong["inference"]["significant"] and wrong["effect"]["mean_ic"] < 0


def test_signal_lag_shifts_within_group():
    d, g, s, y = make_panel(beta=0.25)
    # a lag of 1 breaks the same-row alignment -> the signal no longer predicts y
    r = signal_return_test(d, s, y, g, signal_lag=1, n_boot=200)
    assert not r["inference"]["significant"]


def test_directional_mode_single_series():
    rng = np.random.default_rng(2)
    n = 1500
    d = pd.bdate_range("2015-01-01", periods=n)
    s = rng.normal(size=n)
    y = 0.003 * np.sign(s) + rng.normal(0, .01, n)
    r = signal_return_test(d, s, y, n_boot=300)
    assert r["mode"] == "directional"
    assert r["inference"]["significant"] and r["effect"]["edge"] > 0.05
    noise = signal_return_test(d, rng.normal(size=n), y, n_boot=300)
    assert not noise["inference"]["significant"]


# --- event -> reaction --------------------------------------------------------

def make_event_panel(n_days=1000, k=30, n_events=200, effect=0.01, seed=0, pre=0.0):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2016-01-01", periods=n_days)
    R = rng.normal(0, .01, (n_days, 1)) + rng.normal(0, .015, (n_days, k))
    ev_t = rng.integers(80, n_days - 80, n_events)
    ev_g = rng.integers(0, k, n_events)
    for t, gj in zip(ev_t, ev_g):
        R[t + 1:t + 4, gj] += effect / 3          # +effect over days 1..3
        R[t - 3:t, gj] += pre / 3                 # optional pre-event drift
    dates = np.repeat(days, k)
    groups = np.tile(np.arange(k), n_days)
    return dates, groups, R.ravel(), days[ev_t], ev_g, rng


def test_event_effect_detected():
    d, g, r, ed, eg, _ = make_event_panel()
    res = event_reaction_test(d, g, r, ed, eg, window=(1, 3), n_boot=300)
    assert res["benchmark"] == "market"
    assert res["inference"]["significant"]
    assert 0.007 < res["effect"]["mean_effect"] < 0.013


def test_placebo_events_not_significant():
    d, g, r, _, eg, rng = make_event_panel(effect=0.0)
    days = pd.bdate_range("2016-01-01", periods=1000)
    res = event_reaction_test(d, g, r, days[rng.integers(80, 920, 200)], eg,
                              window=(1, 3), n_boot=300)
    assert not res["inference"]["significant"]


def test_direction_and_sign():
    d, g, r, ed, eg, _ = make_event_panel(effect=-0.01)
    assert event_reaction_test(d, g, r, ed, eg, window=(1, 3), direction="negative",
                               n_boot=200)["inference"]["significant"]
    assert not event_reaction_test(d, g, r, ed, eg, window=(1, 3), direction="positive",
                                   n_boot=200)["inference"]["significant"]
    flipped = event_reaction_test(d, g, r, ed, eg, window=(1, 3), event_sign=-np.ones(len(ed)),
                                  direction="positive", n_boot=200)
    assert flipped["inference"]["significant"]


def test_pre_event_drift_reported():
    d, g, r, ed, eg, _ = make_event_panel(effect=0.0, pre=0.01)
    res = event_reaction_test(d, g, r, ed, eg, window=(1, 3), pre_window=(-3, -1), n_boot=200)
    assert res["effect"]["pre_event_effect"] > 0.005


def test_market_wide_events_need_raw_benchmark():
    rng = np.random.default_rng(1)
    days = pd.bdate_range("2016-01-01", periods=800)
    k = 10
    mkt = rng.normal(0, .01, 800)
    ev = np.sort(rng.choice(np.arange(60, 740), 40, replace=False))
    mkt[ev + 1] += 0.01
    R = mkt[:, None] + rng.normal(0, .005, (800, k))
    d, g = np.repeat(days, k), np.tile(np.arange(k), 800)
    with pytest.raises(ValueError, match="market-wide"):
        event_reaction_test(d, g, R.ravel(), days[ev], benchmark="market")
    res = event_reaction_test(d, g, R.ravel(), days[ev], window=(1, 1), n_boot=300)
    assert res["benchmark"] == "raw" and res["market_wide_events"]
    assert res["inference"]["n_dates"] == 40          # clustered: one unit per event date
    assert res["inference"]["significant"]


def test_too_few_events_raises():
    d, g, r, ed, eg, _ = make_event_panel(n_events=10)
    with pytest.raises(ValueError, match="distinct usable event dates"):
        event_reaction_test(d, g, r, ed, eg)


def test_unknown_event_group_raises():
    d, g, r, ed, eg, _ = make_event_panel()
    with pytest.raises(ValueError, match="not in the returns data"):
        event_reaction_test(d, g, r, ed, np.full(len(ed), 999))


@pytest.mark.slow
def test_event_null_false_positive_rate():
    """Placebo events on a market-factor panel: false positives near nominal."""
    hits = []
    for s in range(60):
        d, g, r, _, eg, rng = make_event_panel(n_days=600, k=15, n_events=80, effect=0.0, seed=s)
        days = pd.bdate_range("2016-01-01", periods=600)
        res = event_reaction_test(d, g, r, days[rng.integers(80, 520, 80)], eg,
                                  window=(1, 3), n_boot=200, seed=s)
        hits.append(res["inference"]["significant"])
    assert np.mean(hits) <= 0.1


@pytest.mark.slow
def test_ic_null_false_positive_rate_overlapping_horizon():
    """Noise signal, 5-day overlapping forward returns: false positives near nominal."""
    hits = []
    for s in range(60):
        rng = np.random.default_rng(s)
        n, k, h = 400, 20, 5
        daily = rng.normal(0, .01, (n + h, 1)) + rng.normal(0, .02, (n + h, k))
        fwd = np.stack([daily[i + 1:i + 1 + h].sum(0) for i in range(n)])
        d = np.repeat(pd.bdate_range("2018-01-01", periods=n), k)
        res = signal_return_test(d, rng.normal(size=n * k), fwd.ravel(),
                                 np.tile(np.arange(k), n), horizon=h, n_boot=200, seed=s)
        hits.append(res["inference"]["significant"])
    assert np.mean(hits) <= 0.1


def test_pre_event_significance_separates_drift_from_noise():
    d, g, r, ed, eg, _ = make_event_panel(effect=0.0, pre=0.01)
    res = event_reaction_test(d, g, r, ed, eg, window=(1, 3), pre_window=(-3, -1), n_boot=200)
    assert res["effect"]["pre_event_significant"] is True
    d, g, r, ed, eg, _ = make_event_panel(effect=0.01, pre=0.0)
    res = event_reaction_test(d, g, r, ed, eg, window=(1, 3), pre_window=(-3, -1), n_boot=200)
    assert res["effect"]["pre_event_significant"] is False
