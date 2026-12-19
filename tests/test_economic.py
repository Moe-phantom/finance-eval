import numpy as np
import pandas as pd
import pytest

from finance_eval.economic import (backtest, expected_max_sharpe, factor_alpha, newey_west_ols,
                                   panel_factors, periods_per_year, sharpe_stats, signal_weights)


def panel(n=800, k=40, beta=0.0, seed=0):
    """R[t] = return into t; signal at t predicts R[t+1] with strength beta."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2018-01-01", periods=n)
    sig = rng.normal(size=(n, k))
    R = rng.normal(0, .008, (n, 1)) + rng.normal(0, .015, (n, k))
    R[1:] += beta * sig[:-1]
    return (np.repeat(days, k), np.tile(np.arange(k), n), R.ravel(), sig.ravel(), R, sig, days)


def test_weights_are_dollar_neutral_and_unit_gross():
    d, g, r, s, *_ = panel(n=60)
    w = signal_weights(pd.DataFrame(s.reshape(60, 40)))
    assert np.allclose(w.sum(axis=1), 0, atol=1e-12)
    assert np.allclose(w.abs().sum(axis=1), 1)


def test_real_signal_earns_and_noise_does_not():
    d, g, r, s, *_ = panel(beta=0.002)
    bt = backtest(d, g, r, signal=s, cost_bps=5)
    assert bt["net"]["sharpe_ann"] > 2 and bt["break_even_cost_bps"] > 5
    noise = np.random.default_rng(9).normal(size=len(s))
    assert abs(backtest(d, g, r, signal=noise, cost_bps=0)["net"]["sharpe_ann"]) < 1.2


def test_costs_lower_net_sharpe_monotonically():
    d, g, r, s, *_ = panel(beta=0.002)
    grid = backtest(d, g, r, signal=s)["cost_grid"]
    sh = [x["sharpe_ann"] for x in grid]
    assert all(a > b for a, b in zip(sh, sh[1:]))


def test_execution_delay_removes_a_one_day_edge():
    d, g, r, s, *_ = panel(beta=0.003)
    assert backtest(d, g, r, signal=s, cost_bps=0)["gross"]["sharpe_ann"] > 3
    assert abs(backtest(d, g, r, signal=s, cost_bps=0, delay=1)["gross"]["sharpe_ann"]) < 1.2


def test_weights_input_matches_signal_input():
    d, g, r, s, *_ = panel(beta=0.002, n=300)
    bt = backtest(d, g, r, signal=s, cost_bps=10)
    w = bt["weights"].stack().reindex(pd.MultiIndex.from_arrays(
        [pd.DatetimeIndex(d), g])).to_numpy()
    bt2 = backtest(d, g, r, weights=w, cost_bps=10)
    assert np.isclose(bt["net"]["sharpe_ann"], bt2["net"]["sharpe_ann"])


def test_single_series_long_short_by_sign():
    rng = np.random.default_rng(1)
    n = 600
    days = pd.bdate_range("2019-01-01", periods=n)
    sig = rng.normal(size=n)
    r = rng.normal(0, .01, n)
    r[1:] += 0.004 * np.sign(sig[:-1])
    bt = backtest(days, None, r, signal=sig, cost_bps=2)
    assert bt["net"]["sharpe_ann"] > 2 and bt["periods_per_year"] == 252


def test_periods_per_year():
    assert periods_per_year(pd.bdate_range("2020", periods=50)) == 252
    assert periods_per_year(pd.date_range("2020", periods=50, freq="W")) == 52
    assert periods_per_year(pd.date_range("2020", periods=50, freq="ME")) == 12


def test_deflation_raises_the_bar():
    rng = np.random.default_rng(2)
    r = rng.normal(0.0008, 0.01, 750)
    one = sharpe_stats(r, 252, n_trials=1)
    many = sharpe_stats(r, 252, n_trials=100)
    assert many["dsr"] < one["dsr"] and np.isclose(one["dsr"], one["psr"])
    assert expected_max_sharpe(10, 0.01) < expected_max_sharpe(1000, 0.01)


def test_psr_false_positive_rate_iid_and_autocorrelated():
    rng = np.random.default_rng(3)
    iid, ar = [], []
    for _ in range(300):
        e = rng.normal(0, .01, 500)
        iid.append(sharpe_stats(e)["psr"] > 0.95)
        x = np.empty(500)
        x[0] = e[0]
        for t in range(1, 500):
            x[t] = 0.4 * x[t - 1] + e[t]
        ar.append(sharpe_stats(x)["psr"] > 0.95)
    assert 0.015 < np.mean(iid) < 0.09
    assert np.mean(ar) < 0.10


def test_newey_west_matches_ols_on_iid():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(2000, 2))
    y = 0.5 + X @ [1.0, -2.0] + rng.normal(size=2000)
    reg = newey_west_ols(y, X)
    assert np.allclose(reg["beta"], [0.5, 1.0, -2.0], atol=0.08)
    assert np.allclose(reg["se"][0], 1 / np.sqrt(2000), rtol=0.15)


def test_momentum_in_disguise_has_no_alpha_but_new_signal_does():
    rng = np.random.default_rng(5)
    n, k = 1200, 50
    days = pd.bdate_range("2015-01-01", periods=n)
    R = rng.normal(0, .008, (n, 1)) + rng.normal(0, .015, (n, k))
    past = pd.DataFrame(R).rolling(60).sum().shift(1).to_numpy()
    R[61:] += 0.0006 * np.sign(past[60:-1])         # momentum premium exists
    d, g = np.repeat(days, k), np.tile(np.arange(k), n)
    fac = panel_factors(d, g, R.ravel())
    assert {"market", "momentum", "reversal", "low_vol"} <= set(fac.columns)
    mom_sig = pd.DataFrame(np.log1p(R)).rolling(200).sum().shift(10).to_numpy().ravel()
    bt = backtest(d, g, R.ravel(), signal=np.nan_to_num(mom_sig, nan=0.0), cost_bps=0)
    fa = factor_alpha(bt["path"]["net"], fac)
    assert fa["betas"]["momentum"] > 0.3 and fa["alpha_t"] < 2.5
    new = rng.normal(size=(n, k))
    R2 = R.copy()
    R2[1:] += 0.002 * new[:-1]
    fac2 = panel_factors(d, g, R2.ravel())
    bt2 = backtest(d, g, R2.ravel(), signal=new.ravel(), cost_bps=0)
    assert factor_alpha(bt2["path"]["net"], fac2)["alpha_t"] > 3


def test_too_short_raises():
    d, g, r, s, *_ = panel(n=20)
    with pytest.raises(ValueError):
        backtest(d, g, r, signal=s)
