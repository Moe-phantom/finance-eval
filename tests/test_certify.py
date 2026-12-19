import numpy as np
import pandas as pd
import pytest

from finance_eval.certify import certify_model

N, K = 1000, 50


def make(beta, seed, rho=0.97, n=N, k=K, beta_after=None, split=None):
    """Persistent signal (AR rho); R[t+1] loads on sig[t] with strength beta."""
    r = np.random.default_rng(seed)
    e = r.normal(size=(n, k))
    sig = e.copy()
    for t in range(1, n):
        sig[t] = rho * sig[t - 1] + np.sqrt(1 - rho ** 2) * e[t]
    R = r.normal(0, .008, (n, 1)) + r.normal(0, .015, (n, k))
    b = np.full(n - 1, beta)
    if beta_after is not None:
        b[split:] = beta_after
    R[1:] += b[:, None] * sig[:-1]
    days = pd.bdate_range("2017-01-02", periods=n)
    return np.repeat(days, k), np.tile(np.arange(k), n), R.ravel(), sig.ravel()


def split_forward(d, g, R, s, at):
    cut = np.sort(np.unique(d))[at]
    bt, fw = d < cut, d >= cut
    fwd = {"dates": d[fw], "groups": g[fw], "returns": R[fw], "predictions": s[fw]}
    return (d[bt], g[bt], R[bt], s[bt]), fwd


def test_real_persistent_signal_is_validated_then_confirmed():
    d, g, R, s = make(0.0008, 1, n=1300)
    back, fwd = split_forward(d, g, R, s, 1000)
    c = certify_model(*back, n_boot=300)
    assert c["level"] == "backtest_validated", c["blockers"]
    assert c["pillars"]["forward"]["pending"]
    c2 = certify_model(*back, forward=fwd, n_boot=300)
    assert c2["level"] == "forward_confirmed", c2["blockers"]
    assert c2["pillars"]["forward"]["n_periods"] == 300


def test_edge_that_stops_after_registration_is_not_confirmed():
    d, g, R, s = make(0.0008, 2, n=1300, beta_after=0.0, split=1000)
    back, fwd = split_forward(d, g, R, s, 1000)
    c = certify_model(*back, forward=fwd, n_boot=300)
    assert c["level"] == "backtest_validated"
    assert any("forward" in b for b in c["blockers"])


def test_short_forward_record_is_pending():
    d, g, R, s = make(0.0008, 1, n=1030)
    back, fwd = split_forward(d, g, R, s, 1000)
    c = certify_model(*back, forward=fwd, n_boot=200)
    assert c["level"] == "backtest_validated" and c["pillars"]["forward"]["pending"]


def test_noise_is_not_established():
    d, g, R, s = make(0.0, 100)
    c = certify_model(d, g, R, s, n_boot=300)
    assert c["level"] == "not_established"
    assert c["claim"].startswith("Do not claim")


def test_high_turnover_edge_stops_at_statistical_edge():
    d, g, R, s = make(0.0015, 1, rho=0.0)          # new signal every day
    c = certify_model(d, g, R, s, cost_bps=10, n_boot=300)
    assert c["pillars"]["predictive"]["passed"]
    assert c["level"] == "statistical_edge"
    assert any("break-even" in b for b in c["blockers"])


def test_known_factor_in_disguise_fails_novelty():
    rng = np.random.default_rng(5)
    n, k = 1200, 50
    days = pd.bdate_range("2015-01-01", periods=n)
    R = rng.normal(0, .008, (n, 1)) + rng.normal(0, .015, (n, k))
    past = pd.DataFrame(R).rolling(220).sum().shift(22).to_numpy()
    R[1:] += 0.0008 * np.nan_to_num(np.sign(past[:-1]))   # a momentum premium
    mom = np.nan_to_num(pd.DataFrame(np.log1p(R)).rolling(230).sum().shift(21).to_numpy())
    d, g = np.repeat(days, k), np.tile(np.arange(k), n)
    c = certify_model(d, g, R.ravel(), mom.ravel(), cost_bps=2, n_boot=300)
    assert not c["pillars"]["novelty"]["passed"]
    assert c["pillars"]["novelty"]["betas"]["momentum"] > 0.3
    assert c["level"] in ("not_established", "statistical_edge")


def test_best_of_many_noise_variants_is_caught():
    d, g, R, _ = make(0.0, 7)
    rng = np.random.default_rng(8)
    variants = {}
    for i in range(20):
        e = rng.normal(size=(N, K))
        for t in range(1, N):
            e[t] = 0.97 * e[t - 1] + np.sqrt(1 - .97 ** 2) * e[t]
        variants[f"v{i}"] = e.ravel()
    from finance_eval.economic import backtest
    best = max(variants, key=lambda v: backtest(d, g, R, signal=variants[v], costs_grid=())
               ["net"]["sharpe_ann"])
    c = certify_model(d, g, R, variants[best], variants=variants, n_boot=300)
    assert c["level"] in ("not_established", "statistical_edge")
    assert c["pillars"]["economic"]["n_trials"] == 20
    assert "pbo" in c["pillars"]["robustness"] and "spa" in c["pillars"]["robustness"]


def test_trials_without_variants_warns():
    d, g, R, s = make(0.0008, 1)
    c = certify_model(d, g, R, s, n_trials=50, n_boot=200)
    assert any("variants were not given" in w for w in c["warnings"])
    assert c["pillars"]["economic"]["n_trials"] == 50


def test_data_failure_blocks():
    d, g, R, s = make(0.0008, 1)
    c = certify_model(d, g, R, s, data_status="FAIL", data_issues=["duplicates"], n_boot=200)
    assert c["level"] == "not_established" and "data failed" in c["blockers"][0]


def test_other_prediction_kinds_run():
    d, g, R, s = make(0.0008, 1)
    p = 1 / (1 + np.exp(-s))
    cp = certify_model(d, g, R, p, kind="probability", n_boot=200)
    assert "probability" in cp["pillars"]["predictive"]
    cr = certify_model(d, g, R, 0.0008 * s, kind="return_forecast", n_boot=200)
    assert "return_forecast" in cr["pillars"]["predictive"]
    from finance_eval.economic import backtest
    w = backtest(d, g, R, signal=s, costs_grid=())["weights"].stack().reindex(
        pd.MultiIndex.from_arrays([pd.DatetimeIndex(d), g])).to_numpy()
    cw = certify_model(d, g, R, w, kind="weights", n_boot=200)
    assert cw["pillars"]["predictive"]["test"].startswith("mean gross return")
    assert cw["level"] in ("statistical_edge", "backtest_validated")
    with pytest.raises(ValueError):
        certify_model(d, g, R, s, kind="vibes")


def test_single_series_directional():
    rng = np.random.default_rng(4)
    n = 1500
    days = pd.bdate_range("2015-01-01", periods=n)
    e = rng.normal(size=n)
    sig = e.copy()
    for t in range(1, n):
        sig[t] = 0.95 * sig[t - 1] + np.sqrt(1 - .95 ** 2) * e[t]
    r = rng.normal(0, .01, n)
    r[1:] += 0.002 * np.sign(sig[:-1])
    c = certify_model(days, None, r, sig, kind="signal", cost_bps=2, n_boot=300)
    assert c["pillars"]["predictive"]["mode"] == "directional"
    assert c["pillars"]["novelty"]["factors"] == ["market"]
