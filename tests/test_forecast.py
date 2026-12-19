import numpy as np
import pandas as pd
import pytest

from finance_eval.forecast import (_expanding_lagged_mean, loss_comparison, probability_scores,
                                   return_forecast_scores)


def panel(n=600, k=20, seed=0):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2019-01-01", periods=n)
    return np.repeat(days, k), np.tile(np.arange(k), n), rng


def test_expanding_mean_uses_only_earlier_dates():
    d = pd.bdate_range("2020-01-01", periods=4)
    m = _expanding_lagged_mean([1.0, 3.0, 5.0, 7.0], d, min_history=1)
    assert np.isnan(m[0]) and np.allclose(m[1:], [1.0, 2.0, 3.0])
    m2 = _expanding_lagged_mean([1.0, 3.0, 5.0, 7.0], d, min_history=2)
    assert np.isnan(m2[:2]).all() and np.allclose(m2[2:], [2.0, 3.0])


def test_informative_probabilities_beat_base_rate_noise_does_not():
    d, g, rng = panel()
    z = rng.normal(size=len(d))
    p_true = 1 / (1 + np.exp(-0.6 * z))
    y = (rng.random(len(d)) < p_true).astype(float)
    good = probability_scores(d, y, p_true, n_boot=300)
    assert good["beats_base_rate"] and good["brier_skill"] > 0.01
    assert good["calibration_error"] < 0.03
    noise = probability_scores(d, y, rng.uniform(0.45, 0.55, len(d)), n_boot=300)
    assert not noise["beats_base_rate"]


def test_overconfidence_shows_in_calibration_error():
    d, g, rng = panel()
    z = rng.normal(size=len(d))
    p_true = 1 / (1 + np.exp(-0.6 * z))
    y = (rng.random(len(d)) < p_true).astype(float)
    over = 1 / (1 + np.exp(-3 * z))
    assert (probability_scores(d, y, over, n_boot=200)["calibration_error"]
            > probability_scores(d, y, p_true, n_boot=200)["calibration_error"] + 0.1)


def test_probability_input_validation():
    d, g, rng = panel(n=50, k=1)
    with pytest.raises(ValueError):
        probability_scores(d, rng.normal(size=50), np.full(50, .5))


def test_return_forecasts_clark_west():
    d, g, rng = panel(n=800)
    signal = rng.normal(size=len(d))
    y = 0.002 * signal + rng.normal(0, .02, len(d))
    good = return_forecast_scores(d, y, 0.002 * signal, groups=g, n_boot=300)
    assert good["beats_benchmark"] and good["oos_r2"] > 0
    bad = return_forecast_scores(d, y, 0.002 * rng.normal(size=len(d)), groups=g, n_boot=300)
    assert not bad["beats_benchmark"] and bad["oos_r2"] < 0


def test_clark_west_size_on_noise_forecasts():
    rej = []
    for s in range(40):
        d, g, rng = panel(n=300, k=10, seed=50 + s)
        y = rng.normal(0, .02, len(d))
        rej.append(return_forecast_scores(d, y, 0.001 * rng.normal(size=len(d)), groups=g,
                                          n_boot=200, seed=s)["beats_benchmark"])
    assert np.mean(rej) <= 0.1


def test_loss_comparison_direction():
    d, g, rng = panel(n=300, k=5)
    lb = rng.random(len(d)) + 0.1
    assert loss_comparison(d, lb - 0.05, lb, n_boot=200)["model_better"]
    assert not loss_comparison(d, lb + 0.05, lb, n_boot=200)["model_better"]
