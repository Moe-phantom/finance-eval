import numpy as np
import pytest

from finance_eval.overfit import pbo, spa_test


def test_pbo_noise_variants_near_one_half():
    vals = [pbo(np.random.default_rng(s).normal(0, .01, (800, 30)), n_blocks=10)["pbo"]
            for s in range(8)]
    assert 0.3 < np.mean(vals) < 0.7


def test_pbo_low_when_one_variant_is_genuinely_better():
    rng = np.random.default_rng(1)
    X = rng.normal(0, .01, (1000, 30))
    X[:, 7] += 0.002
    out = pbo(X, n_blocks=10)
    assert out["pbo"] < 0.1 and out["most_chosen"] == "v7"


def test_pbo_validates_shape():
    with pytest.raises(ValueError):
        pbo(np.zeros((50, 5)), n_blocks=16)
    with pytest.raises(ValueError):
        pbo(np.zeros((500, 1)))


def test_spa_false_positive_rate_on_noise():
    rej_spa, rej_rc = [], []
    for s in range(60):
        X = np.random.default_rng(100 + s).normal(0, .01, (400, 20))
        r = spa_test(X, n_boot=300, seed=s)
        rej_spa.append(r["p_spa"] < 0.05)
        rej_rc.append(r["p_reality_check"] < 0.05)
    assert np.mean(rej_spa) <= 0.12 and np.mean(rej_rc) <= 0.12


def test_spa_detects_real_variant_and_beats_reality_check_with_bad_variants():
    rng = np.random.default_rng(2)
    X = rng.normal(0, .01, (750, 40))
    X[:, :30] -= 0.003                                  # many poor variants
    X[:, 35] += 0.0012                                  # one modestly good one
    r = spa_test(X, n_boot=500)
    assert r["best_variant"] == "v35"
    assert r["p_spa"] < 0.05
    assert r["p_spa"] <= r["p_reality_check"]


def test_spa_benchmark_subtracted():
    rng = np.random.default_rng(3)
    bench = rng.normal(0.001, .01, 600)
    X = bench[:, None] + rng.normal(0, .002, (600, 10))   # just the benchmark plus noise
    assert spa_test(X, bench, n_boot=300)["p_spa"] > 0.05
    assert spa_test(X, n_boot=300)["p_spa"] < 0.05         # vs cash it looks good
