import numpy as np
import pandas as pd
import pytest

from finance_eval import SplitSpec, audit
from finance_eval.walkforward import (WalkForwardSpec, walk_forward_evaluate,
                                      walk_forward_predict, walk_forward_splits)


@pytest.fixture
def panel():
    n_days, k = 400, 5
    dates = pd.Series(np.repeat(pd.bdate_range("2020-01-01", periods=n_days), k))
    return dates, n_days, k


@pytest.mark.parametrize("h,emb", [(1, 0), (5, 3), (20, 0)])
def test_folds_are_purged_ordered_and_disjoint(panel, h, emb):
    dates, _, _ = panel
    spec = WalkForwardSpec(n_folds=4, horizon=h, embargo=emb)
    folds = walk_forward_splits(dates, spec)
    assert len(folds) == 4
    tested = np.concatenate([f.test_idx for f in folds])
    assert len(tested) == len(np.unique(tested))            # each row tested once at most
    for f in folds:
        assert dates.iloc[f.train_idx].max() < dates.iloc[f.test_idx].min()
        assert f.gap_dates == h + emb
        # the core audit agrees, given the full date universe
        rep = audit(dates.iloc[f.train_idx], dates.iloc[f.test_idx],
                    np.zeros(f.test_idx.size), SplitSpec(horizon=h, embargo=emb),
                    all_dates=dates)
        r = rep.to_frame().set_index("check").loc["Purge gap covers the label horizon and embargo"]
        assert r["pass"]
    for a, b in zip(folds, folds[1:]):
        assert a.test_end < b.test_start


def test_panel_dates_never_straddle_folds(panel):
    dates, _, k = panel
    for f in walk_forward_splits(dates, WalkForwardSpec(n_folds=5)):
        assert dates.iloc[f.test_idx].value_counts().eq(k).all()


def test_expanding_vs_rolling(panel):
    dates, _, _ = panel
    exp = walk_forward_splits(dates, WalkForwardSpec(n_folds=3))
    rol = walk_forward_splits(dates, WalkForwardSpec(n_folds=3, mode="rolling", train_window=50))
    assert exp[0].train_start == exp[-1].train_start
    assert all(dates.iloc[f.train_idx].nunique() == 50 for f in rol)
    assert rol[-1].train_start > rol[0].train_start


def test_too_little_data_raises():
    with pytest.raises(ValueError, match="folds"):
        walk_forward_splits(pd.bdate_range("2020-01-01", periods=100), WalkForwardSpec(n_folds=5))


def test_fit_predict_sees_only_past(panel):
    dates, _, _ = panel
    seen = []

    def fp(tr, te):
        seen.append((dates.iloc[tr].max(), dates.iloc[te].min()))
        return np.ones(te.size)
    wf = walk_forward_predict(dates, fp, WalkForwardSpec(n_folds=4, horizon=3))
    assert all(a < b for a, b in seen)
    assert np.isnan(wf.oos_pred[~wf.test_mask]).all()
    assert np.isfinite(wf.oos_pred[wf.test_mask]).all()


def test_bad_fit_predict_shape_raises(panel):
    dates, _, _ = panel
    with pytest.raises(ValueError, match="shape"):
        walk_forward_predict(dates, lambda tr, te: np.ones(3), WalkForwardSpec(n_folds=2))


def test_evaluate_skilled_vs_noise():
    rng = np.random.default_rng(0)
    n = 1500
    dates = pd.bdate_range("2015-01-01", periods=n)
    y = rng.normal(0, .01, n)
    spec = WalkForwardSpec(n_folds=5, min_train_dates=100)

    skilled = walk_forward_predict(
        dates, lambda tr, te: np.where(rng.random(te.size) < .6, np.sign(y[te]), -np.sign(y[te])), spec)
    ev = walk_forward_evaluate(dates, y, skilled, pred_kind="direction", n_boot=300)
    assert ev["verdict"]["beats_strongest"] and ev["fold_consistency"] == 1.0
    assert len(ev["per_fold"]) == 5

    noise = walk_forward_predict(dates, lambda tr, te: rng.choice([-1., 1.], te.size), spec)
    ev = walk_forward_evaluate(dates, y, noise, pred_kind="direction", n_boot=300)
    assert not ev["verdict"]["beats_strongest"]
