"""Tests for finance_eval.core.

The original v2/v3 tests (A*, B*, C*) are kept, corrected where they locked in
a bug. Each REVIEW_FINDINGS.md finding has a regression test named after it.
"""

import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from finance_eval import (
    AuditReport, SplitSpec, audit, benchmark_table, benchmark_verdict,
    bootstrap_edge, chronological_split, directional_accuracy,
    feature_target_leak_check, fit_scaler_on_train, grouped_t_test,
    level_warning, optimal_block_length, to_returns,
    verify_scaler_fitted_on_train,
)


def row(rep, needle):
    f = rep.to_frame()
    return f[f["check"].str.contains(needle, regex=False)].iloc[0]


def persistent_sign(rng, n, mean_len):
    flip = rng.random(n) < 1 / mean_len
    flip[0] = True
    s = rng.choice([-1.0, 1.0], size=flip.sum())
    return s[np.cumsum(flip) - 1]


# --- original tests ---------------------------------------------------------

def test_A1_to_returns_panel_safe():
    px = [100.0, 101.0, 102.0, 200.0, 202.0, 204.0]
    fixed = to_returns(px, groups=["A"] * 3 + ["B"] * 3)
    assert np.isnan(fixed.iloc[3])
    assert abs(pd.Series(px).pct_change().iloc[3] - 0.9608) < 1e-3   # the naive bug


def test_A2_to_returns_sorts_by_date():
    srt = to_returns([102.0, 100.0, 101.0], dates=["2026-01-03", "2026-01-01", "2026-01-02"])
    assert np.isnan(srt.iloc[1]) and abs(srt.iloc[2] - 0.01) < 1e-9


def test_A3_level_heuristic_panel_aware():
    rng = np.random.default_rng(0)
    lev = np.concatenate([100 * np.exp(np.cumsum(rng.normal(0, .02, 300))) for _ in range(3)])
    rets = rng.normal(0, .02, 900)
    grp = np.repeat(["A", "B", "C"], 300)
    assert level_warning(lev, groups=grp)["flagged"]
    assert not level_warning(rets, groups=grp)["flagged"]


def test_A4_empty_audit_fails():
    assert AuditReport().all_passed is False


def test_A5_probabilities_rejected_as_directions():
    with pytest.raises(ValueError):
        directional_accuracy([0.01, -0.01, 0.01], [0.73, 0.21, 0.55], pred_kind="direction")


def test_A6_gap_counted_in_observation_dates_of_the_full_universe():
    # Previously asserted only that the word "observation dates" appeared,
    # which let a gap that always measured 0 pass. See finding 1.1.
    bdays = pd.bdate_range("2026-01-01", periods=200)
    spec = SplitSpec(horizon=5, min_train_dates=20, min_test_dates=20)
    tr, te = chronological_split(bdays, spec)
    rep = audit(bdays[tr], bdays[te], np.zeros(len(te)), spec, all_dates=bdays)
    r = row(rep, "Purge gap")
    assert r["pass"] and "gap=5 observation dates" in r["detail"]


@pytest.fixture(scope="module")
def dependent_panel():
    rng = np.random.default_rng(0)
    n_days, n_tick = 300, 20
    dates = np.repeat(pd.bdate_range("2020-01-01", periods=n_days), n_tick)
    y = np.repeat(rng.normal(0, .012, n_days), n_tick) + rng.normal(0, .004, n_days * n_tick)
    return dates, y


def test_B1_bootstrap_runs_on_dependent_panel(dependent_panel):
    dates, y = dependent_panel
    r = bootstrap_edge(dates, y, np.ones_like(y), np.ones_like(y), pred_kind="direction",
                       mean_block_len=20, n_boot=200, seed=1)
    assert np.isfinite(r.ci_low) and r.n_dates == 300 and r.n_obs == 6000


def test_B2_model_equal_to_baseline_gives_zero_edge(dependent_panel):
    dates, y = dependent_panel
    r = bootstrap_edge(dates, y, np.ones_like(y), np.ones_like(y), pred_kind="direction",
                       n_boot=200, seed=1)
    assert r.edge == 0 and r.ci_low == 0 and r.ci_high == 0 and not r.significant


def test_B3_noise_model_does_not_beat_strongest(dependent_panel):
    dates, _ = dependent_panel
    rng = np.random.default_rng(5)
    y = rng.normal(0.0004, 0.018, len(dates))
    pred = rng.choice([-1.0, 1.0], size=y.size)
    v = benchmark_verdict(benchmark_table(dates, y, pred, pred_kind="direction",
                                          n_boot=300, seed=3))
    assert not v["beats_strongest"]


def test_C1_C2_scaler_verification_catches_full_fit():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 4))
    tr, te = np.arange(280), np.arange(280, 400)
    for cls in (StandardScaler, MinMaxScaler):
        _, _, good = fit_scaler_on_train(X, tr, te, cls())
        assert verify_scaler_fitted_on_train(good, X, tr)[0]
        assert not verify_scaler_fitted_on_train(cls().fit(X), X, tr)[0]


def test_C3_audit_separates_verified_asserted_not_run():
    rng = np.random.default_rng(0)
    dts = pd.bdate_range("2022-01-01", periods=300)
    X = rng.normal(size=(300, 4))
    sp = SplitSpec(horizon=1, embargo=5)
    tr, te = chronological_split(dts, sp)
    rep = audit(dts[tr], dts[te], rng.normal(0, .01, len(te)), sp,
                scaler=StandardScaler().fit(X), X=X, train_idx=tr,
                universe_is_point_in_time=True)
    f = rep.to_frame()
    assert set(f["kind"]) == {"VERIFIED", "ASSERTED", "NOT RUN"}
    r = row(rep, "Scaler")
    assert r["kind"] == "VERIFIED" and not r["pass"]


def test_C4_split_indices_disjoint_and_nonempty():
    tr, te = chronological_split(pd.bdate_range("2022-01-01", periods=300), SplitSpec(embargo=5))
    assert len(tr) and len(te) and not np.intersect1d(tr, te).size


def test_C5_unparseable_dates_rejected():
    with pytest.raises(ValueError):
        chronological_split(["2026-01-01", "not-a-date"] * 60, SplitSpec())


# --- finding 1.1: purge gap -------------------------------------------------

@pytest.mark.parametrize("h,emb", [(1, 0), (5, 0), (5, 10), (20, 30)])
def test_1_1_correct_split_passes_gap_check(h, emb):
    d = pd.bdate_range("2020-01-01", periods=500)
    sp = SplitSpec(horizon=h, embargo=emb)
    tr, te = chronological_split(d, sp)
    rep = audit(d[tr], d[te], np.zeros(len(te)), sp, all_dates=d)
    r = row(rep, "Purge gap")
    assert r["pass"], r["detail"]
    assert f"gap={h + emb} " in r["detail"]


def test_1_1_unpurged_split_fails_gap_check():
    d = pd.bdate_range("2020-01-01", periods=500)
    tr, te = np.arange(350), np.arange(350, 500)
    for sp in (SplitSpec(horizon=5), SplitSpec(horizon=1, embargo=3)):
        rep = audit(d[tr], d[te], np.zeros(150), sp, all_dates=d)
        assert not row(rep, "Purge gap")["pass"]


def test_1_1_gap_not_run_without_all_dates():
    d = pd.bdate_range("2020-01-01", periods=500)
    tr, te = chronological_split(d, SplitSpec(horizon=5))
    rep = audit(d[tr], d[te], np.zeros(len(te)), SplitSpec(horizon=5))
    assert row(rep, "Purge gap")["kind"] == "NOT RUN"
    assert not rep.all_passed


# --- finding 1.2: inference under persistent dependence ---------------------

def test_1_2_block_length_tracks_dependence():
    rng = np.random.default_rng(0)
    white = rng.normal(size=1000)
    ar = np.zeros(1000)
    for t in range(1, 1000):
        ar[t] = 0.9 * ar[t - 1] + rng.normal()
    assert optimal_block_length(white) < 3
    assert optimal_block_length(ar) > 10


def test_1_2_grouped_t_keeps_dates_whole():
    codes = np.repeat(np.arange(8), 3)           # 8 dates x 3 rows
    res = grouped_t_test(codes, np.arange(24.0), n_groups=4)
    # groups are dates {0,1},{2,3},{4,5},{6,7} -> rows 0-5, 6-11, ...
    assert res["group_means"] == [2.5, 8.5, 14.5, 20.5]


def test_1_2_reliability_note_when_few_effective_blocks():
    rng = np.random.default_rng(0)
    n, h = 120, 20
    y = np.convolve(rng.normal(0, .01, n + h - 1), np.ones(h), "valid")
    r = bootstrap_edge(pd.bdate_range("2020-01-01", periods=n), y,
                       rng.choice([-1.0, 1.0], n), np.ones(n), pred_kind="direction",
                       horizon=h, n_boot=100)
    assert any("effective blocks" in note for note in r.notes)


def test_1_2_skilled_model_still_detected():
    rng = np.random.default_rng(1)
    n = 750
    y = rng.normal(0, .01, n)
    p = np.where(rng.random(n) < 0.62, np.sign(y), -np.sign(y))
    r = bootstrap_edge(pd.bdate_range("2020-01-01", periods=n), y, p, np.ones(n),
                       pred_kind="direction", n_boot=300)
    assert r.significant


@pytest.mark.slow
def test_1_2_regime_null_false_positive_rate_is_controlled():
    """Monte Carlo: no-skill persistent model under regime-switching drift.
    Bootstrap alone: ~0.25 false 'beats'. With the grouped-t gate: near 0.025."""
    D = pd.bdate_range("2000-01-01", periods=500)
    boot_only, gated = [], []
    for s in range(200):
        rng = np.random.default_rng(s)
        y = 0.004 * persistent_sign(rng, 500, 60) + rng.normal(0, .01, 500)
        p = persistent_sign(rng, 500, 60)
        r = bootstrap_edge(D, y, p, np.ones(500), pred_kind="direction", n_boot=200, seed=s)
        boot_only.append(r.ci_excludes_zero)
        gated.append(r.significant)
    assert np.mean(boot_only) > 0.12          # documents the failure mode
    assert np.mean(gated) < 0.06


# --- finding 1.3: leaks the audit missed -------------------------------------

def test_1_3_off_by_one_leak_fails_audit():
    from sklearn.linear_model import LogisticRegression
    rng = np.random.default_rng(3)
    N, T = 600, 5
    dates = pd.bdate_range("2018-01-01", periods=N)
    r = rng.normal(0.0004, 0.018, (N, T))
    X, y, d, g = [], [], [], []
    for t in range(T):
        for i in range(20, N - 1):
            X.append(r[i - 18:i + 2, t])          # window swallows the target
            y.append(r[i + 1, t]); d.append(dates[i]); g.append(t)
    X, y, d, g = np.array(X), np.array(y), pd.Series(d), np.array(g)
    sp = SplitSpec(horizon=1, embargo=5)
    tr, te = chronological_split(d, sp)
    Xtr, Xte, sc = fit_scaler_on_train(X, tr, te)
    p = np.where(LogisticRegression(max_iter=500).fit(Xtr, y[tr] > 0).predict(Xte), 1., -1.)
    rep = audit(d.iloc[tr], d.iloc[te], y[te], sp, all_dates=d, target_groups=g[te],
                scaler=sc, X=X, train_idx=tr, test_idx=te,
                y_pred=p, pred_kind="direction", universe_is_point_in_time=True)
    assert not rep.verified_passed
    assert not row(rep, "near-copy")["pass"]
    assert not row(rep, "plausible")["pass"]


def test_1_3_clean_features_pass_leak_check():
    rng = np.random.default_rng(0)
    assert not feature_target_leak_check(rng.normal(size=(500, 10)), rng.normal(size=500))["flagged"]


# --- finding 2.x: audit can mislead -----------------------------------------

def test_2_1_minimal_audit_is_incomplete():
    d = pd.bdate_range("2020-01-01", periods=300)
    tr, te = chronological_split(d, SplitSpec())
    rep = audit(d[tr], d[te], np.random.default_rng(0).normal(0, .01, len(te)), SplitSpec())
    assert rep.verified_passed and not rep.complete and not rep.all_passed
    assert "AUDIT INCOMPLETE" in str(rep)


@pytest.mark.parametrize("h", [5, 20, 60])
def test_2_2_long_horizon_returns_not_flagged(h):
    rng = np.random.default_rng(h)
    y = np.convolve(rng.normal(0, .01, 4000 + h - 1), np.ones(h), "valid")
    lw = level_warning(y, horizon=h)
    assert lw["checked"] and not lw["flagged"]
    # ...while the old behaviour (horizon ignored) flags the longer ones
    if h >= 40:
        assert level_warning(y)["flagged"]


def test_2_2_levels_still_flagged_with_horizon():
    rng = np.random.default_rng(0)
    lev = 100 * np.exp(np.cumsum(rng.normal(0, .02, 3000)))
    assert level_warning(lev, horizon=20)["flagged"]


def test_2_3_shuffled_rows_sorted_by_dates():
    rng = np.random.default_rng(0)
    lev = np.concatenate([100 * np.exp(np.cumsum(rng.normal(0, .02, 300))) for _ in range(3)])
    grp = np.repeat(list("ABC"), 300)
    dts = np.tile(pd.bdate_range("2020-01-01", periods=300), 3)
    perm = rng.permutation(900)
    assert not level_warning(lev[perm], grp[perm])["flagged"]          # order defeats it
    assert level_warning(lev[perm], grp[perm], dates=dts[perm])["flagged"]


def test_2_4_panel_duplicates_fail():
    d = pd.Series(np.repeat(pd.bdate_range("2020-01-01", periods=100), 3))
    g = np.tile(["A", "B", "B"], 100)                # B twice per date
    tr = np.arange(150); te = np.arange(150, 300)
    rep = audit(d.iloc[tr], d.iloc[te], np.zeros(150), SplitSpec(), target_groups=g[te])
    assert not row(rep, "Panel")["pass"]


def test_2_5_pipeline_and_pca_leaks_detected():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 6)) + np.linspace(0, 3, 400)[:, None]   # drifting features
    tr = np.arange(280)
    leaky = make_pipeline(StandardScaler(), PCA(3, random_state=0)).fit(X)
    clean = make_pipeline(StandardScaler(), PCA(3, random_state=0)).fit(X[tr])
    ok_l, why_l = verify_scaler_fitted_on_train(leaky, X, tr)
    ok_c, _ = verify_scaler_fitted_on_train(clean, X, tr)
    assert ok_c and not ok_l and "transform()" in why_l


# --- section 3: validation ---------------------------------------------------

def test_3_length_mismatch_raises():
    d = pd.bdate_range("2020-01-01", periods=300)
    tr, te = chronological_split(d, SplitSpec())
    with pytest.raises(ValueError, match="length mismatch"):
        audit(d[tr], d[te], np.zeros(10), SplitSpec())
    with pytest.raises(ValueError, match="length mismatch"):
        bootstrap_edge(d[:-5], np.zeros(300), np.ones(300), np.ones(300), pred_kind="direction")


def test_3_duplicate_group_date_rejected_by_to_returns():
    with pytest.raises(ValueError, match="share a"):
        to_returns([100, 101, 99, 102],
                   dates=["2020-01-01", "2020-01-02", "2020-01-02", "2020-01-03"])


def test_3_abstentions_count_as_misses_and_coverage_reported():
    r = directional_accuracy([.01, -.01, .02, .01], [0, -1, 0, 1], "direction")
    assert r.accuracy == 0.5 and r.coverage == 0.5


def test_3_baselines_share_one_mask():
    rng = np.random.default_rng(0)
    n = 300
    d = pd.bdate_range("2020-01-01", periods=n)
    y = rng.normal(0, .01, n)
    mom = np.r_[np.nan, np.sign(y[:-1])]          # previous-day sign, first row missing
    tbl = benchmark_table(d, y, rng.choice([-1., 1.], n), pred_kind="direction",
                          extra_baselines={"prev_sign": mom}, n_boot=100)
    assert tbl["model_acc"].nunique() == 1


def test_naive_market_tz_warns():
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        to_returns([1.0, 1.1], dates=["2024-01-02", "2024-01-03"], market_tz="UTC")
    assert any("ignored" in str(x.message) for x in w)
