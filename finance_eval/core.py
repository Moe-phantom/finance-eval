"""
finance_eval.core — evaluation harness for the Mantis finance vertical (v4).

WHAT THIS DOES
    Provides automated checks and explicit assertions for common sources of
    leakage, and dependence-aware inference for directional accuracy claims.

WHAT THIS DOES NOT DO
    See KNOWN_LIMITATIONS at the bottom of this file. Read it before quoting
    any number produced here. This module cannot establish that a model has
    economic value (finance_eval.certify grades that), and passing its checks
    does not mean a pipeline is clean.

v2 changes
    Tier A  correctness: panel-safe returns, sorted input, panel-safe level
            heuristic, non-empty audit, explicit prediction kinds, purge gap
            measured in observation dates rather than calendar days
    Tier B  inference: stationary block bootstrap paired against a benchmark
            suite, replacing the binomial test
    Tier C  scope: audit results separated into VERIFIED and ASSERTED

v3 changes
    Tier A  date handling: observation dates are normalized to midnight;
            tz-aware input requires an explicit market_tz.
    Tier C  audit gains a cross-sectional granularity check.

v4 changes (see REVIEW_FINDINGS.md for the evidence behind each)
    1.1  The purge-gap check counted the gap only among dates present in train
         or test, so it always measured 0: it failed every correctly purged
         split with horizon > 1 and passed unpurged splits. It now measures the
         gap in the full date universe (all_dates) and is NOT RUN without it.
    1.2  Under persistent (regime-like) dependence the block bootstrap declared
         no-skill models significant at 25% instead of 2.5%. Significance now
         also requires a grouped t-test on K contiguous date groups
         (Ibragimov & Mueller 2010), which stays near nominal. Block length is
         data-driven (Politis & White 2004, corrected 2009), never below
         2 * horizon. Too few effective blocks is reported.
    1.3  The audit certified an off-by-one target leak (accuracy 0.994). It now
         checks for an implausibly large edge and for features that are
         near-copies of the target.
    2.x  Skipped checks are listed as NOT RUN and make the audit incomplete.
         The level heuristic subsamples at the label horizon (long-horizon
         return targets were flagged as price levels) and sorts by date (row
         order could defeat it). The panel check now catches duplicate
         (group, date) rows. The scaler check compares transform() output, so
         it covers any deterministic transformer, pipelines included.
    3.x  Length validation everywhere; duplicate (group, date) rows rejected
         by to_returns; abstention coverage reported; baselines share one
         observation mask.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import stats

__all__ = [
    "SplitSpec", "chronological_split",
    "to_returns", "level_warning",
    "DirectionalResult", "directional_accuracy",
    "optimal_block_length", "grouped_t_test", "dependent_mean_test",
    "BootstrapResult", "bootstrap_edge", "benchmark_table",
    "fit_scaler_on_train", "verify_scaler_fitted_on_train",
    "feature_target_leak_check",
    "AuditReport", "audit", "benchmark_verdict",
    "KNOWN_LIMITATIONS",
]


def _check_lengths(**arrays) -> int:
    """Raise if the given array-likes (None skipped) differ in length."""
    lens = {k: len(v) for k, v in arrays.items() if v is not None}
    if len(set(lens.values())) > 1:
        detail = ", ".join(f"{k}={n}" for k, n in lens.items())
        raise ValueError(f"length mismatch: {detail}")
    return next(iter(lens.values())) if lens else 0


# =============================================================================
# Splitting
# =============================================================================

@dataclass(frozen=True)
class SplitSpec:
    """Configuration for a purged chronological split.

    Label convention: the target at observation date t is the outcome over
    (t, t + horizon], measured in observation dates. Training labels that
    overlap a test label must be purged; the minimum gap that guarantees no
    overlap is horizon - 1 dates. chronological_split purges `horizon` dates,
    one more than the minimum, then drops `embargo` further dates.

    horizon : periods (observation dates) ahead the target looks.
    embargo : additional observation dates dropped after the purge.
    """
    train_frac: float = 0.7
    horizon: int = 1
    embargo: int = 0
    min_train_dates: int = 30
    min_test_dates: int = 30

    def __post_init__(self) -> None:
        if not 0.0 < self.train_frac < 1.0:
            raise ValueError("train_frac must be in (0, 1)")
        if self.horizon < 1:
            raise ValueError("horizon must be >= 1")
        if self.embargo < 0:
            raise ValueError("embargo must be >= 0")

    @property
    def required_gap(self) -> int:
        """Observation dates that must separate train and test."""
        return self.horizon - 1 + self.embargo


def _clean_dates(dates: Sequence, *, market_tz: str | None = None) -> pd.Series:
    """Coerce to tz-naive OBSERVATION DATES, normalized to midnight.

    The harness treats one unique value as one market day: chronological_split
    splits on it, bootstrap_edge resamples on it, and audit counts the purge
    gap in it. Intraday timestamps would inflate the apparent number of
    independent units, so input is normalized to date granularity.

    Timezone-naive input is assumed to already represent market-local
    observation dates.

    market_tz : required when input is tz-aware. Converting to UTC can move an
                observation across midnight (Sydney 10:00 +11:00 becomes the
                previous day) and silently relabel the market day. If UTC
                calendar dates are intended, pass market_tz="UTC".
    """
    try:
        s = pd.to_datetime(pd.Series(list(dates)), errors="coerce")
    except ValueError as exc:
        raise ValueError(
            f"dates could not be parsed as a single datetime type ({exc}). "
            "Normalize the offsets upstream, or pass values already localized "
            "to one market timezone."
        ) from exc

    if s.isna().any():
        raise ValueError(f"{int(s.isna().sum())} date(s) could not be parsed (NaT)")

    if isinstance(s.dtype, pd.DatetimeTZDtype):
        if market_tz is None:
            raise ValueError(
                "tz-aware dates require an explicit market_tz (e.g. "
                "'America/New_York'). Converting to UTC can shift the "
                "observation across midnight and relabel the market day. "
                "If UTC calendar dates are intended, pass market_tz='UTC'."
            )
        try:
            s = s.dt.tz_convert(market_tz).dt.tz_localize(None)
        except Exception as exc:
            raise ValueError(f"invalid market_tz: {market_tz!r}") from exc
    elif market_tz is not None:
        warnings.warn(
            f"market_tz={market_tz!r} ignored: these dates are timezone-naive "
            "and are assumed to be market-local observation dates already.",
            UserWarning, stacklevel=2,
        )

    return s.dt.normalize().reset_index(drop=True)


def chronological_split(dates: Sequence, spec: SplitSpec = SplitSpec(), *,
                        market_tz: str | None = None):
    """Return (train_idx, test_idx) positional indices, split on DATES.

    Splitting on dates (not rows) keeps a panel's same-day cross-section
    entirely on one side of the boundary. Dates are normalized to midnight
    first; see _clean_dates for why, and for market_tz.
    """
    d = _clean_dates(dates, market_tz=market_tz)
    unique_dates = np.sort(d.unique())
    n_dates = len(unique_dates)

    cut = int(n_dates * spec.train_frac)
    train_end = cut - spec.horizon          # purge
    test_start = cut + spec.embargo         # embargo

    n_train_dates = max(train_end, 0)
    n_test_dates = max(n_dates - test_start, 0)
    if n_train_dates < spec.min_train_dates:
        raise ValueError(
            f"only {n_train_dates} train dates after purge; "
            f"min_train_dates={spec.min_train_dates}"
        )
    if n_test_dates < spec.min_test_dates:
        raise ValueError(
            f"only {n_test_dates} test dates after embargo; "
            f"min_test_dates={spec.min_test_dates}"
        )

    train_dates = set(unique_dates[:train_end])
    test_dates = set(unique_dates[test_start:])

    train_idx = np.flatnonzero(d.isin(train_dates).to_numpy())
    test_idx = np.flatnonzero(d.isin(test_dates).to_numpy())

    if np.intersect1d(train_idx, test_idx).size:
        raise AssertionError("train and test indices overlap")
    if train_idx.size == 0 or test_idx.size == 0:
        raise AssertionError("empty split")
    return train_idx, test_idx


# =============================================================================
# Targets
# =============================================================================

def to_returns(prices, dates=None, groups=None, log: bool = False, *,
               market_tz: str | None = None) -> pd.Series:
    """Price levels -> returns. Panel-safe and order-safe.

    groups : ticker labels. Returns are computed WITHIN each group, so the
             last price of one ticker is never differenced against the first
             price of the next.
    dates  : if given, rows are sorted by (group, date) before differencing,
             and duplicate (group, date) rows raise.
    """
    px = pd.Series(np.asarray(prices, dtype=float)).reset_index(drop=True)
    _check_lengths(prices=px, dates=dates, groups=groups)
    if log and (px <= 0).any():
        raise ValueError("log returns require strictly positive prices")

    frame = pd.DataFrame({"px": px})
    frame["_g"] = np.asarray(groups) if groups is not None else 0
    if dates is not None:
        frame["_d"] = _clean_dates(dates, market_tz=market_tz)
        dup = frame.duplicated(["_g", "_d"], keep=False)
        if dup.any():
            raise ValueError(
                f"{int(dup.sum())} rows share a (group, date) with another row; "
                "returns between same-day rows are meaningless. Deduplicate first."
            )
        frame = frame.sort_values(["_g", "_d"], kind="mergesort")

    if log:
        out = np.log(frame["px"]).groupby(frame["_g"], sort=False).diff()
    else:
        out = frame.groupby("_g", sort=False)["px"].pct_change()
    return out.reindex(px.index)                  # restore original row order


def level_warning(y, groups=None, threshold: float = 0.8, *,
                  dates=None, horizon: int = 1, min_points: int = 30) -> dict:
    """HEURISTIC (not a test): does the target look like a price level?

    Price levels are near-unit-root; returns are not. The statistic is the
    lag-1 autocorrelation within each group, computed on observations
    subsampled every `horizon` dates (one series per phase, median taken).
    Subsampling removes the overlap of h-day return targets, whose raw lag-1
    autocorrelation is about (h-1)/h and would otherwise be flagged.

    Calibration (random walks vs h-day returns, threshold 0.8): levels with
    >= 100 subsampled points are flagged in >= 98% of draws; returns never
    exceeded 0.34 for any n, h tried.

    dates : if given, rows are sorted by date within group first. Without
            dates, rows are assumed to be in time order within each group.
    """
    s = pd.Series(np.asarray(y, dtype=float))
    _check_lengths(y=s, groups=groups, dates=dates)
    g = pd.Series(np.asarray(groups) if groups is not None else 0, index=s.index)
    if dates is not None:
        d = _clean_dates(dates)
        order = np.lexsort((d.to_numpy(), g.astype(str).to_numpy()))
        s, g = s.iloc[order].reset_index(drop=True), g.iloc[order].reset_index(drop=True)

    h = max(int(horizon), 1)
    acs = []
    for _, grp in s.groupby(g, sort=False):
        grp = grp.dropna().to_numpy()
        phase_acs = []
        for p in range(h):
            sub = grp[p::h]
            if len(sub) >= min_points and np.ptp(sub) > 0:
                ac = pd.Series(sub).autocorr(lag=1)
                if np.isfinite(ac):
                    phase_acs.append(ac)
        if phase_acs:
            acs.append(float(np.median(phase_acs)))
    if not acs:
        return {"checked": False, "flagged": False, "median_ac1": float("nan"),
                "note": f"fewer than {min_points} points per group after "
                        f"subsampling every {h} dates"}

    med = float(np.median(acs))
    flagged = med > threshold
    return {
        "checked": True,
        "flagged": bool(flagged),
        "median_ac1": med,
        "n_groups": len(acs),
        "note": ("median within-group lag-1 autocorrelation (subsampled every "
                 f"{h} dates) exceeds {threshold}; target may be a price level, "
                 "on which R^2 is not evidence of skill") if flagged else "",
    }


# =============================================================================
# Directional accuracy
# =============================================================================

@dataclass
class DirectionalResult:
    n: int
    accuracy: float
    up_share: float
    n_zero_true_dropped: int
    coverage: float = 1.0       # share of scored rows with a non-zero prediction

    def __str__(self) -> str:
        return (f"n={self.n}  accuracy={self.accuracy:.4f}  "
                f"up_share={self.up_share:.4f}  coverage={self.coverage:.4f}")


def _as_direction(pred, kind: str) -> np.ndarray:
    """Convert predictions to {-1, 0, +1}. Explicit kind required."""
    p = np.asarray(pred, dtype=float)
    if kind == "direction":
        finite = p[np.isfinite(p)]
        if finite.size and not np.isin(finite, (-1.0, 0.0, 1.0)).all():
            raise ValueError(
                "pred_kind='direction' requires values in {-1, 0, +1}. "
                "If these are predicted returns use pred_kind='return'; "
                "if they are probabilities, threshold them first."
            )
        return p
    if kind == "return":
        return np.sign(p)
    raise ValueError("pred_kind must be 'direction' or 'return'")


def directional_accuracy(y_true, y_pred, pred_kind: str) -> DirectionalResult:
    """Raw directional accuracy. Zero true returns are DROPPED (documented).

    A prediction of 0 is an abstention and is scored as a MISS: abstaining
    cannot raise accuracy. `coverage` reports how often the model committed.

    This number is meaningless alone. Pass it through bootstrap_edge() or
    benchmark_table() to compare it against baselines.
    """
    _check_lengths(y_true=y_true, y_pred=y_pred)
    yt = np.sign(np.asarray(y_true, dtype=float))
    yp = _as_direction(y_pred, pred_kind)
    finite = np.isfinite(yt) & np.isfinite(yp)
    n_zero = int((finite & (yt == 0)).sum())
    m = finite & (yt != 0)
    yt, yp = yt[m], yp[m]
    if yt.size == 0:
        raise ValueError("no valid observations")
    return DirectionalResult(
        n=int(yt.size),
        accuracy=float((yt == yp).mean()),
        up_share=float((yt > 0).mean()),
        n_zero_true_dropped=n_zero,
        coverage=float((yp != 0).mean()),
    )


# =============================================================================
# Inference: block length, grouped t-test, stationary block bootstrap
# =============================================================================

def optimal_block_length(x) -> float:
    """Politis & White (2004) block length for the stationary bootstrap,
    with the Patton, Politis & White (2009) correction.

    Returns a value in [1, n/3]. 1.0 for a constant or near-white series.
    """
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = x.size
    if n < 10:
        return 1.0
    x = x - x.mean()
    if np.allclose(x, 0.0):
        return 1.0
    kn = max(5, int(np.sqrt(np.log10(n))))
    mmax = int(np.ceil(np.sqrt(n))) + kn
    mmax = min(mmax, n - 1)
    acov = np.array([x[: n - k] @ x[k:] / n for k in range(mmax + 1)])
    rho = acov / acov[0]
    thr = 2.0 * np.sqrt(np.log10(n) / n)
    mhat = mmax - kn
    for m in range(1, mmax - kn + 1):
        if np.all(np.abs(rho[m: m + kn]) < thr):
            mhat = m
            break
    M = min(2 * max(mhat, 1), mmax)
    k = np.arange(-M, M + 1)
    r = np.abs(k) / M
    lam = np.where(r <= 0.5, 1.0, 2.0 * (1.0 - r))
    ac = acov[np.abs(k)]
    G = float(np.sum(lam * np.abs(k) * ac))
    g0 = float(np.sum(lam * ac))
    if g0 <= 0:
        return 1.0
    b = (2.0 * G ** 2 / g0 ** 2) ** (1.0 / 3.0) * n ** (1.0 / 3.0)
    return float(np.clip(b, 1.0, n / 3.0))


def grouped_t_test(date_codes, values, n_groups: int = 4, alpha: float = 0.05) -> dict:
    """Ibragimov & Mueller (2010) t-test on K contiguous groups of dates.

    The mean of `values` is computed within each of K contiguous, equal-size
    blocks of DATES (a date's rows never straddle groups); the K group means
    are treated as approximately independent and compared with a Student t
    with K-1 degrees of freedom. Valid under strong, persistent dependence
    as long as dependence across group boundaries is weak, at the price of
    power. With K=4 it held 0.032 false 'beats' (nominal 0.025) in the
    regime-switching scenario where the block bootstrap gave 0.25.
    """
    codes = np.asarray(date_codes)
    v = np.asarray(values, dtype=float)
    n_dates = int(codes.max()) + 1 if codes.size else 0
    K = int(n_groups)
    if K < 2 or n_dates < K:
        raise ValueError(f"need at least {K} dates and K >= 2")
    group_of_date = np.repeat(np.arange(K), [len(c) for c in np.array_split(np.arange(n_dates), K)])
    g = group_of_date[codes]
    sums = np.bincount(g, weights=v, minlength=K)
    cnts = np.bincount(g, minlength=K)
    means = sums / np.maximum(cnts, 1)
    mean = float(means.mean())
    sd = float(means.std(ddof=1))
    if sd == 0.0:
        t = np.inf if mean > 0 else (-np.inf if mean < 0 else 0.0)
        half = 0.0
    else:
        se = sd / np.sqrt(K)
        t = mean / se
        half = float(stats.t.ppf(1 - alpha / 2, K - 1) * se)
    return {
        "estimate": mean,
        "ci_low": mean - half,
        "ci_high": mean + half,
        "t": float(t),
        "p_one_sided": float(stats.t.sf(t, K - 1)) if np.isfinite(t) else float(t < 0),
        "n_groups": K,
        "group_means": means.tolist(),
    }


@dataclass
class BootstrapResult:
    baseline: str
    model_accuracy: float
    baseline_accuracy: float
    edge: float
    ci_low: float
    ci_high: float
    share_edge_le_zero: float   # share of bootstrap draws <= 0; NOT a p-value
    n_obs: int
    n_dates: int
    mean_block_len: float
    n_boot: int
    robust_ci_low: float = float("nan")
    robust_ci_high: float = float("nan")
    robust_p_one_sided: float = float("nan")
    robust_groups: int = 0
    effective_blocks: float = float("nan")
    notes: list = field(default_factory=list)

    @property
    def ci_excludes_zero(self) -> bool:
        """Bootstrap interval alone excludes zero (kept for compatibility)."""
        return self.ci_low > 0.0

    @property
    def robust_excludes_zero(self) -> bool:
        return self.robust_ci_low > 0.0

    @property
    def significant(self) -> bool:
        """Both the bootstrap and the grouped t-test put the edge above zero."""
        return self.ci_excludes_zero and self.robust_excludes_zero

    def __str__(self) -> str:
        v = "significant" if self.significant else "not significant"
        return (f"vs {self.baseline:<14} acc={self.model_accuracy:.4f} "
                f"base={self.baseline_accuracy:.4f} edge={self.edge:+.4f} "
                f"boot 95% CI [{self.ci_low:+.4f}, {self.ci_high:+.4f}] "
                f"grouped-t CI [{self.robust_ci_low:+.4f}, {self.robust_ci_high:+.4f}]  ({v})")


def _date_block_indices(n_dates: int, mean_block: float, rng) -> np.ndarray:
    """Stationary bootstrap (Politis & Romano): geometric block lengths,
    contiguous blocks of DATES with wraparound."""
    p = 1.0 / max(mean_block, 1.0)
    new_block = rng.random(n_dates) < p
    new_block[0] = True
    block_id = np.cumsum(new_block) - 1
    starts_at = np.flatnonzero(new_block)
    offset = np.arange(n_dates) - starts_at[block_id]
    starts = rng.integers(0, n_dates, size=starts_at.size)
    return (starts[block_id] + offset) % n_dates


MIN_EFFECTIVE_BLOCKS = 20


def bootstrap_edge(
    dates, y_true, y_pred, baseline_pred, *,
    pred_kind: str,
    baseline_kind: str = "direction",
    baseline_name: str = "baseline",
    horizon: int = 1,
    mean_block_len: float | None = None,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
    robust_groups: int = 4,
    market_tz: str | None = None,
) -> BootstrapResult:
    """Paired model-vs-baseline edge with two dependence-aware intervals.

    1. Stationary block bootstrap over contiguous blocks of DATES. Resampling
       whole dates handles cross-sectional dependence exactly. Mean block
       length defaults to max(2 * horizon, Politis-White estimate on the daily
       hit-difference series).
    2. Grouped t-test (Ibragimov-Mueller) on `robust_groups` contiguous date
       groups. Robust to persistent dependence that the bootstrap misses.

    `significant` requires both. The bootstrap alone over-rejected 10x under
    regime-like dependence (REVIEW_FINDINGS.md, 1.2).

    `notes` flags conditions under which the intervals are unreliable.
    """
    _check_lengths(dates=dates, y_true=y_true, y_pred=y_pred, baseline_pred=baseline_pred)
    d = _clean_dates(dates, market_tz=market_tz)
    yt = np.sign(np.asarray(y_true, dtype=float))
    yp = _as_direction(y_pred, pred_kind)
    yb = _as_direction(baseline_pred, baseline_kind)

    m = np.isfinite(yt) & np.isfinite(yp) & np.isfinite(yb) & (yt != 0)
    yt, yp, yb, d = yt[m], yp[m], yb[m], d[m].reset_index(drop=True)

    hit_m = (yt == yp).astype(np.float64)
    hit_b = (yt == yb).astype(np.float64)
    diff = hit_m - hit_b

    codes, uniques = pd.factorize(d, sort=True)
    n_dates = len(uniques)
    if n_dates < 20:
        raise ValueError(f"need >= 20 distinct test dates, got {n_dates}")

    t = dependent_mean_test(codes, diff, horizon=horizon, mean_block_len=mean_block_len,
                            n_boot=n_boot, alpha=alpha, seed=seed,
                            robust_groups=robust_groups)
    return BootstrapResult(
        baseline=baseline_name,
        model_accuracy=float(hit_m.mean()),
        baseline_accuracy=float(hit_b.mean()),
        edge=t["estimate"],
        ci_low=t["ci_low"], ci_high=t["ci_high"],
        share_edge_le_zero=t["share_le_zero"],
        n_obs=int(yt.size), n_dates=n_dates,
        mean_block_len=t["mean_block_len"], n_boot=n_boot,
        robust_ci_low=t["robust_ci_low"], robust_ci_high=t["robust_ci_high"],
        robust_p_one_sided=t["robust_p_one_sided"], robust_groups=t["robust_groups"],
        effective_blocks=t["effective_blocks"], notes=t["notes"],
    )


def dependent_mean_test(date_codes, values, *, horizon: int = 1,
                        mean_block_len: float | None = None, n_boot: int = 1000,
                        alpha: float = 0.05, seed: int = 0,
                        robust_groups: int = 4) -> dict:
    """Inference on the mean of `values` whose rows are grouped by date.

    date_codes : integer date index per row, 0..n_dates-1 in time order.
    Rows of one date are resampled together (cross-sectional dependence);
    dates are resampled in stationary blocks (serial dependence). A grouped
    t-test on `robust_groups` contiguous date groups runs alongside.

    `significant_positive` / `significant_negative` require both intervals to
    exclude zero on that side. Used by bootstrap_edge (hit differences), the
    signal test (daily IC) and the event study (per-event effects).
    """
    codes = np.asarray(date_codes, dtype=np.int64)
    v = np.asarray(values, dtype=float)
    _check_lengths(date_codes=codes, values=v)
    if not np.isfinite(v).all():
        raise ValueError("values must be finite; drop missing rows first")
    n_dates = int(codes.max()) + 1 if codes.size else 0
    if n_dates < 20:
        raise ValueError(f"need >= 20 distinct dates, got {n_dates}")

    order = np.argsort(codes, kind="mergesort")
    counts = np.bincount(codes, minlength=n_dates)
    ptr = np.concatenate([[0], np.cumsum(counts)])[:-1]

    notes: list[str] = []
    if mean_block_len:
        L = float(mean_block_len)
    else:
        present = counts > 0
        daily = (np.bincount(codes, weights=v, minlength=n_dates)[present]
                 / counts[present])
        L = max(float(2 * horizon), optimal_block_length(daily), 2.0)
    eff_blocks = n_dates / L
    if eff_blocks < MIN_EFFECTIVE_BLOCKS:
        notes.append(
            f"only {eff_blocks:.1f} effective blocks (n_dates={n_dates}, block "
            f"length={L:.1f}); the bootstrap interval is unreliable. Use more "
            "dates or a shorter horizon."
        )

    rng = np.random.default_rng(seed)
    means = np.empty(n_boot)
    for b in range(n_boot):
        di = _date_block_indices(n_dates, L, rng)
        lens = counts[di]
        total = int(lens.sum())
        if total == 0:
            means[b] = 0.0
            continue
        base_ptr = np.repeat(ptr[di], lens)
        within = np.arange(total) - np.repeat(np.cumsum(lens) - lens, lens)
        means[b] = v[order[base_ptr + within]].mean()
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])

    K = int(robust_groups)
    gt = grouped_t_test(codes, v, n_groups=K, alpha=alpha)
    if n_dates / K < 2 * horizon:
        notes.append(
            f"grouped t-test groups span {n_dates / K:.1f} dates, under "
            f"2 x horizon={2 * horizon}; overlapping labels make groups dependent."
        )
    est = float(v.mean())
    return {
        "estimate": est,
        "ci_low": float(lo), "ci_high": float(hi),
        "robust_ci_low": gt["ci_low"], "robust_ci_high": gt["ci_high"],
        "robust_p_one_sided": gt["p_one_sided"],
        "robust_groups": K, "group_means": gt["group_means"],
        "significant_positive": bool(lo > 0 and gt["ci_low"] > 0),
        "significant_negative": bool(hi < 0 and gt["ci_high"] < 0),
        "share_le_zero": float((means <= 0).mean()),
        "mean_block_len": L, "effective_blocks": float(eff_blocks),
        "n_obs": int(v.size), "n_dates": n_dates, "alpha": alpha, "notes": notes,
    }


def benchmark_table(
    dates, y_true, y_pred, *, pred_kind: str, horizon: int = 1,
    extra_baselines: Mapping[str, Sequence] | None = None,
    market_tz: str | None = None,
    **kw,
) -> pd.DataFrame:
    """Run the model against a suite of baselines through one pipeline.

    Built-in: always_up, always_down, coin_flip (reported, never chosen as
    strongest). Pass previous-day sign or a
    momentum rule via extra_baselines (they need panel structure the harness
    does not have). Every baseline is scored on the same rows: a row where
    any baseline is missing is dropped for all.

    excludes_0 is True only when BOTH intervals exclude zero.
    """
    yt = np.asarray(y_true, dtype=float).copy()
    _check_lengths(dates=dates, y_true=yt, y_pred=y_pred,
                   **{f"baseline[{k}]": v for k, v in (extra_baselines or {}).items()})
    rng = np.random.default_rng(kw.get("seed", 0))
    baselines: dict[str, np.ndarray] = {
        "always_up": np.ones_like(yt),
        "always_down": -np.ones_like(yt),
        "coin_flip": rng.choice([-1.0, 1.0], size=yt.size),
    }
    if extra_baselines:
        for k, v in extra_baselines.items():
            baselines[k] = np.sign(np.asarray(v, dtype=float))
    common = np.logical_and.reduce([np.isfinite(b) for b in baselines.values()])
    yt[~common] = np.nan

    rows, notes = [], []
    for name, bp in baselines.items():
        r = bootstrap_edge(dates, yt, y_pred, bp, pred_kind=pred_kind,
                           baseline_name=name, horizon=horizon,
                           market_tz=market_tz, **kw)
        notes.extend(n for n in r.notes if n not in notes)
        rows.append({
            "baseline": name,
            "model_acc": round(r.model_accuracy, 4),
            "baseline_acc": round(r.baseline_accuracy, 4),
            "edge": round(r.edge, 4),
            "ci_low": round(r.ci_low, 4),
            "ci_high": round(r.ci_high, 4),
            "robust_ci_low": round(r.robust_ci_low, 4),
            "robust_ci_high": round(r.robust_ci_high, 4),
            "boot_excl_0": r.ci_excludes_zero,
            "robust_excl_0": r.robust_excludes_zero,
            "excludes_0": r.significant,
            "robust_p": r.robust_p_one_sided,
        })
    tbl = pd.DataFrame(rows).sort_values("baseline_acc", ascending=False,
                                         ignore_index=True)
    # A random baseline (coin_flip) cannot beat the better constant rule in
    # expectation; it can only top the table by luck, and comparing against
    # it adds its own noise. The strongest baseline is chosen among the
    # deterministic ones: built-in constants and caller-supplied rules.
    tbl["strongest"] = False
    eligible = tbl.index[tbl["baseline"] != "coin_flip"]
    tbl.loc[eligible[0], "strongest"] = True   # highest deterministic baseline
    tbl.attrs["notes"] = notes
    return tbl


def benchmark_verdict(tbl: pd.DataFrame) -> dict:
    """The verdict is against the STRONGEST baseline only.

    Beating a weak baseline is not evidence. A model that predicts pure noise
    will "significantly" beat always-down in an up-drifting sample, and will
    beat a coin flip whenever the sample is unbalanced. Only the hardest
    baseline in the table carries information.
    """
    if tbl.empty:
        raise ValueError("empty benchmark table")
    row = tbl.loc[tbl["strongest"]].iloc[0]
    beaten = [r.baseline for r in tbl.itertuples() if r.excludes_0]
    out = {
        "strongest_baseline": row["baseline"],
        "strongest_baseline_acc": float(row["baseline_acc"]),
        "model_acc": float(row["model_acc"]),
        "edge_vs_strongest": float(row["edge"]),
        "ci": (float(row["ci_low"]), float(row["ci_high"])),
        "beats_strongest": bool(row["excludes_0"]),
        "baselines_beaten": beaten,
        "note": ("" if row["excludes_0"] else
                 "Model does not beat the strongest baseline. Any other "
                 "baseline it beats is not evidence of skill."),
        "reliability_notes": list(tbl.attrs.get("notes", [])),
    }
    if "robust_ci_low" in tbl.columns:
        out["robust_ci"] = (float(row["robust_ci_low"]), float(row["robust_ci_high"]))
    if "robust_p" in tbl.columns:
        out["robust_p_one_sided"] = float(row["robust_p"])
    return out


# =============================================================================
# Scaling / fitted-transformer verification
# =============================================================================

def fit_scaler_on_train(X, train_idx, test_idx, scaler=None):
    """Fit on train, transform both. Validates indices and finiteness."""
    X = np.asarray(X, dtype=float)
    tr, te = np.asarray(train_idx), np.asarray(test_idx)
    if np.intersect1d(tr, te).size:
        raise ValueError("train_idx and test_idx overlap")
    if tr.size == 0 or te.size == 0:
        raise ValueError("empty train or test index")
    if max(tr.max(), te.max()) >= len(X) or min(tr.min(), te.min()) < 0:
        raise ValueError("index out of range for X")
    if not np.isfinite(X[tr]).all() or not np.isfinite(X[te]).all():
        raise ValueError("X contains NaN or inf")

    if scaler is None:
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler()
    scaler.fit(X[tr])
    return scaler.transform(X[tr]), scaler.transform(X[te]), scaler


_PARAM_ATTRS = ("mean_", "scale_", "var_", "data_min_", "data_max_", "center_",
                "components_", "statistics_", "quantiles_")


def verify_scaler_fitted_on_train(scaler, X, train_idx, *, probe_rows: int = 500,
                                  seed: int = 0) -> tuple[bool, str]:
    """VERIFY (not assert) that a fitted transformer saw only training rows.

    Refits a clone on X[train_idx] and compares transform() output on a probe
    of X, so any deterministic transformer works (scalers, PCA, imputers,
    sklearn Pipelines). Falls back to comparing learned attributes when the
    object has no transform(). A transformer with unseeded randomness can
    differ from its own refit; seed it (random_state) before verifying.
    """
    try:
        from sklearn.base import clone
    except ImportError:
        return False, "sklearn unavailable"

    X = np.asarray(X, dtype=float)
    tr = np.asarray(train_idx)
    try:
        ref = clone(scaler).fit(X[tr])
    except Exception as exc:
        return False, f"could not refit a clone on train rows ({exc})"

    if hasattr(scaler, "transform"):
        rng = np.random.default_rng(seed)
        probe = X[rng.choice(len(X), size=min(probe_rows, len(X)), replace=False)]
        try:
            a, b = scaler.transform(probe), ref.transform(probe)
        except Exception as exc:
            return False, f"transform() failed on probe rows ({exc})"
        a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        if a.shape == b.shape and np.allclose(a, b, rtol=1e-6, atol=1e-9, equal_nan=True):
            return True, f"transform() matches a train-only refit on {len(probe)} probe rows"
        dev = float(np.nanmax(np.abs(a - b))) if a.shape == b.shape else float("inf")
        return False, (f"transform() differs from a train-only refit (max abs diff "
                       f"{dev:.3g}); fitted on rows outside train, or unseeded randomness")

    params = [a for a in _PARAM_ATTRS if hasattr(scaler, a) and hasattr(ref, a)]
    if not params:
        return False, "no transform() and no comparable fitted attributes found"
    for a in params:
        if not np.allclose(getattr(scaler, a), getattr(ref, a), equal_nan=True):
            return False, f"{a} differs from a train-only fit"
    return True, f"matches train-only fit on {', '.join(params)}"


def feature_target_leak_check(X_test, y_test, *, max_abs_rank_corr: float = 0.9) -> dict:
    """Flag feature columns that are near-copies of the target.

    Same-row Spearman correlation between each feature and the target. A
    column with |rho| above the threshold almost certainly contains the
    target (an off-by-one window, a label column left in X). Subtle leaks
    (the target inside a 20-day average) produce small correlations and are
    NOT detected.
    """
    X = np.asarray(X_test, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    y = np.asarray(y_test, dtype=float)
    _check_lengths(X_test=X, y_test=y)
    yr = pd.Series(y).rank()
    worst, worst_col = 0.0, None
    for j in range(X.shape[1]):
        col = pd.Series(X[:, j])
        ok = col.notna() & yr.notna()
        if ok.sum() < 10 or col[ok].nunique() < 2:
            continue
        rho = col[ok].rank().corr(yr[ok])
        if np.isfinite(rho) and abs(rho) > abs(worst):
            worst, worst_col = float(rho), j
    return {
        "flagged": bool(abs(worst) > max_abs_rank_corr),
        "max_abs_rank_corr": abs(worst),
        "column": worst_col,
    }


# =============================================================================
# Audit with VERIFIED / ASSERTED / NOT RUN separation
# =============================================================================

KINDS = ("VERIFIED", "ASSERTED", "NOT RUN")


@dataclass
class AuditReport:
    checks: list = field(default_factory=list)

    def add(self, name: str, passed: bool | None, kind: str, detail: str = "") -> None:
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}")
        self.checks.append({"check": name, "kind": kind,
                            "pass": None if kind == "NOT RUN" else bool(passed),
                            "detail": detail})

    def not_run(self, name: str, detail: str) -> None:
        self.add(name, None, "NOT RUN", detail)

    @property
    def complete(self) -> bool:
        return not any(c["kind"] == "NOT RUN" for c in self.checks)

    @property
    def all_passed(self) -> bool:
        """Every check ran and passed. An empty or incomplete audit is False."""
        ran = [c for c in self.checks if c["kind"] != "NOT RUN"]
        return bool(ran) and self.complete and all(c["pass"] for c in ran)

    @property
    def verified_passed(self) -> bool:
        v = [c for c in self.checks if c["kind"] == "VERIFIED"]
        return bool(v) and all(c["pass"] for c in v)

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.checks)

    def to_dict(self) -> dict:
        return {"verified_passed": self.verified_passed, "complete": self.complete,
                "all_passed": self.all_passed, "checks": list(self.checks)}

    def __str__(self) -> str:
        if not self.checks:
            return "AUDIT EMPTY — no checks were run"
        out = []
        labels = {"VERIFIED": "", "ASSERTED": "  (caller's word, not checked)",
                  "NOT RUN": "  (inputs not supplied; nothing was checked)"}
        for kind in KINDS:
            rows = [c for c in self.checks if c["kind"] == kind]
            if not rows:
                continue
            out.append(f"[{kind}]{labels[kind]}")
            for c in rows:
                tag = "----" if kind == "NOT RUN" else ("PASS" if c["pass"] else "FAIL")
                out.append(f"  {tag}  {c['check']}")
                if c["detail"]:
                    out.append(f"        {c['detail']}")
        n_ast = sum(c["kind"] == "ASSERTED" for c in self.checks)
        n_nr = sum(c["kind"] == "NOT RUN" for c in self.checks)
        out.append("")
        out.append("VERIFIED CHECKS PASSED" if self.verified_passed
                   else "VERIFIED CHECKS FAILED")
        if n_nr:
            out.append(f"AUDIT INCOMPLETE: {n_nr} check(s) NOT RUN.")
        if n_ast:
            out.append(f"{n_ast} item(s) were ASSERTED, not verified.")
        return "\n".join(out)


def audit(
    dates_train, dates_test, y_target, spec: SplitSpec, *,
    all_dates=None,
    target_groups=None,
    scaler=None, X=None, train_idx=None, test_idx=None,
    y_pred=None, pred_kind: str | None = None,
    max_plausible_edge: float = 0.10,
    universe_is_point_in_time: bool | None = None,
    market_tz: str | None = None,
) -> AuditReport:
    """Run checks. VERIFIED items are computed; ASSERTED items are the
    caller's word; NOT RUN items lacked the inputs and make the audit
    incomplete.

    all_dates : the full date column the split was made from (train, purged
                and test rows). Required to measure the purge gap: purged dates
                are in neither dates_train nor dates_test.
    y_target  : test-set targets, aligned with dates_test.
    X, test_idx : with y_target, enable the feature-near-copy check on X[test_idx].
    y_pred, pred_kind : enable the implausible-edge check.
    """
    a = AuditReport()
    _check_lengths(dates_test=dates_test, y_target=y_target,
                   target_groups=target_groups, y_pred=y_pred)
    dtr = _clean_dates(dates_train, market_tz=market_tz)
    dte = _clean_dates(dates_test, market_tz=market_tz)
    utr, ute = np.sort(dtr.unique()), np.sort(dte.unique())

    a.add("Test window strictly after train window", utr.max() < ute.min(),
          "VERIFIED",
          f"train ends {pd.Timestamp(utr.max()).date()}, "
          f"test starts {pd.Timestamp(ute.min()).date()}")

    a.add("No dates shared between train and test",
          len(set(utr) & set(ute)) == 0, "VERIFIED")

    gap_name = "Purge gap covers the label horizon and embargo"
    if all_dates is not None:
        universe = np.sort(_clean_dates(all_dates, market_tz=market_tz).unique())
        missing = np.setdiff1d(np.concatenate([utr, ute]), universe)
        if missing.size:
            a.add(gap_name, False, "VERIFIED",
                  f"{missing.size} train/test date(s) are not in all_dates")
        else:
            gap_obs = int(np.searchsorted(universe, ute.min())
                          - np.searchsorted(universe, utr.max()) - 1)
            a.add(gap_name, gap_obs >= spec.required_gap, "VERIFIED",
                  f"gap={gap_obs} observation dates; required >= "
                  f"{spec.required_gap} (horizon {spec.horizon} - 1 + embargo "
                  f"{spec.embargo}), counted in dates present in all_dates")
    else:
        a.not_run(gap_name, "pass all_dates (the full date column) so the purged "
                            "dates between train and test can be counted")

    if target_groups is not None:
        tg = pd.Series(np.asarray(target_groups))
        n_groups = int(tg.nunique())
        dup = int(pd.DataFrame({"g": tg, "d": dte}).duplicated().sum())
        rows_per_date = len(dte) / max(len(ute), 1)
        collapsed = n_groups > 1 and rows_per_date < 1.5
        ok = dup == 0 and not collapsed
        detail = (f"{len(dte)} rows, {len(ute)} distinct dates, {n_groups} groups, "
                  f"{rows_per_date:.1f} rows/date, {dup} duplicate (group, date) rows")
        if collapsed:
            detail += (" — about one row per date despite multiple groups: dates are "
                       "probably per-row (shifted or row-indexed), which defeats "
                       "date-level splitting and resampling")
        a.add("Panel: test dates carry the cross-section, no duplicates", ok,
              "VERIFIED", detail)
    else:
        a.not_run("Panel: test dates carry the cross-section, no duplicates",
                  "pass target_groups (e.g. ticker) for panel data")

    lw = level_warning(y_target, groups=target_groups, dates=dte, horizon=spec.horizon)
    if lw["checked"]:
        detail = lw.get("note") or f"median within-group lag-1 ac = {lw['median_ac1']:.3f}"
        a.add("Target does not look like a price level [HEURISTIC]",
              not lw["flagged"], "VERIFIED", detail)
    else:
        a.not_run("Target does not look like a price level [HEURISTIC]", lw["note"])

    if scaler is not None and X is not None and train_idx is not None:
        ok, why = verify_scaler_fitted_on_train(scaler, X, train_idx)
        a.add("Scaler/transformer fitted on train only", ok, "VERIFIED", why)
    else:
        a.not_run("Scaler/transformer fitted on train only",
                  "pass scaler, X and train_idx")

    if X is not None and test_idx is not None:
        Xa = np.asarray(X, dtype=float)
        Xte = Xa[np.asarray(test_idx)]
        _check_lengths(X_test=Xte, y_target=y_target)
        fl = feature_target_leak_check(Xte, y_target)
        a.add("No feature is a near-copy of the target", not fl["flagged"], "VERIFIED",
              f"max |rank corr| feature vs target = {fl['max_abs_rank_corr']:.3f}"
              + (f" (column {fl['column']}): the target is almost certainly in X"
                 if fl["flagged"] else ""))
    else:
        a.not_run("No feature is a near-copy of the target", "pass X and test_idx")

    if y_pred is not None and pred_kind is not None:
        dr = directional_accuracy(y_target, y_pred, pred_kind)
        base = max(dr.up_share, 1 - dr.up_share)
        edge = dr.accuracy - base
        a.add("Edge is plausible for return prediction [HEURISTIC]",
              edge <= max_plausible_edge, "VERIFIED",
              f"accuracy {dr.accuracy:.3f} vs best constant {base:.3f} "
              f"(edge {edge:+.3f}, limit {max_plausible_edge:+.2f})"
              + ("; an edge this large on returns usually means leakage — "
                 "investigate before reporting" if edge > max_plausible_edge else ""))
    else:
        a.not_run("Edge is plausible for return prediction [HEURISTIC]",
                  "pass y_pred and pred_kind")

    if universe_is_point_in_time is not None:
        a.add("Universe is point-in-time", universe_is_point_in_time, "ASSERTED",
              "the harness cannot inspect index constituent history")
    else:
        a.not_run("Universe is point-in-time",
                  "pass universe_is_point_in_time=True/False to state it")
    return a


# =============================================================================
KNOWN_LIMITATIONS = """
This harness does NOT check, and passing it does NOT establish:

  Feature construction
    - features built from information unavailable at prediction time; only
      near-copies of the target are detected (|rank corr| > 0.9)
    - rolling windows that span the train/test boundary
    - restated fundamentals, revised macro data, as-of availability
    - decision vs. execution timestamps (a 16:05 release cannot be traded
      at 16:00, but a daily dataset will not show that)

  Data integrity
    - split/dividend adjustment of prices
    - corporate actions, ticker reuse, delisted and merged securities
    - point-in-time index constituents (ASSERTED only)
    - the market timezone: for tz-naive input the harness assumes the dates
      are already market-local observation dates and cannot verify it
    - near-duplicate documents split across the train/test boundary

  Evaluation design
    - no validation split; using the test set to choose models, features or
      hyperparameters invalidates it
    - a single split can be one regime (walk-forward: see finance_eval.walkforward)
    - no regime breakdown (bull/bear, high/low volatility)
    - testing many models or subgroups inflates false positives regardless of
      what any single result shows (ledger: see finance_eval.ledger)

  Inference
    - observation granularity is assumed DAILY. Dates are normalized to
      midnight, so an intraday design is collapsed to days (conservative for
      inference, but bar-level designs are not supported)
    - the grouped t-test assumes weak dependence across its K groups; very
      long regimes relative to the test window still undermine it
    - with overlapping labels the bootstrap improves on iid resampling but
      does not fully reproduce the dependence structure
    - the level and plausible-edge checks are HEURISTICS, not tests

  Economic value (this module)
    - no transaction costs, PnL, Sharpe or drawdown here: a statistically
      detectable directional edge can still lose money

This module exists to stop an accuracy figure being reported without a
baseline. Whether a model has alpha is graded by finance_eval.certify:
net-of-cost Deflated Sharpe, factor alpha, robustness, overfitting across
variants, and a registered forward test. Even its top level,
forward_confirmed, is evidence, not proof; it still ignores market impact,
borrow costs and capacity, and trials it is not told about.
"""
