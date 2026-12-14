"""
finance_eval.walkforward — walk-forward (rolling-origin) evaluation.

One chronological split tests one regime. Walk-forward cuts the timeline into
consecutive test blocks; each block is predicted by a model fitted only on
dates before it, separated by the same purge and embargo as
chronological_split (gap = horizon + embargo observation dates).

    folds = walk_forward_splits(df["date"], WalkForwardSpec(n_folds=5, horizon=5))
    wf = walk_forward_predict(df["date"], fit_predict, spec)
    ev = walk_forward_evaluate(df["date"], y, wf, pred_kind="direction", horizon=5)

The out-of-sample predictions of all folds are pooled for inference (more
test data, more power than a single split), and every fold is also scored
on its own so a result carried by one period is visible.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from .core import (_as_direction, _check_lengths, _clean_dates, benchmark_table,
                   benchmark_verdict)

__all__ = ["WalkForwardSpec", "Fold", "walk_forward_splits",
           "WalkForwardResult", "walk_forward_predict", "walk_forward_evaluate"]


@dataclass(frozen=True)
class WalkForwardSpec:
    """Walk-forward configuration. All lengths are in observation dates.

    n_folds         : number of consecutive test blocks
    min_train_dates : training dates available to the first fold (after purge)
    mode            : "expanding" (train on all history) or "rolling"
    train_window    : rolling mode only: training dates per fold
    horizon, embargo: as in SplitSpec; gap between train and test is
                      horizon + embargo dates
    min_test_dates  : smallest acceptable test block
    """
    n_folds: int = 5
    min_train_dates: int = 60
    mode: str = "expanding"
    train_window: int | None = None
    horizon: int = 1
    embargo: int = 0
    min_test_dates: int = 20

    def __post_init__(self) -> None:
        if self.n_folds < 1:
            raise ValueError("n_folds must be >= 1")
        if self.horizon < 1 or self.embargo < 0:
            raise ValueError("horizon must be >= 1 and embargo >= 0")
        if self.mode not in ("expanding", "rolling"):
            raise ValueError("mode must be 'expanding' or 'rolling'")
        if self.mode == "rolling" and not self.train_window:
            raise ValueError("rolling mode needs train_window")
        if self.min_train_dates < 1:
            raise ValueError("min_train_dates must be >= 1")


@dataclass
class Fold:
    index: int
    train_idx: np.ndarray
    test_idx: np.ndarray
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    gap_dates: int

    def summary(self) -> dict:
        return {"fold": self.index,
                "train": f"{self.train_start.date()} .. {self.train_end.date()}",
                "test": f"{self.test_start.date()} .. {self.test_end.date()}",
                "n_train": int(self.train_idx.size), "n_test": int(self.test_idx.size),
                "gap_dates": self.gap_dates}


def walk_forward_splits(dates, spec: WalkForwardSpec = WalkForwardSpec(), *,
                        market_tz: str | None = None) -> list[Fold]:
    """Return the folds: positional (train_idx, test_idx) per test block."""
    d = _clean_dates(dates, market_tz=market_tz)
    u = np.sort(d.unique())
    n = len(u)
    gap = spec.horizon + spec.embargo
    first_test = spec.min_train_dates + gap
    span = n - first_test
    if span < spec.n_folds * spec.min_test_dates:
        raise ValueError(
            f"{n} dates leave {max(span, 0)} for testing; {spec.n_folds} folds x "
            f"min_test_dates={spec.min_test_dates} needs {spec.n_folds * spec.min_test_dates}. "
            "Use fewer folds, a smaller min_train_dates, or more data."
        )
    blocks = np.array_split(np.arange(first_test, n), spec.n_folds)

    codes = np.searchsorted(u, d.to_numpy())
    folds = []
    for k, blk in enumerate(blocks):
        t0, t1 = int(blk[0]), int(blk[-1])
        tr_hi = t0 - gap                                   # exclusive
        tr_lo = 0 if spec.mode == "expanding" else max(0, tr_hi - spec.train_window)
        train_idx = np.flatnonzero((codes >= tr_lo) & (codes < tr_hi))
        test_idx = np.flatnonzero((codes >= t0) & (codes <= t1))
        if train_idx.size == 0 or test_idx.size == 0:
            raise AssertionError(f"fold {k}: empty train or test")
        gap_obs = t0 - (tr_hi - 1) - 1
        assert gap_obs == gap, "purge invariant violated"
        folds.append(Fold(k, train_idx, test_idx,
                          pd.Timestamp(u[tr_lo]), pd.Timestamp(u[tr_hi - 1]),
                          pd.Timestamp(u[t0]), pd.Timestamp(u[t1]), gap_obs))
    return folds


@dataclass
class WalkForwardResult:
    oos_pred: np.ndarray            # aligned with input rows; NaN where never tested
    fold_of_row: np.ndarray         # fold index per row; -1 where never tested
    folds: list

    @property
    def test_mask(self) -> np.ndarray:
        return self.fold_of_row >= 0

    def fold_table(self) -> pd.DataFrame:
        return pd.DataFrame([f.summary() for f in self.folds])


def walk_forward_predict(dates, fit_predict: Callable[[np.ndarray, np.ndarray], np.ndarray],
                         spec: WalkForwardSpec = WalkForwardSpec(), *,
                         market_tz: str | None = None) -> WalkForwardResult:
    """Run fit_predict(train_idx, test_idx) -> predictions for test_idx, per fold.

    fit_predict must fit ONLY on train_idx (including any scaler, feature
    selection or orientation choice) and return one prediction per test row.
    """
    folds = walk_forward_splits(dates, spec, market_tz=market_tz)
    n = len(dates)
    pred = np.full(n, np.nan)
    fold_of_row = np.full(n, -1)
    for f in folds:
        p = np.asarray(fit_predict(f.train_idx, f.test_idx), dtype=float)
        if p.shape != (f.test_idx.size,):
            raise ValueError(f"fold {f.index}: fit_predict returned shape {p.shape}, "
                             f"expected ({f.test_idx.size},)")
        pred[f.test_idx] = p
        fold_of_row[f.test_idx] = f.index
    return WalkForwardResult(pred, fold_of_row, folds)


def walk_forward_evaluate(dates, y_true, wf: WalkForwardResult, *, pred_kind: str,
                          horizon: int = 1, extra_baselines=None,
                          market_tz: str | None = None, **kw) -> dict:
    """Pooled benchmark verdict over all out-of-sample rows, plus per-fold scores.

    Returns {"table", "verdict", "per_fold", "fold_consistency"}. per_fold
    scores the model against the pooled strongest baseline within each fold;
    fold_consistency is the share of folds where that edge is positive.
    """
    _check_lengths(dates=dates, y_true=y_true, oos_pred=wf.oos_pred)
    m = wf.test_mask
    d_all = _clean_dates(dates, market_tz=market_tz)
    y = np.asarray(y_true, dtype=float)
    eb = None
    if extra_baselines:
        eb = {k: np.asarray(v, dtype=float)[m] for k, v in extra_baselines.items()}
    tbl = benchmark_table(d_all[m].reset_index(drop=True), y[m], wf.oos_pred[m],
                          pred_kind=pred_kind, horizon=horizon, extra_baselines=eb, **kw)
    verdict = benchmark_verdict(tbl)

    strongest = verdict["strongest_baseline"]
    rng = np.random.default_rng(kw.get("seed", 0))
    rows = []
    for f in wf.folds:
        idx = f.test_idx
        yt = np.sign(y[idx])
        yp = _as_direction(wf.oos_pred[idx], pred_kind)
        if strongest == "always_up":
            yb = np.ones_like(yt)
        elif strongest == "always_down":
            yb = -np.ones_like(yt)
        elif strongest == "coin_flip":
            yb = rng.choice([-1.0, 1.0], size=yt.size)
        else:
            yb = np.sign(np.asarray(extra_baselines[strongest], dtype=float)[idx])
        ok = np.isfinite(yt) & np.isfinite(yp) & np.isfinite(yb) & (yt != 0)
        if not ok.any():
            continue
        acc_m = float((yt[ok] == yp[ok]).mean())
        acc_b = float((yt[ok] == yb[ok]).mean())
        rows.append({"fold": f.index, "test": f"{f.test_start.date()} .. {f.test_end.date()}",
                     "n": int(ok.sum()), "model_acc": round(acc_m, 4),
                     "baseline_acc": round(acc_b, 4), "edge": round(acc_m - acc_b, 4)})
    per_fold = pd.DataFrame(rows)
    consistency = float((per_fold["edge"] > 0).mean()) if len(per_fold) else float("nan")
    return {"table": tbl, "verdict": verdict, "per_fold": per_fold,
            "fold_consistency": consistency}
