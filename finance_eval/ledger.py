"""
finance_eval.ledger — remember every hypothesis tested, per dataset.

An agent that tries 40 ideas on the same returns will find one that "works"
by chance. The ledger counts the tests run against the same OUTCOME data (a
"family"), so each new verdict is held to a bar that rises with the number
of attempts, and a family can be reviewed afterwards.

Family = fingerprint of (dates, groups, outcome values). Different signals
tested against the same returns share a family; the same signal on a
different dataset does not.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from .core import _clean_dates

__all__ = ["dataset_fingerprint", "Ledger", "holm_adjust"]

SCHEMA = """
CREATE TABLE IF NOT EXISTS tests (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at    TEXT NOT NULL,
    dataset_id    TEXT NOT NULL,
    hypothesis    TEXT,
    test_type     TEXT NOT NULL,
    params        TEXT,
    estimate      REAL,
    p_value       REAL,
    tier          TEXT,
    family_size   INTEGER,
    session       TEXT,
    result        TEXT
);
CREATE INDEX IF NOT EXISTS tests_dataset ON tests(dataset_id);
"""


def dataset_fingerprint(dates, outcome, groups=None) -> str:
    """Stable 16-hex-digit id of the outcome data (order-independent)."""
    df = pd.DataFrame({"d": _clean_dates(dates).to_numpy(),
                       "g": (np.asarray(groups).astype(str) if groups is not None
                             else np.zeros(len(outcome), dtype=int).astype(str)),
                       "y": np.round(np.asarray(outcome, dtype=float), 12)})
    df = df.sort_values(["g", "d"], kind="mergesort").reset_index(drop=True)
    h = pd.util.hash_pandas_object(df, index=False).to_numpy()
    return hashlib.sha256(h.tobytes()).hexdigest()[:16]


def holm_adjust(p_values) -> np.ndarray:
    """Holm step-down adjusted p-values (FWER), same order as input."""
    p = np.asarray(p_values, dtype=float)
    m = p.size
    if m == 0:
        return p
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj


class Ledger:
    """SQLite-backed record of tests. path=':memory:' for a throwaway ledger."""

    def __init__(self, path: str = "finance_eval_ledger.sqlite"):
        self.path = path
        self._con = sqlite3.connect(path, check_same_thread=False)
        self._con.executescript(SCHEMA)
        self._con.commit()

    def close(self) -> None:
        self._con.close()

    def family_size(self, dataset_id: str) -> int:
        """Tests already recorded against this dataset."""
        (n,) = self._con.execute("SELECT COUNT(*) FROM tests WHERE dataset_id = ?",
                                 (dataset_id,)).fetchone()
        return int(n)

    def record(self, *, dataset_id: str, test_type: str, result: dict, verdict: dict,
               hypothesis: str | None = None, params: dict | None = None,
               session: str | None = None) -> int:
        inf = result.get("inference", {})
        cur = self._con.execute(
            "INSERT INTO tests (created_at, dataset_id, hypothesis, test_type, params, "
            "estimate, p_value, tier, family_size, session, result) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (datetime.now(timezone.utc).isoformat(timespec="seconds"), dataset_id,
             hypothesis, test_type, json.dumps(params or {}, default=str),
             _f(inf.get("estimate")), _f(inf.get("p_value")), verdict.get("tier"),
             verdict.get("family_size"), session,
             json.dumps({"result": result, "verdict": verdict}, default=_json_default)))
        self._con.commit()
        return int(cur.lastrowid)

    def family(self, dataset_id: str) -> pd.DataFrame:
        return pd.read_sql_query(
            "SELECT id, created_at, hypothesis, test_type, estimate, p_value, tier, "
            "family_size, session FROM tests WHERE dataset_id = ? ORDER BY id",
            self._con, params=(dataset_id,))

    def family_review(self, dataset_id: str, alpha: float = 0.05) -> pd.DataFrame:
        """Re-assess the whole family with Holm's method.

        A test judged 'supported' when it was the 3rd attempt may not survive
        once 40 attempts exist. holds_now says whether its p-value still clears
        the family-wise bar today. The other conditions for 'supported'
        (consistency, data checks, both tests agreeing) were fixed at test time,
        so only previously supported tests can hold now.
        """
        fam = self.family(dataset_id)
        if fam.empty:
            return fam
        p = fam["p_value"].fillna(1.0).to_numpy()
        fam["holm_p"] = holm_adjust(p)
        fam["holds_now"] = (fam["tier"] == "supported") & (fam["holm_p"] <= alpha)
        return fam

    def get(self, test_id: int) -> dict:
        row = self._con.execute("SELECT result FROM tests WHERE id = ?", (test_id,)).fetchone()
        if row is None:
            raise KeyError(test_id)
        return json.loads(row[0])


def _f(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if np.isfinite(x) else None


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (pd.Timestamp,)):
        return str(o)
    return str(o)
