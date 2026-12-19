"""Forward testing: freeze a model, then judge it only on what came after.

A backtest, however careful, is run by someone who has seen the data. The
only evidence that cannot have been fitted to the past is performance on
data that did not exist when the model was frozen. This module records that
commitment and keeps the forward record honest.

  Registry.register()         freeze a model: name, specification, SHA-256 of
                              the model file, registration time. Forward data
                              starts the day AFTER registration, whatever date
                              the caller claims.
  Registry.verify_artifact()  is this still the model that was registered?
  Registry.log_predictions()  append-only prediction log. Each prediction is
                              stamped when it is recorded; one recorded after
                              its own date is kept but marked late and never
                              counts. A prediction cannot be changed once
                              logged.
  Registry.forward_rows()     the predictions that count as forward evidence.

The registry shares a SQLite file with the ledger if given the same path.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .core import _check_lengths, _clean_dates

__all__ = ["Registry"]

SCHEMA = """
CREATE TABLE IF NOT EXISTS models (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    name            TEXT NOT NULL,
    registered_at   TEXT NOT NULL,
    forward_from    TEXT NOT NULL,
    spec            TEXT,
    spec_sha256     TEXT,
    artifact_sha256 TEXT,
    kind            TEXT,
    notes           TEXT
);
CREATE TABLE IF NOT EXISTS predictions (
    model_id     INTEGER NOT NULL,
    as_of        TEXT NOT NULL,
    grp          TEXT NOT NULL,
    value        REAL,
    recorded_at  TEXT NOT NULL,
    late         INTEGER NOT NULL,
    PRIMARY KEY (model_id, as_of, grp)
);
"""

KINDS = ("signal", "direction", "probability", "return_forecast", "weights")


def _sha256(artifact) -> str | None:
    if artifact is None:
        return None
    if isinstance(artifact, (bytes, bytearray)):
        data = bytes(artifact)
    else:
        p = Path(artifact)
        if not p.is_file():
            raise FileNotFoundError(f"model artifact not found: {artifact}")
        data = p.read_bytes()
    return hashlib.sha256(data).hexdigest()


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Registry:
    """Frozen models and their time-stamped forward predictions."""

    def __init__(self, path: str = "finance_eval_ledger.sqlite"):
        self.path = path
        self._con = sqlite3.connect(path, check_same_thread=False)
        self._con.executescript(SCHEMA)
        self._con.commit()

    def close(self) -> None:
        self._con.close()

    def register(self, name: str, *, spec: dict | None = None, artifact=None,
                 kind: str = "signal", notes: str = "", _now: datetime | None = None) -> int:
        """Freeze a model. Returns its id.

        spec     : everything needed to reproduce it (features, parameters,
                   training window, universe). Stored and hashed.
        artifact : the model file (path or bytes); its SHA-256 is stored so a
                   later run can prove the model was not changed.
        """
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}")
        now = _now or _utcnow()
        spec_json = json.dumps(spec or {}, sort_keys=True, default=str)
        forward_from = (pd.Timestamp(now.date()) + pd.Timedelta(days=1)).date().isoformat()
        cur = self._con.execute(
            "INSERT INTO models (name, registered_at, forward_from, spec, spec_sha256, "
            "artifact_sha256, kind, notes) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (name, now.isoformat(timespec="seconds"), forward_from, spec_json,
             hashlib.sha256(spec_json.encode()).hexdigest(), _sha256(artifact), kind, notes))
        self._con.commit()
        return int(cur.lastrowid)

    def get(self, model_id: int) -> dict:
        row = self._con.execute(
            "SELECT id, name, registered_at, forward_from, spec, spec_sha256, "
            "artifact_sha256, kind, notes FROM models WHERE id = ?", (model_id,)).fetchone()
        if row is None:
            raise KeyError(f"no registered model {model_id}")
        keys = ("id", "name", "registered_at", "forward_from", "spec", "spec_sha256",
                "artifact_sha256", "kind", "notes")
        out = dict(zip(keys, row))
        out["spec"] = json.loads(out["spec"])
        return out

    def verify_artifact(self, model_id: int, artifact) -> bool:
        stored = self.get(model_id)["artifact_sha256"]
        if stored is None:
            raise ValueError("this model was registered without an artifact")
        return _sha256(artifact) == stored

    def log_predictions(self, model_id: int, dates, groups, values, *,
                        _now: datetime | None = None) -> dict:
        """Append predictions. A prediction for date t must be logged by the end of t.

        Returns counts of rows stored, rejected as late, and duplicates ignored.
        Re-logging a different value for a (date, group) already logged raises.
        """
        self.get(model_id)
        _check_lengths(dates=dates, groups=groups, values=values)
        now = _now or _utcnow()
        today = now.date()
        d = _clean_dates(dates)
        g = (np.asarray(groups).astype(str) if groups is not None
             else np.full(len(d), "0"))
        v = np.asarray(values, dtype=float)
        stored = late = dup = 0
        stamp = now.isoformat(timespec="seconds")
        for di, gi, vi in zip(d, g, v):
            as_of = di.date()
            is_late = int(as_of < today)
            row = self._con.execute(
                "SELECT value FROM predictions WHERE model_id=? AND as_of=? AND grp=?",
                (model_id, as_of.isoformat(), gi)).fetchone()
            if row is not None:
                if not (row[0] == vi or (row[0] is None and not np.isfinite(vi))):
                    raise ValueError(f"prediction for {as_of} / {gi} already logged "
                                     "with a different value; the log is append-only")
                dup += 1
                continue
            self._con.execute(
                "INSERT INTO predictions VALUES (?, ?, ?, ?, ?, ?)",
                (model_id, as_of.isoformat(), gi, float(vi) if np.isfinite(vi) else None,
                 stamp, is_late))
            stored += 1
            late += is_late
        self._con.commit()
        return {"stored": stored, "late": late, "duplicates": dup}

    def predictions(self, model_id: int, *, include_late: bool = False) -> pd.DataFrame:
        q = ("SELECT as_of, grp, value, recorded_at, late FROM predictions "
             "WHERE model_id = ?" + ("" if include_late else " AND late = 0") +
             " ORDER BY as_of, grp")
        df = pd.read_sql_query(q, self._con, params=(model_id,))
        df["as_of"] = pd.to_datetime(df["as_of"])
        return df

    def forward_rows(self, model_id: int) -> pd.DataFrame:
        """Predictions that count: logged on time, dated on or after forward_from."""
        m = self.get(model_id)
        p = self.predictions(model_id)
        return p[p["as_of"] >= pd.Timestamp(m["forward_from"])].reset_index(drop=True)

    def forward_mask(self, model_id: int, dates) -> np.ndarray:
        """For data the caller re-scores with the frozen model: rows after forward_from."""
        start = pd.Timestamp(self.get(model_id)["forward_from"])
        return (_clean_dates(dates) >= start).to_numpy()
