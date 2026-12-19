from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from finance_eval.registry import Registry


def at(y, m, d, h=21):
    return datetime(y, m, d, h, tzinfo=timezone.utc)


def test_forward_window_starts_after_registration(tmp_path):
    reg = Registry(str(tmp_path / "r.sqlite"))
    mid = reg.register("lstm-v1", spec={"lookback": 20}, artifact=b"weights",
                       _now=at(2026, 3, 2))
    m = reg.get(mid)
    assert m["forward_from"] == "2026-03-03" and m["spec"] == {"lookback": 20}
    mask = reg.forward_mask(mid, pd.to_datetime(["2026-03-02", "2026-03-03"]))
    assert mask.tolist() == [False, True]


def test_artifact_hash_detects_changes(tmp_path):
    reg = Registry(str(tmp_path / "r.sqlite"))
    f = tmp_path / "model.bin"
    f.write_bytes(b"v1")
    mid = reg.register("m", artifact=str(f))
    assert reg.verify_artifact(mid, str(f))
    f.write_bytes(b"v2")
    assert not reg.verify_artifact(mid, str(f))


def test_late_predictions_never_count(tmp_path):
    reg = Registry(str(tmp_path / "r.sqlite"))
    mid = reg.register("m", _now=at(2026, 3, 2))
    days = pd.to_datetime(["2026-03-04", "2026-03-05", "2026-03-06"])
    # logged on the 5th: the 4th is late, the 5th and 6th are on time
    out = reg.log_predictions(mid, days, ["A"] * 3, [0.1, 0.2, 0.3], _now=at(2026, 3, 5, 15))
    assert out == {"stored": 3, "late": 1, "duplicates": 0}
    fwd = reg.forward_rows(mid)
    assert fwd["as_of"].dt.strftime("%Y-%m-%d").tolist() == ["2026-03-05", "2026-03-06"]
    assert len(reg.predictions(mid, include_late=True)) == 3


def test_predictions_before_forward_window_do_not_count(tmp_path):
    reg = Registry(str(tmp_path / "r.sqlite"))
    mid = reg.register("m", _now=at(2026, 3, 2, 9))
    reg.log_predictions(mid, pd.to_datetime(["2026-03-02"]), ["A"], [1.0],
                        _now=at(2026, 3, 2, 10))
    assert reg.forward_rows(mid).empty


def test_log_is_append_only(tmp_path):
    reg = Registry(str(tmp_path / "r.sqlite"))
    mid = reg.register("m", _now=at(2026, 3, 2))
    d = pd.to_datetime(["2026-03-04"])
    reg.log_predictions(mid, d, ["A"], [0.5], _now=at(2026, 3, 3))
    assert reg.log_predictions(mid, d, ["A"], [0.5], _now=at(2026, 3, 3))["duplicates"] == 1
    with pytest.raises(ValueError):
        reg.log_predictions(mid, d, ["A"], [0.9], _now=at(2026, 3, 3))


def test_unknown_model_and_kind(tmp_path):
    reg = Registry(str(tmp_path / "r.sqlite"))
    with pytest.raises(KeyError):
        reg.get(99)
    with pytest.raises(ValueError):
        reg.register("m", kind="vibes")
