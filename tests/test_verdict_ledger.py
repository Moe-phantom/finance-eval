import numpy as np
import pandas as pd
import pytest

from finance_eval.ledger import Ledger, dataset_fingerprint, holm_adjust
from finance_eval.verdict import make_verdict


def result(est=0.03, p=0.001, sig=True, cons=0.8, notes=(), mode="cross_sectional_ic",
           test="signal_return"):
    return {"test": test, "mode": mode, "consistency": cons,
            "inference": {"estimate": est, "ci_low": est / 2, "ci_high": est * 1.5,
                          "robust_ci_low": est / 3, "robust_ci_high": est * 2,
                          "p_value": p, "significant": sig, "notes": list(notes)},
            "effect": {"mean_ic": est}}


def test_supported_when_everything_holds():
    v = make_verdict(result(), family_size=1)
    assert v["tier"] == "supported" and v["reasons"] == []
    assert v["summary"].startswith("Supported")


def test_multiple_testing_downgrades_to_weak():
    v = make_verdict(result(p=0.004), family_size=20)
    assert v["tier"] == "weak" and not v["survives_multiple_testing"]
    assert "multiple-testing" in v["reasons"][0]
    assert make_verdict(result(p=0.004), family_size=1)["tier"] == "supported"


def test_not_significant_is_not_supported():
    assert make_verdict(result(sig=False, p=0.3), family_size=1)["tier"] == "not_supported"


def test_inconsistency_and_unreliability_and_implausibility_block():
    assert make_verdict(result(cons=0.4), family_size=1)["tier"] == "weak"
    assert make_verdict(result(notes=["only 8.0 effective blocks ... unreliable"]),
                        family_size=1)["tier"] == "weak"
    assert make_verdict(result(est=0.35), family_size=1)["tier"] == "weak"


def test_data_failure_blocks_everything():
    v = make_verdict(result(), family_size=1, data_status="FAIL", data_issues=["duplicates"])
    assert v["tier"] == "not_supported" and "data failed checks" in v["reasons"][0]


def test_event_pre_drift_blocks():
    r = {"test": "event_reaction", "window": [1, 5], "n_used": 100, "consistency": 1.0,
         "inference": {"estimate": .01, "ci_low": .005, "ci_high": .015, "p_value": 1e-4,
                       "significant": True, "notes": []},
         "effect": {"mean_effect": .01, "pre_event_effect": .008}}
    v = make_verdict(r, family_size=1)
    assert v["tier"] == "weak" and "before the event" in v["reasons"][0]


def test_holm():
    assert np.allclose(holm_adjust([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


def test_fingerprint_order_independent_and_sensitive():
    d = pd.bdate_range("2020-01-01", periods=50)
    y = np.random.default_rng(0).normal(size=50)
    a = dataset_fingerprint(d, y)
    assert a == dataset_fingerprint(d[::-1], y[::-1])
    assert a != dataset_fingerprint(d, y + 1e-6)


def test_ledger_counts_family_and_reviews(tmp_path):
    led = Ledger(str(tmp_path / "l.sqlite"))
    for i, p in enumerate([0.001, 0.2, 0.3, 0.4, 0.5]):
        m = led.family_size("ds1") + 1
        r = result(p=p, sig=p < 0.05)
        led.record(dataset_id="ds1", test_type="signal_return", result=r,
                   verdict=make_verdict(r, family_size=m), hypothesis=f"h{i}")
    led.record(dataset_id="ds2", test_type="signal_return", result=result(),
               verdict=make_verdict(result(), family_size=1))
    assert led.family_size("ds1") == 5 and led.family_size("ds2") == 1
    rev = led.family_review("ds1")
    assert rev.loc[0, "tier"] == "supported" and rev.loc[0, "holds_now"]   # 0.001*5 = 0.005
    # persists across connections
    led.close()
    assert Ledger(str(tmp_path / "l.sqlite")).family_size("ds1") == 5


def test_review_drops_early_finding_once_family_grows(tmp_path):
    led = Ledger(":memory:")
    r = result(p=0.01)
    led.record(dataset_id="x", test_type="t", result=r, verdict=make_verdict(r, family_size=1))
    for _ in range(9):
        led.record(dataset_id="x", test_type="t", result=result(p=0.5, sig=False),
                   verdict={"tier": "not_supported", "family_size": 2})
    rev = led.family_review("x")
    assert rev.loc[0, "tier"] == "supported" and not rev.loc[0, "holds_now"]   # 0.01*10 > .05


def test_data_failure_lists_only_failures_and_keeps_warnings_as_caveats():
    v = make_verdict(result(), family_size=1, data_status="FAIL", data_issues=["duplicates"],
                     data_warnings=["survivorship"])
    assert v["tier"] == "not_supported"
    assert "survivorship" not in v["reasons"][0] and "survivorship" in v["caveats"]


def test_insignificant_pre_drift_does_not_block():
    r = {"test": "event_reaction", "window": [1, 5], "n_used": 100, "consistency": 1.0,
         "inference": {"estimate": .01, "ci_low": .005, "ci_high": .015, "p_value": 1e-4,
                       "significant": True, "notes": []},
         "effect": {"mean_effect": .01, "pre_event_effect": .008,
                    "pre_event_significant": False}}
    assert make_verdict(r, family_size=1)["tier"] == "supported"
    r["effect"]["pre_event_significant"] = True
    assert make_verdict(r, family_size=1)["tier"] == "weak"


def test_summary_has_no_double_full_stop():
    v = make_verdict(result(notes=["only 9.0 effective blocks; the bootstrap interval is "
                                   "unreliable. Use more dates."]), family_size=1)
    assert v["tier"] == "weak" and ".." not in v["summary"]
