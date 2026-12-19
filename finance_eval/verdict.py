"""
finance_eval.verdict — turn a test result into a three-tier verdict.

supported      The effect is in the hypothesised direction, both the block
               bootstrap (nominal level) and the grouped t-test (at the
               family-adjusted level alpha / m) exclude zero, it holds in most
               time periods, the data passed its checks, and nothing about it
               looks too good to be true.
weak           Nominally significant, but it fails at least one of: the
               multiple-testing bar, period consistency, a reliability
               condition, or a plausibility check. Worth a closer look, not
               worth reporting as a finding.
not_supported  Not distinguishable from no effect (or from the strongest naive
               baseline), or the data failed checks so no result can be
               reported.

m is the number of hypotheses tested on the same outcome data, this one
included (Bonferroni). With m = 20 the one-sided bar is p < 0.0025, about
t > 3, in line with Harvey, Liu & Zhu (2016) for new return predictors.
"""

from __future__ import annotations

__all__ = ["make_verdict", "PLAUSIBILITY"]

# Effects beyond these are far outside what real data shows without look-ahead.
PLAUSIBILITY = {
    "cross_sectional_ic": 0.20,     # mean daily rank IC
    "directional": 0.10,            # accuracy edge over the strongest baseline
}


def make_verdict(result: dict, *, family_size: int, alpha: float = 0.05,
                 min_consistency: float = 0.6, data_status: str | None = None,
                 data_issues: list | None = None,
                 data_warnings: list | None = None) -> dict:
    """family_size: tests on this outcome data INCLUDING this one (>= 1).

    data_issues   : the checks behind data_status (failures when it is FAIL).
    data_warnings : warnings to report as caveats alongside a FAIL.
    """
    m = max(int(family_size), 1)
    inf = result["inference"]
    alpha_adj = alpha / m
    est, p = inf["estimate"], inf["p_value"]
    nominal = bool(inf["significant"])
    adjusted = nominal and p <= alpha_adj
    consistency = result.get("consistency")
    consistent = consistency is not None and consistency >= min_consistency

    blockers, caveats = [], []
    if data_status == "FAIL":
        blockers.append("the data failed checks (" + "; ".join(data_issues or []) +
                        "); no result on it can be reported")
    elif data_status == "WARN" and data_issues:
        caveats.extend(data_issues)
    caveats.extend(w for w in (data_warnings or []) if w not in caveats)

    if nominal and not adjusted:
        blockers.append(f"does not clear the multiple-testing bar: p={p:.4g} > "
                        f"{alpha_adj:.4g} (alpha {alpha} / {m} tests on this data)")
    if nominal and not consistent:
        blockers.append(f"inconsistent over time: holds in {consistency:.0%} of periods, "
                        f"needs {min_consistency:.0%}")
    for n in inf.get("notes", []):
        if "unreliable" in n:
            blockers.append(n)
        else:
            caveats.append(n)

    mode = result.get("mode")
    if mode in PLAUSIBILITY and abs(est) > PLAUSIBILITY[mode]:
        blockers.append(f"effect {est:+.3f} exceeds {PLAUSIBILITY[mode]:.2f}, which real "
                        "data rarely shows without look-ahead; audit the data first")
    if result.get("test") == "event_reaction":
        pre = result["effect"].get("pre_event_effect")
        mean = result["effect"]["mean_effect"]
        # only a pre-event drift that is itself distinguishable from zero counts;
        # without that test (too few dates) fall back to the size rule alone
        pre_sig = result["effect"].get("pre_event_significant")
        if (pre is not None and pre == pre and mean and pre * mean > 0
                and abs(pre) >= 0.5 * abs(mean) and pre_sig is not False):
            blockers.append(f"returns move before the event ({pre:+.4f}, vs {mean:+.4f} "
                            "after): anticipation, leakage or mis-dated events")

    if data_status == "FAIL" or not nominal:
        tier = "not_supported"
    elif blockers:
        tier = "weak"
    else:
        tier = "supported"

    return {
        "tier": tier,
        "family_size": m,
        "alpha": alpha,
        "alpha_adjusted": alpha_adj,
        "nominally_significant": nominal,
        "survives_multiple_testing": adjusted,
        "consistency": consistency,
        "reasons": blockers if tier != "supported" else [],
        "caveats": caveats,
        "summary": _summary(result, tier, m, alpha_adj, blockers),
    }


def _fmt_ci(inf, pct=False):
    f = (lambda x: f"{100 * x:+.2f}%") if pct else (lambda x: f"{x:+.4f}")
    return f"{f(inf['ci_low'])} to {f(inf['ci_high'])}"


def _summary(result, tier, m, alpha_adj, blockers) -> str:
    inf, eff = result["inference"], result.get("effect", {})
    head = {"supported": "Supported", "weak": "Weak evidence",
            "not_supported": "Not supported"}[tier]
    test, mode = result.get("test"), result.get("mode")
    if test == "signal_return" and mode == "cross_sectional_ic":
        what = (f"out-of-sample rank IC averaged {eff['mean_ic']:+.4f} "
                f"(95% CI {_fmt_ci(inf)})")
    elif test == "signal_return":
        what = (f"directional accuracy {eff['model_accuracy']:.1%} vs "
                f"{eff['strongest_baseline_accuracy']:.1%} for the strongest naive rule "
                f"({eff['strongest_baseline']}), edge 95% CI {_fmt_ci(inf)}")
    elif test == "event_reaction":
        w = result["window"]
        what = (f"abnormal return over event days {w[0]}..{w[1]} averaged "
                f"{100 * eff['mean_effect']:+.2f}% vs matched non-event dates "
                f"(95% CI {_fmt_ci(inf, pct=True)}, {result['n_used']} events)")
    else:
        what = f"estimate {inf['estimate']:+.4g}"
    cons = result.get("consistency")
    cons_txt = f", same sign in {cons:.0%} of periods" if cons == cons and cons is not None else ""
    tail = (f" {m} hypothes{'is' if m == 1 else 'es'} tested on this data; "
            f"bar p < {alpha_adj:.2g}.")
    why = ""
    if tier != "supported" and blockers:
        why = " Held back: " + blockers[0].rstrip(".") + "."
    elif tier == "not_supported":
        why = " Not distinguishable from no effect."
    return f"{head}: {what}{cons_txt}.{why}{tail}"
