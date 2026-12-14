# finance-eval: review findings

> **Status (v4):** findings 1.1–1.3, 2.1–2.5 and section 3 are fixed, each with a
> regression test in `tests/test_core.py`. 1.2 calibration after the fix:
> `review/calibration.py` (all no-skill scenarios at or below 0.03). The scripts in
> `review/` other than `calibration.py` show the pre-v4 behaviour; some call the
> old API on purpose.

Scope: rigorous statistical audit, reproduction of every README claim, adversarial
leakage testing, and a gap analysis against established methods. Findings are ranked
by how badly they could mislead someone quoting a number from this harness.

All 14 tests pass and every number quoted in the README reproduces exactly. The
problems below are things the tests do not exercise.

---

## Severity 1: the harness gives a wrong answer

### 1.1 The purge-gap audit check is broken: it always measures 0

`audit()` computes the gap only over dates that appear in train or test
(`finance_eval.py:613-615`). Purged and embargoed dates are in neither set, so
nothing ever lies between the last train date and the first test date. The gap is
always 0.

| horizon | embargo | real gap | audit says | audit result |
|---|---|---|---|---|
| 1 | 0 | 1 | 0 | PASS |
| 5 | 0 | 5 | 0 | **FAIL** (split was correct) |
| 5 | 10 | 15 | 0 | **FAIL** |
| 20 | 30 | 50 | 0 | **FAIL** |
| 1 | none (unpurged split) | 0 | 0 | PASS |

The check fails every correctly purged split with horizon > 1, and it cannot tell a
purged split from an unpurged one. The README's v2 note ("the old check saw an 8-day
calendar gap where there were 0 observation dates") is this bug's own output: there
were 5 purged observation dates. Test A6 asserts only that the word "observation
dates" appears in the detail string, so it passes while locking the bug in.

**Fix:** pass the full date universe (or the split indices) to `audit`, or have
`chronological_split` return the cut dates so the gap can be measured.

### 1.2 Under regime-dependent returns, the bootstrap declares no-skill models significant up to 10x too often

Monte Carlo, 400 replications per scenario, true edge vs the strongest baseline = 0.
"False beats" is the rate at which `ci_low > 0`; nominal is 0.025.

| scenario | false "beats" | two-sided |
|---|---|---|
| A. iid series, n=250 | 0.020 | 0.045 |
| B. 20-ticker panel, market factor | 0.030 | 0.068 |
| C. panel, market-timing model | 0.030 | 0.070 |
| D. overlapping h=20 labels, persistent model | 0.048 | 0.103 |
| **E. regime-switching drift, persistent model** | **0.250** | **0.485** |
| F. tiny sample, n=25 | 0.033 | 0.090 |

Scenario E is ordinary market behaviour: drift that persists for weeks, and a model
that holds its position. The default block length `2 * horizon` (= 2 at h=1) ties
block length to the label overlap. It ignores serial dependence in the hit series,
which comes from persistence in both the returns and the predictions.

A data-driven block length does not fix this. Politis–White chose L≈3 (21% false
positives), and even L=60 gives 14.5%. With about 8 effective regimes in 500 days,
no block bootstrap is well calibrated.

A grouped t-test (Ibragimov & Müller 2010) on K contiguous chunks of the paired
hit-difference series stays close to nominal:

| scenario | K=4 | K=8 | K=16 |
|---|---|---|---|
| A | 0.020 | 0.026 | 0.020 |
| D | 0.020 | 0.025 | 0.031 |
| E | 0.032 | 0.079 | 0.128 |
| power (n=250, true acc 0.60) | 0.37 | 0.50 | 0.57 |

**Fix:** report the grouped t-test (K=4 default) next to the bootstrap, and require
both for `beats_strongest`. Also report the effective number of blocks
(n_dates / L) and warn when it falls below about 20. Scenarios D and F also show
mild over-rejection (2x nominal two-sided), which the conservative gate covers.

### 1.3 A blatant target leak passes the audit

The off-by-one window from `demo_leak_catalog.py`, run through the full recommended
pipeline (chronological split, purge, train-only scaler, benchmark table, audit),
gives:

- accuracy 0.994
- `beats_strongest = True`
- `audit(...).verified_passed = True`

The audit never looks at predictions or features. It can certify the worst bug in
the project's own catalog.

**Fix:** add VERIFIED checks that can actually fire on this:
- a "too good to be true" flag: edge vs strongest above a threshold (e.g. accuracy > 0.65 on daily returns), shown as FAIL with a request for investigation
- a per-feature check: any single feature column whose same-row correlation / AUC with the target is near-perfect

---

## Severity 2: the audit can mislead

### 2.1 A minimal audit reports success
`audit(dates_train, dates_test, y, spec)` runs 4 checks and prints
"VERIFIED CHECKS PASSED". The scaler, universe and cross-section checks are skipped
silently. The report should list them as **NOT RUN**, and the headline should say so.

### 2.2 The level heuristic flags legitimate long-horizon targets
A cumulative h-day forward return has lag-1 autocorrelation ≈ (h−1)/h. Any target
with h > 20 crosses the 0.95 threshold. Measured: 40-day and 60-day forward returns
are flagged as "price level" and fail the audit. The threshold should depend on
`spec.horizon`, or the check should run on non-overlapping subsamples.

### 2.3 The level heuristic is defeated by row order
`level_warning` takes no dates. It computes autocorrelation in whatever order the
rows arrive. Shuffled price levels: flagged = False. `audit` passes `y_target`
without sorting.

### 2.4 The cross-section check is effectively dead after v3
v3 normalises intraday timestamps to midnight before this check runs. As a result,
the scenario it was written to catch (intraday timestamps in a panel) can no longer
trigger it. It fires only when every row is on a distinct calendar day. It also
passes if a single date has two rows.

### 2.5 The scaler check covers only a few attribute names
A `Pipeline(StandardScaler, PCA)` fit on all data reports "no comparable fitted
attributes found". That counts as a failure, but for the wrong reason, so it reads
as a tooling problem rather than a leak. PCA alone is caught only because it happens
to expose `mean_`. Imputers, target encoders and feature selectors are not covered.
**Fix:** refit a clone on the train rows and compare `transform()` output on a probe
of X. That works for any deterministic transformer.

---

## Severity 3: input validation and correctness

- **No length validation.** `audit` accepted a 50-row `y_target` against 2,890 test
  dates. `bootstrap_edge` with mismatched lengths fails with an opaque `IndexError`.
- **Duplicate (group, date) rows** in `to_returns` silently produce a return between
  two same-day rows. Gaps in dates silently produce multi-day returns. Both should
  raise or warn.
- **Abstentions (prediction 0) count as misses.** That is defensible and
  conservative, but undocumented. There is no coverage figure (the share of days
  the model actually took a position).
- **The split over-purges by one date** relative to the audit's own criterion
  (`gap >= h-1`, correct for labels on (t, t+h]). This is conservative and harmless,
  but split and audit disagree, and the label convention is never written down.
- **`share_edge_le_zero` reads like a p-value but isn't one** (the bootstrap
  distribution isn't centred on the null). Rename it or document it.
- `extra_baselines` containing NaN mask different rows per baseline, so
  `model_acc` differs between rows of the same table.

## Severity 4: docs and demos

- `demo_dependence.py` prints "block resampling (L=10) 2.0x wider" next to
  "date resampling (L=1) 2.7x wider", which makes it look as though L matters for
  cross-sectional dependence. Over 30 seeds the two widths are the same
  (0.077 vs 0.076). The printed gap is single-seed noise.
- The README "What changed in v2" contains the 0-observation-dates claim (see 1.1).
- `test_changes.py` is a script with its own runner, not a pytest suite. A6 and
  B1 assert almost nothing.

---

## Gap analysis vs established methods

| Area | Present | Missing (recommended additions in bold) |
|---|---|---|
| Split design | one purged chronological split | **walk-forward / expanding-window evaluation**, **purged k-fold with embargo** (López de Prado), combinatorial purged CV |
| Overfitting / selection | strongest-baseline rule | **multiple-testing ledger** with Romano–Wolf / Hansen SPA or White's Reality Check; **probability of backtest overfitting** (CSCV, Bailey et al. 2014) |
| Direction | accuracy + bootstrap | **Pesaran–Timmermann test**, **grouped t-test (1.2)**, coverage/abstention rate |
| Probabilities | rejected | **Brier, log-loss, calibration / reliability**, AUC, **Diebold–Mariano** vs base-rate forecast (HAC) |
| Return forecasts | sign only | **rank IC per date, mean IC + IC-IR with Newey–West**, **Campbell–Thompson out-of-sample R²** vs historical mean, Clark–West for nested models |
| Positions / P&L | none (deliberately) | costs, turnover, **Sharpe with Lo (2002) / HAC correction**, drawdown, **probabilistic and deflated Sharpe** (Bailey & López de Prado 2014) |
| Intraday | collapsed to days | bar-level blocks, session-aware purge in bars |

---

## A decision for you

The README says P&L, Sharpe and costs are "not implemented, deliberately", because
a backtest engine invites stronger claims. You asked for position/P&L support. One
way to square this is a P&L module that reports only *deflated* Sharpe and
cost-adjusted figures, never raw Sharpe alone. That keeps the "falsification tool"
character. Tell me if you'd rather keep the original stance.

---

## Proposed implementation order

1. Fix 1.1 (purge gap) and its test; correct the README claim.
2. Add the grouped t-test and effective-block warning; make the verdict require both (1.2). Add the Monte Carlo calibration study as a test.
3. Add leak detectors to the audit (1.3); list NOT RUN checks (2.1).
4. Fix the level heuristic (2.2, 2.3), the generic transformer check (2.5), and input validation (section 3).
5. Convert the tests to pytest, with one regression test per finding above.
6. New modules: walk-forward evaluation; probability and return-forecast metrics; multiple-testing ledger + deflated Sharpe; P&L (pending your decision); bar-level intraday mode.

Reproduction scripts for every number in this report:
`review/` (`gap.py`, `adv.py`, `mc.py`, `mc2.py`, `mc3.py`, `demo_chk.py`). Run each with `python review/<name>.py` from the repo root.
