# Finance hypothesis tester for Mantis

Mantis agents generate hypotheses about financial data. This package decides how much
evidence the data actually gives each one, and says so in a form an agent has to respect:
**supported**, **weak** or **not supported**, with a one-sentence summary it can quote.

It is built to stop the two ways exploratory agents produce false findings:

- **Chance.** Try enough ideas on the same returns and one will "work". Every test is
  recorded in a ledger. The more hypotheses tested on a dataset, the higher the bar for
  each new one.
- **Look-ahead and bad data.** Client data arrives in any shape. Before anything is
  tested, the data is checked for duplicates, gaps, unadjusted splits, survivorship,
  forward-shifted return columns, signals that copy the future, and values used before
  they were published.

## For agents: one call

```python
from finance_eval.agent import test_hypothesis

out = test_hypothesis(
    "client_prices.csv",                      # or a DataFrame; columns are auto-detected
    hypothesis="Stocks with rising insider buying outperform over 20 days",
    test="signal_return", signal_col="insider_buy", horizon=20, direction="positive",
    ledger="mantis_ledger.sqlite", session="user-123")

out["verdict"]["tier"]       # "supported" | "weak" | "not_supported"
out["verdict"]["summary"]    # e.g. "Weak evidence: out-of-sample rank IC averaged
                             #  +0.0210 (95% CI +0.0040 to +0.0380), same sign in 80%
                             #  of periods. Held back: does not clear the multiple-
                             #  testing bar ... 12 hypotheses tested on this data."
out["agent_guidance"]        # what the agent may and may not claim
```

Event hypotheses take an events table (one row per event; include the security column
for stock-specific events, leave it out for market-wide ones):

```python
test_hypothesis("client_prices.csv", hypothesis="Banks fall after surprise rate hikes",
                test="event_reaction", events="rate_hikes.csv", window=(1, 5),
                direction="negative", ledger="mantis_ledger.sqlite")
```

### MCP server

Any MCP-capable agent framework can call the same functions as tools:

```bash
pip install -e ".[mcp]"
```

```bash
FINANCE_EVAL_LEDGER=/var/mantis/ledger.sqlite FINANCE_EVAL_DATA_DIR=/var/mantis/data finance-eval-mcp
```

Tools: `check_dataset`, `test_signal_hypothesis`, `test_event_hypothesis`,
`review_hypothesis_family`. Data is passed as file paths (.csv, .parquet, .json); with
`FINANCE_EVAL_DATA_DIR` set, paths outside it are refused. Add `--http` for
streamable HTTP instead of stdio. Works with the `mcp` Python SDK 1.x and 2.x.

## Verdict tiers

| tier | meaning |
|---|---|
| **supported** | Effect in the hypothesised direction. The block bootstrap excludes zero, *and* the grouped t-test clears α / m, where m counts every hypothesis tested on the same outcome data (Bonferroni; m = 20 means p < 0.0025, about t > 3). It also holds in at least 60% of time periods, the data passed its checks, and the effect is not implausibly large. |
| **weak** | Nominally significant, but held back by at least one of: the multiple-testing bar, inconsistency over time, too few independent blocks, an effect too large to be real without look-ahead, or returns that move *before* the event. The first reason is in the summary. |
| **not_supported** | Indistinguishable from no effect (or from the strongest naive rule), or the data failed its checks, so nothing on it can be reported. |

`review_family(dataset_id, ledger)` re-checks every earlier finding on a dataset with
Holm's method. An idea that was "supported" as the 3rd test may not hold once 40 have
been run.

## What is tested, and how

**Signal → return** (`signal_return_test`). Walk-forward: the timeline is cut into
5 consecutive test periods, each preceded by a purged and embargoed training window.
- On a panel (5 or more securities on a typical date), the statistic is the daily
  cross-sectional rank IC, averaged out of sample. If no direction is given, it is
  learned from each training window, never from the test period.
- On a single series it is directional accuracy against the strongest naive rule
  (always up / always down).
- `signal_lag` delays the signal for data published after its date. The data checks
  suggest a lag when there is a publication-date column.

**Event → reaction** (`event_reaction_test`). For each event, the return over event
days `window` minus the mean return of the same security on matched control dates.
Controls are within ±60 days and their windows overlap no event. Returns are
market-adjusted for stock-specific events, raw for market-wide ones. Inference is
clustered by event date, and a pre-event window is reported to catch anticipation or
mis-dated events.

Both use the same inference: a stationary block bootstrap over dates, with block
length from Politis & White and never shorter than the horizon, plus a grouped t-test
on 4 contiguous date groups (Ibragimov & Müller). Both must agree.

**Data checks** (`check_data`): schema detection, date parsing and timezone,
intraday stamps, duplicates, gaps, frequency, survivorship (no security ever leaves),
missing values, non-positive and stale prices, split-sized jumps, a return column that
is really the next period's return, signals that copy or implausibly predict the next
return, and values published after their stamped date.

### Calibration

False-positive rates on data with no effect, measured by Monte Carlo
(`review/calibration.py`, `review/calibration_hypotheses.py`):

| null scenario | false positives | nominal |
|---|---|---|
| directional edge, regime drift + persistent model (bootstrap alone: 0.210) | 0.030 | 0.025 |
| directional edge, panel with market factor | 0.010 | 0.025 |
| directional edge, overlapping 20-day labels | 0.020 | 0.025 |
| signal IC, persistent noise signal, 5-day overlapping returns | 0.020 | 0.025 |
| signal directional, regime drift + persistent signal | 0.000 | 0.025 |
| event study, placebo stock events | 0.020 | 0.05 |
| event study, placebo market-wide events | 0.055 | 0.05 |

The price is power: a model with true accuracy 0.60 over 750 days is detected 71% of
the time. The tool would rather miss a weak effect than report a false one.

## What it does not do

- It does not show economic value: no transaction costs, P&L, Sharpe or drawdown yet.
  A statistically real edge can still lose money after costs.
- Data checks catch the common failures, not all of them. Point-in-time index
  membership, restated fundamentals and execution timing cannot be seen in a price
  file.
- Daily (or coarser) data only. Intraday timestamps are collapsed to dates.
- The ledger only counts tests that go through it. Ideas an agent tried elsewhere, or
  that a human chose after looking at the data, are invisible to it.

See `KNOWN_LIMITATIONS` in `finance_eval/core.py` for the full list.

## Files

| File | Purpose |
|---|---|
| `finance_eval/agent.py` | `test_hypothesis`, `check_dataset`, `review_family`: the JSON API |
| `finance_eval/mcp_server.py` | MCP server exposing the API as tools |
| `finance_eval/hypotheses.py` | Signal → return and event → reaction tests |
| `finance_eval/data_checks.py` | Schema detection and data checks |
| `finance_eval/verdict.py` | Three-tier verdict and plain-language summary |
| `finance_eval/ledger.py` | SQLite ledger, dataset fingerprints, Holm review |
| `finance_eval/walkforward.py` | Walk-forward folds and evaluation |
| `finance_eval/core.py` | Splits, inference, model audit (the original harness) |
| `tests/` | pytest suite; `pytest -m "not slow"` skips the Monte Carlo tests |
| `review/` | Scripts behind every number in `REVIEW_FINDINGS.md` and the calibration tables |
| `REVIEW_FINDINGS.md` | The review that started v4 |
| `demo_*.py`, `verify_v3.py` | Demonstrations of the original harness |

## Evaluating a trained model

The original harness is still here for evaluating a model's predictions directly.

### Quickstart

```python
from finance_eval import (SplitSpec, chronological_split, fit_scaler_on_train,
                          benchmark_table, benchmark_verdict, audit)

spec = SplitSpec(train_frac=0.7, horizon=1, embargo=10)
tr, te = chronological_split(df["date"], spec)
X_tr, X_te, scaler = fit_scaler_on_train(X, tr, te)

model.fit(X_tr, y[tr])
pred = model.predict(X_te)          # must be {-1, 0, +1} for pred_kind='direction'

tbl = benchmark_table(df["date"].iloc[te], y[te], pred,
                      pred_kind="direction", horizon=spec.horizon)
print(tbl)
print(benchmark_verdict(tbl))       # verdict is vs the STRONGEST baseline only

print(audit(df["date"].iloc[tr], df["date"].iloc[te], y[te], spec,
            all_dates=df["date"],                       # needed for the purge gap
            target_groups=df["ticker"].iloc[te],
            scaler=scaler, X=X, train_idx=tr, test_idx=te,
            y_pred=pred, pred_kind="direction",
            universe_is_point_in_time=True))            # ASSERTED
```

Any check whose inputs are missing is listed as **NOT RUN** and the audit is
reported as incomplete.

### Reporting standard

Report the benchmark table plus the audit. A single accuracy figure is not a result.

**The verdict is against the strongest baseline only.** A pure-noise model will
"significantly" beat always-down in an up-drifting sample. Measured here: a random
model scored 0.5102 and beat both always_down and coin_flip with intervals excluding
zero, while failing against always_up (0.5203). Only the hardest baseline carries
information.

## Changelog

### v4

Every change below has a regression test in `tests/test_core.py` and the evidence in
`REVIEW_FINDINGS.md`.

**Purge-gap check fixed.** It measured the gap only among dates present in train or
test, so it always read 0. It failed every correctly purged split with horizon > 1 and
passed unpurged ones. It now counts the gap in `all_dates` and is NOT RUN without it.

**Significance needs two tests to agree.** Under regime-like dependence, the block
bootstrap alone called no-skill models significant 21% of the time (nominal 2.5%).
`excludes_0` and `beats_strongest` now also require a grouped t-test on 4 contiguous
date groups (Ibragimov & Müller 2010). Block length is data-driven (Politis & White),
never below 2 × horizon. Measured false "beats" rates (`review/calibration.py`):

| no-skill scenario | bootstrap only | v4 |
|---|---|---|
| iid series | 0.018 | 0.005 |
| 20-ticker panel, market factor | 0.030 | 0.010 |
| panel, market-timing model | 0.033 | 0.003 |
| overlapping h=20 labels | 0.050 | 0.020 |
| regime drift, persistent model | **0.210** | 0.030 |
| 25 dates | 0.035 | 0.010 |

The price is power. A model with true accuracy 0.60 over 750 days is detected 71% of
the time (bootstrap alone: 97.5%). This is deliberate: the harness prefers missing a
weak effect to reporting a false one.

**The audit catches target leaks.** It now flags features that are near-copies of the
target and edges too large to be plausible for return prediction. The off-by-one
window (accuracy 0.994), which previously passed, now fails both checks.

**Smaller fixes.** The level heuristic subsamples at the label horizon (40- and 60-day
return targets were flagged as price levels) and sorts by date. The panel check catches
duplicate (group, date) rows. The scaler check compares `transform()` output, so it
covers PCA, imputers and sklearn Pipelines. Lengths are validated everywhere.
`to_returns` rejects duplicate dates. Abstentions are reported as `coverage`. Baselines
share one observation mask. `coin_flip` is reported but never chosen as the strongest
baseline: it can only top the table by luck, and comparing against it adds noise.

### v2

**Tier A — correctness.** `to_returns` computes within ticker groups and sorts by
date (previously differenced across ticker boundaries, and trusted input order).
The price-level check runs within group (previously correlated across a concatenated
panel, making it meaningless there). An empty audit no longer reports success.
`directional_accuracy` requires an explicit `pred_kind`; passing probabilities as
directions now raises instead of silently scoring everything in [0,1] as "up" —
measured effect on a test case: 0.67 accuracy from nothing. The purge gap is counted
in observation dates, not calendar days. (The v2 note here said a horizon=5 split had
"0 observation dates" of gap. That figure was the v2 bug itself: there were 5. Fixed in v4.)

**Tier B — inference.** The binomial test is replaced by a stationary block bootstrap
(Politis–Romano) resampling contiguous blocks of dates, paired against a baseline
suite. On a 400-day × 20-ticker panel with one market factor, the iid-row assumption
behind `binomtest` produced a CI width of 0.031 where date-level resampling gave
0.084 — the old p-values were anticonservative by roughly a factor of three in
interval width.

Block resampling **addresses cross-sectional dependence, provides confidence
intervals, and substantially improves inference under overlapping labels.** It does
not fully reproduce the dependence structure when labels overlap. Mean block length
defaults to `2 × horizon`; it must exceed the label horizon. Measured: at horizon=1
block length barely matters (0.143 vs 0.125), at horizon=20 it matters a lot
(L=1: 0.135, L=40: 0.318).

**Tier C — scope.** Audit output is split into VERIFIED (computed by the harness)
and ASSERTED (the caller's word). The scaler check moved from asserted to verified —
it refits a clone on the training rows and compares learned parameters, catching a
full-array fit. Point-in-time universe remains ASSERTED; the harness cannot inspect
constituent history.

### Not implemented yet

P&L, transaction costs and Sharpe (planned as a module that reports deflated, cost-
adjusted figures only); lead-lag and macro-link tests; probability and return-forecast
scoring for trained models; bar-level intraday inference; a user-facing evidence card.
