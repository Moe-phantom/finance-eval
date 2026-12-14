"""
finance_eval.data_checks — validate client-supplied data before testing it.

Mantis clients bring their own data, so nothing about its layout, frequency,
timezone or cleanliness can be assumed. check_data() detects the schema,
then runs checks for the problems that most often turn noise into a
"finding":

  integrity   unparseable or tz-ambiguous dates, duplicate (group, date)
              rows, gaps, stale prices, non-positive prices, missing values
  adjustment  single-period moves matching split ratios (unadjusted prices)
  universe    no security ever leaves the panel (survivorship bias)
  look-ahead  a return column aligned with the NEXT period's price change;
              signals that are near-copies of, or implausibly predictive of,
              future returns; values published after the date they are
              stamped with (as-of violations)

Each check reports PASS, WARN, FAIL or NOT RUN. FAIL means results computed
on this data should not be reported; WARN means they need the caveat named.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .core import _clean_dates

__all__ = ["DataReport", "detect_schema", "check_data"]

STATUSES = ("PASS", "WARN", "FAIL", "NOT RUN")

_DATE_NAMES = ("date", "datetime", "timestamp", "time", "day", "asof", "as_of", "period")
_GROUP_NAMES = ("ticker", "symbol", "asset", "permno", "isin", "cusip", "sedol", "id",
                "security", "instrument", "name", "company", "group", "code")
_PRICE_NAMES = ("adj_close", "adjclose", "adjusted_close", "close", "price", "px",
                "last", "px_last", "settle")
_RETURN_NAMES = ("ret", "return", "returns", "r", "pct_change", "daily_return")
_PUBLISHED_NAMES = ("published", "published_at", "release_date", "available",
                    "available_at", "knowledge_date", "report_date", "filed", "filing_date")

SPLIT_RATIOS = (2, 3, 4, 5, 8, 10, 20)


@dataclass
class DataReport:
    schema: dict
    summary: dict = field(default_factory=dict)
    checks: list = field(default_factory=list)

    def add(self, name: str, status: str, detail: str = "", **extra) -> None:
        if status not in STATUSES:
            raise ValueError(f"status must be one of {STATUSES}")
        self.checks.append({"check": name, "status": status, "detail": detail, **extra})

    @property
    def status(self) -> str:
        s = {c["status"] for c in self.checks}
        return "FAIL" if "FAIL" in s else ("WARN" if "WARN" in s else "PASS")

    @property
    def suggested_signal_lag(self) -> int:
        lags = [c.get("suggested_signal_lag", 0) for c in self.checks]
        return int(max(lags, default=0))

    def to_dict(self) -> dict:
        return {"status": self.status, "schema": self.schema, "summary": self.summary,
                "suggested_signal_lag": self.suggested_signal_lag,
                "checks": [{k: _jsonable(v) for k, v in c.items()} for c in self.checks]}

    def __str__(self) -> str:
        out = [f"DATA CHECK: {self.status}",
               "schema: " + ", ".join(f"{k}={v}" for k, v in self.schema.items() if v),
               "summary: " + ", ".join(f"{k}={v}" for k, v in self.summary.items())]
        for c in self.checks:
            out.append(f"  {c['status']:<7} {c['check']}")
            if c["detail"]:
                out.append(f"          {c['detail']}")
        return "\n".join(out)


def _jsonable(v):
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, (pd.Timestamp,)):
        return str(v.date())
    return v


def _match(cols, names, *, exclude=()):
    low = {c: str(c).strip().lower().replace(" ", "_") for c in cols if c not in exclude}
    for n in names:
        for c, l in low.items():
            if l == n:
                return c
    for n in names:
        for c, l in low.items():
            if len(n) > 2 and n in l:
                return c
    return None


def detect_schema(df: pd.DataFrame, *, date_col=None, group_col=None, price_col=None,
                  return_col=None, signal_cols=None, published_col=None) -> dict:
    """Guess the role of each column; explicit arguments always win."""
    cols = list(df.columns)
    if date_col is None:
        date_col = next((c for c in cols if pd.api.types.is_datetime64_any_dtype(df[c])), None)
        date_col = date_col or _match(cols, _DATE_NAMES)
    if published_col is None:
        published_col = _match(cols, _PUBLISHED_NAMES, exclude=(date_col,))
    used = {date_col, published_col}
    if group_col is None:
        group_col = _match(cols, _GROUP_NAMES, exclude=used)
        if group_col is not None and pd.api.types.is_float_dtype(df[group_col]):
            group_col = None
    used.add(group_col)
    if price_col is None:
        price_col = _match(cols, _PRICE_NAMES, exclude=used)
    used.add(price_col)
    if return_col is None:
        return_col = _match(cols, _RETURN_NAMES, exclude=used)
    used.add(return_col)
    if signal_cols is None:
        signal_cols = [c for c in cols if c not in used
                       and pd.api.types.is_numeric_dtype(df[c])
                       and not pd.api.types.is_bool_dtype(df[c])]
    return {"date": date_col, "group": group_col, "price": price_col,
            "return": return_col, "signals": list(signal_cols), "published": published_col}


def check_data(df: pd.DataFrame, *, date_col=None, group_col=None, price_col=None,
               return_col=None, signal_cols=None, published_col=None,
               market_tz: str | None = None, max_plausible_ic: float = 0.3) -> DataReport:
    """Detect the schema and run every check the available columns allow."""
    schema = detect_schema(df, date_col=date_col, group_col=group_col, price_col=price_col,
                           return_col=return_col, signal_cols=signal_cols,
                           published_col=published_col)
    rep = DataReport(schema=schema)
    rep.summary["n_rows"] = int(len(df))

    if schema["date"] is None:
        rep.add("Date column found", "FAIL", "no datetime column and no column named like a date; "
                "pass date_col")
        return rep

    raw = df[schema["date"]]
    try:
        d = _clean_dates(raw, market_tz=market_tz)
    except ValueError as exc:
        rep.add("Dates parse to market-local observation dates", "FAIL", str(exc))
        return rep
    rep.add("Dates parse to market-local observation dates", "PASS",
            f"column '{schema['date']}'")

    parsed = pd.to_datetime(pd.Series(list(raw)), errors="coerce")
    if isinstance(parsed.dtype, pd.DatetimeTZDtype):
        parsed = parsed.dt.tz_convert(market_tz).dt.tz_localize(None)
    intraday = int((parsed != parsed.dt.normalize()).sum())
    rep.add("Daily granularity", "WARN" if intraday else "PASS",
            (f"{intraday} rows carry a time of day; the harness collapses them to "
             "dates, so intraday structure is not tested") if intraday else "")

    g = (df[schema["group"]].astype(str).to_numpy() if schema["group"] is not None
         else np.zeros(len(df), dtype=int))
    frame = pd.DataFrame({"_d": d.to_numpy(), "_g": g}, index=df.index)
    if schema["price"] is not None:
        frame["_px"] = pd.to_numeric(df[schema["price"]], errors="coerce").to_numpy()
    if schema["return"] is not None:
        frame["_ret"] = pd.to_numeric(df[schema["return"]], errors="coerce").to_numpy()
    for s in schema["signals"]:
        frame[f"sig::{s}"] = pd.to_numeric(df[s], errors="coerce").to_numpy()
    frame = frame.sort_values(["_g", "_d"], kind="mergesort").reset_index(drop=True)

    u = np.sort(frame["_d"].unique())
    n_groups = int(frame["_g"].nunique())
    rep.summary.update(n_groups=n_groups, n_dates=int(len(u)),
                       first_date=str(pd.Timestamp(u[0]).date()),
                       last_date=str(pd.Timestamp(u[-1]).date()))

    _check_duplicates(rep, frame)
    step = _check_frequency_and_gaps(rep, frame)
    _check_universe(rep, frame, u, n_groups, step)
    _check_missing(rep, df, schema)

    period_ret = None
    if "_px" in frame:
        period_ret = _check_prices(rep, frame)
    else:
        rep.add("Prices positive, adjusted and not stale", "NOT RUN", "no price column")

    if "_ret" in frame:
        _check_return_alignment(rep, frame, period_ret)
    if period_ret is None and "_ret" in frame:
        period_ret = frame["_ret"]

    _check_signals(rep, frame, schema["signals"], period_ret, max_plausible_ic)
    _check_published(rep, df, schema, d, u)
    return rep


# --- individual checks --------------------------------------------------------

def _check_duplicates(rep, frame):
    dup = int(frame.duplicated(["_g", "_d"]).sum())
    rep.add("No duplicate (group, date) rows", "FAIL" if dup else "PASS",
            f"{dup} duplicate rows; deduplicate before testing" if dup else "")


def _check_frequency_and_gaps(rep, frame) -> float:
    days = frame.groupby("_g", sort=False)["_d"].diff().dt.days.dropna()
    if days.empty:
        rep.add("Regular spacing, no long gaps", "NOT RUN", "fewer than 2 dates per group")
        return 1.0
    step = float(days.median())
    freq = ("daily" if step <= 1.5 else "weekly" if step <= 8 else
            "monthly" if step <= 35 else "quarterly" if step <= 100 else "annual or sparse")
    rep.summary["frequency"] = freq
    # a daily calendar has 3-day weekends and 4-day holiday weekends
    limit = max(3 * step, 5)
    long_gaps = days[days > limit]
    status = "WARN" if len(long_gaps) else "PASS"
    rep.add("Regular spacing, no long gaps", status,
            (f"{len(long_gaps)} gaps longer than {limit:.0f} days (largest "
             f"{int(long_gaps.max())}); forward returns across a gap span more time "
             "than the horizon says") if len(long_gaps) else f"{freq} data")
    return step


def _check_universe(rep, frame, u, n_groups, step):
    if n_groups < 10:
        rep.add("Universe includes securities that leave (no survivorship)", "NOT RUN",
                "fewer than 10 groups")
        return
    span_days = (pd.Timestamp(u[-1]) - pd.Timestamp(u[0])).days
    last = frame.groupby("_g")["_d"].max()
    first = frame.groupby("_g")["_d"].min()
    tol = pd.Timedelta(days=max(10, 5 * step))
    exits = int((last < pd.Timestamp(u[-1]) - tol).sum())
    entries = int((first > pd.Timestamp(u[0]) + tol).sum())
    rep.summary.update(groups_leaving=exits, groups_entering=entries)
    if span_days >= 365 * 2 and exits == 0:
        rep.add("Universe includes securities that leave (no survivorship)", "WARN",
                f"none of {n_groups} groups stops trading in {span_days // 365} years. "
                "Real universes lose members (delistings, mergers); this one may be "
                "today's survivors, which inflates backtested returns", asserted=False)
    else:
        rep.add("Universe includes securities that leave (no survivorship)", "PASS",
                f"{exits} groups leave and {entries} enter during the sample")


def _check_missing(rep, df, schema):
    cols = [c for c in [schema["price"], schema["return"], *schema["signals"]] if c is not None]
    if not cols:
        return
    miss = {c: float(pd.to_numeric(df[c], errors="coerce").isna().mean()) for c in cols}
    bad = {c: m for c, m in miss.items() if m > 0.2}
    rep.add("Missing values under 20% per column", "WARN" if bad else "PASS",
            ", ".join(f"{c}: {m:.0%} missing" for c, m in bad.items()))


def _check_prices(rep, frame) -> pd.Series:
    px = frame["_px"]
    nonpos = int((px <= 0).sum())
    rep.add("Prices strictly positive", "FAIL" if nonpos else "PASS",
            f"{nonpos} rows with price <= 0" if nonpos else "")

    ret = px.groupby(frame["_g"], sort=False).pct_change()
    hits = []
    for k in SPLIT_RATIOS:
        for target, kind in ((1.0 / k - 1.0, f"{k}-for-1 split"),
                             (k - 1.0, f"1-for-{k} reverse split")):
            m = np.isclose(ret, target, rtol=0.0, atol=0.015 * max(1.0, abs(target)))
            for i in np.flatnonzero(m):
                hits.append((frame["_g"].iat[i], pd.Timestamp(frame["_d"].iat[i]).date(), kind))
    hits = sorted(set(hits), key=lambda x: (str(x[0]), x[1]))
    rep.add("Prices adjusted for splits", "WARN" if hits else "PASS",
            (f"{len(hits)} single-period moves match split ratios, e.g. "
             + "; ".join(f"{g} {dt} ({k})" for g, dt, k in hits[:3])
             + ". Use split- and dividend-adjusted prices") if hits else "")

    extreme = int((ret.abs() > 0.5).sum())
    if extreme > len(hits):
        rep.add("No extreme single-period returns", "WARN",
                f"{extreme} moves larger than 50%: data errors or corporate actions")

    same = px.groupby(frame["_g"], sort=False).diff().eq(0)
    run_id = (~same).cumsum()
    runs = same.groupby([frame["_g"], run_id]).sum()
    stale = int((runs >= 9).sum())          # 10+ identical consecutive prices
    rep.add("No stale (repeated) prices", "WARN" if stale else "PASS",
            (f"{stale} runs of 10+ identical consecutive prices: forward-filled or "
             "illiquid data understate volatility and fake predictability") if stale else "")
    return ret


def _check_return_alignment(rep, frame, period_ret):
    name = "Return column is the period's own return (not forward-shifted)"
    if period_ret is None:
        rep.add(name, "NOT RUN", "needs a price column to compare against")
        return
    r = frame["_ret"]
    nxt = period_ret.groupby(frame["_g"], sort=False).shift(-1)
    same_c = r.corr(period_ret)
    next_c = r.corr(nxt)
    if np.isfinite(next_c) and next_c > 0.9 and (not np.isfinite(same_c) or next_c > same_c):
        rep.add(name, "FAIL",
                f"the return column matches the NEXT period's price change (corr "
                f"{next_c:.2f}) rather than its own ({same_c:.2f}): it is a forward "
                "return. Using it as a feature leaks the target")
    elif np.isfinite(same_c) and same_c > 0.9:
        rep.add(name, "PASS", f"corr with own-period price change {same_c:.2f}")
    else:
        rep.add(name, "WARN",
                f"return column matches neither the own-period ({same_c:.2f}) nor the "
                f"next-period ({next_c:.2f}) price change; check its definition")


def _check_signals(rep, frame, signals, period_ret, max_ic):
    name = "Signals are not near-copies of future returns"
    if not signals:
        return
    if period_ret is None:
        rep.add(name, "NOT RUN", "needs a price or return column")
        return
    fut = period_ret.groupby(frame["_g"], sort=False).shift(-1)
    flagged, implausible, details = [], [], []
    for s in signals:
        x = frame[f"sig::{s}"]
        if x.nunique(dropna=True) < 2:
            details.append(f"{s}: constant")
            continue
        rho = x.corr(fut, method="spearman")
        if not np.isfinite(rho):
            continue
        if abs(rho) > 0.9:
            flagged.append(f"{s} (rank corr with next-period return {rho:+.2f})")
        elif abs(rho) > max_ic:
            implausible.append(f"{s} ({rho:+.2f})")
    if flagged:
        rep.add(name, "FAIL", "contain the future return: " + "; ".join(flagged))
    elif implausible:
        rep.add(name, "WARN",
                "predictive correlation with the next-period return above "
                f"{max_ic:.2f}, implausible for real data without look-ahead: "
                + "; ".join(implausible))
    else:
        rep.add(name, "PASS", "; ".join(details))


def _check_published(rep, df, schema, d, u):
    name = "Values were published by the date they are stamped with (as-of)"
    if schema["published"] is None:
        rep.add(name, "NOT RUN",
                "no publication-date column; if values (fundamentals, macro, filings) are "
                "released after their period, pass published_col or use signal_lag")
        return
    pub = _clean_dates(df[schema["published"]].ffill())
    late = pub.to_numpy() > d.to_numpy()
    n_late = int(late.sum())
    if not n_late:
        rep.add(name, "PASS", f"column '{schema['published']}'")
        return
    pos_obs = np.searchsorted(u, d.to_numpy()[late])
    pos_pub = np.searchsorted(u, pub.to_numpy()[late], side="left")
    lag = int(np.max(pos_pub - pos_obs))
    rep.add(name, "FAIL",
            f"{n_late} rows ({n_late / len(df):.0%}) were published after their date; "
            f"the longest delay is {lag} observation dates. Test with signal_lag={lag} "
            "or re-stamp values at publication", suggested_signal_lag=lag)
