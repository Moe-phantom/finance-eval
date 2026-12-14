"""
finance_eval.mcp_server — expose the hypothesis tester to agents over MCP.

Run:    python -m finance_eval.mcp_server            (stdio)
        python -m finance_eval.mcp_server --http     (streamable HTTP)

Environment:
    FINANCE_EVAL_LEDGER   path of the SQLite ledger (default
                          ./finance_eval_ledger.sqlite). Every test is
                          recorded there; tests on the same outcome data form
                          one family for multiple-testing control.
    FINANCE_EVAL_DATA_DIR if set, data paths must resolve inside it.

Data is passed as file paths (.csv, .parquet, .json) the server can read.
"""

from __future__ import annotations

import os
import sys

from . import agent

try:                                    # mcp >= 2
    from mcp.server.mcpserver import MCPServer as _Server
except ImportError:                     # mcp 1.x
    from mcp.server.fastmcp import FastMCP as _Server

INSTRUCTIONS = (
    "Statistical tester for finance hypotheses. Call check_dataset first on new data. "
    "Use test_signal_hypothesis for 'variable X predicts future returns' and "
    "test_event_hypothesis for 'returns react to events E'. "
    + agent.AGENT_GUIDANCE
)

mcp = _Server(name="finance-eval", instructions=INSTRUCTIONS)


def _ledger_path() -> str:
    return os.environ.get("FINANCE_EVAL_LEDGER", "finance_eval_ledger.sqlite")


def _resolve(path: str) -> str:
    root = os.environ.get("FINANCE_EVAL_DATA_DIR")
    full = os.path.realpath(path if not root or os.path.isabs(path) else os.path.join(root, path))
    if root and os.path.commonpath([full, os.path.realpath(root)]) != os.path.realpath(root):
        raise ValueError("path is outside FINANCE_EVAL_DATA_DIR")
    if not os.path.isfile(full):
        raise ValueError(f"no such file: {path}")
    return full


def _opt(x):
    return None if x in (None, "", "auto", "none", "null") else x


@mcp.tool()
def check_dataset(path: str, date_col: str = "", group_col: str = "", price_col: str = "",
                  return_col: str = "", published_col: str = "", market_tz: str = "") -> dict:
    """Detect the columns of a dataset and check it for problems (duplicates, gaps,
    unadjusted splits, survivorship, look-ahead). Records nothing."""
    return agent.check_dataset(_resolve(path), date_col=_opt(date_col),
                               group_col=_opt(group_col), price_col=_opt(price_col),
                               return_col=_opt(return_col), published_col=_opt(published_col),
                               market_tz=_opt(market_tz))


@mcp.tool()
def test_signal_hypothesis(path: str, hypothesis: str, signal_col: str, horizon: int = 1,
                           direction: str = "", signal_lag: int = -1, date_col: str = "",
                           group_col: str = "", price_col: str = "", return_col: str = "",
                           published_col: str = "", market_tz: str = "",
                           session: str = "") -> dict:
    """Test whether signal_col predicts returns over the next `horizon` periods,
    out of sample (walk-forward). direction: "positive", "negative" or "" to learn it.
    signal_lag: periods the signal is published after its date (-1 = from the data).
    Returns a verdict tier (supported / weak / not_supported) and a summary to quote."""
    return agent.test_hypothesis(
        _resolve(path), hypothesis=hypothesis, test="signal_return", signal_col=signal_col,
        horizon=horizon, direction=_opt(direction),
        signal_lag=None if signal_lag < 0 else signal_lag,
        date_col=_opt(date_col), group_col=_opt(group_col), price_col=_opt(price_col),
        return_col=_opt(return_col), published_col=_opt(published_col),
        market_tz=_opt(market_tz), ledger=_ledger_path(), session=_opt(session))


@mcp.tool()
def test_event_hypothesis(path: str, events_path: str, hypothesis: str,
                          window_start: int = 1, window_end: int = 5, direction: str = "",
                          event_date_col: str = "", event_group_col: str = "",
                          event_sign_col: str = "", benchmark: str = "auto",
                          date_col: str = "", group_col: str = "", price_col: str = "",
                          return_col: str = "", market_tz: str = "",
                          session: str = "") -> dict:
    """Test whether returns over event days window_start..window_end are abnormal
    compared with matched non-event dates of the same security. events_path holds
    one row per event (date, and the security for stock-specific events; omit the
    group column for market-wide events). direction: "positive", "negative" or ""."""
    return agent.test_hypothesis(
        _resolve(path), hypothesis=hypothesis, test="event_reaction",
        events=_resolve(events_path), event_date_col=_opt(event_date_col),
        event_group_col=_opt(event_group_col), event_sign_col=_opt(event_sign_col),
        window=(window_start, window_end), direction=_opt(direction),
        benchmark=benchmark or "auto", date_col=_opt(date_col), group_col=_opt(group_col),
        price_col=_opt(price_col), return_col=_opt(return_col), market_tz=_opt(market_tz),
        ledger=_ledger_path(), session=_opt(session))


@mcp.tool()
def review_hypothesis_family(dataset_id: str) -> dict:
    """List every hypothesis tested on a dataset and which earlier 'supported'
    findings still hold after counting all tests made since (Holm)."""
    return agent.review_family(dataset_id, _ledger_path())


def main(argv=None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    mcp.run("streamable-http" if "--http" in argv else "stdio")


if __name__ == "__main__":
    main()
