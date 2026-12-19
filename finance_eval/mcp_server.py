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
    "test_event_hypothesis for 'returns react to events E'. To judge a trained model, "
    "use certify_model; to forward-test it, register_model once and log_predictions "
    "every period before outcomes are known. "
    + agent.AGENT_GUIDANCE + " " + agent.CERTIFY_GUIDANCE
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


@mcp.tool()
def certify_model(path: str, prediction_col: str = "", kind: str = "signal",
                  direction: str = "positive", horizon: int = 1, cost_bps: float = 10.0,
                  n_trials: int = 1, variant_cols: str = "", model_id: int = -1,
                  artifact_path: str = "", date_col: str = "", group_col: str = "",
                  price_col: str = "", return_col: str = "", market_tz: str = "",
                  session: str = "") -> dict:
    """Grade how good a model is: not_established, statistical_edge, backtest_validated
    or forward_confirmed. prediction_col holds the model's out-of-sample predictions
    (kind: signal, direction, probability, return_forecast or weights). cost_bps is the
    one-way trading cost. n_trials: how many models or variants were tried; variant_cols
    (comma-separated) holds the other variants' predictions. model_id: a registered
    model whose logged predictions form the forward record."""
    return agent.certify(
        _resolve(path), prediction_col=_opt(prediction_col), kind=kind, direction=direction,
        horizon=horizon, cost_bps=cost_bps, n_trials=n_trials,
        variant_cols=_opt(variant_cols), registry=_ledger_path() if model_id >= 0 else None,
        model_id=model_id if model_id >= 0 else None,
        artifact=_resolve(artifact_path) if artifact_path else None,
        date_col=_opt(date_col), group_col=_opt(group_col), price_col=_opt(price_col),
        return_col=_opt(return_col), market_tz=_opt(market_tz), ledger=_ledger_path(),
        session=_opt(session))


@mcp.tool()
def register_model(name: str, kind: str = "signal", spec_json: str = "{}",
                   artifact_path: str = "", notes: str = "") -> dict:
    """Freeze a model for forward testing: stores its specification and the SHA-256 of
    its model file. Only predictions dated after today, logged on time, will count."""
    import json
    return agent.register_model(_ledger_path(), name, spec=json.loads(spec_json or "{}"),
                                artifact=_resolve(artifact_path) if artifact_path else None,
                                kind=kind, notes=notes)


@mcp.tool()
def log_predictions(model_id: int, path: str, prediction_col: str, date_col: str = "",
                    group_col: str = "") -> dict:
    """Append a registered model's predictions from a file. Each is time-stamped now; a
    prediction for a date already past is kept but never counts. Logged values cannot
    be changed."""
    return agent.log_predictions(_ledger_path(), model_id, _resolve(path),
                                 prediction_col=prediction_col, date_col=_opt(date_col),
                                 group_col=_opt(group_col))


def main(argv=None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    mcp.run("streamable-http" if "--http" in argv else "stdio")


if __name__ == "__main__":
    main()
