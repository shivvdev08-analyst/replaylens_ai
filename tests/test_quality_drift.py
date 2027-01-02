"""Quality drift (v1.36.0): current vs previous window, with noise guard."""
from datetime import datetime, timedelta, timezone

from fastapi.testclient import TestClient

from app import __version__
from app.drift import quality_drift
from app.main import create_app
from app.models import FlaggedClaim, JudgeResult, Step, StepType, Trace

NOW = datetime(2026, 12, 15, 12, 0, tzinfo=timezone.utc)


def _run(days_ago, passed=True, groundedness=0.9, latency=100, cost=0.001,
         agent="qa-agent", tags=None, kind=None):
    trace = Trace(agent_name=agent, input="What is the refund policy?",
                  tags=tags or [],
                  created_at=NOW - timedelta(days=days_ago))
    step = Step(trace_id=trace.id, type=StepType.output,
                content="Refund within 30 days.",
                latency_ms=latency, cost=cost)
    if passed is not None:
        claims = ([FlaggedClaim(claim="90 days", overlap=0.2,
                                reason="unsupported", kind=kind)]
                  if kind else [])
        step.judge_result = JudgeResult(
            step_id=step.id, groundedness_score=groundedness,
            passed=passed, flagged_claims=claims)
    trace.steps = [step]
    return trace


def _batch(days_ago, passed, failed, **kw):
    return ([_run(days_ago, passed=True, **kw) for _ in range(passed)]
            + [_run(days_ago, passed=False, groundedness=0.3,
                    kind="unsupported_number", **kw)
               for _ in range(failed)])


def test_significant_regression_is_called_regressed():
    traces = _batch(10, 20, 0) + _batch(2, 10, 10)
    result = quality_drift(traces, window_days=7, now=NOW)
    assert result["previous_window"]["pass_rate"] == 1.0
    assert result["current_window"]["pass_rate"] == 0.5
    assert result["deltas"]["pass_rate"] == -0.5
    assert result["pass_rate_significant"] is True
    assert result["verdict"] == "regressed"
    shift = result["failure_kind_shifts"][0]
    assert shift == {"kind": "unsupported_number", "previous": 0,
                     "current": 10, "delta": 10}


def test_significant_improvement_and_stable():
    improved = quality_drift(_batch(10, 10, 10) + _batch(2, 20, 0),
                             window_days=7, now=NOW)
    assert improved["verdict"] == "improved"
    stable = quality_drift(_batch(10, 27, 3) + _batch(2, 28, 3),
                           window_days=7, now=NOW)
    assert stable["verdict"] == "stable"
    assert abs(stable["deltas"]["pass_rate"]) < 0.05


def test_material_but_noisy_drop_is_watch_not_regressed():
    # 5/5 -> 3/5 is a 40-point drop that small samples cannot prove.
    result = quality_drift(_batch(10, 5, 0) + _batch(2, 3, 2),
                           window_days=7, now=NOW)
    assert result["deltas"]["pass_rate"] == -0.4
    assert result["pass_rate_significant"] is False
    assert result["verdict"] == "watch"


def test_insufficient_data_never_called_stable():
    result = quality_drift(_batch(2, 3, 0), window_days=7, now=NOW)
    assert result["verdict"] == "insufficient_data"
    assert result["previous_window"]["pass_rate"] is None
    assert result["deltas"]["pass_rate"] is None
    assert result["pass_rate_p_value"] is None
    # Lowering the bar explicitly is the caller's choice.
    lowered = quality_drift(_batch(10, 3, 0) + _batch(2, 3, 0),
                            window_days=7, min_judged=3, now=NOW)
    assert lowered["verdict"] == "stable"
    assert lowered["pass_rate_p_value"] == 1.0  # both all-pass


def test_window_boundaries_filters_and_future_excluded():
    traces = [
        _run(7, passed=True),            # exactly at split -> previous
        _run(6.9, passed=False, kind="low_overlap"),
        _run(14, passed=True),           # exactly at prev start -> neither
        _run(-1, passed=True),           # future -> neither
        _run(2, passed=True, agent="other-agent", tags=["prod"]),
    ]
    result = quality_drift(traces, window_days=7, now=NOW)
    assert result["previous_window"]["traces"] == 1
    assert result["current_window"]["traces"] == 2
    assert quality_drift(traces, window_days=7, now=NOW,
                         agent_name="OTHER")["current_window"]["traces"] == 1
    assert quality_drift(traces, window_days=7, now=NOW,
                         tag="prod")["current_window"]["traces"] == 1


def test_latency_cost_pct_change_and_unjudged_ignored():
    traces = (_batch(10, 10, 0, latency=100, cost=0.001)
              + _batch(2, 10, 0, latency=150, cost=0.002)
              + [_run(2, passed=None, latency=9999)])
    result = quality_drift(traces, window_days=7, now=NOW)
    assert result["current_window"]["judged_output_steps"] == 10
    assert result["deltas"]["avg_latency_pct_change"] is not None
    # Unjudged trace still counts toward latency (it ran, as reported).
    assert result["current_window"]["traces"] == 11
    assert result["deltas"]["avg_cost_pct_change"] > 90


def test_endpoint_and_version():
    client = TestClient(create_app(seed=False))
    assert client.get("/health").json()["version"] == __version__
    empty = client.get("/metrics/drift").json()
    assert empty["verdict"] == "insufficient_data"
    assert empty["window_days"] == 7
    assert client.get("/metrics/drift?window_days=0").status_code == 422
    assert client.get("/metrics/drift?min_judged=0").status_code == 422
