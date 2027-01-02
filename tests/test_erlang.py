"""Erlang audit: k stages add."""
from fastapi.testclient import TestClient

from app import __version__
from app.erlang import erlang, extract_erlang
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

# Erlang k = 4, lambda = 2: mean k/lambda
# = 2 (not single-stage 1/lambda = 0.5),
# variance k/lambda^2 = 1 (not 0.25, not
# E[X^2] = 5), sd 1, median 1.836, mode
# (k-1)/lambda = 1.5, P(X<=2) = 0.5665 via
# the Poisson link (not 1 - e^-4 = 0.9817),
# P(X>2) = 0.4335, density at 2 is 0.3907
# but P(X = 2) = 0 (continuous).
EVIDENCE = ("Erlang distribution with k = 4 and "
            "lambda = 2, so the mean is 0.5.")
WRONG = EVIDENCE
RIGHT = ("Erlang distribution with k = 4 and "
         "lambda = 2, P(X <= 2) = 0.5665, "
         "P(X > 2) = 0.4335, P(X = 2) = 0, "
         "mean = 2, variance = 1, "
         "standard deviation = 1, "
         "median = 1.836, mode = 1.5.")
REQUEST = "What is the Erlang mean?"


def _trace(steps, agent="stats-agent", tags=()):
    trace = Trace(agent_name=agent, input=REQUEST,
                  tags=list(tags))
    built = []
    for step_type, content, chunks, passed in steps:
        step = Step(trace_id=trace.id, type=step_type,
                    content=content,
                    evidence_chunks=list(chunks))
        if passed is not None:
            step.judge_result = JudgeResult(
                step_id=step.id, passed=passed,
                groundedness_score=0.9)
        built.append(step)
    trace.steps = built
    return trace


def _out(content, chunks=(), passed=None):
    return (StepType.output, content, chunks, passed)


def _kinds(text):
    return [f["kind"] for f in extract_erlang(text)]


def test_grounded_single_stage_mean_passes_judge():
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    assert RuleBasedJudge().judge_step(
        step, request=REQUEST).passed
    found = extract_erlang(WRONG)
    assert [f["kind"] for f in found] == ["wrong_mean"]
    assert "one exponential stage" in found[0]["detail"]


def test_correct_all_eight_and_traps():
    assert _kinds(RIGHT) == [None] * 8
    # k = 1 is the exponential special case:
    # mode 0, mean 1/lambda, median ln2/lambda.
    assert _kinds(
        "Erlang variable with k = 1 and rate = 2, "
        "P(X <= 1) = 0.8647, mean = 0.5, "
        "variance = 0.25, median = 0.3466, "
        "mode = 0.") == [None] * 5
    # Density as point probability, single-stage
    # CDF, wrong tail.
    found = extract_erlang(
        "Erlang distribution with k = 4 and "
        "lambda = 2, P(X = 2) = 0.3907, "
        "P(X <= 2) = 0.9817, P(X > 2) = 0.5665.")
    assert [f["kind"] for f in found] == [
        "wrong_probability"] * 3
    details = " ".join(f["detail"] for f in found)
    assert "density quoted" in details
    assert "single-stage" in details
    assert "wrong tail" in details
    # Single-stage variance, E[X^2], median/mode
    # swapped with the mean.
    found = extract_erlang(
        "Erlang distribution with k = 4 and "
        "lambda = 2, variance = 0.25, "
        "standard deviation = 2.2361, "
        "median = 2, mode = 0.")
    assert [f["kind"] for f in found] == [
        "wrong_variance", "wrong_standard_deviation",
        "wrong_median", "wrong_mode"]
    details = " ".join(f["detail"] for f in found)
    assert "one stage" in details
    assert "sqrt(E[X^2])" in details
    assert "mode is 1.5" in details or "mode" in details


def test_finite_moments_and_invalid():
    assert _kinds(
        "Erlang distribution with k = 4 and "
        "lambda = 2, mean is infinite, "
        "variance is infinite."
    ) == ["wrong_mean", "wrong_variance"]
    # Non-integer k is gamma, not Erlang.
    assert _kinds(
        "Erlang distribution with k = 2.5 and "
        "lambda = 2, mean = 1.25."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Erlang distribution with k = 0 and "
        "lambda = 2, mean = 0."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Erlang distribution with k = 4 and "
        "lambda = 0, mean = 2."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Erlang distribution with k = 4 and "
        "lambda = 2, P(X <= 2) = 1.5."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Erlang distribution with k = 4 and "
        "lambda = 2, variance = -1."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Erlang distribution with k = 4 and "
        "lambda = 2, mode = -1."
    ) == ["invalid_configuration"]
    # Bare Erlang(4, 2), missing a parameter,
    # scale parametrisation and conditional
    # sentences not parsed.
    assert _kinds("Erlang(4, 2): mean = 2.") == []
    assert _kinds(
        "Erlang distribution with k = 4, "
        "mean = 2.") == []
    assert _kinds(
        "Erlang distribution with k = 4 and "
        "scale = 0.5, mean = 2.") == []
    assert _kinds(
        "Erlang distribution with k = 4 and "
        "lambda = 2 given that it rained, "
        "mean = 2.") == []


def test_aggregate_and_endpoint(tmp_path):
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               tags=["stats"]),
        _trace([_out(RIGHT)], agent="other-agent"),
    ]
    report = erlang(traces)
    assert report["verdict"] == "errors_found"
    assert report["erlang_claims_checked"] == 9
    assert report["erlang_claims_correct"] == 8
    assert report["erlang_error_rate"] == 0.111
    assert report["by_kind"]["wrong_mean"] == 1
    assert report["worst_steps"][0]["judge_passed"] is True
    assert erlang(traces, tag="stats")[
        "total_traces"] == 1
    empty = erlang([_trace([_out("Hello.")])])
    assert empty["verdict"] == "no_erlang_claims"
    assert empty["erlang_error_rate"] is None

    app = create_app(db_path=str(tmp_path / "t.db"))
    with TestClient(app) as client:
        assert client.get("/health").json()["version"] \
            == __version__
        body = client.get("/metrics/erlang").json()
        assert "erlang_claims_checked" in body
        assert "wrong_mean" in body["by_kind"]


def test_percent_and_approx():
    assert _kinds(
        "Erlang distribution with k = 4 and "
        "lambda = 2, P(X <= 2) = 56.65%.") == [None]
    # "About" widens tolerance to 5%.
    assert _kinds(
        "Erlang distribution with k = 4 and "
        "lambda = 2, mean is about 2.05.") == [None]
