"""Half-Cauchy audit: folded Cauchy, no mean."""
from fastapi.testclient import TestClient

from app import __version__
from app.half_cauchy import extract_half_cauchy, half_cauchy
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

# Half-Cauchy gamma = 2: X = |Cauchy(0, 2)|,
# median gamma = 2 (not 0), mode 0,
# P(X<=2) = (2/pi) arctan(1) = 0.5 (not
# unfolded CDF 0.75), P(X>2) = 0.5, density
# at 0 is 0.3183 but P(X = 0) = 0, and the
# mean/variance/sd do not exist.
EVIDENCE = ("Half-Cauchy distribution with gamma = 2, "
            "so the mean is 0.")
WRONG = EVIDENCE
RIGHT = ("Half-Cauchy distribution with gamma = 2, "
         "P(X <= 2) = 0.5, "
         "P(X > 2) = 0.5, P(X = 0) = 0, "
         "mean is infinite, variance is undefined, "
         "standard deviation does not exist, "
         "median = 2, mode = 0.")
REQUEST = "What is the half-Cauchy mean?"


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
    return [f["kind"] for f in extract_half_cauchy(text)]


def test_grounded_unfolded_mean_passes_judge():
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    assert RuleBasedJudge().judge_step(
        step, request=REQUEST).passed
    found = extract_half_cauchy(WRONG)
    assert [f["kind"] for f in found] == ["wrong_mean"]
    assert "unfolded Cauchy centre" in found[0]["detail"]


def test_correct_all_eight_and_traps():
    assert _kinds(RIGHT) == [None] * 8
    # "scale = " states gamma too.
    assert _kinds(
        "Half Cauchy variable with scale = 2, "
        "median = 2, mode = 0.") == [None] * 2
    # Density as point probability, unfolded
    # Cauchy CDF, wrong tail.
    found = extract_half_cauchy(
        "Half-Cauchy distribution with gamma = 2, "
        "P(X = 0) = 0.3183, "
        "P(X <= 2) = 0.75, P(X > 4) = 0.7048.")
    assert [f["kind"] for f in found] == [
        "wrong_probability"] * 3
    details = " ".join(f["detail"] for f in found)
    assert "density quoted" in details
    assert "unfolded Cauchy CDF" in details
    assert "wrong tail" in details
    # gamma as mean, gamma^2 as variance,
    # finite sd, median 0, mode at median.
    found = extract_half_cauchy(
        "Half-Cauchy distribution with gamma = 2, "
        "mean = 2, variance = 4, "
        "standard deviation = 2, "
        "median = 0, mode = 2.")
    assert [f["kind"] for f in found] == [
        "wrong_mean", "wrong_variance",
        "wrong_standard_deviation",
        "wrong_median", "wrong_mode"]
    details = " ".join(f["detail"] for f in found)
    assert "gamma quoted as the mean" in details
    assert "does not exist" in details
    assert "mode is 0" in details


def test_no_finite_moments_and_invalid():
    assert _kinds(
        "Half-Cauchy distribution with gamma = 0, "
        "median = 0."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Half-Cauchy distribution with gamma = -1, "
        "median = 0."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Half-Cauchy distribution with gamma = 2, "
        "P(X <= 2) = 1.5."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Half-Cauchy distribution with gamma = 2, "
        "variance = -1."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Half-Cauchy distribution with gamma = 2, "
        "median = -1."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Half-Cauchy distribution with gamma = 2, "
        "mode = -1."
    ) == ["invalid_configuration"]
    # Bare HalfCauchy(2), missing gamma, a plain
    # Cauchy and conditional sentences not parsed.
    assert _kinds("HalfCauchy(2): median = 2.") == []
    assert _kinds(
        "Half-Cauchy distribution, median = 2.") == []
    assert _kinds(
        "Cauchy distribution with gamma = 2, "
        "median = 0.") == []
    assert _kinds(
        "Half-Cauchy distribution with gamma = 2 "
        "given that it rained, median = 2.") == []


def test_aggregate_and_endpoint(tmp_path):
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               tags=["stats"]),
        _trace([_out(RIGHT)], agent="other-agent"),
    ]
    report = half_cauchy(traces)
    assert report["verdict"] == "errors_found"
    assert report["half_cauchy_claims_checked"] == 9
    assert report["half_cauchy_claims_correct"] == 8
    assert report["half_cauchy_error_rate"] == 0.111
    assert report["by_kind"]["wrong_mean"] == 1
    assert report["worst_steps"][0]["judge_passed"] is True
    assert half_cauchy(traces, tag="stats")[
        "total_traces"] == 1
    empty = half_cauchy([_trace([_out("Hello.")])])
    assert empty["verdict"] == "no_half_cauchy_claims"
    assert empty["half_cauchy_error_rate"] is None

    app = create_app(db_path=str(tmp_path / "t.db"))
    with TestClient(app) as client:
        assert client.get("/health").json()["version"] \
            == __version__
        body = client.get("/metrics/half-cauchy").json()
        assert "half_cauchy_claims_checked" in body
        assert "wrong_mean" in body["by_kind"]


def test_percent_and_approx():
    assert _kinds(
        "Half-Cauchy distribution with gamma = 2, "
        "P(X <= 2) = 50%.") == [None]
    assert _kinds(
        "Half-Cauchy distribution with gamma = 2, "
        "median is about 2.05.") == [None]
