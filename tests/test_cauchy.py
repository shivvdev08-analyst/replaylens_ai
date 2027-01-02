"""Cauchy audit: the mean does not exist."""
from fastapi.testclient import TestClient

from app import __version__
from app.cauchy import cauchy, extract_cauchy
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

# Cauchy(x0=2, gamma=3): median = mode = 2,
# P(X <= 5) = 0.5 + arctan(1)/pi = 0.75,
# P(X > 2) = 0.5, f(2) = 1/(3 pi) = 0.1061.
# Mean/variance/sd undefined; claimed mean 2 is x0.
EVIDENCE = ("Cauchy distribution with location "
            "x0 = 2, scale gamma = 3, so the mean "
            "is 2.")
WRONG = EVIDENCE
RIGHT = ("Cauchy distribution with location x0 = 2, "
         "scale gamma = 3, P(X <= 5) = 0.75, "
         "P(X > 2) = 0.5, f(2) = 0.1061, "
         "median = 2, mode = 2, "
         "mean is undefined.")
REQUEST = "What is the Cauchy mean?"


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
    return [f["kind"] for f in extract_cauchy(text)]


def test_grounded_x0_as_mean_passes_judge():
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    assert RuleBasedJudge().judge_step(
        step, request=REQUEST).passed
    found = extract_cauchy(WRONG)
    assert [f["kind"] for f in found] == ["wrong_mean"]
    assert "undefined" in found[0]["detail"]
    assert "median and the mode" in found[0]["detail"]


def test_correct_all_six_and_traps():
    assert _kinds(RIGHT) == [None] * 6
    # Variance gamma^2, sd = gamma, median = gamma,
    # mode = gamma.
    found = extract_cauchy(
        "Cauchy distribution with location x0 = 2, "
        "scale gamma = 3, variance = 9, "
        "standard deviation = 3, median = 3, "
        "mode = 3.")
    assert [f["kind"] for f in found] == [
        "wrong_variance", "wrong_standard_deviation",
        "wrong_median", "wrong_mode"]
    assert "gamma^2 quoted" in found[0]["detail"]
    assert "half-width" in found[1]["detail"]
    # Density as point probability, normal CDF,
    # mean called infinite.
    found = extract_cauchy(
        "Cauchy distribution with location x0 = 2, "
        "scale gamma = 3, P(X = 2) = 0.1061, "
        "P(X <= 5) = 0.8413.")
    assert [f["kind"] for f in found] == [
        "wrong_probability", "wrong_probability"]
    assert "density f(x) quoted" in found[0]["detail"]
    assert "heavier tails" in found[1]["detail"]
    found = extract_cauchy(
        "Cauchy distribution with location x0 = 2, "
        "scale gamma = 3, mean is infinite, "
        "variance is infinite.")
    assert [f["kind"] for f in found] == [
        "wrong_mean", None]


def test_variants_and_standard():
    # Bare x0/gamma naming, percent probability,
    # variance does not exist.
    assert _kinds(
        "Cauchy-distributed with x0 = 2, gamma = 3, "
        "median = 2, P(X <= 5) = 75%, "
        "variance does not exist."
    ) == [None, None, None]
    # Greek gamma, half-width naming.
    assert _kinds(
        "Cauchy distribution, location = 2, "
        "half-width at half maximum = 3, "
        "mode = 2.") == [None]
    assert _kinds(
        "Cauchy distribution with x0 = 2, γ = 3, "
        "median = 2.") == [None]
    # Standard Cauchy: median/mode 0, f(0) = 1/pi,
    # P(X <= 1) = 0.75.
    assert _kinds(
        "Cauchy distribution with location x0 = 0, "
        "scale gamma = 1, median = 0, mode = 0, "
        "f(0) = 0.3183, P(X <= 1) = 0.75."
    ) == [None] * 4


def test_invalid_and_unrelated():
    assert _kinds(
        "Cauchy distribution with location x0 = 2, "
        "scale gamma = 0, median = 2."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Cauchy distribution with location x0 = 2, "
        "scale gamma = -3, median = 2."
    ) == ["invalid_configuration"]
    # Bare pair not parsed (some texts give scale
    # first), no name, conditional.
    assert _kinds("Cauchy(2, 3): mean = 2.") == []
    assert _kinds(
        "With x0 = 2, gamma = 3, mean = 2.") == []
    assert _kinds(
        "Cauchy distribution with x0 = 2, "
        "gamma = 3 given that it rained, "
        "mean = 2.") == []


def test_aggregate_and_endpoint(tmp_path):
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               tags=["stats"]),
        _trace([_out(RIGHT)], agent="other-agent"),
    ]
    report = cauchy(traces)
    assert report["verdict"] == "errors_found"
    assert report["cauchy_claims_checked"] == 7
    assert report["cauchy_claims_correct"] == 6
    assert report["cauchy_error_rate"] == 0.143
    assert report["by_kind"]["wrong_mean"] == 1
    assert report["worst_steps"][0]["judge_passed"] is True
    assert cauchy(traces, tag="stats")[
        "total_traces"] == 1
    empty = cauchy([_trace([_out("Hello.")])])
    assert empty["verdict"] == "no_cauchy_claims"
    assert empty["cauchy_error_rate"] is None

    app = create_app(db_path=str(tmp_path / "t.db"))
    with TestClient(app) as client:
        assert client.get("/health").json()["version"] \
            == __version__
        body = client.get("/metrics/cauchy").json()
        assert "cauchy_claims_checked" in body
        assert "wrong_mean" in body["by_kind"]
