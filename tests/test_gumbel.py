"""Gumbel audit: mean is mu+gamma*beta."""
from fastapi.testclient import TestClient

from app import __version__
from app.gumbel import extract_gumbel, gumbel
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

# Gumbel(mu=2, beta=3): mode = 2, median = 3.0995,
# mean = mu + gamma*beta = 3.7316,
# variance = pi^2 beta^2/6 = 14.8044,
# sd = pi*beta/sqrt(6) = 3.8476,
# P(X <= 5) = exp(-exp(-1)) = 0.6922,
# P(X > 2) = 1 - exp(-1) = 0.6321, f(2) = 0.1226.
EVIDENCE = ("Gumbel distribution with location "
            "mu = 2, scale beta = 3, so the mean "
            "is 2.")
WRONG = EVIDENCE
RIGHT = ("Gumbel distribution with location mu = 2, "
         "scale beta = 3, P(X <= 5) = 0.6922, "
         "P(X > 2) = 0.6321, f(2) = 0.1226, "
         "mean = 3.7316, variance = 14.8044, "
         "standard deviation = 3.8476, "
         "median = 3.0995, mode = 2.")
REQUEST = "What is the Gumbel mean?"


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
    return [f["kind"] for f in extract_gumbel(text)]


def test_grounded_mode_as_mean_passes_judge():
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    assert RuleBasedJudge().judge_step(
        step, request=REQUEST).passed
    found = extract_gumbel(WRONG)
    assert [f["kind"] for f in found] == ["wrong_mean"]
    assert "gamma*beta" in found[0]["detail"]
    assert "mu is the mode" in found[0]["detail"]


def test_correct_all_eight_and_traps():
    assert _kinds(RIGHT) == [None] * 8
    # Variance = beta^2, sd = beta, median = mu,
    # mode = mean.
    found = extract_gumbel(
        "Gumbel distribution with location mu = 2, "
        "scale beta = 3, variance = 9, "
        "standard deviation = 3, median = 2, "
        "mode = 3.7316.")
    assert [f["kind"] for f in found] == [
        "wrong_variance", "wrong_standard_deviation",
        "wrong_median", "wrong_mode"]
    assert "pi^2 / 6" in found[0]["detail"]
    assert "36.79%" in found[2]["detail"]
    # Density as point probability, normal CDF.
    found = extract_gumbel(
        "Gumbel distribution with location mu = 2, "
        "scale beta = 3, P(X = 2) = 0.1226, "
        "P(X <= 5) = 0.8413.")
    assert [f["kind"] for f in found] == [
        "wrong_probability", "wrong_probability"]
    assert "density f(x) quoted" in found[0]["detail"]
    assert "double exponential" in found[1]["detail"]


def test_variants_and_standard():
    # Bare mu/beta naming, percent probability.
    assert _kinds(
        "Gumbel-distributed with mu = 2, beta = 3, "
        "median = 3.0995, P(X <= 5) = 69.22%, "
        "variance = 14.8044."
    ) == [None, None, None]
    # Greek mu, location/scale naming.
    assert _kinds(
        "Gumbel distribution, location = 2, "
        "scale = 3, mode = 2.") == [None]
    assert _kinds(
        "Gumbel distribution with μ = 2, β = 3, "
        "median = 3.0995.") == [None]
    # Standard Gumbel: mode 0, median 0.3665,
    # mean gamma = 0.5772, variance pi^2/6
    # = 1.6449, sd 1.2825, f(0) = exp(-1)
    # = 0.3679, P(X <= 0) = 0.3679.
    assert _kinds(
        "Gumbel distribution with location mu = 0, "
        "scale beta = 1, mean = 0.5772, "
        "variance = 1.6449, "
        "standard deviation = 1.2825, "
        "f(0) = 0.3679, P(X <= 0) = 0.3679, "
        "median = 0.3665, mode = 0."
    ) == [None] * 7


def test_invalid_and_unrelated():
    assert _kinds(
        "Gumbel distribution with location mu = 2, "
        "scale beta = 0, median = 2."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Gumbel distribution with location mu = 2, "
        "scale beta = -3, median = 2."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Gumbel distribution with location mu = 2, "
        "scale beta = 3, variance = -14.8044."
    ) == ["invalid_configuration"]
    # Bare pair not parsed (some texts give scale
    # first), no name, conditional.
    assert _kinds("Gumbel(2, 3): mean = 2.") == []
    assert _kinds(
        "With mu = 2, beta = 3, mean = 2.") == []
    assert _kinds(
        "Gumbel distribution with mu = 2, "
        "beta = 3 given that it rained, "
        "mean = 2.") == []


def test_aggregate_and_endpoint(tmp_path):
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               tags=["stats"]),
        _trace([_out(RIGHT)], agent="other-agent"),
    ]
    report = gumbel(traces)
    assert report["verdict"] == "errors_found"
    assert report["gumbel_claims_checked"] == 9
    assert report["gumbel_claims_correct"] == 8
    assert report["gumbel_error_rate"] == 0.111
    assert report["by_kind"]["wrong_mean"] == 1
    assert report["worst_steps"][0]["judge_passed"] is True
    assert gumbel(traces, tag="stats")[
        "total_traces"] == 1
    empty = gumbel([_trace([_out("Hello.")])])
    assert empty["verdict"] == "no_gumbel_claims"
    assert empty["gumbel_error_rate"] is None

    app = create_app(db_path=str(tmp_path / "t.db"))
    with TestClient(app) as client:
        assert client.get("/health").json()["version"] \
            == __version__
        body = client.get("/metrics/gumbel").json()
        assert "gumbel_claims_checked" in body
        assert "wrong_mean" in body["by_kind"]
