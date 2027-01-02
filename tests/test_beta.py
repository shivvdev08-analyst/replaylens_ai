"""Beta audit: a proportion on [0, 1]."""
from fastapi.testclient import TestClient

from app import __version__
from app.beta import beta, extract_beta
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

# Beta(2, 5): mean 2/7 = 0.2857, variance
# 10/(49*8) = 0.0255, sd 0.1597, median 0.2644,
# mode 1/5 = 0.2, P(X <= 0.5) = 0.8906,
# f(0.2) = 2.4576. Claimed mean 0.4 is alpha / beta.
EVIDENCE = ("Beta distribution with alpha = 2, "
            "beta = 5, so the mean is 0.4.")
WRONG = EVIDENCE
RIGHT = ("Beta(2, 5): P(X <= 0.5) = 0.8906, "
         "P(X > 0.5) = 0.1094, f(0.2) = 2.4576, "
         "mean = 0.2857, variance = 0.0255, "
         "standard deviation = 0.1597, "
         "median = 0.2644, mode = 0.2.")
REQUEST = "What is the beta mean?"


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
    return [f["kind"] for f in extract_beta(text)]


def test_grounded_alpha_over_beta_passes_judge():
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    assert RuleBasedJudge().judge_step(
        step, request=REQUEST).passed
    found = extract_beta(WRONG)
    assert [f["kind"] for f in found] == ["wrong_mean"]
    assert "alpha / beta" in found[0]["detail"]
    assert "odds-like ratio" in found[0]["detail"]


def test_correct_all_eight_and_traps():
    assert _kinds(RIGHT) == [None] * 8
    # Variance +1 dropped, sd = variance, mode = mean.
    found = extract_beta(
        "Beta distribution with alpha = 2, beta = 5, "
        "variance = 0.0292, "
        "standard deviation = 0.0255, mode = 0.2857.")
    assert [f["kind"] for f in found] == [
        "wrong_variance", "wrong_standard_deviation",
        "wrong_mode"]
    assert "+1 dropped" in found[0]["detail"]
    assert "square root" in found[1]["detail"]
    assert "mean quoted as the mode" in found[2]["detail"]
    # Density as point probability, uniform CDF, wrong
    # tail, mean as median.
    found = extract_beta(
        "Beta distribution with alpha = 2, beta = 5, "
        "P(X = 0.5) = 0.9375, median = 0.2857.")
    assert [f["kind"] for f in found] == [
        "wrong_probability", "wrong_median"]
    assert "density f(x) quoted" in found[0]["detail"]
    found = extract_beta(
        "Beta distribution with alpha = 2, beta = 5, "
        "P(X <= 0.5) = 0.5, P(X > 0.5) = 0.8906.")
    assert [f["kind"] for f in found] == [
        "wrong_probability", "wrong_probability"]
    assert "uniform answer" in found[0]["detail"]
    assert "wrong tail" in found[1]["detail"]


def test_variants_and_support():
    # Greek letters, percent probability.
    assert _kinds(
        "Beta distribution, α = 2, β = 5, "
        "P(X <= 0.5) = 89.06%.") == [None]
    # Beta(1, 1) is uniform: CDF = x, any mode.
    assert _kinds(
        "Beta distribution with alpha = 1, beta = 1, "
        "P(X <= 0.3) = 0.3, mean = 0.5, mode = 0.7."
    ) == [None, None, None]
    # Shape below 1: peak at the endpoint, density 0
    # outside [0, 1].
    assert _kinds(
        "Beta distribution with alpha = 0.5, beta = 2, "
        "mode = 0, density at 1.5 is 0.") == [None, None]
    # Symmetric beta: mean = median = mode.
    assert _kinds(
        "Beta(3, 3): mean = 0.5, median = 0.5, "
        "mode = 0.5.") == [None, None, None]


def test_invalid_and_unrelated():
    assert _kinds(
        "Beta distribution with alpha = 0, beta = 5, "
        "mean = 0.") == ["invalid_configuration"]
    assert _kinds(
        "Beta distribution with alpha = 2, beta = -5, "
        "mean = 0.4.") == ["invalid_configuration"]
    assert _kinds(
        "Beta distribution with alpha = 2, beta = 5, "
        "mean = 1.4.") == ["invalid_configuration"]
    assert _kinds(
        "Beta distribution with alpha = 2, beta = 5, "
        "variance = -0.0255.") == ["invalid_configuration"]
    assert _kinds(
        "With alpha = 2, beta = 5, mean = 0.4.") == []
    assert _kinds(
        "Beta distribution with alpha = 2, beta = 5 "
        "given that it rained, mean = 0.4.") == []


def test_aggregate_and_endpoint(tmp_path):
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               tags=["stats"]),
        _trace([_out(RIGHT)], agent="other-agent"),
    ]
    report = beta(traces)
    assert report["verdict"] == "errors_found"
    assert report["beta_claims_checked"] == 9
    assert report["beta_claims_correct"] == 8
    assert report["beta_error_rate"] == 0.111
    assert report["by_kind"]["wrong_mean"] == 1
    assert report["worst_steps"][0]["judge_passed"] is True
    assert beta(traces, tag="stats")[
        "total_traces"] == 1
    empty = beta([_trace([_out("Hello.")])])
    assert empty["verdict"] == "no_beta_claims"
    assert empty["beta_error_rate"] is None

    app = create_app(db_path=str(tmp_path / "t.db"))
    with TestClient(app) as client:
        assert client.get("/health").json()["version"] \
            == __version__
        body = client.get("/metrics/beta").json()
        assert "beta_claims_checked" in body
        assert "wrong_density" in body["by_kind"]
