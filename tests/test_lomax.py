"""Lomax audit: Pareto shifted to zero."""
from fastapi.testclient import TestClient

from app import __version__
from app.lomax import extract_lomax, lomax
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

# Lomax shape alpha, scale lambda (density
# (alpha/lambda)*(1+x/lambda)^-(alpha+1), CDF
# 1-(lambda/(lambda+x))^alpha, x >= 0; moments
# verified by numerical integration).
# alpha = 4, lambda = 2: mean 0.6667 (not plain
# Pareto 2.6667), variance 0.8889, sd 0.9428,
# median 0.3784 (not 2.3784), mode 0 (not 2),
# skewness 7.0711, P(X <= 2) = 0.9375,
# P(X > 2) = 0.0625, density at 2 is 0.0625.
# alpha = 2, lambda = 1: mean 1, median 0.4142,
# P(X <= 1) = 0.75, variance does not exist.
EVIDENCE = ("Lomax distribution with shape "
            "alpha = 4 and scale lambda = 2, "
            "so the mean is 2.6667.")
WRONG = EVIDENCE
RIGHT = ("Lomax distribution with shape "
         "alpha = 4 and scale lambda = 2, "
         "P(X <= 2) = 0.9375, "
         "P(X > 2) = 0.0625, "
         "mean = 0.6667, variance = 0.8889, "
         "standard deviation = 0.9428, "
         "median = 0.3784, mode = 0, "
         "skewness = 7.0711.")
REQUEST = "What is the Lomax mean?"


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
    return [f["kind"] for f in extract_lomax(text)]


def test_grounded_pareto_mean_passes_judge():
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    assert RuleBasedJudge().judge_step(
        step, request=REQUEST).passed
    found = extract_lomax(WRONG)
    assert [f["kind"] for f in found] == ["wrong_mean"]
    assert "plain Pareto mean" in found[0]["detail"]


def test_correct_all_eight_and_traps():
    assert _kinds(RIGHT) == [None] * 8
    assert _kinds(
        "Lomax variable with shape parameter "
        "alpha = 2 and scale parameter "
        "lambda = 1, mean = 1, median = 0.4142, "
        "mode = 0, P(X <= 1) = 0.75."
    ) == [None] * 4
    found = extract_lomax(
        "Lomax distribution with shape alpha = 4 "
        "and scale lambda = 2, "
        "P(X <= 2) = 0, P(X > 2) = 1, "
        "P(X = 2) = 0.0625, P(X <= 2) = 0.0625.")
    assert [f["kind"] for f in found] == [
        "wrong_probability"] * 4
    details = " ".join(f["detail"] for f in found)
    assert "plain Pareto CDF" in details
    assert "plain Pareto survival" in details
    assert "density quoted as a point" in details
    assert "wrong tail" in details
    cases = [
        ("mean = 2.6667", "plain Pareto mean"),
        ("mean = 0.5", "lambda/alpha quoted"),
        ("mean = 2", "scale lambda quoted as the mean"),
        ("mean = 0.3784", "median quoted as the mean"),
        ("median = 2.3784", "plain Pareto median"),
        ("median = 0.6667", "mean quoted as the median"),
        ("mode = 2", "plain Pareto mode"),
        ("mode = 0.3784", "median quoted as the mode"),
        ("variance = 0.9428",
         "standard deviation quoted as the variance"),
        ("standard deviation = 0.8889",
         "variance quoted as the sd"),
        ("skewness = 2", "exponential skewness"),
        ("skewness = 0", "zero skewness quoted"),
    ]
    for claim, needle in cases:
        found = extract_lomax(
            "Lomax distribution with shape "
            "alpha = 4 and scale lambda = 2, "
            + claim + ".")
        assert len(found) == 1, claim
        assert found[0]["kind"] is not None, claim
        assert needle in found[0]["detail"], claim


def test_moment_existence_and_invalid():
    # alpha = 1: no mean; alpha = 2: no variance;
    # alpha = 3: no skewness.
    assert _kinds(
        "Lomax distribution with shape alpha = 1 "
        "and scale lambda = 1, mean = 1."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Lomax distribution with shape alpha = 2 "
        "and scale lambda = 1, variance = 1."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Lomax distribution with shape alpha = 3 "
        "and scale lambda = 2, skewness = 3."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Lomax distribution with shape alpha = 0 "
        "and scale lambda = 1, mean = 1."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Lomax distribution with shape alpha = 4 "
        "and scale lambda = 2, P(X <= 2) = 1.5."
    ) == ["invalid_configuration"]


def test_not_parsed():
    assert _kinds("Lomax(4, 2), mean = 2.6667.") == []
    assert _kinds(
        "Lomax distribution with shape alpha = 4, "
        "mean = 2.6667.") == []
    assert _kinds(
        "Lomax distribution with alpha = 4 and "
        "lambda = 2, mean = 2.6667.") == []
    assert _kinds(
        "Pareto distribution with shape alpha = 4 "
        "and scale lambda = 2, mean = 2.6667.") == []
    assert _kinds(
        "Lomax distribution with shape alpha = 4 "
        "and scale lambda = 2 given that it "
        "rained, mean = 2.6667.") == []


def test_aggregate_and_endpoint(tmp_path):
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               tags=["stats"]),
        _trace([_out(RIGHT)], agent="other-agent"),
    ]
    report = lomax(traces)
    assert report["verdict"] == "errors_found"
    assert report["lomax_claims_checked"] == 9
    assert report["lomax_claims_correct"] == 8
    assert report["lomax_error_rate"] == 0.111
    assert report["by_kind"]["wrong_mean"] == 1
    assert report["worst_steps"][0]["judge_passed"] is True
    assert lomax(traces, tag="stats")["total_traces"] == 1
    empty = lomax([_trace([_out("Hello.")])])
    assert empty["verdict"] == "no_lomax_claims"
    assert empty["lomax_error_rate"] is None

    app = create_app(db_path=str(tmp_path / "t.db"))
    with TestClient(app) as client:
        assert client.get("/health").json()["version"] \
            == __version__
        body = client.get("/metrics/lomax").json()
        assert "lomax_claims_checked" in body
        assert "wrong_mean" in body["by_kind"]


def test_percent_and_approx():
    assert _kinds(
        "Lomax distribution with shape alpha = 4 "
        "and scale lambda = 2, P(X <= 2) = 93.75%."
    ) == [None]
    assert _kinds(
        "Lomax distribution with shape alpha = 4 "
        "and scale lambda = 2, mean is about 0.67."
    ) == [None]
