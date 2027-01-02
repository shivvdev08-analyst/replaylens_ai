"""F-distribution audit: mean d2/(d2-2)."""
from fastapi.testclient import TestClient

from app import __version__
from app.f_distribution import (
    extract_f_distribution, f_distribution)
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

# F(d1=5, d2=10): mean = 10/8 = 1.25,
# variance = 1.3542, sd = 1.1637, median = 0.9319,
# mode = 0.5, P(X <= 1) = 0.5349, P(X > 1) = 0.4651,
# f(1) = 0.4955. Mean > median > mode (right skew).
EVIDENCE = ("F distribution with d1 = 5, d2 = 10, "
            "so the mean is 1.0.")
WRONG = EVIDENCE
RIGHT = ("F distribution with d1 = 5, d2 = 10, "
         "P(X <= 0) = 0, P(X <= 1) = 0.5349, "
         "P(X > 1) = 0.4651, "
         "f(1) = 0.4955, mean = 1.25, "
         "variance = 1.3542, "
         "standard deviation = 1.1637, "
         "median = 0.9319, mode = 0.5.")
REQUEST = "What is the F-distribution mean?"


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
    return [f["kind"]
            for f in extract_f_distribution(text)]


def test_grounded_mean_one_passes_judge():
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    assert RuleBasedJudge().judge_step(
        step, request=REQUEST).passed
    found = extract_f_distribution(WRONG)
    assert [f["kind"] for f in found] == ["wrong_mean"]
    assert "d2/(d2-2)" in found[0]["detail"]
    assert "limit as d2 grows" in found[0]["detail"]


def test_correct_all_nine_and_traps():
    assert _kinds(RIGHT) == [None] * 9
    # Median/mode/P(X<=1) all claimed as 1/1/0.5.
    found = extract_f_distribution(
        "F distribution with d1 = 5, d2 = 10, "
        "P(X <= 1) = 0.50, median = 1.0, mode = 1.0.")
    assert [f["kind"] for f in found] == [
        "wrong_probability", "wrong_median",
        "wrong_mode"]
    assert "only when d1 = d2" in found[0]["detail"]
    assert "only when d1 = d2" in found[1]["detail"]
    # Swapped d1/d2 mean, density as point probability,
    # mass below zero.
    found = extract_f_distribution(
        "F distribution with d1 = 5, d2 = 10, "
        "mean = 1.6667, P(X = 1) = 0.4955, "
        "P(X <= -1) = 0.1.")
    assert [f["kind"] for f in found] == [
        "wrong_probability", "wrong_probability",
        "wrong_mean"]
    assert "density f(x) quoted" in found[0]["detail"]
    assert "swapped" in found[2]["detail"]
    # d1 = d2: median really is 1, mean still > 1.
    assert _kinds(
        "F distribution with d1 = 10, d2 = 10, "
        "median = 1, P(X <= 1) = 0.5, mean = 1.25."
    ) == [None] * 3


def test_existence_by_d2():
    # d2 <= 2: mean infinite, variance undefined,
    # median/mode still exist.
    assert _kinds(
        "F distribution with d1 = 5, d2 = 2, "
        "mean is infinite, variance is undefined, "
        "mode = 0.3."
    ) == [None] * 3
    assert _kinds(
        "F distribution with d1 = 5, d2 = 2, "
        "mean = 1, variance = 1."
    ) == ["wrong_mean", "wrong_variance"]
    # 2 < d2 <= 4: mean finite, variance infinite.
    assert _kinds(
        "F distribution with d1 = 5, d2 = 3, "
        "mean = 3, variance is infinite."
    ) == [None, None]
    assert _kinds(
        "F distribution with d1 = 5, d2 = 3, "
        "variance is undefined."
    ) == ["wrong_variance"]
    # d2 > 4: finite, so infinite is wrong.
    assert _kinds(
        "F distribution with d1 = 5, d2 = 10, "
        "variance is infinite."
    ) == ["wrong_variance"]
    # d1 <= 2: mode is 0.
    assert _kinds(
        "F distribution with d1 = 2, d2 = 10, "
        "mode = 0, mean = 1.25."
    ) == [None, None]


def test_variants_and_invalid():
    assert _kinds(
        "F-distributed with numerator degrees of "
        "freedom = 5 and denominator degrees of "
        "freedom = 10, mean = 1.25, "
        "P(X <= 1) = 53.49%."
    ) == [None, None]
    assert _kinds(
        "F distribution F(5, 10), median = 0.9319."
    ) == [None]
    assert _kinds(
        "F distribution with df1 = 5, df2 = 10, "
        "mode = 0.5.") == [None]
    assert _kinds(
        "F distribution with d1 = 0, d2 = 10, "
        "mean = 1."
    ) == ["invalid_configuration"]
    assert _kinds(
        "F distribution with d1 = 5, d2 = 10, "
        "variance = -1.3542."
    ) == ["invalid_configuration"]
    assert _kinds(
        "F distribution with d1 = 5, d2 = 10, "
        "median = -0.9319."
    ) == ["invalid_configuration"]
    # Bare pair not parsed, one df only, conditional,
    # noncentral.
    assert _kinds("F(5, 10): mean = 1.") == []
    assert _kinds(
        "F distribution with d1 = 5, mean = 1.") == []
    assert _kinds(
        "F distribution with d1 = 5, d2 = 10 "
        "given that it rained, mean = 1.") == []
    assert _kinds(
        "Noncentral F distribution with d1 = 5, "
        "d2 = 10, mean = 1.") == []


def test_aggregate_and_endpoint(tmp_path):
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               tags=["stats"]),
        _trace([_out(RIGHT)], agent="other-agent"),
    ]
    report = f_distribution(traces)
    assert report["verdict"] == "errors_found"
    assert report["f_distribution_claims_checked"] == 10
    assert report["f_distribution_claims_correct"] == 9
    assert report["f_distribution_error_rate"] == 0.1
    assert report["by_kind"]["wrong_mean"] == 1
    assert report["worst_steps"][0]["judge_passed"] is True
    assert f_distribution(traces, tag="stats")[
        "total_traces"] == 1
    empty = f_distribution([_trace([_out("Hello.")])])
    assert empty["verdict"] == "no_f_distribution_claims"
    assert empty["f_distribution_error_rate"] is None

    app = create_app(db_path=str(tmp_path / "t.db"))
    with TestClient(app) as client:
        assert client.get("/health").json()["version"] \
            == __version__
        body = client.get(
            "/metrics/f-distribution").json()
        assert "f_distribution_claims_checked" in body
        assert "wrong_mean" in body["by_kind"]


def test_approx():
    # "About" widens tolerance to 5%.
    assert _kinds(
        "F distribution with d1 = 5, d2 = 10, "
        "mean is about 1.3.") == [None]
