"""Poisson audit: the factorial is not
optional."""
from fastapi.testclient import TestClient

from app import __version__
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace
from app.poisson import extract_poisson, poisson

# lambda = 3, k = 2: P(X = 2) = e^-3 * 9/2 = 0.224,
# mean = variance = 3, sd = sqrt(3) = 1.732. Claimed
# 0.448 drops the 2! denominator.
EVIDENCE = ("Poisson distribution with lambda = 3, "
            "so P(X = 2) = 0.448.")
WRONG = EVIDENCE
RIGHT = ("Poisson lambda = 3: P(X = 2) = 0.224, "
         "mean = 3, variance = 3, standard "
         "deviation = 1.732.")
REQUEST = "What is the Poisson probability?"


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
    return [f["kind"] for f in extract_poisson(text)]


def test_grounded_dropped_factorial_passes_judge():
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    result = RuleBasedJudge().judge_step(step,
                                         request=REQUEST)
    assert result.passed
    found = extract_poisson(WRONG)
    assert [f["kind"] for f in found] == [
        "wrong_probability"]
    assert "0.224042" in found[0]["detail"]
    assert "k!" in found[0]["detail"]


def test_correct_all_four_claims():
    assert _kinds(RIGHT) == [None] * 4
    # P(X = 0) quoted for k = 2, variance = lambda^2,
    # sd = lambda: named traps.
    found = extract_poisson(
        "Poisson lambda = 3, P(X = 2) = 0.0498, "
        "variance = 9, standard deviation = 3.")
    assert [f["kind"] for f in found] == [
        "wrong_probability", "wrong_variance",
        "wrong_standard_deviation"]
    assert "P(X = 0)" in found[0]["detail"]
    assert "lambda^2" in found[1]["detail"]
    assert "sqrt(lambda)" in found[2]["detail"]


def test_exactly_events_and_percent():
    # lambda = 2, k = 0: P = e^-2 = 0.1353 = 13.5%.
    assert _kinds(
        "Poisson lambda = 2, the probability of "
        "exactly 0 events is 13.5%.") == [None]
    assert _kinds(
        "Poisson λ = 5, P(X = 5) = 0.175.") == [None]


def test_invalid_configurations():
    assert _kinds(
        "Poisson lambda = -1, mean = -1."
    ) == ["invalid_configuration"]
    # lambda^k / k! with e^-lambda dropped exceeds 1.
    assert _kinds(
        "Poisson lambda = 3, P(X = 2) = 4.5."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Poisson lambda = 3, variance = -3."
    ) == ["invalid_configuration"]


def test_parsing_variants_and_unrelated():
    # No "Poisson" in the sentence: not parsed.
    assert _kinds("lambda = 3, P(X = 2) = 0.448.") == []
    # Cumulative claims are out of scope.
    assert _kinds(
        "Poisson lambda = 3, the probability of at "
        "most 2 events is 0.5.") == []
    assert _kinds("Hello, the answer is 42.") == []


def test_aggregate_and_endpoint(tmp_path):
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               tags=["stats"]),
        _trace([_out(RIGHT)], agent="other-agent"),
    ]
    report = poisson(traces)
    assert report["verdict"] == "errors_found"
    assert report["poisson_claims_checked"] == 5
    assert report["poisson_claims_correct"] == 4
    assert report["poisson_error_rate"] == 0.2
    assert report["by_kind"]["wrong_probability"] == 1
    assert report["worst_steps"][0]["judge_passed"] is True
    assert poisson(traces, tag="stats")[
        "total_traces"] == 1
    empty = poisson([_trace([_out("Hello.")])])
    assert empty["verdict"] == "no_poisson_claims"
    assert empty["poisson_error_rate"] is None

    app = create_app(db_path=str(tmp_path / "t.db"))
    with TestClient(app) as client:
        health = client.get("/health").json()
        assert health["version"] == __version__
        body = client.get("/metrics/poisson").json()
        assert "poisson_claims_checked" in body
        assert "wrong_probability" in body["by_kind"]
