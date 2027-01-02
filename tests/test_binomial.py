"""Binomial audit: the choose term is
not optional."""
from fastapi.testclient import TestClient

from app import __version__
from app.binomial import binomial, extract_binomial
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

# n = 10, p = 0.3, k = 3: P(X = 3) = C(10, 3) *
# 0.3^3 * 0.7^7 = 120 * 0.0022236 = 0.2668, mean =
# np = 3, variance = np(1 - p) = 2.1, sd = 1.449.
# Claimed 0.0022 drops the C(10, 3) = 120 choose term.
EVIDENCE = ("Binomial distribution with n = 10 and "
            "p = 0.3, so P(X = 3) = 0.0022.")
WRONG = EVIDENCE
RIGHT = ("Binomial n = 10, p = 0.3: P(X = 3) = "
         "0.267, mean = 3, variance = 2.1, standard "
         "deviation = 1.449.")
REQUEST = "What is the binomial probability?"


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
    return [f["kind"] for f in extract_binomial(text)]


def test_grounded_dropped_choose_passes_judge():
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    result = RuleBasedJudge().judge_step(step,
                                         request=REQUEST)
    assert result.passed
    found = extract_binomial(WRONG)
    assert [f["kind"] for f in found] == [
        "wrong_probability"]
    assert "0.266828" in found[0]["detail"]
    assert "choose term" in found[0]["detail"]


def test_correct_all_four_claims():
    assert _kinds(RIGHT) == [None] * 4
    # p^k alone, variance = np (Poisson), sd = variance:
    # named traps.
    found = extract_binomial(
        "Binomial n = 10, p = 0.3, P(X = 3) = 0.027, "
        "variance = 3, standard deviation = 2.1.")
    assert [f["kind"] for f in found] == [
        "wrong_probability", "wrong_variance",
        "wrong_standard_deviation"]
    assert "p^k alone" in found[0]["detail"]
    assert "Poisson" in found[1]["detail"]
    assert "square root" in found[2]["detail"]


def test_trials_percent_and_exactly_variants():
    # 5 trials, p = 50%: P(X = 5) = 0.5^5 = 0.03125.
    assert _kinds(
        "Binomial with 5 trials and success "
        "probability 50%, the probability of exactly "
        "5 successes is 3.125%.") == [None]
    # Fair coin, n = 4: P(X = 2) = 6/16 = 0.375.
    assert _kinds(
        "Binomial n = 4, p = 0.5, P(X = 2) = 0.375."
    ) == [None]


def test_invalid_configurations():
    assert _kinds(
        "Binomial n = 10, p = 1.3, mean = 13."
    ) == ["invalid_configuration"]
    # More successes than trials.
    assert _kinds(
        "Binomial n = 10, p = 0.3, P(X = 11) = 0.01."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Binomial n = 10, p = 0.3, variance = -2.1."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Binomial n = 0, p = 0.3, mean = 0."
    ) == ["invalid_configuration"]


def test_parsing_variants_and_unrelated():
    # No "binomial" in the sentence: not parsed.
    assert _kinds(
        "n = 10, p = 0.3, P(X = 3) = 0.0022.") == []
    # Cumulative claims are out of scope.
    assert _kinds(
        "Binomial n = 10, p = 0.3, the probability "
        "of at most 3 successes is 0.65.") == []
    assert _kinds("Hello, the answer is 42.") == []


def test_aggregate_and_endpoint(tmp_path):
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               tags=["stats"]),
        _trace([_out(RIGHT)], agent="other-agent"),
    ]
    report = binomial(traces)
    assert report["verdict"] == "errors_found"
    assert report["binomial_claims_checked"] == 5
    assert report["binomial_claims_correct"] == 4
    assert report["binomial_error_rate"] == 0.2
    assert report["by_kind"]["wrong_probability"] == 1
    assert report["worst_steps"][0]["judge_passed"] is True
    assert binomial(traces, tag="stats")[
        "total_traces"] == 1
    empty = binomial([_trace([_out("Hello.")])])
    assert empty["verdict"] == "no_binomial_claims"
    assert empty["binomial_error_rate"] is None

    app = create_app(db_path=str(tmp_path / "t.db"))
    with TestClient(app) as client:
        health = client.get("/health").json()
        assert health["version"] == __version__
        body = client.get("/metrics/binomial").json()
        assert "binomial_claims_checked" in body
        assert "wrong_probability" in body["by_kind"]
