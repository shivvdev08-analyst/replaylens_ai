"""Geometric audit: trials are not failures."""
from fastapi.testclient import TestClient

from app import __version__
from app.geometric import extract_geometric, geometric
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

# Geometric p = 0.25, trials until first success:
# mean 1/p = 4, variance q/p^2 = 12, sd = 3.464,
# median 3, mode 1, P(X = 3) = q^2 p = 0.141,
# P(X > 3) = q^3 = 0.422. Claimed mean 3 is the
# failures-before-success mean q/p.
EVIDENCE = ("Geometric distribution with p = 0.25, "
            "so the mean is 3.")
WRONG = EVIDENCE
RIGHT = ("Geometric with p = 0.25: P(X = 3) = 0.141, "
         "P(X > 3) = 0.422, mean = 4, variance = 12, "
         "standard deviation = 3.464, median = 3, "
         "mode = 1.")
REQUEST = "What is the geometric mean?"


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
    return [f["kind"] for f in extract_geometric(text)]


def test_grounded_failures_mean_passes_judge():
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    result = RuleBasedJudge().judge_step(step,
                                         request=REQUEST)
    assert result.passed
    found = extract_geometric(WRONG)
    assert [f["kind"] for f in found] == ["wrong_mean"]
    assert "1 / p" in found[0]["detail"]
    assert "failures" in found[0]["detail"]


def test_correct_all_seven_claims():
    assert _kinds(RIGHT) == [None] * 7
    # Failures formula for trials, variance with a p
    # dropped, sd = variance, median = mean, mode 0:
    # named traps.
    found = extract_geometric(
        "Geometric with p = 0.25, P(X = 3) = 0.105, "
        "variance = 3, standard deviation = 12, "
        "median = 4, mode = 0.")
    assert [f["kind"] for f in found] == [
        "wrong_probability", "wrong_variance",
        "wrong_standard_deviation", "wrong_median",
        "wrong_mode"]
    assert "failures convention" in found[0]["detail"]
    assert "p dropped" in found[1]["detail"]
    assert "square root" in found[2]["detail"]
    assert "mean quoted as the median" in found[3]["detail"]
    # Wrong tail: CDF quoted for the upper tail.
    found = extract_geometric(
        "Geometric with p = 0.25, P(X > 3) = 0.578.")
    assert [f["kind"] for f in found] == [
        "wrong_probability"]
    assert "wrong tail" in found[0]["detail"]


def test_failures_convention_and_variants():
    # Same numbers, failures convention: mean 3 is
    # right, P(X = 2) = q^2 p, median 2, mode 0.
    assert _kinds(
        "Geometric failures before the first success "
        "with p = 0.25: P(X = 2) = 0.141, mean = 3, "
        "median = 2, mode = 0.") == [None] * 4
    # Trials mean quoted under failures convention.
    found = extract_geometric(
        "Geometric number of failures before the "
        "first success, p = 0.25, mean = 4.")
    assert [f["kind"] for f in found] == ["wrong_mean"]
    assert "trials" in found[0]["detail"]
    # Percent p and percent probability, words form.
    assert _kinds(
        "Geometric with success probability 25%, the "
        "probability the first success is on trial 3 "
        "is about 14.1%.") == [None]
    # CDF and >= forms.
    assert _kinds(
        "Geometric with p = 0.25, P(X <= 3) = 0.578, "
        "P(X >= 3) = 0.5625.") == [None, None]
    # Support: no success in 0 trials.
    assert _kinds(
        "Geometric with p = 0.25, P(X = 0) = 0.") == [None]


def test_invalid_configurations():
    assert _kinds(
        "Geometric with p = 1.25, mean = 1."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Geometric with p = 0.25, P(X = 3) = 1.4."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Geometric with p = 0.25, variance = -12."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Geometric with p = 0.25, P(X = 2.5) = 0.1."
    ) == ["invalid_configuration"]


def test_parsing_variants_and_unrelated():
    # No "geometric" in the sentence: not parsed.
    assert _kinds("With p = 0.25, mean = 3.") == []
    # Memoryless / conditional are out of scope.
    assert _kinds(
        "Geometric with p = 0.25 is memoryless, "
        "mean = 3.") == []
    assert _kinds("Hello, the answer is 42.") == []


def test_aggregate_and_endpoint(tmp_path):
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               tags=["stats"]),
        _trace([_out(RIGHT)], agent="other-agent"),
    ]
    report = geometric(traces)
    assert report["verdict"] == "errors_found"
    assert report["geometric_claims_checked"] == 8
    assert report["geometric_claims_correct"] == 7
    assert report["geometric_error_rate"] == 0.125
    assert report["by_kind"]["wrong_mean"] == 1
    assert report["worst_steps"][0]["judge_passed"] is True
    assert geometric(traces, tag="stats")[
        "total_traces"] == 1
    empty = geometric([_trace([_out("Hello.")])])
    assert empty["verdict"] == "no_geometric_claims"
    assert empty["geometric_error_rate"] is None

    app = create_app(db_path=str(tmp_path / "t.db"))
    with TestClient(app) as client:
        health = client.get("/health").json()
        assert health["version"] == __version__
        body = client.get("/metrics/geometric").json()
        assert "geometric_claims_checked" in body
        assert "wrong_mode" in body["by_kind"]
