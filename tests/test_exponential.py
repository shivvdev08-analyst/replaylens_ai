"""Exponential audit: rate is not the mean."""
from fastapi.testclient import TestClient

from app import __version__
from app.exponential import exponential, extract_exponential
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

# lambda = 0.5: mean = 1/lambda = 2, variance = 4,
# sd = 2, median = ln2/0.5 = 1.386, P(X > 2) = e^-1
# = 0.3679, P(X <= 2) = 0.6321. Claimed mean 0.5 is
# lambda itself.
EVIDENCE = ("Exponential distribution with lambda = 0.5, "
            "so the mean is 0.5.")
WRONG = EVIDENCE
RIGHT = ("Exponential lambda = 0.5: P(X > 2) = 0.368, "
         "mean = 2, variance = 4, "
         "standard deviation = 2, median = 1.386.")
REQUEST = "What is the exponential mean wait?"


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
    return [f["kind"] for f in extract_exponential(text)]


def test_grounded_rate_as_mean_passes_judge():
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    result = RuleBasedJudge().judge_step(step,
                                         request=REQUEST)
    assert result.passed
    found = extract_exponential(WRONG)
    assert [f["kind"] for f in found] == ["wrong_mean"]
    assert "1 / lambda" in found[0]["detail"]
    assert "rate" in found[0]["detail"]


def test_correct_all_five_claims():
    assert _kinds(RIGHT) == [None] * 5
    # variance = mean, sd = variance, median = mean:
    # named traps.
    found = extract_exponential(
        "Exponential lambda = 0.5, variance = 2, "
        "standard deviation = 4, median = 2.")
    assert [f["kind"] for f in found] == [
        "wrong_variance", "wrong_standard_deviation",
        "wrong_median"]
    assert "mean squared" in found[0]["detail"]
    assert "square root" in found[1]["detail"]
    assert "right tail" in found[2]["detail"]
    # Wrong tail: e^-1 quoted for the CDF.
    found = extract_exponential(
        "Exponential lambda = 0.5, P(X <= 2) = 0.368.")
    assert [f["kind"] for f in found] == [
        "wrong_probability"]
    assert "wrong tail" in found[0]["detail"]


def test_words_percent_density_and_point_variants():
    # Probability in words, as a percent.
    assert _kinds(
        "Exponential lambda = 0.5, the probability "
        "X is above 2 is about 36.8%.") == [None]
    # Density at x = 2: 0.5 * e^-1 = 0.1839; dropping
    # lambda gives e^-1 = 0.3679.
    assert _kinds(
        "Exponential lambda = 0.5, the density at "
        "x = 2 is 0.1839.") == [None]
    found = extract_exponential(
        "Exponential lambda = 0.5, f(2) = 0.3679.")
    assert [f["kind"] for f in found] == ["wrong_density"]
    assert "survival" in found[0]["detail"]
    # A single point of a continuous variable: P = 0,
    # the density 0.1839 is not a probability.
    found = extract_exponential(
        "Exponential lambda = 0.5, P(X = 2) = 0.1839.")
    assert [f["kind"] for f in found] == [
        "wrong_probability"]
    assert "density" in found[0]["detail"]
    # Rate word and symbol instead of "lambda".
    assert _kinds(
        "Exponential rate = 0.5, mean = 2.") == [None]
    assert _kinds(
        "Exponential λ = 0.5, P(X <= 2) = 0.632.") == [None]


def test_invalid_configurations():
    assert _kinds(
        "Exponential lambda = -0.5, mean = 2."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Exponential lambda = 0.5, P(X > 2) = 1.4."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Exponential lambda = 0.5, variance = -4."
    ) == ["invalid_configuration"]


def test_parsing_variants_and_unrelated():
    # No "exponential" in the sentence: not parsed.
    assert _kinds("lambda = 0.5, mean = 0.5.") == []
    # Memoryless/conditional claims are out of scope.
    assert _kinds(
        "Exponential lambda = 0.5, given that X > 2, "
        "the mean is 0.5.") == []
    assert _kinds("Hello, the answer is 42.") == []


def test_aggregate_and_endpoint(tmp_path):
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               tags=["stats"]),
        _trace([_out(RIGHT)], agent="other-agent"),
    ]
    report = exponential(traces)
    assert report["verdict"] == "errors_found"
    assert report["exponential_claims_checked"] == 6
    assert report["exponential_claims_correct"] == 5
    assert report["exponential_error_rate"] == 0.167
    assert report["by_kind"]["wrong_mean"] == 1
    assert report["worst_steps"][0]["judge_passed"] is True
    assert exponential(traces, tag="stats")[
        "total_traces"] == 1
    empty = exponential([_trace([_out("Hello.")])])
    assert empty["verdict"] == "no_exponential_claims"
    assert empty["exponential_error_rate"] is None

    app = create_app(db_path=str(tmp_path / "t.db"))
    with TestClient(app) as client:
        health = client.get("/health").json()
        assert health["version"] == __version__
        body = client.get("/metrics/exponential").json()
        assert "exponential_claims_checked" in body
        assert "wrong_median" in body["by_kind"]
