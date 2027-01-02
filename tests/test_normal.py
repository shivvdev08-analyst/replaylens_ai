"""Normal audit: sigma is not the variance."""
from fastapi.testclient import TestClient

from app import __version__
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace
from app.normal import extract_normal, normal

# mu = 100, sigma = 15, x = 130: z = 2, Phi(2) =
# 0.97725, so P(X > 130) = 0.02275 and variance =
# sigma^2 = 225. Claimed 0.977 is the wrong tail.
EVIDENCE = ("Normal distribution with mu = 100 and "
            "sigma = 15, so P(X > 130) = 0.977.")
WRONG = EVIDENCE
RIGHT = ("Normal mu = 100, sigma = 15: for x = 130 "
         "the z-score is 2, P(X <= 130) = 0.977, "
         "variance = 225, standard deviation = 15.")
REQUEST = "What is the normal tail probability?"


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
    return [f["kind"] for f in extract_normal(text)]


def test_grounded_wrong_tail_passes_judge():
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    result = RuleBasedJudge().judge_step(step,
                                         request=REQUEST)
    assert result.passed
    found = extract_normal(WRONG)
    assert [f["kind"] for f in found] == [
        "wrong_probability"]
    assert "0.02275" in found[0]["detail"]
    assert "wrong tail" in found[0]["detail"]


def test_correct_all_four_claims():
    assert _kinds(RIGHT) == [None] * 4
    # variance = sigma, sd = variance, inverted z:
    # named traps. x = 130, mu = 100, sigma = 15:
    # sigma / (x - mu) = 0.5, true z = 2.
    found = extract_normal(
        "Normal mu = 100, sigma = 15, variance = 15, "
        "standard deviation = 225.")
    assert [f["kind"] for f in found] == [
        "wrong_variance", "wrong_standard_deviation"]
    assert "sigma itself" in found[0]["detail"]
    assert "square root" in found[1]["detail"]
    found = extract_normal(
        "Normal mu = 100, sigma = 15, for x = 130 "
        "the z-score is 0.5.")
    assert [f["kind"] for f in found] == ["wrong_z_score"]
    assert "inverted" in found[0]["detail"]


def test_words_percent_density_and_point_variants():
    # Probability in words, as a percent.
    assert _kinds(
        "Normal mu = 100, sigma = 15, the probability "
        "X is above 130 is about 2.3%.") == [None]
    # Density at the mean: 1 / (15 * sqrt(2 pi)) =
    # 0.0266; dropping sqrt(2 pi) gives 1/15 = 0.0667.
    assert _kinds(
        "Normal mu = 100, sigma = 15, the density at "
        "x = 100 is 0.0266.") == [None]
    found = extract_normal(
        "Normal mu = 100, sigma = 15, f(100) = 0.0667.")
    assert [f["kind"] for f in found] == ["wrong_density"]
    assert "sqrt(2 pi)" in found[0]["detail"]
    # A single point of a continuous variable: P = 0,
    # the density 0.0036 is not a probability.
    found = extract_normal(
        "Normal mu = 100, sigma = 15, "
        "P(X = 130) = 0.0036.")
    assert [f["kind"] for f in found] == [
        "wrong_probability"]
    assert "density" in found[0]["detail"]
    # Symbols instead of words.
    assert _kinds(
        "Normal μ = 0, σ = 1, P(X <= 0) = 0.5.") == [None]


def test_invalid_configurations():
    assert _kinds(
        "Normal mu = 100, sigma = -15, variance = 225."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Normal mu = 100, sigma = 15, "
        "P(X > 130) = 1.4.") == ["invalid_configuration"]
    assert _kinds(
        "Normal mu = 100, sigma = 15, variance = -225."
    ) == ["invalid_configuration"]


def test_parsing_variants_and_unrelated():
    # No "normal" in the sentence: not parsed.
    assert _kinds(
        "mu = 100, sigma = 15, P(X > 130) = 0.977.") == []
    # Interval claims are out of scope.
    assert _kinds(
        "Normal mu = 100, sigma = 15, the probability "
        "between 85 and 115 is 0.68.") == []
    assert _kinds("Hello, the answer is 42.") == []


def test_aggregate_and_endpoint(tmp_path):
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               tags=["stats"]),
        _trace([_out(RIGHT)], agent="other-agent"),
    ]
    report = normal(traces)
    assert report["verdict"] == "errors_found"
    assert report["normal_claims_checked"] == 5
    assert report["normal_claims_correct"] == 4
    assert report["normal_error_rate"] == 0.2
    assert report["by_kind"]["wrong_probability"] == 1
    assert report["worst_steps"][0]["judge_passed"] is True
    assert normal(traces, tag="stats")[
        "total_traces"] == 1
    empty = normal([_trace([_out("Hello.")])])
    assert empty["verdict"] == "no_normal_claims"
    assert empty["normal_error_rate"] is None

    app = create_app(db_path=str(tmp_path / "t.db"))
    with TestClient(app) as client:
        health = client.get("/health").json()
        assert health["version"] == __version__
        body = client.get("/metrics/normal").json()
        assert "normal_claims_checked" in body
        assert "wrong_z_score" in body["by_kind"]
