"""Folded normal audit: X = |N(mu, sigma^2)|."""
from fastapi.testclient import TestClient

from app import __version__
from app.folded_normal import extract_folded_normal, folded_normal
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

# Folded normal mu = 1, sigma = 2: mean 1.7912
# (not unfolded mu = 1), variance 1.7917 (not
# sigma^2 = 4, not E[X^2] = 5), sd 1.3385,
# median 1.5245 (not mu), mode 0 (|mu| <= sigma),
# P(X <= 2) = 0.6247 (not Phi(0.5) = 0.6915),
# P(X > 2) = 0.3753, density at 0 is 0.3521
# but P(X = 0) = 0.
EVIDENCE = ("Folded normal distribution with mu = 1 "
            "and sigma = 2, so the mean is 1.")
WRONG = EVIDENCE
RIGHT = ("Folded normal distribution with mu = 1 "
         "and sigma = 2, "
         "P(X <= 2) = 0.6247, "
         "P(X > 2) = 0.3753, P(X = 0) = 0, "
         "mean = 1.7912, variance = 1.7917, "
         "standard deviation = 1.3385, "
         "median = 1.5245, mode = 0.")
REQUEST = "What is the folded normal mean?"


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
    return [f["kind"] for f in extract_folded_normal(text)]


def test_grounded_unfolded_mean_passes_judge():
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    assert RuleBasedJudge().judge_step(
        step, request=REQUEST).passed
    found = extract_folded_normal(WRONG)
    assert [f["kind"] for f in found] == ["wrong_mean"]
    assert "unfolded normal mean" in found[0]["detail"]


def test_correct_all_eight_and_traps():
    assert _kinds(RIGHT) == [None] * 8
    # Greek letters state mu/sigma too; when
    # |mu| > sigma the mode is interior, below mu.
    assert _kinds(
        "Folded normal variable with μ = 3 "
        "and σ = 2, mode = 2.9265.") == [None]
    assert _kinds(
        "Folded normal distribution with mu = 3 "
        "and sigma = 2, mode = 3.") == ["wrong_mode"]
    # Density as point probability, CDF missing
    # its second term, wrong tail.
    found = extract_folded_normal(
        "Folded normal distribution with mu = 1 "
        "and sigma = 2, "
        "P(X = 0) = 0.3521, "
        "P(X <= 2) = 0.6915, P(X > 2) = 0.6247.")
    assert [f["kind"] for f in found] == [
        "wrong_probability"] * 3
    details = " ".join(f["detail"] for f in found)
    assert "density quoted" in details
    assert "drops the second CDF term" in details
    assert "wrong tail" in details
    # mu as mean/median/mode, sigma^2 as
    # variance, sigma as sd, E[X^2] as variance.
    found = extract_folded_normal(
        "Folded normal distribution with mu = 1 "
        "and sigma = 2, "
        "mean = 1, variance = 4, "
        "standard deviation = 2, "
        "median = 1, mode = 1.")
    assert [f["kind"] for f in found] == [
        "wrong_mean", "wrong_variance",
        "wrong_standard_deviation",
        "wrong_median", "wrong_mode"]
    details = " ".join(f["detail"] for f in found)
    assert "unfolded normal variance" in details
    assert "mode is 0" in details
    found = extract_folded_normal(
        "Folded normal distribution with mu = 1 "
        "and sigma = 2, variance = 5.")
    assert [f["kind"] for f in found] == ["wrong_variance"]
    assert "E[X^2]" in found[0]["detail"]


def test_invalid_and_not_parsed():
    assert _kinds(
        "Folded normal distribution with mu = 1 "
        "and sigma = 0, median = 1."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Folded normal distribution with mu = 1 "
        "and sigma = -2, median = 1."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Folded normal distribution with mu = 1 "
        "and sigma = 2, P(X <= 2) = 1.5."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Folded normal distribution with mu = 1 "
        "and sigma = 2, variance = -1."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Folded normal distribution with mu = 1 "
        "and sigma = 2, median = -1."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Folded normal distribution with mu = 1 "
        "and sigma = 2, mode = -1."
    ) == ["invalid_configuration"]
    # Bare FoldedNormal(...), missing mu or
    # sigma, a plain normal and conditional
    # sentences not parsed.
    assert _kinds("FoldedNormal(1, 2): mean = 1.") == []
    assert _kinds(
        "Folded normal distribution with sigma = 2, "
        "mean = 1.") == []
    assert _kinds(
        "Folded normal distribution with mu = 1, "
        "mean = 1.") == []
    assert _kinds(
        "Normal distribution with mu = 1 "
        "and sigma = 2, mean = 1.") == []
    assert _kinds(
        "Folded normal distribution with mu = 1 "
        "and sigma = 2 given that it rained, "
        "mean = 1.") == []


def test_aggregate_and_endpoint(tmp_path):
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               tags=["stats"]),
        _trace([_out(RIGHT)], agent="other-agent"),
    ]
    report = folded_normal(traces)
    assert report["verdict"] == "errors_found"
    assert report["folded_normal_claims_checked"] == 9
    assert report["folded_normal_claims_correct"] == 8
    assert report["folded_normal_error_rate"] == 0.111
    assert report["by_kind"]["wrong_mean"] == 1
    assert report["worst_steps"][0]["judge_passed"] is True
    assert folded_normal(traces, tag="stats")[
        "total_traces"] == 1
    empty = folded_normal([_trace([_out("Hello.")])])
    assert empty["verdict"] == "no_folded_normal_claims"
    assert empty["folded_normal_error_rate"] is None

    app = create_app(db_path=str(tmp_path / "t.db"))
    with TestClient(app) as client:
        assert client.get("/health").json()["version"] \
            == __version__
        body = client.get("/metrics/folded-normal").json()
        assert "folded_normal_claims_checked" in body
        assert "wrong_mean" in body["by_kind"]


def test_percent_and_approx():
    assert _kinds(
        "Folded normal distribution with mu = 1 "
        "and sigma = 2, P(X <= 2) = 62.47%.") == [None]
    assert _kinds(
        "Folded normal distribution with mu = 1 "
        "and sigma = 2, "
        "median is about 1.55.") == [None]
