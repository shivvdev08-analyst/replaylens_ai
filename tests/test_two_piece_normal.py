"""Two-piece normal audit: mu is the mode."""
from fastapi.testclient import TestClient

from app import __version__
from app.two_piece_normal import (
    two_piece_normal, extract_two_piece_normal)
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

# Two-piece normal mu = 1, sigma_left = 1,
# sigma_right = 3: mean 2.5958 (not mu = 1),
# variance 4.4535 (not averaged-scale 4, not
# sigma_right^2 = 9), sd 2.1103, median
# 2.2922 (not mu), mode 1, P(X <= 1) = 0.25
# (mass splits 1:3, not 0.5), P(X <= 4) =
# 0.7620, P(X > 4) = 0.2380.
EVIDENCE = ("Two-piece normal distribution with mu = 1, "
            "sigma_left = 1 and sigma_right = 3, "
            "so the mean is 1.")
WRONG = EVIDENCE
RIGHT = ("Two-piece normal distribution with mu = 1, "
         "sigma_left = 1 and sigma_right = 3, "
         "P(X <= 1) = 0.25, "
         "P(X <= 4) = 0.7620, P(X > 4) = 0.2380, "
         "mean = 2.5958, variance = 4.4535, "
         "standard deviation = 2.1103, "
         "median = 2.2922, mode = 1.")
REQUEST = "What is the two-piece normal mean?"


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
            for f in extract_two_piece_normal(text)]


def test_grounded_join_mean_passes_judge():
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    assert RuleBasedJudge().judge_step(
        step, request=REQUEST).passed
    found = extract_two_piece_normal(WRONG)
    assert [f["kind"] for f in found] == ["wrong_mean"]
    assert "mu quoted as the mean" in found[0]["detail"]


def test_correct_all_eight_and_traps():
    assert _kinds(RIGHT) == [None] * 8
    # "Split normal", sigma_1/sigma_2 and a
    # wider left piece state it too; the mean
    # and median fall below mu.
    assert _kinds(
        "Split normal variable with mu = 1, "
        "sigma_1 = 3 and sigma_2 = 1, "
        "mean = -0.5958, median = -0.2922, "
        "P(X <= 1) = 0.75."
    ) == [None, None, None]
    # Equal scales reduce to a plain normal:
    # mean = median = mode = mu, P(X <= mu)
    # really is 0.5.
    assert _kinds(
        "Two-piece normal distribution with mu = 1, "
        "sigma_left = 2 and sigma_right = 2, "
        "mean = 1, median = 1, mode = 1, "
        "variance = 4, P(X <= 1) = 0.5."
    ) == [None] * 5
    # Midpoint 0.5, density as point
    # probability, mu as median, mean as mode.
    found = extract_two_piece_normal(
        "Two-piece normal distribution with mu = 1, "
        "sigma_left = 1 and sigma_right = 3, "
        "P(X <= 1) = 0.5, P(X = 1) = 0.1995, "
        "median = 1, mode = 2.5958.")
    assert [f["kind"] for f in found] == [
        "wrong_probability", "wrong_probability",
        "wrong_median", "wrong_mode"]
    details = " ".join(f["detail"] for f in found)
    assert "mu were the midpoint" in details
    assert "density quoted as a point" in details
    assert "mu quoted as the median" in details
    assert "mean quoted as the mode" in details
    # Averaged-scale variance, sigma_right^2,
    # averaged sd.
    found = extract_two_piece_normal(
        "Two-piece normal distribution with mu = 1, "
        "sigma_left = 1 and sigma_right = 3, "
        "variance = 4, standard deviation = 2.")
    assert [f["kind"] for f in found] == [
        "wrong_variance", "wrong_standard_deviation"]
    details = " ".join(f["detail"] for f in found)
    assert "averaged scale squared" in details
    assert "averaged scale quoted as the sd" in details
    found = extract_two_piece_normal(
        "Two-piece normal distribution with mu = 1, "
        "sigma_left = 1 and sigma_right = 3, "
        "variance = 9.")
    assert [f["kind"] for f in found] == ["wrong_variance"]
    assert "sigma_right^2 quoted" in found[0]["detail"]


def test_invalid_and_not_parsed():
    assert _kinds(
        "Two-piece normal distribution with mu = 1, "
        "sigma_left = 0 and sigma_right = 3, mean = 1."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Two-piece normal distribution with mu = 1, "
        "sigma_left = 1 and sigma_right = -3, mean = 1."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Two-piece normal distribution with mu = 1, "
        "sigma_left = 1 and sigma_right = 3, "
        "P(X <= 4) = 1.5."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Two-piece normal distribution with mu = 1, "
        "sigma_left = 1 and sigma_right = 3, "
        "variance = -1."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Two-piece normal distribution with mu = 1, "
        "sigma_left = 1 and sigma_right = 3, "
        "standard deviation = -1."
    ) == ["invalid_configuration"]
    # Bare TwoPieceNormal(...), plain normal,
    # skew-normal, missing sigma_right and
    # conditional sentences not parsed.
    assert _kinds(
        "TwoPieceNormal(1, 1, 3): mean = 1.") == []
    assert _kinds(
        "Normal distribution with mu = 1, "
        "sigma_left = 1 and sigma_right = 3, "
        "mean = 1.") == []
    assert _kinds(
        "Skew-normal distribution with mu = 1, "
        "sigma_left = 1 and sigma_right = 3, "
        "mean = 1.") == []
    assert _kinds(
        "Two-piece normal distribution with mu = 1 "
        "and sigma_left = 1, mean = 1.") == []
    assert _kinds(
        "Two-piece normal distribution with mu = 1, "
        "sigma_left = 1 and sigma_right = 3 given "
        "that it rained, mean = 1.") == []


def test_aggregate_and_endpoint(tmp_path):
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               tags=["stats"]),
        _trace([_out(RIGHT)], agent="other-agent"),
    ]
    report = two_piece_normal(traces)
    assert report["verdict"] == "errors_found"
    assert report["two_piece_normal_claims_checked"] == 9
    assert report["two_piece_normal_claims_correct"] == 8
    assert report["two_piece_normal_error_rate"] == 0.111
    assert report["by_kind"]["wrong_mean"] == 1
    assert report["worst_steps"][0]["judge_passed"] is True
    assert two_piece_normal(traces, tag="stats")[
        "total_traces"] == 1
    empty = two_piece_normal([_trace([_out("Hello.")])])
    assert empty["verdict"] == "no_two_piece_normal_claims"
    assert empty["two_piece_normal_error_rate"] is None

    app = create_app(db_path=str(tmp_path / "t.db"))
    with TestClient(app) as client:
        assert client.get("/health").json()["version"] \
            == __version__
        body = client.get(
            "/metrics/two-piece-normal").json()
        assert "two_piece_normal_claims_checked" in body
        assert "wrong_mean" in body["by_kind"]


def test_percent_and_approx():
    assert _kinds(
        "Two-piece normal distribution with mu = 1, "
        "sigma_left = 1 and sigma_right = 3, "
        "P(X <= 4) = 76.20%.") == [None]
    assert _kinds(
        "Two-piece normal distribution with mu = 1, "
        "sigma_left = 1 and sigma_right = 3, "
        "mean is about 2.6.") == [None]
