"""Inverse-gamma audit: moments need alpha."""
from fastapi.testclient import TestClient

from app import __version__
from app.inverse_gamma import (
    extract_inverse_gamma, inverse_gamma)
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

# Inverse-gamma alpha = 5, beta = 4:
# mean 1 (not beta/alpha = 0.8), variance
# 0.3333 (not (beta/alpha)^2 = 0.64), sd
# 0.5774 (not beta/alpha), median 0.8564,
# mode 0.6667, skewness 3.4641 (not alpha),
# P(X <= 1) = 0.6288, P(X <= 4) = 0.9963,
# P(X > 1) = 0.3712, density at 1 is 0.7815.
EVIDENCE = ("Inverse-gamma distribution with "
            "alpha = 5 and beta = 4, "
            "so the mean is 0.8.")
WRONG = EVIDENCE
RIGHT = ("Inverse-gamma distribution with "
         "alpha = 5 and beta = 4, "
         "P(X <= 1) = 0.6288, "
         "P(X <= 4) = 0.9963, P(X > 1) = 0.3712, "
         "mean = 1, variance = 0.3333, "
         "standard deviation = 0.5774, "
         "median = 0.8564, mode = 0.6667, "
         "skewness = 3.4641.")
REQUEST = "What is the inverse-gamma mean?"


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
            for f in extract_inverse_gamma(text)]


def test_grounded_beta_over_alpha_mean_passes_judge():
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    assert RuleBasedJudge().judge_step(
        step, request=REQUEST).passed
    found = extract_inverse_gamma(WRONG)
    assert [f["kind"] for f in found] == ["wrong_mean"]
    assert "beta/alpha quoted as the mean" in found[0]["detail"]


def test_correct_all_nine_and_traps():
    assert _kinds(RIGHT) == [None] * 9
    # Greek parameters and the spaced name.
    assert _kinds(
        "Inverse gamma variable with α = 5 "
        "and β = 4, mean = 1, median = 0.8564, "
        "P(X <= 1) = 0.6288."
    ) == [None] * 3
    # Plain gamma CDF, density as point
    # probability, wrong tail.
    found = extract_inverse_gamma(
        "Inverse-gamma distribution with "
        "alpha = 5 and beta = 4, "
        "P(X <= 1) = 0.3712, P(X = 1) = 0.7815, "
        "P(X > 1) = 0.6288.")
    assert [f["kind"] for f in found] == [
        "wrong_probability"] * 3
    details = " ".join(f["detail"] for f in found)
    assert "plain gamma CDF" in details
    assert "density quoted as a point" in details
    assert "wrong tail" in details
    # Mode/median as mean, (beta/alpha)^2 as
    # variance, sd as variance and vice versa,
    # beta/alpha as sd, mean as median/mode,
    # alpha/zero as skewness.
    cases = [
        ("mode = 0.6667, median = 0.8564", None),
        ("mean = 0.6667", "mode quoted as the mean"),
        ("mean = 0.8564", "median quoted as the mean"),
        ("variance = 0.64", "(beta/alpha)^2 quoted"),
        ("variance = 0.5774",
         "standard deviation quoted as the variance"),
        ("standard deviation = 0.3333",
         "variance quoted as the sd"),
        ("standard deviation = 0.8",
         "beta/alpha quoted as the sd"),
        ("median = 1", "mean quoted as the median"),
        ("mode = 1", "mean quoted as the mode"),
        ("skewness = 5", "alpha quoted as the skewness"),
        ("skewness = 0", "zero skewness quoted"),
    ]
    for claim, trap in cases:
        found = extract_inverse_gamma(
            "Inverse-gamma distribution with "
            f"alpha = 5 and beta = 4, {claim}.")
        if trap is None:
            assert [f["kind"] for f in found] == [None] * 2
        else:
            assert len(found) == 1
            assert found[0]["kind"] is not None
            assert trap in found[0]["detail"], claim


def test_invalid_and_not_parsed():
    assert _kinds(
        "Inverse-gamma distribution with "
        "alpha = 0 and beta = 4, mean = 1."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Inverse-gamma distribution with "
        "alpha = 5 and beta = -4, mean = 1."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Inverse-gamma distribution with "
        "alpha = 5 and beta = 4, "
        "P(X <= 1) = 1.5."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Inverse-gamma distribution with "
        "alpha = 5 and beta = 4, "
        "variance = -1."
    ) == ["invalid_configuration"]
    # Existence traps: finite mean needs
    # alpha > 1, variance/sd alpha > 2,
    # skewness alpha > 3 -- but the mode
    # still exists at alpha = 1.
    found = extract_inverse_gamma(
        "Inverse-gamma distribution with "
        "alpha = 1 and beta = 4, mean = 4, "
        "mode = 2.")
    assert [f["kind"] for f in found] == [
        "invalid_configuration", None]
    assert "alpha > 1" in found[0]["detail"]
    assert _kinds(
        "Inverse-gamma distribution with "
        "alpha = 0.5 and beta = 4, mean = 8."
    ) == ["invalid_configuration"]
    found = extract_inverse_gamma(
        "Inverse-gamma distribution with "
        "alpha = 2 and beta = 4, variance = 4.")
    assert [f["kind"] for f in found] == [
        "invalid_configuration"]
    assert "alpha > 2" in found[0]["detail"]
    assert _kinds(
        "Inverse-gamma distribution with "
        "alpha = 2 and beta = 4, "
        "standard deviation = 2."
    ) == ["invalid_configuration"]
    found = extract_inverse_gamma(
        "Inverse-gamma distribution with "
        "alpha = 3 and beta = 4, skewness = 2.")
    assert [f["kind"] for f in found] == [
        "invalid_configuration"]
    assert "alpha > 3" in found[0]["detail"]
    # Bare InverseGamma(...), plain gamma,
    # missing beta and conditional not parsed.
    assert _kinds(
        "InverseGamma(5, 4): mean = 0.8.") == []
    assert _kinds(
        "Gamma distribution with alpha = 5 "
        "and beta = 4, mean = 0.8.") == []
    assert _kinds(
        "Inverse-gamma distribution with "
        "alpha = 5, mean = 0.8.") == []
    assert _kinds(
        "Inverse-gamma distribution with "
        "alpha = 5 and beta = 4 given "
        "that it rained, mean = 0.8.") == []


def test_aggregate_and_endpoint(tmp_path):
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               tags=["stats"]),
        _trace([_out(RIGHT)], agent="other-agent"),
    ]
    report = inverse_gamma(traces)
    assert report["verdict"] == "errors_found"
    assert report["inverse_gamma_claims_checked"] == 10
    assert report["inverse_gamma_claims_correct"] == 9
    assert report["inverse_gamma_error_rate"] == 0.1
    assert report["by_kind"]["wrong_mean"] == 1
    assert report["worst_steps"][0]["judge_passed"] is True
    assert inverse_gamma(traces, tag="stats")[
        "total_traces"] == 1
    empty = inverse_gamma([_trace([_out("Hello.")])])
    assert empty["verdict"] == "no_inverse_gamma_claims"
    assert empty["inverse_gamma_error_rate"] is None

    app = create_app(db_path=str(tmp_path / "t.db"))
    with TestClient(app) as client:
        assert client.get("/health").json()["version"] \
            == __version__
        body = client.get(
            "/metrics/inverse-gamma").json()
        assert "inverse_gamma_claims_checked" in body
        assert "wrong_mean" in body["by_kind"]


def test_percent_and_approx():
    assert _kinds(
        "Inverse-gamma distribution with "
        "alpha = 5 and beta = 4, "
        "P(X <= 1) = 62.88%.") == [None]
    assert _kinds(
        "Inverse-gamma distribution with "
        "alpha = 5 and beta = 4, "
        "mean is about 1.04.") == [None]
