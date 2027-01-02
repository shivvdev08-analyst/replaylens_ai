"""Half-t audit: folded Student's t."""
from fastapi.testclient import TestClient

from app import __version__
from app.half_cauchy import extract_half_cauchy
from app.half_normal import extract_half_normal
from app.half_t import extract_half_t, half_t
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace
from app.student_t import extract_student_t

# Half-t degrees of freedom nu, scale sigma
# (density 2*t_pdf(x/sigma; nu)/sigma, CDF
# 2*T_nu(x/sigma) - 1, x >= 0; moments only
# for order k < nu; verified by numerical
# integration). nu = 3, sigma = 1: mean
# 1.1027 (not plain t 0, not half-normal
# 0.7979), variance 1.7841 (E[X^2] = 3),
# sd 1.3357, median 0.7649 (not 0, not
# half-normal 0.6745), mode 0,
# P(X <= 1) = 0.6090 (not plain t CDF
# 0.8045, not half-normal CDF 0.6827),
# P(X > 1) = 0.3910, density at 1 is
# 0.4135. nu = 5, sigma = 1: mean 0.9490,
# variance 0.7660, sd 0.8752, median
# 0.7267, skewness 2.5496, P(X <= 1) =
# 0.6368. nu = 1 is half-Cauchy (median
# sigma, no mean); nu = 2 mean sqrt(2),
# no variance; nu = 3 no skewness.
PREFIX = ("Half-t distribution with degrees of "
          "freedom nu = 3 and scale sigma = 1, ")
EVIDENCE = PREFIX + "so the mean is 0.7979."
WRONG = EVIDENCE
RIGHT = (PREFIX
         + "P(X <= 1) = 0.6090, "
         "P(X > 1) = 0.3910, "
         "mean = 1.1027, variance = 1.7841, "
         "standard deviation = 1.3357, "
         "median = 0.7649, mode = 0.")
REQUEST = "What is the half-t mean?"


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
    return [f["kind"] for f in extract_half_t(text)]


def test_grounded_half_normal_mean_passes_judge():
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    assert RuleBasedJudge().judge_step(
        step, request=REQUEST).passed
    found = extract_half_t(WRONG)
    assert [f["kind"] for f in found] == ["wrong_mean"]
    assert "half-normal mean" in found[0]["detail"]
    # Neighbouring audits must not claim
    # half-t sentences, including the half
    # Student's t wording.
    assert extract_half_normal(WRONG) == []
    assert extract_half_cauchy(WRONG) == []
    assert extract_student_t(
        "Half Student's t distribution with "
        "degrees of freedom nu = 3 and scale "
        "sigma = 1, mean = 1.1027, "
        "median = 0.7649.") == []
    assert extract_student_t(
        "Half-Student's t distribution with "
        "degrees of freedom nu = 3, "
        "mean = 1.1027.") == []


def test_correct_claims_and_traps():
    assert _kinds(RIGHT) == [None] * 7
    assert _kinds(
        "Half Student's t distribution with "
        "df = 5 and scale sigma = 1, "
        "mean = 0.9490, variance = 0.7660, "
        "standard deviation = 0.8752, "
        "median = 0.7267, skewness = 2.5496, "
        "P(X <= 1) = 0.6368."
    ) == [None] * 6
    assert _kinds(
        "Half-t variable with degrees of "
        "freedom nu = 1 and scale sigma = 2, "
        "median = 2, mode = 0, "
        "mean is undefined."
    ) == [None] * 3
    assert _kinds(
        "Half-t distribution with degrees of "
        "freedom nu = 2 and scale sigma = 1, "
        "mean = 1.4142."
    ) == [None]
    found = extract_half_t(
        PREFIX
        + "P(X <= 1) = 0.8045, P(X > 1) = 0.1955, "
        "P(X = 1) = 0.4135, P(X <= 1) = 0.6827, "
        "P(X <= 1) = 0.3910.")
    assert [f["kind"] for f in found] == [
        "wrong_probability"] * 5
    details = " ".join(f["detail"] for f in found)
    assert "plain Student's t CDF" in details
    assert "plain Student's t survival" in details
    assert "density quoted as a point" in details
    assert "half-normal CDF" in details
    assert "wrong tail" in details
    cases = [
        ("mean = 0", "0 quoted as the mean"),
        ("mean = 0.7649", "median quoted as the mean"),
        ("variance = 3", "E[X^2] quoted as the variance"),
        ("variance = 0.3634", "half-normal variance"),
        ("standard deviation = 0.6028",
         "half-normal standard deviation"),
        ("standard deviation = 1.732",
         "sqrt(E[X^2]) quoted"),
        ("median = 0", "0 quoted as the median"),
        ("median = 0.6745", "half-normal median"),
        ("median = 1.1027", "mean quoted as the median"),
        ("median = 1", "scale sigma quoted as the median"),
        ("mode = 0.7649", "median quoted as the mode"),
        ("mode = 1", "scale sigma quoted as the mode"),
    ]
    for claim, needle in cases:
        found = extract_half_t(PREFIX + claim + ".")
        assert len(found) == 1, claim
        assert found[0]["kind"] is not None, claim
        assert needle in found[0]["detail"], claim
    for claim, needle in [
            ("skewness = 0", "plain Student's t skewness"),
            ("skewness = 0.9953",
             "half-normal skewness")]:
        found = extract_half_t(
            "Half-t distribution with degrees of "
            "freedom nu = 5 and scale sigma = 1, "
            + claim + ".")
        assert len(found) == 1, claim
        assert found[0]["kind"] == "wrong_skewness", claim
        assert needle in found[0]["detail"], claim


def test_moment_existence_and_invalid():
    # Finite claims where the moment does
    # not exist: mean needs nu > 1,
    # variance/sd nu > 2, skewness nu > 3.
    for text in (
            "Half-t distribution with degrees of "
            "freedom nu = 1 and scale sigma = 1, "
            "mean = 1.",
            "Half-t distribution with degrees of "
            "freedom nu = 2 and scale sigma = 1, "
            "variance = 2.",
            "Half-t distribution with degrees of "
            "freedom nu = 2 and scale sigma = 1, "
            "standard deviation = 1.4142.",
            PREFIX + "skewness = 0.9953."):
        assert _kinds(text) == [
            "invalid_configuration"], text
    # Saying so is correct; claiming a
    # finite moment is infinite is wrong.
    assert _kinds(PREFIX + "skewness does not exist.") \
        == [None]
    assert _kinds(
        "Half-t distribution with degrees of "
        "freedom nu = 5 and scale sigma = 1, "
        "skewness is infinite.") == ["wrong_skewness"]
    assert _kinds(PREFIX + "mean is undefined.") \
        == ["wrong_mean"]
    assert _kinds(
        "Half-t distribution with degrees of "
        "freedom nu = 0 and scale sigma = 1, "
        "mean = 1.") == ["invalid_configuration"]
    assert _kinds(
        "Half-t distribution with degrees of "
        "freedom nu = 3 and scale sigma = 0, "
        "mean = 1.") == ["invalid_configuration"]
    assert _kinds(PREFIX + "P(X <= 1) = 1.5.") \
        == ["invalid_configuration"]


def test_not_parsed():
    assert _kinds("HalfT(3, 1), mean = 0.7979.") == []
    assert _kinds(
        "Half-t distribution with scale "
        "sigma = 1, mean = 0.7979.") == []
    assert _kinds(
        "Half-t distribution with degrees of "
        "freedom nu = 3, mean = 0.7979.") == []
    assert _kinds(
        "Student's t distribution with degrees "
        "of freedom nu = 3, mean = 1.1027.") == []
    assert _kinds(
        "Half-normal distribution with sigma = 1, "
        "mean = 1.1027.") == []
    assert _kinds(
        "Half-Cauchy distribution with gamma = 1, "
        "median = 0.7649.") == []
    assert _kinds(
        PREFIX + "mean = 0.7979 given that it "
        "rained.") == []


def test_aggregate_and_endpoint(tmp_path):
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               tags=["stats"]),
        _trace([_out(RIGHT)], agent="other-agent"),
    ]
    report = half_t(traces)
    assert report["verdict"] == "errors_found"
    assert report["half_t_claims_checked"] == 8
    assert report["half_t_claims_correct"] == 7
    assert report["half_t_error_rate"] == 0.125
    assert report["by_kind"]["wrong_mean"] == 1
    assert report["worst_steps"][0]["judge_passed"] is True
    assert half_t(traces, tag="stats")["total_traces"] == 1
    empty = half_t([_trace([_out("Hello.")])])
    assert empty["verdict"] == "no_half_t_claims"
    assert empty["half_t_error_rate"] is None

    app = create_app(db_path=str(tmp_path / "t.db"))
    with TestClient(app) as client:
        assert client.get("/health").json()["version"] \
            == __version__
        body = client.get("/metrics/half-t").json()
        assert "half_t_claims_checked" in body
        assert "wrong_mean" in body["by_kind"]
        assert "wrong_sd" in body["by_kind"]
        assert "wrong_skewness" in body["by_kind"]


def test_percent_and_approx():
    assert _kinds(PREFIX + "P(X <= 1) = 60.90%.") == [None]
    assert _kinds(PREFIX + "mean is about 1.10.") == [None]
