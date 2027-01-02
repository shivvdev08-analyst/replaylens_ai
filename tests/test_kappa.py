"""Cohen's kappa audit: agreement is not kappa."""
from fastapi.testclient import TestClient

from app import __version__
from app.judge import RuleBasedJudge
from app.kappa import extract_kappa, kappa
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

# Both pass 40, judge only 10, human only 5, both fail 45:
# po = 0.85, pe = 0.5, kappa = 0.7.
BASE = ("Both pass 40, judge only 10, human only 5, "
        "both fail 45, so ")
EVIDENCE = BASE + "Cohen's kappa is 0.85."
WRONG = EVIDENCE
RIGHT = BASE + "Cohen's kappa is 0.7."
REQUEST = "How well does the judge agree with humans?"


def _trace(steps, agent="judge-agent", tags=()):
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
    return [f["kind"] for f in extract_kappa(text)]


def test_grounded_raw_agreement_passes_judge_not_audit():
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    result = RuleBasedJudge().judge_step(step,
                                         request=REQUEST)
    assert result.passed
    found = extract_kappa(WRONG)
    assert [f["kind"] for f in found] == ["wrong_kappa"]
    assert "0.7" in found[0]["detail"]
    assert "raw observed agreement" in found[0]["detail"]


def test_kappa_po_pe_values():
    assert _kinds(RIGHT) == [None]
    assert _kinds(
        BASE + "the observed agreement is 0.85 and "
        "Cohen's kappa is 0.7.") == [None, None]
    assert _kinds(
        BASE + "the expected agreement is 0.5 and "
        "kappa is 70%.") == [None, None]
    assert _kinds(
        BASE + "the observed agreement is 0.7 and "
        "kappa is 0.7.") == ["wrong_observed_agreement",
                              None]
    assert _kinds(
        BASE + "the chance agreement is 0.85 and "
        "kappa is 0.7.") == ["wrong_expected_agreement",
                              None]


def test_kappa_traps():
    # Unnormalized po - pe.
    found = extract_kappa(BASE + "kappa is 0.35.")
    assert found[0]["kind"] == "wrong_kappa"
    assert "without dividing" in found[0]["detail"]
    # Chance agreement quoted as kappa.
    found = extract_kappa(BASE + "kappa is 0.5.")
    assert "expected (chance) agreement" in \
        found[0]["detail"]
    # Above 1: impossible for any table.
    assert _kinds(BASE + "kappa is 1.2.") == ["wrong_kappa"]


def test_stated_po_pe_pair():
    assert _kinds(
        "Observed agreement is 0.85 and expected "
        "agreement is 0.5, so Cohen's kappa is 0.7.") == \
        [None]
    assert _kinds(
        "Observed agreement is 0.85 and expected "
        "agreement is 0.5, so Cohen's kappa is 0.85.") == \
        ["wrong_kappa"]
    # Worse than chance: kappa is negative, and that is
    # a real value, not an error.
    assert _kinds(
        "Both pass 10, judge only 40, human only 40, "
        "both fail 10, so kappa is -0.6.") == [None]


def test_invalid_and_undefined():
    found = extract_kappa(
        "Both pass -5, judge only 10, human only 5, "
        "both fail 45, so kappa is 0.7.")
    assert found[0]["kind"] == "invalid_configuration"
    assert "cannot be negative" in found[0]["detail"]
    # One label only: pe = 1, kappa undefined, not 1.
    found = extract_kappa(
        "Both pass 100, judge only 0, human only 0, "
        "both fail 0, so kappa is 1.")
    assert found[0]["kind"] == "invalid_configuration"
    assert "undefined" in found[0]["detail"]


def test_parsing_variants_and_unrelated():
    assert _kinds(
        "Both positive 40, rater 1 only 10, rater 2 "
        "only 5, both negative 45; kappa is 0.7.") == [None]
    # No table and no po/pe pair: nothing to recompute.
    assert _kinds("Cohen's kappa is 0.85 here.") == []
    assert _kinds("Hello, the answer is 42.") == []
    # Agreement without a kappa context is not audited.
    assert _kinds(
        "Both pass 40, judge only 10, human only 5, "
        "both fail 45.") == []


def test_aggregate_and_endpoint(tmp_path):
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               tags=["judge"]),
        _trace([_out(RIGHT)], agent="other-agent"),
    ]
    report = kappa(traces)
    assert report["verdict"] == "errors_found"
    assert report["kappa_claims_checked"] == 2
    assert report["kappa_claims_correct"] == 1
    assert report["kappa_error_rate"] == 0.5
    assert report["by_kind"]["wrong_kappa"] == 1
    assert report["worst_steps"][0]["judge_passed"] is True
    assert kappa(traces, tag="judge")["total_traces"] == 1
    empty = kappa([_trace([_out("Hello.")])])
    assert empty["verdict"] == "no_kappa_claims"
    assert empty["kappa_error_rate"] is None

    app = create_app(db_path=str(tmp_path / "t.db"))
    with TestClient(app) as client:
        health = client.get("/health").json()
        assert health["version"] == __version__
        body = client.get("/metrics/kappa").json()
        assert "kappa_claims_checked" in body
        assert "wrong_kappa" in body["by_kind"]
