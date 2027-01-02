"""Bayes audit: grounded numbers, wrong posterior."""
from fastapi.testclient import TestClient

from app import __version__
from app.bayes import bayes, extract_bayes
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

EVIDENCE = ("A disease affects 1% of people. The test "
            "sensitivity is 99% and the false positive rate "
            "is 5%. The probability of disease given a "
            "positive test is listed as 99% in the table.")
WRONG = ("With prevalence 1%, sensitivity 99% and false "
         "positive rate 5%, the probability of disease "
         "given a positive test is 99%.")
RIGHT = ("With prevalence 1%, sensitivity 99% and false "
         "positive rate 5%, the probability of disease "
         "given a positive test is 16.7%.")
REQUEST = "What is the probability of disease given a positive test?"


def _trace(steps, agent="stats-agent", tags=(),
           input_text=REQUEST):
    trace = Trace(agent_name=agent, input=input_text, tags=list(tags))
    built = []
    for step_type, content, chunks, passed in steps:
        step = Step(trace_id=trace.id, type=step_type, content=content,
                    evidence_chunks=list(chunks))
        if passed is not None:
            step.judge_result = JudgeResult(
                step_id=step.id, passed=passed, groundedness_score=0.9)
        built.append(step)
    trace.steps = built
    return trace


def _out(content, chunks=(), passed=None):
    return (StepType.output, content, chunks, passed)


def _kind(text):
    found = extract_bayes(text)
    assert len(found) == 1, (text, found)
    return found[0]["kind"]


def test_wrong_posterior_passes_judge_but_not_audit():
    # Every number appears in the evidence, so grounding
    # passes; only Bayes sees 0.99*0.01/(0.99*0.01+0.05*0.99)
    # = 16.7%, not the 99% sensitivity.
    step = Step(trace_id="t", type=StepType.output, content=WRONG,
                evidence_chunks=[EVIDENCE])
    result = RuleBasedJudge().judge_step(step, request=REQUEST)
    assert result.passed is True
    found = extract_bayes(WRONG)
    assert [f["kind"] for f in found] == ["wrong_posterior"]
    assert "16.666667%" in found[0]["detail"]


def test_medical_forms_and_specificity():
    assert _kind(RIGHT) is None
    # Specificity 95% means false positive rate 5%: same answer.
    assert _kind(
        "With prevalence 1%, sensitivity 99% and specificity "
        "95%, the probability of disease given a positive "
        "test is 16.7%.") is None
    assert _kind(
        "With prevalence 1%, sensitivity 99% and specificity "
        "95%, the probability of disease given a positive "
        "test is 95%.") == "wrong_posterior"
    # Decimal form of the same posterior.
    assert _kind(
        "With prevalence 0.01, sensitivity 0.99 and false "
        "positive rate 0.05, the posterior probability "
        "is 0.167.") is None
    # About = 5% tolerance; a plain rounded 17% also passes.
    assert _kind(RIGHT.replace("16.7%", "about 17%")) is None
    assert _kind(RIGHT.replace("16.7%", "17%")) is None
    assert _kind(RIGHT.replace("16.7%", "20%")) == "wrong_posterior"


def test_formula_form():
    assert _kind(
        "Given P(B|A) = 0.9, P(A) = 0.1 and P(B) = 0.2, "
        "P(A|B) is 0.45.") is None
    assert _kind(
        "Given P(B|A) = 0.9, P(A) = 0.1 and P(B) = 0.2, "
        "P(A|B) is 0.9.") == "wrong_posterior"
    # Inputs after the claim are not parsed (the symmetric
    # formula would make input and claim indistinguishable).
    assert extract_bayes(
        "P(A|B) is 0.45 given P(B|A) = 0.9, P(A) = 0.1 "
        "and P(B) = 0.2.") == []


def test_likelihood_ratio_form():
    # Prior odds 1/9 x LR 9 = odds 1, so posterior 50%.
    assert _kind(
        "With a prior probability of 10% and a likelihood "
        "ratio of 9, the posterior probability is 50%.") is None
    assert _kind(
        "With a prior probability of 10% and a likelihood "
        "ratio of 9, the posterior probability is 90%."
    ) == "wrong_posterior"
    # A zero prior stays zero however strong the evidence.
    assert _kind(
        "With a prior probability of 0% and a likelihood "
        "ratio of 100, the posterior probability is 0%.") is None


def test_undefined_and_impossible():
    assert _kind(
        "Given P(B|A) = 0.9, P(A) = 0.1 and P(B) = 0, "
        "P(A|B) is 0.45.") == "undefined_posterior"
    assert _kind(WRONG.replace("99%.", "120%.")
                 ) == "impossible_probability"
    assert _kind(
        "Given P(B|A) = 1.5, P(A) = 0.1 and P(B) = 0.2, "
        "P(A|B) is 0.45.") == "impossible_probability"
    # Inconsistent inputs imply a posterior above 1.
    assert _kind(
        "Given P(B|A) = 0.9, P(A) = 0.5 and P(B) = 0.2, "
        "P(A|B) is 0.45.") == "impossible_probability"


def test_bare_posterior_not_counted():
    assert extract_bayes("The posterior probability is 99%.") == []
    assert extract_bayes(
        "Sensitivity is 99%, so the test is accurate.") == []


def test_audit_aggregation_and_filters():
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               agent="bad-agent", tags=["eval"]),
        _trace([_out(RIGHT, [EVIDENCE], passed=True)],
               agent="good-agent"),
        _trace([_out("No numbers here.")], agent="quiet-agent"),
    ]
    result = bayes(traces)
    assert result["verdict"] == "errors_found"
    assert result["bayes_claims_checked"] == 2
    assert result["bayes_claims_correct"] == 1
    assert result["bayes_error_rate"] == 0.5
    assert result["by_kind"]["wrong_posterior"] == 1
    assert result["worst_steps"][0]["judge_passed"] is True
    assert bayes(traces, agent_name="good")["verdict"] == "clean"
    assert bayes(traces, tag="eval")["total_traces"] == 1
    quiet = bayes([traces[2]])
    assert quiet["verdict"] == "no_bayes_claims"
    assert quiet["bayes_error_rate"] is None


def test_endpoint_and_version():
    client = TestClient(create_app(db_path=":memory:"))
    assert client.get("/health").json()["version"] == __version__
    trace = client.post("/traces", json={
        "agent_name": "bayes-demo", "input": REQUEST}).json()
    client.post(f"/traces/{trace['id']}/steps", json={
        "type": "output", "content": WRONG,
        "evidence_chunks": [EVIDENCE]})
    judged = client.post(f"/traces/{trace['id']}/judge").json()
    assert judged["steps"][-1]["judge_result"]["passed"] is True
    result = client.get("/metrics/bayes").json()
    assert result["by_kind"]["wrong_posterior"] == 1
    assert result["worst_steps"][0]["judge_passed"] is True
