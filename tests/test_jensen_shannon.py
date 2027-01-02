"""Jensen-Shannon audit: grounded, wrong divergence."""
from fastapi.testclient import TestClient

from app import __version__
from app.jensen_shannon import extract_js, jensen_shannon
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

EVIDENCE = ("p = [0.5, 0.5], q = [0.9, 0.1], "
            "Jensen-Shannon divergence 0.74 bits.")
WRONG = ("With p = [0.5, 0.5] and q = [0.9, 0.1], "
         "the Jensen-Shannon divergence is 0.74 bits.")
RIGHT = WRONG.replace("is 0.74 bits", "is 0.15 bits")
REQUEST = "What is the Jensen-Shannon divergence?"


def _trace(steps, agent="lm-agent", tags=(), input_text=REQUEST):
    trace = Trace(agent_name=agent, input=input_text,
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
    return [f["kind"] for f in extract_js(text)]


def test_grounded_wrong_jsd_passes_judge_not_audit():
    # 0.74 is grounded (and roughly KL), so judging passes;
    # only the formula sees JSD = 0.147 bits.
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    result = RuleBasedJudge().judge_step(step, request=REQUEST)
    assert result.passed is True
    found = extract_js(WRONG)
    assert [f["kind"] for f in found] == ["wrong_js_divergence"]
    assert "is 0.146793 bits, not 0.74 bits" in found[0]["detail"]
    assert "D_KL(p || q)" in found[0]["detail"]


def test_jsd_forms_symmetry_and_bounds():
    assert _kinds(RIGHT) == [None]
    # Symmetric: swapping p and q changes nothing (unlike KL).
    assert _kinds(
        "With p = [0.9, 0.1] and q = [0.5, 0.5], "
        "the JS divergence is 0.15 bits.") == [None]
    # Identical: exactly 0. Disjoint: exactly 1 bit, finite
    # even though KL would be infinite.
    assert _kinds(
        "With p = [0.5, 0.5] and q = [0.5, 0.5], "
        "JSD = 0.0 bits.") == [None]
    assert _kinds(
        "With p = [1, 0] and q = [0, 1], the "
        "Jensen-Shannon divergence is 1.0 bits.") == [None]
    # Percent distributions, about, nats (0.147 * ln 2 = 0.102).
    assert _kinds(
        "With p = [50%, 50%] and q = [90%, 10%], the "
        "Jensen Shannon divergence is about 0.15 bits.") == [None]
    assert _kinds(WRONG.replace("0.74 bits", "0.10 nats")) == [None]
    assert _kinds(
        WRONG.replace("0.74 bits", "0.15 nats")
    ) == ["wrong_js_divergence"]


def test_distance_is_square_root_not_divergence():
    # sqrt(0.147) = 0.383.
    assert _kinds(
        "With p = [0.5, 0.5] and q = [0.9, 0.1], the "
        "Jensen-Shannon distance is 0.38.") == [None]
    found = extract_js(WRONG.replace("0.74 bits", "0.38 bits"))
    assert [f["kind"] for f in found] == ["wrong_js_divergence"]
    assert "distance (the square root)" in found[0]["detail"]
    found = extract_js(
        "With p = [0.5, 0.5] and q = [0.9, 0.1], the "
        "JS distance is 0.15.")
    assert [f["kind"] for f in found] == ["wrong_js_distance"]
    assert "is the Jensen-Shannon divergence" in found[0]["detail"]


def test_invalid_mismatch_impossible():
    assert _kinds(
        "With p = [0.5, 0.6] and q = [0.9, 0.1], the "
        "Jensen-Shannon divergence is 0.15 bits."
    ) == ["invalid_distribution"]
    assert _kinds(
        "With p = [0.5, 0.5] and q = [0.2, 0.3, 0.5], the "
        "Jensen-Shannon divergence is 0.15 bits."
    ) == ["dimension_mismatch"]
    # Bounded: above 1 bit (or ln 2 nats) is impossible,
    # however different the distributions are.
    assert _kinds(WRONG.replace("0.74 bits", "1.5 bits")
                  ) == ["impossible_value"]
    assert _kinds(WRONG.replace("0.74 bits", "0.8 nats")
                  ) == ["impossible_value"]
    assert _kinds(WRONG.replace("0.74 bits", "-0.1 bits")
                  ) == ["impossible_value"]
    found = extract_js(WRONG.replace("0.74 bits", "0.0 bits"))
    assert [f["kind"] for f in found] == ["wrong_js_divergence"]
    assert "only when p and q are identical" in found[0]["detail"]


def test_rounding_and_bare_claim():
    assert _kinds(WRONG.replace("0.74 bits", "0 bits")) == [None]
    assert _kinds(
        WRONG.replace("is 0.74", "is about 0.74")
    ) == ["wrong_js_divergence"]
    assert extract_js(
        "For [0.5, 0.5], the Jensen-Shannon divergence "
        "is 0.15 bits.") == []
    assert extract_js(
        "Jensen-Shannon divergence is symmetric.") == []
    # Distributions inside the claim phrase are not parsed.
    assert extract_js(
        "The Jensen-Shannon divergence between [0.5, 0.5] "
        "and [0.9, 0.1] is 0.15 bits.") == []


def test_audit_aggregation_and_filters():
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               agent="bad-agent", tags=["eval"]),
        _trace([_out(RIGHT, [EVIDENCE], passed=True)],
               agent="good-agent"),
        _trace([_out("No numbers here.")], agent="quiet-agent"),
    ]
    result = jensen_shannon(traces)
    assert result["verdict"] == "errors_found"
    assert result["js_claims_checked"] == 2
    assert result["js_claims_correct"] == 1
    assert result["js_error_rate"] == 0.5
    assert result["by_kind"]["wrong_js_divergence"] == 1
    assert result["worst_steps"][0]["judge_passed"] is True
    assert jensen_shannon(
        traces, agent_name="good")["verdict"] == "clean"
    assert jensen_shannon(traces, tag="eval")[
        "total_traces"] == 1
    quiet = jensen_shannon([traces[2]])
    assert quiet["verdict"] == "no_js_claims"
    assert quiet["js_error_rate"] is None


def test_endpoint_and_version():
    client = TestClient(create_app(db_path=":memory:"))
    assert client.get("/health").json()["version"] == __version__
    trace = client.post("/traces", json={
        "agent_name": "js-demo", "input": REQUEST}).json()
    client.post(f"/traces/{trace['id']}/steps", json={
        "type": "output", "content": WRONG,
        "evidence_chunks": [EVIDENCE]})
    judged = client.post(f"/traces/{trace['id']}/judge").json()
    assert judged["steps"][-1]["judge_result"]["passed"] is True
    result = client.get("/metrics/jensen-shannon").json()
    assert result["by_kind"]["wrong_js_divergence"] == 1
    assert result["worst_steps"][0]["judge_passed"] is True
