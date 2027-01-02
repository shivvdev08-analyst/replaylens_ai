"""Mixture-of-experts audit: grounded, wrong MoE maths."""
from fastapi.testclient import TestClient

from app import __version__
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace
from app.moe import extract_moe, moe

# 8 experts, top-2, 1B per expert, 2B shared: total is
# 2 + 8*1 = 10B, active per token is 2 + 2*1 = 4B.
EVIDENCE = ("8 experts, top-2 routing, 1 billion parameters "
            "per expert, 2 billion shared parameters, "
            "10 billion active parameters.")
WRONG = ("A mixture-of-experts model with 8 experts, "
         "top-2 routing, 1 billion parameters per expert "
         "and 2 billion shared parameters has 10 billion "
         "active parameters per token.")
RIGHT = ("A mixture-of-experts model with 8 experts, "
         "top-2 routing, 1 billion parameters per expert "
         "and 2 billion shared parameters has 4 billion "
         "active parameters per token.")
REQUEST = "How many parameters are active per token?"
BASE = ("A mixture-of-experts model with 8 experts, "
        "top-2 routing, 1 billion parameters per expert "
        "and 2 billion shared parameters ")


def _trace(steps, agent="ml-agent", tags=(),
           input_text=REQUEST):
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
    return [f["kind"] for f in extract_moe(text)]


def test_grounded_value_passes_judge_not_audit():
    # 10 billion is grounded, so judging passes; only the
    # audit sees shared + top_k * per-expert.
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    result = RuleBasedJudge().judge_step(step,
                                         request=REQUEST)
    assert result.passed is True
    found = extract_moe(WRONG)
    assert [f["kind"] for f in found] == [
        "wrong_active_parameters"]
    assert "is 4,000,000,000" in found[0]["detail"]
    assert "total parameter count" in found[0]["detail"]
    assert _kinds(RIGHT) == [None]


def test_total_and_active_traps():
    assert _kinds(BASE + "has total parameters of "
                  "10 billion.") == [None]
    found = extract_moe(BASE + "has total parameters of "
                        "4 billion.")
    assert [f["kind"] for f in found] == [
        "wrong_total_parameters"]
    assert "active count per token" in found[0]["detail"]
    # 2B shared + 1 expert: top-k forgotten.
    found = extract_moe(BASE + "has active parameters "
                        "of 3 billion.")
    assert "top-k forgotten" in found[0]["detail"]
    # 2 routed experts alone: shared forgotten.
    found = extract_moe(BASE + "has active parameters "
                        "of 2 billion.")
    assert "shared parameters forgotten" in \
        found[0]["detail"]


def test_active_fraction():
    assert _kinds(BASE + "has an active fraction of "
                  "0.4.") == [None]
    assert _kinds(BASE + "so 40% of the parameters are "
                  "active.") == [None]
    # 2/8 = 25% is the expert fraction; shared weights
    # are always active, so the parameter share is 40%.
    found = extract_moe(BASE + "so 25% of the parameters "
                        "are active.")
    assert [f["kind"] for f in found] == [
        "wrong_active_fraction"]
    assert "expert fraction" in found[0]["detail"]


def test_layers_scale_experts_not_shared():
    # 1B shared + 32 layers * top-2 * 100M = 7.4B active.
    assert _kinds(
        "An MoE model with 32 layers, 8 experts, top-2 "
        "routing, 100 million parameters per expert and "
        "1 billion shared parameters has active "
        "parameters of 7.4 billion.") == [None]


def test_tokens_per_expert_and_assignments():
    base = ("An MoE layer with 8 experts, top-2 routing "
            "and 4096 tokens ")
    assert _kinds(base + "has tokens per expert of "
                  "1024.") == [None]
    found = extract_moe(base + "has tokens per expert "
                        "of 512.")
    assert [f["kind"] for f in found] == [
        "wrong_tokens_per_expert"]
    assert "top-k forgotten" in found[0]["detail"]
    assert _kinds(base + "has total routing assignments "
                  "of 8192.") == [None]
    found = extract_moe(base + "has total routing "
                        "assignments of 4096.")
    assert [f["kind"] for f in found] == [
        "wrong_routing_assignments"]


def test_expert_capacity_rounds_up_with_factor():
    base = ("An MoE layer with 8 experts, top-2 routing, "
            "4096 tokens and capacity factor 1.25 ")
    # ceil(1.25 * 4096 * 2 / 8) = 1280.
    assert _kinds(base + "has expert capacity of "
                  "1280 tokens.") == [None]
    found = extract_moe(base + "has expert capacity of "
                        "1024 tokens.")
    assert [f["kind"] for f in found] == [
        "wrong_expert_capacity"]
    assert "capacity factor forgotten" in \
        found[0]["detail"]


def test_no_moe_context_no_claims():
    assert extract_moe(
        "The model has 10 billion active parameters."
    ) == []


def test_invalid_configuration():
    assert _kinds(
        "An MoE model with 4 experts and top-8 routing, "
        "1 billion parameters per expert, has total "
        "parameters of 4 billion.") == [
        "invalid_configuration"]


def test_audit_aggregation_and_filters():
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               agent="bad-agent", tags=["eval"]),
        _trace([_out(RIGHT, [EVIDENCE], passed=True)],
               agent="good-agent"),
        _trace([_out("No numbers here.")],
               agent="quiet-agent"),
    ]
    result = moe(traces)
    assert result["verdict"] == "errors_found"
    assert result["moe_claims_checked"] == 2
    assert result["moe_claims_correct"] == 1
    assert result["moe_error_rate"] == 0.5
    assert result["by_kind"][
        "wrong_active_parameters"] == 1
    assert result["worst_steps"][0]["judge_passed"] is True
    assert moe(traces, agent_name="good")[
        "verdict"] == "clean"
    assert moe(traces, tag="eval")["total_traces"] == 1
    quiet = moe([traces[2]])
    assert quiet["verdict"] == "no_moe_claims"
    assert quiet["moe_error_rate"] is None


def test_endpoint_and_version():
    client = TestClient(create_app(db_path=":memory:"))
    assert client.get("/health").json()["version"] == __version__
    trace = client.post("/traces", json={
        "agent_name": "moe-demo",
        "input": REQUEST}).json()
    client.post(f"/traces/{trace['id']}/steps", json={
        "type": "output", "content": WRONG,
        "evidence_chunks": [EVIDENCE]})
    judged = client.post(
        f"/traces/{trace['id']}/judge").json()
    assert judged["steps"][-1]["judge_result"][
        "passed"] is True
    result = client.get("/metrics/moe").json()
    assert result["by_kind"][
        "wrong_active_parameters"] == 1
    assert result["worst_steps"][0]["judge_passed"] is True
