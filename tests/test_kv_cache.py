"""KV-cache audit: grounded, wrong cache maths."""
from fastapi.testclient import TestClient

from app import __version__
from app.judge import RuleBasedJudge
from app.kv_cache import extract_kv_cache, kv_cache
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

# 2 * 32 * 8 * 128 * 4096 * 2 = 536,870,912 bytes
# = 512 MiB = 0.5 GiB; half of it counts the keys only.
EVIDENCE = ("32 layers, 8 kv heads, head dimension 128, "
            "sequence length 4096, fp16, kv cache size "
            "is 268435456 bytes.")
WRONG = ("With 32 layers, 8 kv heads, head dimension "
         "128, sequence length 4096, fp16, the kv cache "
         "size is 268435456 bytes.")
RIGHT = ("With 32 layers, 8 kv heads, head dimension "
         "128, sequence length 4096, fp16, the kv cache "
         "size is 536870912 bytes.")
REQUEST = "How large is the KV cache?"
BASE = ("With 32 layers, 8 kv heads, head dimension 128, "
        "sequence length 4096, fp16, the kv cache size "
        "is ")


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
    return [f["kind"] for f in extract_kv_cache(text)]


def test_grounded_value_passes_judge_not_audit():
    # 268435456 is grounded, so judging passes; only the
    # audit sees 2 * 32 * 8 * 128 * 4096 * 2.
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    result = RuleBasedJudge().judge_step(step,
                                         request=REQUEST)
    assert result.passed is True
    found = extract_kv_cache(WRONG)
    assert [f["kind"] for f in found] == [
        "wrong_kv_cache_size"]
    assert "is 536,870,912 bytes" in found[0]["detail"]
    assert "keys only" in found[0]["detail"]
    assert _kinds(RIGHT) == [None]
    # Commas in the claimed size are accepted.
    assert _kinds(BASE + "536,870,912 bytes.") == [None]


def test_units_decimal_and_binary():
    assert _kinds(BASE + "0.5 GiB.") == [None]
    assert _kinds(BASE + "512 MiB.") == [None]
    # 536.87 MB is the same size in decimal units.
    assert _kinds(BASE + "536.87 MB.") == [None]
    # But 0.500 GB is 500,000,000 bytes, not 0.5 GiB.
    found = extract_kv_cache(BASE + "0.500 GB.")
    assert [f["kind"] for f in found] == [
        "wrong_kv_cache_size"]
    assert "right in GiB, not GB" in found[0]["detail"]


def test_query_heads_are_not_kv_heads():
    # GQA: 32 query heads share 8 kv heads; sizing with
    # the query heads gives 2 GiB, four times too much.
    found = extract_kv_cache(
        "With 32 layers, 32 query heads, 8 kv heads, "
        "head dimension 128, sequence length 4096, fp16, "
        "the kv cache size is 2 GiB.")
    assert [f["kind"] for f in found] == [
        "wrong_kv_cache_size"]
    assert "query heads" in found[0]["detail"]
    assert "536,870,912" in found[0]["detail"]


def test_batch_and_bits_traps():
    # Batch 4 quadruples the cache to 2 GiB.
    assert _kinds(
        BASE.replace("fp16,", "fp16, batch size 4,")
        + "2 GiB.") == [None]
    found = extract_kv_cache(
        BASE.replace("fp16,", "fp16, batch size 4,")
        + "0.5 GiB.")
    assert [f["kind"] for f in found] == [
        "wrong_kv_cache_size"]
    assert "batch forgotten" in found[0]["detail"]
    # fp16 counted as 16 bytes instead of 16 bits: 4 GiB.
    found = extract_kv_cache(BASE + "4 GiB.")
    assert [f["kind"] for f in found] == [
        "wrong_kv_cache_size"]
    assert "16 bits" in found[0]["detail"]


def test_per_token_size():
    # 2 * 32 * 8 * 128 * 2 = 131,072 bytes = 128 KiB.
    base = ("With 32 layers, 8 kv heads, head dimension "
            "128, fp16, the kv cache per token is ")
    assert _kinds(base + "128 KiB.") == [None]
    assert _kinds(base + "131072 bytes.") == [None]
    found = extract_kv_cache(base + "64 KiB.")
    assert [f["kind"] for f in found] == [
        "wrong_per_token_size"]
    assert "keys only" in found[0]["detail"]
    # The per-token wording is not also counted as a
    # total claim.
    assert len(extract_kv_cache(base + "128 KiB.")) == 1


def test_per_layer_size():
    # One layer: 536,870,912 / 32 = 16,777,216 = 16 MiB.
    base = ("With 32 layers, 8 key-value heads, head "
            "dimension 128, context length 4096, bf16, "
            "the key-value cache size per layer is ")
    assert _kinds(base + "16 MiB.") == [None]
    found = extract_kv_cache(base + "0.5 GiB.")
    assert [f["kind"] for f in found] == [
        "wrong_per_layer_size"]
    assert "whole model" in found[0]["detail"]
    # Quoting one layer as the total is named too.
    found = extract_kv_cache(BASE + "16 MiB.")
    assert [f["kind"] for f in found] == [
        "wrong_kv_cache_size"]
    assert "one layer" in found[0]["detail"]


def test_precision_forms():
    # Explicit bytes per element, and int8 halving fp16.
    assert _kinds(
        BASE.replace("fp16,", "2 bytes per element,")
        + "0.5 GiB.") == [None]
    assert _kinds(BASE.replace("fp16,", "int8,")
                  + "0.25 GiB.") == [None]
    assert _kinds(BASE.replace("fp16,", "fp32,")
                  + "1 GiB.") == [None]
    # No precision stated: the byte size is unknown, so
    # the claim is not recomputed at all.
    assert extract_kv_cache(
        BASE.replace("fp16, ", "") + "0.5 GiB.") == []


def test_no_kv_cache_context_no_claims():
    assert extract_kv_cache(
        "The cache size is 268435456 bytes with 32 "
        "layers, 8 kv heads, head dimension 128, "
        "sequence length 4096, fp16.") == []


def test_invalid_configuration():
    assert _kinds(
        "With 0 layers, 8 kv heads, head dimension 128, "
        "sequence length 4096, fp16, the kv cache size "
        "is 0 bytes.") == ["invalid_configuration"]
    assert _kinds(
        "With 32 layers, 2.5 kv heads, head dimension "
        "128, sequence length 4096, fp16, the kv cache "
        "size is 0.5 GiB.") == ["invalid_configuration"]


def test_audit_aggregation_and_filters():
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               agent="bad-agent", tags=["eval"]),
        _trace([_out(RIGHT, [EVIDENCE], passed=True)],
               agent="good-agent"),
        _trace([_out("No numbers here.")],
               agent="quiet-agent"),
    ]
    result = kv_cache(traces)
    assert result["verdict"] == "errors_found"
    assert result["kv_cache_claims_checked"] == 2
    assert result["kv_cache_claims_correct"] == 1
    assert result["kv_cache_error_rate"] == 0.5
    assert result["by_kind"]["wrong_kv_cache_size"] == 1
    assert result["worst_steps"][0]["judge_passed"] is True
    assert kv_cache(traces, agent_name="good")[
        "verdict"] == "clean"
    assert kv_cache(traces, tag="eval")[
        "total_traces"] == 1
    quiet = kv_cache([traces[2]])
    assert quiet["verdict"] == "no_kv_cache_claims"
    assert quiet["kv_cache_error_rate"] is None


def test_endpoint_and_version():
    client = TestClient(create_app(db_path=":memory:"))
    assert client.get("/health").json()["version"] == __version__
    trace = client.post("/traces", json={
        "agent_name": "kv-cache-demo",
        "input": REQUEST}).json()
    client.post(f"/traces/{trace['id']}/steps", json={
        "type": "output", "content": WRONG,
        "evidence_chunks": [EVIDENCE]})
    judged = client.post(
        f"/traces/{trace['id']}/judge").json()
    assert judged["steps"][-1]["judge_result"][
        "passed"] is True
    result = client.get("/metrics/kv-cache").json()
    assert result["by_kind"]["wrong_kv_cache_size"] == 1
    assert result["worst_steps"][0]["judge_passed"] is True
