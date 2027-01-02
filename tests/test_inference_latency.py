"""Inference-latency audit: grounded, wrong maths."""
from fastapi.testclient import TestClient

from app import __version__
from app.inference_latency import (
    extract_inference_latency, inference_latency)
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

# TTFT 200 ms + (101 - 1) * TPOT 20 ms = 2,200 ms.
# 2.0 seconds is the decode phase alone.
EVIDENCE = ("TTFT of 200 ms, TPOT of 20 ms, 101 output "
            "tokens, total latency of 2.0 seconds.")
WRONG = ("With a TTFT of 200 ms and a TPOT of 20 ms, "
         "generating 101 output tokens takes a total "
         "latency of 2.0 seconds.")
RIGHT = WRONG.replace("2.0 seconds", "2.2 seconds")
REQUEST = "What is the total latency for generating output tokens?"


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
    return [f["kind"] for f in extract_inference_latency(text)]


def test_grounded_value_passes_judge_not_audit():
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    result = RuleBasedJudge().judge_step(step,
                                         request=REQUEST)
    assert result.passed
    found = extract_inference_latency(WRONG)
    assert [f["kind"] for f in found] == [
        "wrong_total_latency"]
    assert "2,200 ms" in found[0]["detail"]
    assert "decode phase alone" in found[0]["detail"]


def test_total_latency_traps():
    assert _kinds(RIGHT) == [None]
    # First token counted twice: 200 + 101 * 20.
    found = extract_inference_latency(
        RIGHT.replace("2.2 seconds", "2,220 ms"))
    assert found[0]["kind"] == "wrong_total_latency"
    assert "counted in TTFT" in found[0]["detail"]
    # One token: total is TTFT alone.
    assert _kinds(
        "With a TTFT of 200 ms and a TPOT of 20 ms, "
        "generating 1 output tokens takes a total "
        "latency of 200 ms.") == [None]


def test_decode_time():
    base = ("With a TPOT of 20 ms and 101 output "
            "tokens, the decode time is {}.")
    assert _kinds(base.format("2,000 ms")) == [None]
    found = extract_inference_latency(
        base.format("2,020 ms"))
    assert found[0]["kind"] == "wrong_decode_time"
    assert "n - 1" in found[0]["detail"]


def test_decode_throughput():
    base = ("At a TPOT of 20 ms, the decode throughput "
            "is {} tokens per second.")
    assert _kinds(base.format(50)) == [None]
    found = extract_inference_latency(base.format(20))
    assert found[0]["kind"] == "wrong_decode_throughput"
    assert "read as a rate" in found[0]["detail"]


def test_overall_throughput_and_bare_throughput():
    base = ("With a TTFT of 200 ms and a TPOT of 20 ms "
            "for 101 output tokens, the {} throughput "
            "is {} tokens per second.")
    assert _kinds(base.format("overall", "about 45.9")) \
        == [None]
    found = extract_inference_latency(
        base.format("overall", 50))
    assert found[0]["kind"] == "wrong_overall_throughput"
    assert "decode rate" in found[0]["detail"]
    # Bare throughput matching either rate is accepted.
    assert _kinds(base.format("", 50).replace(
        "the  throughput", "the throughput")) == [None]
    found = extract_inference_latency(
        base.format("", 30).replace(
            "the  throughput", "the throughput"))
    assert found[0]["kind"] == "wrong_overall_throughput"


def test_max_output_tokens_in_budget():
    base = ("With a latency budget of 2.2 seconds, a "
            "TTFT of 200 ms and a TPOT of 20 ms, the "
            "maximum output tokens is {}.")
    assert _kinds(base.format(101)) == [None]
    # Fewer fits too; only overstated is flagged.
    assert _kinds(base.format(100)) == [None]
    found = extract_inference_latency(base.format(110))
    assert found[0]["kind"] == "wrong_max_output_tokens"
    assert "101" in found[0]["detail"]


def test_unrelated_timings_not_flagged():
    assert _kinds(
        "The meeting takes a total latency of 2 seconds "
        "to start.") == []
    assert _kinds("Hello, the answer is 42.") == []


def test_invalid_configuration():
    found = extract_inference_latency(
        "At a TPOT of 0 ms, the decode throughput is "
        "50 tokens per second.")
    assert found[0]["kind"] == "invalid_configuration"
    found = extract_inference_latency(
        "With a latency budget of 100 ms, a TTFT of "
        "200 ms and a TPOT of 20 ms, the maximum output "
        "tokens is 1.")
    assert found[0]["kind"] == "invalid_configuration"


def test_aggregate_and_endpoint(tmp_path):
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               tags=["latency"]),
        _trace([_out(RIGHT)], agent="other-agent"),
    ]
    report = inference_latency(traces)
    assert report["verdict"] == "errors_found"
    assert report["inference_latency_claims_checked"] == 2
    assert report["inference_latency_claims_correct"] == 1
    assert report["inference_latency_error_rate"] == 0.5
    assert report["by_kind"]["wrong_total_latency"] == 1
    assert report["worst_steps"][0]["judge_passed"] is True
    assert inference_latency(traces, tag="latency")[
        "total_traces"] == 1
    empty = inference_latency([_trace([_out("Hello.")])])
    assert empty["verdict"] == "no_inference_latency_claims"
    assert empty["inference_latency_error_rate"] is None

    app = create_app(db_path=str(tmp_path / "t.db"))
    with TestClient(app) as client:
        health = client.get("/health").json()
        assert health["version"] == __version__
        body = client.get(
            "/metrics/inference-latency").json()
        assert "inference_latency_claims_checked" in body
        assert "wrong_total_latency" in body["by_kind"]
