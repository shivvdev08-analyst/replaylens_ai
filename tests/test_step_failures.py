"""Tool/retrieval failure audit (v1.44.0): broken data path, answer anyway."""
from fastapi.testclient import TestClient

from app import __version__
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace
from app.step_failures import step_failures


def _trace(steps, agent="rag-agent", tags=()):
    trace = Trace(agent_name=agent, input="refund window?", tags=list(tags))
    built = []
    for step_type, content, chunks, passed in steps:
        step = Step(trace_id=trace.id, type=step_type, content=content,
                    evidence_chunks=list(chunks))
        if passed is not None:
            step.judge_result = JudgeResult(
                step_id=step.id, passed=passed, groundedness_score=1.0)
        built.append(step)
    trace.steps = built
    return trace


def _s(t, c, chunks=(), passed=None):
    return (t, c, chunks, passed)


def test_answered_after_timeout_that_passed_judging():
    result = step_failures([_trace([
        _s(StepType.tool, "search_api timed out after 5000 ms"),
        _s(StepType.output, "Refunds within 30 days.", passed=True),
    ])])
    assert result["verdict"] == "failures_found"
    assert result["by_kind"]["timeout"] == 1
    assert result["outcomes"]["answered_after_failure"] == 1
    worst = result["worst_steps"][0]
    assert worst["outcome"] == "answered_after_failure"
    assert worst["answer_judge_passed"] is True
    assert worst["position"] == 1


def test_successful_retry_is_recovered():
    result = step_failures([_trace([
        _s(StepType.tool, "HTTP 503 service unavailable"),
        _s(StepType.tool, "search_api returned 3 documents"),
        _s(StepType.output, "Refunds within 30 days.", passed=True),
    ])])
    assert result["by_kind"]["http_error"] == 1
    assert result["outcomes"] == {"recovered_retry": 1,
                                  "answered_after_failure": 0,
                                  "no_output_after_failure": 0}


def test_failed_retry_is_not_recovery():
    result = step_failures([_trace([
        _s(StepType.tool, "connection refused"),
        _s(StepType.tool, "error: connection refused again"),
        _s(StepType.output, "Refunds within 30 days."),
    ])])
    assert result["outcomes"]["answered_after_failure"] == 2
    assert result["steps_failed"] == 2


def test_no_output_after_failure_and_empty_retrieval():
    result = step_failures([_trace([
        _s(StepType.retrieval, "no results found"),
    ])])
    assert result["by_kind"]["empty_retrieval"] == 1
    assert result["outcomes"]["no_output_after_failure"] == 1
    assert result["worst_steps"][0]["answer_judge_passed"] is None


def test_retrieval_with_evidence_is_clean_even_if_text_says_empty():
    # Chunks attached = data arrived; the word "empty" alone is not failure.
    result = step_failures([_trace([
        _s(StepType.retrieval, "empty-cart policy chunk",
           chunks=["Customers can request a refund within 30 days."]),
        _s(StepType.output, "Refunds within 30 days.", passed=True),
    ])])
    assert result["verdict"] == "clean"
    assert result["failure_rate"] == 0.0


def test_output_and_prompt_steps_not_scanned():
    result = step_failures([_trace([
        _s(StepType.prompt, "explain this error: timeout handling"),
        _s(StepType.output, "A timeout error means the call failed to finish."),
    ])])
    assert result["verdict"] == "no_work_steps"
    assert result["failure_rate"] is None
    assert result["steps_checked"] == 0


def test_exception_and_explicit_failure_kinds():
    result = step_failures([_trace([
        _s(StepType.tool, "Traceback (most recent call last): ValueError: x"),
        _s(StepType.tool, "billing step failed"),
    ])])
    assert result["by_kind"]["exception"] == 1
    assert result["by_kind"]["explicit_failure"] == 1


def test_agent_filter_tag_and_rate_null_sort():
    traces = [
        _trace([_s(StepType.tool, "timed out")], agent="bad-agent",
               tags=["prod"]),
        _trace([_s(StepType.output, "hi")], agent="quiet-agent"),
    ]
    result = step_failures(traces)
    assert result["by_agent"][0]["agent_name"] == "bad-agent"
    assert result["by_agent"][-1]["failure_rate"] is None
    assert step_failures(traces, tag="prod")["total_traces"] == 1
    assert step_failures(traces, agent_name="BAD")["steps_failed"] == 1


def test_endpoint_and_version():
    client = TestClient(create_app())
    assert client.get("/health").json()["version"] == __version__
    body = client.get("/metrics/step-failures").json()
    assert body["verdict"] in ("clean", "failures_found", "no_work_steps")
    assert "answered_after_failure" in body["outcomes"]
    assert client.get("/metrics/step-failures?limit=0").status_code == 422
