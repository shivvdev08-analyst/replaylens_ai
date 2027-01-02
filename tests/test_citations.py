"""Citation-integrity audit (v1.44.0): references that point at nothing."""
from fastapi.testclient import TestClient

from app import __version__
from app.citations import citation_numbers, citations, strip_citations
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

EVIDENCE = ["Customers can request a refund within 30 days of purchase."]


def _trace(steps, agent="rag-agent", tags=(), input_text="refund window?"):
    trace = Trace(agent_name=agent, input=input_text, tags=list(tags))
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


def _out(content, chunks=EVIDENCE, passed=None):
    return (StepType.output, content, chunks, passed)


def test_valid_citation_passes_judge_and_audit():
    # Before v1.44.0 the judge false-flagged even a valid [1] as an
    # unsupported number.
    step = Step(trace_id="t", type=StepType.output,
                content="Customers can request a refund within 30 days "
                        "of purchase [1].",
                evidence_chunks=EVIDENCE)
    result = RuleBasedJudge().judge_step(step, request="refund window?")
    assert result.passed and result.judge == "rule-based-v6"
    audit = citations([_trace([_out(step.content, passed=True)])])
    assert audit["verdict"] == "clean"
    assert audit["citations_total"] == 1
    assert audit["citations_valid"] == 1


def test_dangling_citation_passes_judge_but_audit_flags_it():
    content = ("Customers can request a refund within 30 days of "
               "purchase [3].")
    step = Step(trace_id="t", type=StepType.output, content=content,
                evidence_chunks=EVIDENCE)
    assert RuleBasedJudge().judge_step(
        step, request="refund window?").passed
    audit = citations([_trace([_out(content, passed=True)])])
    assert audit["verdict"] == "issues_found"
    assert audit["by_kind"]["dangling_citation"] == 1
    worst = audit["worst_steps"][0]
    assert worst["judge_passed"] is True
    assert worst["citations"] == [3]
    assert worst["evidence_chunks"] == 1


def test_citation_without_evidence_and_zero_marker():
    audit = citations([_trace([
        _out("Refunds take 30 days [1].", chunks=()),
        _out("Refunds take 30 days [0]."),
    ])])
    assert audit["by_kind"]["citation_without_evidence"] == 1
    assert audit["by_kind"]["dangling_citation"] == 1
    assert audit["steps_with_issues"] == 2


def test_multi_and_source_markers():
    assert citation_numbers("a [1, 3] b (Source 2) c [Source 4]") == \
        [1, 3, 2, 4]
    audit = citations([_trace([
        _out("Refunds within 30 days [1, 2].",
             chunks=EVIDENCE + ["Shipping is free."])])])
    assert audit["verdict"] == "clean"
    assert audit["citations_valid"] == 2


def test_code_index_and_year_are_not_citations():
    assert citation_numbers("items[1] and results[0] in [2024]") == []
    assert strip_citations("claim [1].") == "claim ."


def test_unsupported_url_in_grounded_answer():
    content = ("Customers can request a refund within 30 days of "
               "purchase, see https://refunds.example.com/policy .")
    step = Step(trace_id="t", type=StepType.output, content=content,
                evidence_chunks=EVIDENCE)
    assert RuleBasedJudge().judge_step(
        step, request="refund window?").passed
    audit = citations([_trace([_out(content, passed=True)])])
    assert audit["by_kind"]["unsupported_url"] == 1
    assert audit["urls_total"] == 1 and audit["urls_supported"] == 0


def test_url_supported_by_evidence_input_or_bare_host():
    audit = citations([_trace([
        _out("See https://example.com/refunds for the policy.",
             chunks=["Policy at https://www.example.com/refunds/ "
                     "explains refunds."]),
        _out("The page https://example.com/ has details.",
             chunks=["Details live on example.com for customers."]),
    ], input_text="what does https://example.com/refunds say?")])
    assert audit["verdict"] == "clean"
    assert audit["urls_supported"] == 2
    # A deep path on a known host still needs the path in evidence.
    deep = citations([_trace([
        _out("See https://example.com/invented-page for details.",
             chunks=["Details live on example.com for customers."])])])
    assert deep["by_kind"]["unsupported_url"] == 1


def test_no_output_steps_rate_null_and_agent_sort():
    traces = [
        _trace([_out("Refunds within 30 days [9].")], agent="bad-agent",
               tags=["prod"]),
        _trace([(StepType.prompt, "refund?", (), None)],
               agent="quiet-agent"),
    ]
    result = citations(traces)
    assert result["by_agent"][0]["agent_name"] == "bad-agent"
    assert result["by_agent"][-1]["issue_rate"] is None
    assert citations(traces, tag="prod")["total_traces"] == 1
    empty = citations([traces[1]])
    assert empty["verdict"] == "no_output_steps"
    assert empty["issue_rate"] is None


def test_endpoint_and_version():
    client = TestClient(create_app())
    assert client.get("/health").json()["version"] == __version__
    body = client.get("/metrics/citations").json()
    assert body["verdict"] in ("clean", "issues_found", "no_output_steps")
    assert "dangling_citation" in body["by_kind"]
    assert client.get("/metrics/citations?limit=0").status_code == 422
