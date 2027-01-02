"""List-count audit (v1.55.0): grounded numbers, miscounted list."""
from fastapi.testclient import TestClient

from app import __version__
from app.judge import RuleBasedJudge
from app.list_counts import extract_list_counts, list_counts
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

EVIDENCE = ("The plan has 3 tiers. The tiers are Basic, Standard, "
            "Premium and Enterprise.")
WRONG = "There are 3 tiers: Basic, Standard, Premium and Enterprise."
RIGHT = "There are 4 tiers: Basic, Standard, Premium and Enterprise."


def _trace(steps, agent="rag-agent", tags=(), input_text="tiers?"):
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


def test_wrong_count_passes_judge_but_not_audit():
    # 3 and every tier name appear in the evidence, so grounding
    # passes; only counting the list sees four tiers, not three.
    step = Step(trace_id="t", type=StepType.output, content=WRONG,
                evidence_chunks=[EVIDENCE])
    result = RuleBasedJudge().judge_step(
        step, request="how many tiers are there?")
    assert result.passed is True
    found = extract_list_counts(WRONG)
    assert [f["kind"] for f in found] == ["wrong_list_count"]
    assert "listed 4" in found[0]["detail"]


def test_inline_forms():
    assert extract_list_counts(RIGHT)[0]["kind"] is None
    assert extract_list_counts(
        "The 3 options are Alpha, Beta and Gamma.")[0]["kind"] is None
    found = extract_list_counts(
        "Two colours are available: red, blue and green.")
    assert found[0]["kind"] == "wrong_list_count"
    assert extract_list_counts(
        "Two colours are available: red and blue.")[0]["kind"] is None
    assert extract_list_counts(
        "There are 2 formats; PDF; CSV.")[0]["kind"] is None


def test_block_lists_and_spelled_out_counts():
    found = extract_list_counts(
        "Here are three steps:\n- Open it\n- Fill it\n- Send it\n"
        "- Wait for a reply")
    assert [f["kind"] for f in found] == ["wrong_list_count"]
    assert extract_list_counts(
        "Here are 3 steps:\n1. Open it\n2. Fill it\n3. Send it"
    )[0]["kind"] is None
    # Nested sub-items do not inflate the top-level recount.
    assert extract_list_counts(
        "Follow these 2 steps:\n- Open\n  - sub a\n  - sub b\n- Send"
    )[0]["kind"] is None


def test_numbering_errors():
    found = extract_list_counts("Steps:\n1. Open\n2. Fill\n2. Send")
    assert [f["kind"] for f in found] == ["numbering_error"]
    assert "1, 2, 2" in found[0]["detail"]
    found = extract_list_counts("Steps:\n1. Open\n2. Fill\n4. Send")
    assert found[0]["kind"] == "numbering_error"
    # Correct numbering with no stated count is checked and clean.
    assert extract_list_counts(
        "Steps:\n1. Open\n2. Fill")[0]["kind"] is None
    # A list starting above 1 may continue an earlier list.
    assert extract_list_counts("Steps:\n3. Open\n4. Fill") == []
    # Stated count and numbering can both be wrong, separately.
    kinds = [f["kind"] for f in extract_list_counts(
        "Here are 2 steps:\n1. Open\n2. Fill\n2. Send")]
    assert kinds == ["wrong_list_count", "numbering_error"]


def test_traps_not_parsed():
    # Approximate counts and ranges make no exact claim.
    assert extract_list_counts(
        "About 3 options: Alpha, Beta, Gamma and Delta.") == []
    assert extract_list_counts(
        "There are 3-4 options: Alpha, Beta, Gamma, Delta and "
        "Epsilon.") == []
    # A count with no enumeration attached is not recounted.
    assert extract_list_counts(
        "There are 3 days in the trial. It costs 30 dollars.") == []
    # A bullet list with no stated count makes no count claim.
    assert extract_list_counts("- Alpha\n- Beta\n- Gamma") == []


def test_no_list_counts_rate_is_null():
    empty = list_counts([_trace([_out(
        "The plan lasts 30 days and costs 5 dollars.", [EVIDENCE])])])
    assert empty["verdict"] == "no_list_counts"
    assert empty["list_count_error_rate"] is None
    assert list_counts([])["verdict"] == "no_output_steps"


def test_filters_and_worst_steps():
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)], agent="alpha",
               tags=["prod"]),
        _trace([_out(RIGHT, [EVIDENCE])], agent="beta"),
    ]
    assert list_counts(traces, agent_name="ALP")["total_errors"] == 1
    assert list_counts(traces, tag="prod")["list_counts_checked"] == 1
    body = list_counts(traces)
    assert body["list_counts_correct"] == 1
    assert body["worst_steps"][0]["judge_passed"] is True
    assert body["by_kind"]["wrong_list_count"] == 1


def test_endpoint_and_version():
    client = TestClient(create_app(db_path=":memory:"))
    assert client.get("/health").json()["version"] == __version__
    res = client.get("/metrics/list-counts")
    assert res.status_code == 200
    body = res.json()
    assert (body["list_count_error_rate"] is None
            or body["list_counts_checked"] > 0)
    assert client.get("/metrics/list-counts?limit=0").status_code == 422
