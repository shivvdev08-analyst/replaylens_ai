"""Quote-integrity audit (v1.55.0): quotes that are not verbatim."""
from fastapi.testclient import TestClient

from app import __version__
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace
from app.quote_integrity import extract_quotes, quote_integrity

EVIDENCE = ("The policy states customers can request a refund within "
            "30 days of purchase with a receipt.")
ALTERED = ('The policy says: "customers can request a full refund '
           'within 30 days of purchase with a receipt."')
VERBATIM = ('The policy says: "customers can request a refund within '
            '30 days of purchase with a receipt."')


def _trace(steps, agent="rag-agent", tags=(), input_text="refund policy?"):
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


def test_altered_quote_passes_judge_but_not_audit():
    # "full" is inserted inside the quotation marks. Overlap is high
    # and every number is grounded, so the judge passes it; only a
    # verbatim check sees the quote was reworded.
    step = Step(trace_id="t", type=StepType.output, content=ALTERED,
                evidence_chunks=[EVIDENCE])
    result = RuleBasedJudge().judge_step(
        step, request="what is the refund policy?")
    assert result.passed is True
    audit = quote_integrity(
        [_trace([_out(ALTERED, [EVIDENCE], passed=True)])])
    assert audit["verdict"] == "errors_found"
    assert audit["by_kind"]["altered_quote"] == 1
    worst = audit["worst_steps"][0]
    assert worst["judge_passed"] is True
    assert worst["examples"][0]["kind"] == "altered_quote"
    assert worst["examples"][0]["best_source_word_overlap"] >= 0.6


def test_verbatim_and_elided_quotes_are_clean():
    elided = ('The policy says "customers can request a refund ... '
              'with a receipt."')
    audit = quote_integrity([_trace([
        _out(VERBATIM, [EVIDENCE], passed=True),
        _out(elided, [EVIDENCE], passed=True),
    ])])
    assert audit["verdict"] == "clean"
    assert audit["quotes_checked"] == 2
    assert audit["quotes_verbatim"] == 2
    assert audit["quote_error_rate"] == 0.0


def test_quote_from_nowhere_and_no_quotes_rate_is_null():
    invented = ('The CEO said "we will double every salary next '
                'quarter for everyone."')
    audit = quote_integrity(
        [_trace([_out(invented, [EVIDENCE], passed=True)])])
    assert audit["by_kind"]["quote_not_in_sources"] == 1
    assert audit["quote_error_rate"] == 1.0
    # No quotes stated: no denominator, rate null -- not a perfect 0.
    empty = quote_integrity([_trace([_out(
        "Customers can request a refund within 30 days.", [EVIDENCE])])])
    assert empty["verdict"] == "no_quotes"
    assert empty["quote_error_rate"] is None
    assert quote_integrity([])["verdict"] == "no_output_steps"


def test_scare_quotes_skipped_and_blockquotes_checked():
    assert extract_quotes('This is a "premium" plan for teams.') == []
    audit = quote_integrity([_trace([_out(
        "> customers can request a full refund within 30 days\n"
        "That is the policy.", [EVIDENCE])])])
    assert audit["by_kind"]["altered_quote"] == 1
    # Curly quotes count too.
    curly = "It says “customers can request a full refund within 30 days”."
    assert quote_integrity(
        [_trace([_out(curly, [EVIDENCE])])])["total_errors"] == 1


def test_quote_of_user_input_is_verbatim():
    # Quoting the user's own words back is legitimate: the trace
    # input is a recorded source.
    trace = _trace(
        [_out('You asked: "can I get a refund after forty days" -- '
              'the policy allows 30 days.', [EVIDENCE])],
        input_text="can I get a refund after forty days?")
    assert quote_integrity([trace])["verdict"] == "clean"


def test_filters_and_min_words():
    traces = [
        _trace([_out(ALTERED, [EVIDENCE])], agent="alpha", tags=["prod"]),
        _trace([_out(VERBATIM, [EVIDENCE])], agent="beta"),
    ]
    assert quote_integrity(traces, agent_name="ALP")["total_errors"] == 1
    assert quote_integrity(traces, tag="prod")["quotes_checked"] == 1
    # Raising min_words past the quote length checks nothing.
    assert quote_integrity(traces, min_words=20)["verdict"] == "no_quotes"


def test_endpoint_and_version():
    client = TestClient(create_app(db_path=":memory:"))
    assert client.get("/health").json()["version"] == __version__
    res = client.get("/metrics/quote-integrity")
    assert res.status_code == 200
    body = res.json()
    assert body["min_words"] == 4
    assert body["quote_error_rate"] is None or body["quotes_checked"] > 0
    assert client.get(
        "/metrics/quote-integrity?min_words=1").status_code == 422
