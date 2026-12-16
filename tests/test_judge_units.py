"""Unit-aware number support (v1.10.0, rule-based-v5): a number with a
unit is compared as a quantity, so equal durations in different units
support each other and the same number in a different unit does not."""
from app.judge import RuleBasedJudge, unsupported_numbers
from app.models import Step, StepType

EVIDENCE = ["Customers can request a full refund within 30 days of purchase."]


def judge(content, evidence=EVIDENCE):
    step = Step(trace_id="t", type=StepType.output, content=content,
                evidence_chunks=evidence)
    return RuleBasedJudge().judge_step(step, request="What is the refund policy?")


def test_equal_duration_in_different_units_passes():
    result = judge("Customers can request a full refund within 720 hours "
                   "of purchase.")
    assert result.passed, result.flagged_claims
    assert result.judge == "rule-based-v6"


def test_same_number_different_unit_is_flagged():
    # Bare-number matching used to false-pass this: 30 appears in evidence.
    result = judge("Customers can request a full refund within 30 hours "
                   "of purchase.")
    assert not result.passed
    flag = result.flagged_claims[0]
    assert flag.kind == "unsupported_number"
    assert "30 hours" in flag.reason


def test_invented_duration_still_flagged_with_unit_label():
    result = judge("Customers can request a full refund within 90 days "
                   "of purchase.")
    assert not result.passed
    assert "90 days" in result.flagged_claims[0].reason


def test_weeks_and_reverse_conversion():
    assert unsupported_numbers("within 2 weeks", "within 14 days") == []
    assert unsupported_numbers("within 30 days", "within 720 hours") == []
    assert unsupported_numbers("within 1 year", "within 365 days") == []


def test_length_and_mass_dimensions():
    assert unsupported_numbers("1 km away", "1000 meters away") == []
    assert unsupported_numbers("2 kg", "2000 grams") == []
    # Same number, different dimension: not support.
    assert unsupported_numbers("30 kg", "30 days") == ["30 kg"]


def test_ranges_yield_both_endpoints():
    assert unsupported_numbers("5-7 days", "5 to 7 days") == []
    assert unsupported_numbers("5-7 days", "within 7 days") == ["5 days"]


def test_bare_numbers_keep_original_check():
    assert unsupported_numbers("order 42", "order 42 shipped") == []
    assert unsupported_numbers("order 43", "order 42 shipped") == ["43"]


def test_ambiguous_month_is_not_converted():
    # A month is 28-31 days, so it is deliberately not a known unit:
    # "1 month" is not treated as equal to "30 days" (bare 1 is absent).
    assert unsupported_numbers("within 1 month", "within 30 days") == ["1"]
