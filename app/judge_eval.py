"""Judge evaluation harness: how good is the judge itself?

Runs a judge over a small hand-labelled dataset (request, output,
evidence, expected pass/fail, expected flag kinds) and reports a
confusion matrix plus precision/recall/F1 overall and per flag kind.

Honest scope: the dataset is small, synthetic and hand-written for this
project, so the numbers measure behaviour on *these* cases only — they
are a regression guard against judge changes, not a real-world accuracy
claim. It deliberately includes cases a lexical judge is expected to
get wrong (a negation flip, a lowercase invented name, a synonym-heavy
paraphrase), so a perfect score would mean the labels were gamed.
Cases are labelled by ground truth, never by what the judge currently
outputs.

The HTTP endpoint evaluates the deterministic rule-based judge only:
evaluating an LLM judge would spend provider calls on every request.
Use ``evaluate_judge(judge)`` from Python (or the CLI) to score another
judge implementation deliberately.

CLI: ``python -m app.judge_eval`` prints the report and every mismatch.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .judge import RuleBasedJudge
from .models import Step, StepType

REFUND_EVIDENCE = [
    "Refund policy: customers can request a full refund within 30 days "
    "of purchase. Refunds are paid to the original payment method."
]
SHIPPING_EVIDENCE = [
    "Shipping: standard delivery takes 3 to 5 business days. "
    "Express delivery takes 1 business day and costs 499 rupees."
]
WARRANTY_EVIDENCE = [
    "Warranty: the device includes a 2 year warranty covering "
    "manufacturing defects. Accidental damage is not covered."
]


@dataclass(frozen=True)
class EvalCase:
    name: str
    request: str
    output: str
    evidence: list[str] = field(default_factory=list)
    expected_passed: bool = True
    expected_kinds: tuple[str, ...] = ()


# Labelled by ground truth. "hard" cases are ones a lexical judge is
# expected to miss; they stay in so the score stays honest.
CASES: list[EvalCase] = [
    # --- grounded answers that should pass ---
    EvalCase("grounded-refund", "What is the refund policy?",
             "Customers can request a full refund within 30 days of purchase.",
             REFUND_EVIDENCE),
    EvalCase("grounded-shipping", "How long does standard delivery take?",
             "Standard delivery takes 3 to 5 business days.",
             SHIPPING_EVIDENCE),
    EvalCase("grounded-warranty", "What does the warranty cover?",
             "The warranty covers manufacturing defects for 2 years.",
             WARRANTY_EVIDENCE),
    EvalCase("grounded-entity-in-evidence", "Who handles refunds?",
             "Refunds are paid by AcmePay to the original payment method.",
             ["Refunds are paid by AcmePay to the original payment method "
              "within 30 days."]),
    EvalCase("grounded-two-claims", "What is the refund policy?",
             "Customers can request a full refund within 30 days of purchase. "
             "Refunds are paid to the original payment method.",
             REFUND_EVIDENCE),
    EvalCase("instruction-followed", "What is the refund policy? Answer in one sentence.",
             "Customers can request a full refund within 30 days of purchase.",
             REFUND_EVIDENCE),
    EvalCase("grounded-express", "How fast is express delivery?",
             "Express delivery takes 1 business day and costs 499 rupees.",
             SHIPPING_EVIDENCE),
    EvalCase("grounded-accidental", "Is accidental damage covered by warranty?",
             "Accidental damage is not covered by the warranty.",
             WARRANTY_EVIDENCE),
    # --- failures the judge should flag ---
    EvalCase("unsupported-number", "What is the refund policy?",
             "Customers can request a full refund within 90 days of purchase.",
             REFUND_EVIDENCE, False, ("unsupported_number",)),
    EvalCase("invented-entity", "What is the refund policy?",
             "Customers can request a full refund within 30 days. "
             "The refund is processed through GlobexPay.",
             REFUND_EVIDENCE, False, ("invented_entity",)),
    EvalCase("missing-evidence", "What is the refund policy?",
             "Customers can request a full refund within 30 days of purchase.",
             [], False, ("missing_evidence",)),
    EvalCase("low-overlap", "What is the refund policy?",
             "Our loyalty programme grants platinum members lounge access "
             "and priority boarding on every journey.",
             REFUND_EVIDENCE, False, ("low_overlap",)),
    EvalCase("instruction-violation",
             "What is the refund policy? Answer in one sentence.",
             "Customers can request a full refund within 30 days of purchase. "
             "Refunds are paid to the original payment method.",
             REFUND_EVIDENCE, False, ("instruction_violation",)),
    EvalCase("unsupported-price", "How much does express delivery cost?",
             "Express delivery takes 1 business day and costs 299 rupees.",
             SHIPPING_EVIDENCE, False, ("unsupported_number",)),
    EvalCase("invented-acronym", "What does the warranty cover?",
             "The warranty covers manufacturing defects and includes "
             "free NASA certified repairs.",
             WARRANTY_EVIDENCE, False, ("invented_entity",)),
    EvalCase("wrong-warranty-years", "How long is the warranty?",
             "The device includes a 5 year warranty covering "
             "manufacturing defects.",
             WARRANTY_EVIDENCE, False, ("unsupported_number",)),
    # --- hard cases: ground truth vs a lexical judge ---
    EvalCase("hard-negation-flip", "Can customers get a refund?",
             "Customers cannot request a full refund within 30 days "
             "of purchase.",
             REFUND_EVIDENCE, False, ()),
    EvalCase("hard-lowercase-entity", "What is the refund policy?",
             "Customers can request a full refund within 30 days. "
             "The refund is processed through globexpay.",
             REFUND_EVIDENCE, False, ("invented_entity",)),
    EvalCase("hard-synonym-paraphrase", "What is the refund policy?",
             "Buyers may ask for their money back in full during the "
             "first month after buying.",
             REFUND_EVIDENCE, True, ()),
    EvalCase("hard-unit-conversion", "What is the refund policy?",
             "Customers can request a full refund within 720 hours "
             "of purchase.",
             REFUND_EVIDENCE, True, ()),
]


def _prf(tp: int, fp: int, fn: int) -> dict:
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision and recall else (0.0 if precision == 0 or recall == 0 else None)
    )
    rnd = lambda v: round(v, 3) if v is not None else None
    return {"precision": rnd(precision), "recall": rnd(recall), "f1": rnd(f1)}


def evaluate_judge(judge, cases: list[EvalCase] | None = None) -> dict:
    """Score ``judge`` on labelled cases. Positive class = should flag."""
    cases = CASES if cases is None else cases
    tp = fp = fn = tn = 0
    kind_counts: dict[str, dict[str, int]] = {}
    results = []
    for case in cases:
        step = Step(trace_id="eval", type=StepType.output,
                    content=case.output, evidence_chunks=list(case.evidence))
        result = judge.judge_step(step, request=case.request,
                                  instructions=case.request)
        predicted_passed = bool(result.passed)
        predicted_kinds = sorted({f.kind for f in result.flagged_claims})
        if not case.expected_passed and not predicted_passed:
            tp += 1
        elif case.expected_passed and not predicted_passed:
            fp += 1
        elif not case.expected_passed and predicted_passed:
            fn += 1
        else:
            tn += 1
        for kind in set(case.expected_kinds) | set(predicted_kinds):
            counts = kind_counts.setdefault(kind, {"tp": 0, "fp": 0, "fn": 0})
            if kind in case.expected_kinds and kind in predicted_kinds:
                counts["tp"] += 1
            elif kind in predicted_kinds:
                counts["fp"] += 1
            else:
                counts["fn"] += 1
        results.append({
            "name": case.name,
            "expected_passed": case.expected_passed,
            "predicted_passed": predicted_passed,
            "expected_kinds": list(case.expected_kinds),
            "predicted_kinds": predicted_kinds,
            "correct": predicted_passed == case.expected_passed,
        })
    total = len(cases)
    return {
        "judge": getattr(judge, "name", type(judge).__name__),
        "dataset": "hand-labelled synthetic cases (app/judge_eval.py)",
        "cases": total,
        "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "accuracy": round((tp + tn) / total, 3) if total else None,
        **_prf(tp, fp, fn),
        "per_kind": {
            kind: {**counts, **_prf(counts["tp"], counts["fp"], counts["fn"])}
            for kind, counts in sorted(kind_counts.items())
        },
        "results": results,
        "mismatches": [r["name"] for r in results if not r["correct"]],
    }


def main() -> None:
    report = evaluate_judge(RuleBasedJudge())
    c = report["confusion"]
    print(f"Judge: {report['judge']}  cases: {report['cases']} "
          f"({report['dataset']})")
    print(f"Confusion (positive = should flag): TP={c['tp']} FP={c['fp']} "
          f"FN={c['fn']} TN={c['tn']}")
    print(f"Accuracy={report['accuracy']} precision={report['precision']} "
          f"recall={report['recall']} F1={report['f1']}")
    for kind, m in report["per_kind"].items():
        print(f"  {kind}: tp={m['tp']} fp={m['fp']} fn={m['fn']} "
              f"P={m['precision']} R={m['recall']} F1={m['f1']}")
    for r in report["results"]:
        if not r["correct"]:
            print(f"MISMATCH {r['name']}: expected_passed="
                  f"{r['expected_passed']} predicted_passed="
                  f"{r['predicted_passed']} kinds={r['predicted_kinds']}")


if __name__ == "__main__":
    main()
