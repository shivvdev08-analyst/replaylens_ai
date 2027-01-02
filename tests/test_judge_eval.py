"""Judge evaluation harness (v1.8.0, scores updated v1.10.0): labelled cases, confusion matrix,
per-kind precision/recall, endpoint. Labels are ground truth, including
hard cases the lexical judge is expected to miss — tests pin the honest
score, so improving the judge must update them deliberately."""
from fastapi.testclient import TestClient

from app import __version__
from app.judge import RuleBasedJudge
from app.judge_eval import CASES, EvalCase, evaluate_judge
from app.main import create_app
from app.models import JudgeResult


def test_dataset_is_balanced_and_labelled():
    assert len(CASES) == 20
    assert sum(c.expected_passed for c in CASES) == 10
    assert len({c.name for c in CASES}) == len(CASES)
    assert any(c.name.startswith("hard-") for c in CASES)


def test_rule_judge_score_on_labelled_cases():
    report = evaluate_judge(RuleBasedJudge())
    assert report["judge"] == "rule-based-v6"
    assert report["confusion"] == {"tp": 10, "fp": 1, "fn": 0, "tn": 9}
    assert report["accuracy"] == 0.95
    assert report["precision"] == 0.909
    assert report["recall"] == 1.0
    assert report["f1"] == 0.952
    # The known lexical blind spots stay visible, not hidden.
    # Negation flips are caught since rule-based-v4 and unit
    # conversions since rule-based-v5; the one remaining mismatch is
    # the synonym paraphrase (a false positive).
    assert set(report["mismatches"]) == {"hard-synonym-paraphrase"}
    assert kinds_negation(report) == 1


def kinds_negation(report):
    return report["per_kind"]["negation_mismatch"]["tp"]


def test_per_kind_metrics():
    report = evaluate_judge(RuleBasedJudge())
    kinds = report["per_kind"]
    assert kinds["unsupported_number"]["recall"] == 1.0
    assert kinds["invented_entity"]["tp"] == 2
    assert kinds["invented_entity"]["fn"] == 1  # lowercase invented name
    assert kinds["instruction_violation"]["f1"] == 1.0
    # Number check fires before missing-evidence, so that kind is missed
    # even though the case is correctly flagged overall.
    assert kinds["missing_evidence"]["recall"] == 0.0


class _AlwaysPassJudge:
    name = "always-pass"

    def judge_step(self, step, request=None, instructions=None):
        return JudgeResult(step_id=step.id, passed=True, judge=self.name)


def test_harness_scores_any_judge_and_handles_empty_positive_class():
    cases = [EvalCase("ok", "q?", "answer", ["answer"])]
    report = evaluate_judge(_AlwaysPassJudge(), cases)
    assert report["confusion"] == {"tp": 0, "fp": 0, "fn": 0, "tn": 1}
    assert report["precision"] is None and report["recall"] is None
    assert report["accuracy"] == 1.0


def test_evaluation_endpoint():
    client = TestClient(create_app(seed=False))
    res = client.get("/judge/evaluation")
    assert res.status_code == 200
    body = res.json()
    assert body["judge"] == "rule-based-v6"
    assert body["cases"] == 20
    assert body["confusion"]["tp"] == 10
    assert "synthetic" in body["dataset"]
    assert client.get("/health").json()["version"] == __version__
