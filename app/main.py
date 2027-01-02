"""ReplayLens AI API.

Run locally:
    uvicorn app.main:app --reload
Then open http://127.0.0.1:8000/ for the dashboard and /docs for the API.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from fastapi import Body, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from . import __version__
from .alerts import resolve_alert_config, send_flagged_alert
from .auth import ApiKeyMiddleware, resolve_api_key
from .batch_judge import flagged_claim_count, needs_judging, output_steps
from .citations import citations
from .comparison import SORTS, compare_agents
from .dataset_export import dataset_rows, to_jsonl
from .evidence import evidence_utilisation
from .evidence_contradictions import evidence_contradictions
from .evidence_duplicates import evidence_duplicates
from .failures import FAILURE_KINDS, cluster_failures
from .feedback import disagreement_queue, feedback_summary
from .drift import quality_drift
from .flakiness import flakiness
from .instrumentation import instrumentation_coverage
from .judge import RuleBasedJudge
from .judge_eval import evaluate_judge
from .llm_judge import build_judge
from .otel_export import build_otlp_export
from .output_issues import output_issues
from .arithmetic import arithmetic
from .date_claims import date_claims
from .quote_integrity import quote_integrity
from .unit_conversions import unit_conversions
from .comparisons import comparisons
from .ranges import ranges
from .aggregates import aggregates
from .differences import differences
from .proportions import proportions
from .list_counts import list_counts
from .superlatives import superlatives
from .ratios import ratios
from .clock_times import clock_times
from .journeys import journeys
from .interest import interest
from .pricing import pricing
from .geometry import geometry
from .probability import probability
from .percentage_change import percentage_change
from .profit_loss import profit_loss
from .work_time import work_time
from .mixtures import mixtures
from .powers import powers
from .logarithms import logarithms
from .combinatorics import combinatorics
from .trigonometry import trigonometry
from .variance import variance
from .correlation import correlation
from .bayes import bayes
from .sequences import sequences
from .classification import classification
from .regression_metrics import regression_metrics
from .vector_similarity import vector_similarity
from .entropy import entropy
from .kl_divergence import kl_divergence
from .jensen_shannon import jensen_shannon
from .mutual_information import mutual_information
from .softmax import softmax
from .attention import attention
from .convolution import convolution
from .gradient import gradient
from .activation import activation
from .loss import loss
from .batch_norm import batch_norm
from .dropout import dropout
from .adam import adam
from .rmsprop import rmsprop
from .adagrad import adagrad
from .momentum import momentum
from .lr_schedule import lr_schedule
from .weight_decay import weight_decay
from .gradient_clipping import gradient_clipping
from .gradient_accumulation import gradient_accumulation
from .ema import ema
from .lora import lora
from .kv_cache import kv_cache
from .quantization import quantization
from .moe import moe
from .speculative_decoding import speculative_decoding
from .flops import flops
from .chinchilla import chinchilla
from .training_memory import training_memory
from .inference_latency import inference_latency
from .api_cost import api_cost
from .vector_store import vector_store
from .chunking import chunking
from .retrieval import retrieval
from .cross_validation import cross_validation
from .ndcg import ndcg
from .kappa import kappa
from .mcc import mcc
from .roc_auc import roc_auc
from .pr_auc import pr_auc
from .calibration import calibration
from .ab_test import ab_test
from .confidence_interval import confidence_interval
from .sample_size import sample_size
from .statistical_power import statistical_power
from .effect_size import effect_size
from .t_test import t_test
from .anova import anova
from .linear_regression import linear_regression
from .logistic_regression import logistic_regression
from .poisson import poisson
from .binomial import binomial
from .normal import normal
from .exponential import exponential
from .uniform import uniform
from .geometric import geometric
from .negative_binomial import negative_binomial
from .hypergeometric import hypergeometric
from .beta import beta
from .gamma import gamma
from .lognormal import lognormal
from .cauchy import cauchy
from .laplace import laplace
from .gumbel import gumbel
from .pareto import pareto
from .rayleigh import rayleigh
from .student_t import student_t
from .f_distribution import f_distribution
from .triangular import triangular
from .logistic_distribution import logistic_distribution
from .chi_distribution import chi_distribution
from .nakagami import nakagami
from .rice import rice
from .inverse_gaussian import inverse_gaussian
from .levy import levy
from .frechet import frechet
from .log_logistic import log_logistic
from .burr import burr
from .dagum import dagum
from .kumaraswamy import kumaraswamy
from .arcsine import arcsine
from .pert import pert
from .bernoulli import bernoulli
from .rademacher import rademacher
from .skellam import skellam
from .discrete_uniform import discrete_uniform
from .logarithmic import logarithmic
from .erlang import erlang
from .half_normal import half_normal
from .half_logistic import half_logistic
from .half_cauchy import half_cauchy
from .folded_normal import folded_normal
from .truncated_normal import truncated_normal
from .censored_normal import censored_normal
from .rectified_normal import rectified_normal
from .skew_normal import skew_normal
from .two_piece_normal import two_piece_normal
from .generalized_normal import generalized_normal
from .asymmetric_laplace import asymmetric_laplace
from .birnbaum_saunders import birnbaum_saunders
from .inverse_gamma import inverse_gamma
from .generalized_pareto import generalized_pareto
from .lindley import lindley
from .gompertz import gompertz
from .inverse_weibull import inverse_weibull
from .lomax import lomax
from .inverse_rayleigh import inverse_rayleigh
from .half_t import half_t
from .moyal import moyal
from .semicircle import semicircle
from .raised_cosine import raised_cosine
from .zipf import zipf
from .maxwell_boltzmann import maxwell_boltzmann
from .weibull import weibull
from .chi_square import chi_square
from .prompt_injection import prompt_injection
from .step_failures import step_failures
from .otel_import import parse_otlp_import, source_trace_tag
from .models import (
    BatchJudgeCreate,
    FeedbackCreate,
    HumanFeedback,
    RegressionRun,
    RegressionRunCreate,
    RegressionSuiteCreate,
    RegressionTest,
    RegressionTestCreate,
    Step,
    StepCreate,
    Trace,
    TraceCompareCreate,
    TraceCreate,
    PurgeCreate,
    TraceImportCreate,
    TraceTagsUpdate,
)
from .retention import purge_candidates
from .report import build_trace_report
from .redaction import redact_many, redact_text, resolve_redaction
from .regression import original_evidence, run_regression_test
from .regression_health import regression_health
from .step_repeats import step_repeats
from .step_sequence import step_sequence
from .regression_suite import (
    run_regression_suite,
    select_tests,
    unknown_candidate_ids,
)
from .percentiles import distribution, trace_totals
from .postgres_store import PostgresStore
from .quality_gate import evaluate_quality_gate
from .seed import seed_demo
from .step_metrics import step_breakdown
from .tag_summary import SORTS as TAG_SORTS, summarize_tags
from .trace_diff import diff_traces
from .trace_io import build_export, materialize_import
from .trend import BUCKETS, metrics_trend
from .store import SqliteStore, Store

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


def build_store(db_path: str | Path | None = None,
                database_url: str | None = None):
    """Pick the store: PostgreSQL if a database URL is given, else SQLite
    if a path is given, else in-memory (tests)."""
    if database_url:
        return PostgresStore(database_url)
    if db_path:
        return SqliteStore(db_path)
    return Store()


def create_app(seed: bool = True, db_path: str | Path | None = None,
               database_url: str | None = None, judge=None,
               api_key: str | None = None,
               redaction: bool | None = None,
               alert_webhook_url: str | None = None,
               alert_transport=None) -> FastAPI:
    """Build the app.

    Storage, in precedence order: ``database_url`` (PostgreSQL, needs the
    optional psycopg driver), ``db_path`` (SQLite file), or in-memory
    (what the tests use). The module-level app reads REPLAYLENS_DATABASE_URL
    / REPLAYLENS_DB_PATH. The demo trace is seeded only into an empty
    store, so restarts do not duplicate it. ``judge`` defaults to
    build_judge(): rule-based unless REPLAYLENS_JUDGE=llm is configured
    (see app/llm_judge.py), in which case LLM judging falls back to the
    rule-based judge on any provider failure. ``api_key``: None resolves
    REPLAYLENS_API_KEY from the environment/.env (unset = auth disabled,
    the local default); pass "" to force auth off. ``redaction``: None
    resolves REPLAYLENS_REDACTION (on by default); when on, secrets/PII
    in ingested text are replaced with typed placeholders before storage
    (see app/redaction.py). ``alert_webhook_url``: None resolves
    REPLAYLENS_ALERT_WEBHOOK_URL (unset = no alerts); pass "" to force
    alerts off. When set, a judging run that flags a trace POSTs a
    trace_flagged JSON event there, best-effort (see app/alerts.py).
    """
    app = FastAPI(
        title="ReplayLens AI",
        description=(
            "Black-box recorder for AI agents: capture traces, replay steps, "
            "judge groundedness against retrieved evidence, and convert "
            "failures into regression tests. MVP — PostgreSQL, SQLite or "
            "in-memory storage, rule-based judge by default, optional "
            "LLM judge."
        ),
        version=__version__,
    )
    resolved_key = resolve_api_key() if api_key is None else (api_key or None)
    redaction_on = resolve_redaction() if redaction is None else redaction
    if alert_webhook_url is None:
        alert_config = resolve_alert_config()
    elif alert_webhook_url.strip():
        # Explicit URL (tests/callers): validate through the same path.
        alert_config = resolve_alert_config(
            {"REPLAYLENS_ALERT_WEBHOOK_URL": alert_webhook_url})
    else:
        alert_config = None

    def _redact(text: str) -> str:
        return redact_text(text)[0] if redaction_on else text

    def _redact_all(texts: list[str]) -> list[str]:
        return redact_many(texts) if redaction_on else list(texts)
    if resolved_key:
        app.add_middleware(ApiKeyMiddleware, api_key=resolved_key)
    # The Next.js frontend runs on its own dev origin (localhost:3000);
    # allow it (and 127.0.0.1) to call this API from the browser.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:3000",
            "http://127.0.0.1:3000",
        ],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    store = build_store(db_path=db_path, database_url=database_url)
    judge = judge if judge is not None else build_judge()
    if seed and not store.list_traces():
        seed_demo(store)
    app.state.store = store
    app.state.judge = judge
    app.state.alert_config = alert_config

    def _trace_or_404(trace_id: str) -> Trace:
        trace = store.get_trace(trace_id)
        if trace is None:
            raise HTTPException(status_code=404, detail="Trace not found")
        return trace

    def _judge_and_save(trace: Trace) -> Trace:
        """Judge every step of one trace and persist the verdicts."""
        # Relevance is scored against the recorded user input;
        # instruction checks also see prompt steps, where format
        # instructions usually live.
        instructions = "\n".join(
            [trace.input]
            + [s.content for s in trace.steps if s.type.value == "prompt"]
        )
        for step in trace.steps:
            step.judge_result = judge.judge_step(
                step, request=trace.input, instructions=instructions
            )
        flagged = any(
            s.judge_result and s.judge_result.passed is False
            for s in trace.steps
        )
        trace.status = "flagged" if flagged else "passed"
        saved = store.save_trace(trace)
        # Alert only after the verdict is persisted, and never let a
        # broken webhook fail the judging request (send_flagged_alert
        # swallows delivery errors; a passed trace sends nothing).
        send_flagged_alert(alert_config, saved, transport=alert_transport)
        return saved

    @app.get("/health")
    def health() -> dict:
        body = {"ok": True, "service": "replaylens-ai", "version": __version__,
                "judge": judge.name, "store": store.name,
                "auth": "api-key" if resolved_key else "disabled",
                "redaction": "enabled" if redaction_on else "disabled",
                "alerts": "webhook" if alert_config else "disabled"}
        pool_info = getattr(store, "pool_info", None)
        if pool_info is not None:  # PostgreSQL store only
            body["pool"] = pool_info
        return body

    @app.post("/traces", response_model=Trace, status_code=201)
    def create_trace(payload: TraceCreate) -> Trace:
        trace = Trace(
            agent_name=payload.agent_name,
            input=_redact(payload.input),
            status=payload.status,
            # Tags are stored text too: scrub them like other ingestion.
            tags=_redact_all(payload.tags),
        )
        return store.add_trace(trace)

    @app.get("/traces", response_model=list[Trace])
    def list_traces(
        q: str | None = Query(
            default=None,
            description="Case-insensitive substring matched against agent "
            "name, input, step content, evidence, and flagged claims.",
        ),
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent-name substring."
        ),
        status: str | None = Query(
            default=None,
            description="Exact trace status, e.g. completed/passed/flagged.",
        ),
        flagged_only: bool = Query(
            default=False,
            description="Only traces with at least one judged-failed step.",
        ),
        tag: str | None = Query(
            default=None,
            description="Exact tag match (tags are normalised lowercase, "
            "e.g. prod, prompt-v2).",
        ),
        flag_kind: str | None = Query(
            default=None,
            description="Only traces with a flagged claim of exactly this "
            "kind, e.g. invented_entity, unsupported_number, "
            "negation_mismatch (case/spacing-insensitive).",
        ),
        limit: int | None = Query(default=None, ge=1, le=200),
        offset: int = Query(default=0, ge=0),
    ) -> list[Trace]:
        """List traces newest first, optionally searched/filtered/paginated.

        With no parameters this returns every trace, as before.
        """
        traces = store.search_traces(
            q=q, agent_name=agent_name, status=status,
            flagged_only=flagged_only, tag=tag, flag_kind=flag_kind,
        )
        if limit is None:
            return traces[offset:]
        return traces[offset:offset + limit]

    @app.post("/traces/judge-all")
    def judge_all(payload: BatchJudgeCreate | None = None) -> dict:
        """Judge a backlog of traces in one call, oldest first.

        By default only traces with an unjudged output step are judged
        (already-judged traces are skipped, never silently re-judged);
        pass ``only_unjudged: false`` to re-judge everything matching,
        e.g. after a judge upgrade — with an LLM judge configured that
        spends one provider call per output step, hence the ``limit``
        cap (default 50) and the ``remaining_unjudged`` count so a
        backlog can be drained in bounded calls. Traces with no output
        steps are skipped: there is nothing to judge.
        """
        payload = payload or BatchJudgeCreate()
        needle = (payload.agent_name or "").strip().lower()

        def _matching(traces):
            return [
                t for t in traces
                if not needle or needle in t.agent_name.lower()
            ]

        # list_traces is newest first; a backlog drains oldest first.
        considered = _matching(list(reversed(store.list_traces())))
        results = []
        skipped_judged = skipped_no_output = 0
        for trace in considered:
            if not output_steps(trace):
                skipped_no_output += 1
                continue
            if payload.only_unjudged and not needs_judging(trace):
                skipped_judged += 1
                continue
            if len(results) >= payload.limit:
                # Keep scanning so skip counts cover every considered
                # trace; the unjudged remainder is reported separately.
                continue
            judged = _judge_and_save(trace)
            results.append({
                "trace_id": judged.id,
                "agent_name": judged.agent_name,
                "status": judged.status,
                "flagged_claims": flagged_claim_count(judged),
            })
        return {
            "judge": judge.name,
            "only_unjudged": payload.only_unjudged,
            "limit": payload.limit,
            "considered": len(considered),
            "judged": len(results),
            "passed": sum(1 for r in results if r["status"] == "passed"),
            "flagged": sum(1 for r in results if r["status"] == "flagged"),
            "flagged_claims": sum(r["flagged_claims"] for r in results),
            "skipped_already_judged": skipped_judged,
            "skipped_no_output_steps": skipped_no_output,
            "remaining_unjudged": sum(
                1 for t in _matching(store.list_traces())
                if needs_judging(t)
            ),
            "results": results,
        }

    @app.post("/traces/compare")
    def compare_traces(payload: TraceCompareCreate) -> dict:
        """Diff trace B against baseline trace A, step by step.

        Steps align by position; latency/cost deltas are b - a, as
        reported by the agent. Judge fields are null for unjudged steps.
        """
        return diff_traces(
            _trace_or_404(payload.trace_a_id),
            _trace_or_404(payload.trace_b_id),
        )

    @app.post("/traces/import", response_model=Trace, status_code=201)
    def import_trace(payload: TraceImportCreate) -> Trace:
        """Import a trace exported by GET /traces/{id}/export.

        The copy gets fresh trace/step IDs (importing never overwrites
        the original) and, when the file carries judge results, its
        status is recomputed from them rather than trusted.
        """
        try:
            trace = materialize_import(payload)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        # An imported file is exactly where a secret recorded elsewhere
        # would re-enter storage, so it goes through the same scrub.
        trace.input = _redact(trace.input)
        trace.tags = _redact_all(trace.tags)
        for step in trace.steps:
            step.content = _redact(step.content)
            step.evidence_chunks = _redact_all(step.evidence_chunks)
            if step.judge_result:
                for flag in step.judge_result.flagged_claims:
                    flag.claim = _redact(flag.claim)
                    flag.reason = _redact(flag.reason)
        return store.add_trace(trace)

    @app.post("/otel/import", status_code=201)
    def import_otel(payload: dict = Body(...)) -> dict:
        """Import OTLP/JSON spans as ReplayLens traces.

        Accepts the ExportTraceServiceRequest JSON shape an OTel
        Collector receives: spans group by traceId, GenAI operation
        names map to step types, span durations become latency, and
        preceding retrieval content becomes the output step's
        evidence. Re-importing the same traceId is skipped via the
        otel-trace-<id> tag (Collector retries do not duplicate).
        JSON import only -- not a protobuf/gRPC OTLP receiver.
        The whole payload is validated before anything is stored.
        """
        try:
            traces = parse_otlp_import(payload)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        existing_tags = {tag for t in store.list_traces()
                         for tag in t.tags}
        imported, skipped = [], []
        for trace in traces:
            tag = source_trace_tag(trace)
            if tag and tag in existing_tags:
                skipped.append({
                    "source_trace_id": tag.removeprefix("otel-trace-"),
                    "reason": "already imported (otel-trace tag present)",
                })
                continue
            trace.agent_name = _redact(trace.agent_name)
            trace.input = _redact(trace.input)
            trace.tags = _redact_all(trace.tags)
            for step in trace.steps:
                step.content = _redact(step.content)
                step.evidence_chunks = _redact_all(step.evidence_chunks)
                if step.judge_result:
                    for flag in step.judge_result.flagged_claims:
                        flag.claim = _redact(flag.claim)
                        flag.reason = _redact(flag.reason)
            saved = store.add_trace(trace)
            if tag:
                existing_tags.add(tag)
            imported.append({
                "trace_id": saved.id,
                "source_trace_id": (tag or "").removeprefix("otel-trace-"),
                "agent_name": saved.agent_name,
                "status": saved.status,
                "steps": len(saved.steps),
            })
        return {
            "imported": len(imported),
            "skipped_duplicates": len(skipped),
            "traces": imported,
            "skipped": skipped,
        }

    @app.get("/traces/{trace_id}", response_model=Trace)
    def get_trace(trace_id: str) -> Trace:
        return _trace_or_404(trace_id)

    @app.put("/traces/{trace_id}/tags", response_model=Trace)
    def update_trace_tags(trace_id: str,
                          payload: TraceTagsUpdate) -> Trace:
        """Replace a trace's tags (normalised; empty list clears them).

        Lets an operator label a run after the fact — e.g. tag the
        traces from a bad deploy "incident-2026-12" so they can be
        filtered and compared as a group.
        """
        trace = _trace_or_404(trace_id)
        trace.tags = _redact_all(payload.tags)
        return store.save_trace(trace)

    @app.delete("/traces/{trace_id}")
    def delete_trace(trace_id: str) -> dict:
        """Delete one trace and everything derived from it.

        Steps, judge results/feedback, and regression tests/runs made
        from this trace (they copy its input and flagged claims) are
        removed too -- a privacy/retention delete that left copies
        behind would not be a delete. Returns what was removed;
        404 when the trace does not exist (deleting twice is an
        error the caller should see, not a silent success).
        """
        deleted = store.delete_trace(trace_id)
        if deleted is None:
            raise HTTPException(status_code=404, detail="Trace not found")
        return {"deleted": True, **deleted}

    @app.post("/traces/purge")
    def purge_traces(payload: PurgeCreate) -> dict:
        """Retention purge: traces older than ``older_than_days``.

        Dry-run by default -- reports the cutoff and matching trace
        ids and deletes nothing. Pass ``dry_run: false`` to delete
        (each trace cascades like DELETE /traces/{id}); the response
        then carries the removed counts. ``agent_name`` optionally
        narrows to one agent (substring, like trace search).
        """
        cutoff, matched = purge_candidates(
            store.list_traces(),
            older_than_days=payload.older_than_days,
            agent_name=payload.agent_name,
        )
        result = {
            "dry_run": payload.dry_run,
            "older_than_days": payload.older_than_days,
            "agent_name": payload.agent_name,
            "cutoff": cutoff.isoformat(),
            "matched_traces": len(matched),
            "trace_ids": [t.id for t in matched],
            "deleted_traces": 0,
            "deleted_steps": 0,
            "deleted_regression_tests": 0,
            "deleted_regression_runs": 0,
        }
        if not payload.dry_run:
            for trace in matched:
                deleted = store.delete_trace(trace.id)
                if deleted is None:  # raced with another delete
                    continue
                result["deleted_traces"] += 1
                result["deleted_steps"] += deleted["steps"]
                result["deleted_regression_tests"] += (
                    deleted["regression_tests"])
                result["deleted_regression_runs"] += (
                    deleted["regression_runs"])
        return result

    @app.get("/traces/{trace_id}/export")
    def export_trace(trace_id: str) -> dict:
        """Export one trace as a versioned JSON envelope.

        Steps, evidence, latency/cost and judge results included, so a
        failing run can be attached to a bug report and re-imported
        into another ReplayLens with POST /traces/import.
        """
        return build_export(_trace_or_404(trace_id))

    @app.get("/traces/{trace_id}/otel")
    def export_trace_otel(trace_id: str) -> Response:
        """Export one trace as OpenTelemetry OTLP/JSON spans.

        Root span for the run plus one child span per step, judge
        verdict as span status, flagged claims as span events -- the
        payload an OTel Collector's OTLP/HTTP receiver accepts, so the
        run can land in Tempo/Jaeger/Honeycomb. Export only; see
        app/otel_export.py for the mapping and its limits.
        """
        trace = _trace_or_404(trace_id)
        payload = build_otlp_export(trace, app.version)
        return Response(
            content=json.dumps(payload),
            media_type="application/json",
            headers={"Content-Disposition":
                     f'attachment; filename="replaylens-trace-'
                     f'{trace.id}-otlp.json"'})

    @app.get("/traces/{trace_id}/report")
    def trace_report(trace_id: str) -> Response:
        """Markdown incident report for one trace.

        Verdict + flagged claims first, then the step replay with
        evidence and regression coverage -- the version you paste into
        a bug report, unlike the JSON/OTLP machine exports. Stored
        (redacted) text; unjudged traces say so. See app/report.py.
        """
        trace = _trace_or_404(trace_id)
        markdown = build_trace_report(trace, store.list_regression_tests())
        return Response(
            content=markdown,
            media_type="text/markdown; charset=utf-8",
            headers={"Content-Disposition":
                     f'attachment; filename="replaylens-trace-'
                     f'{trace.id}-report.md"'})

    @app.post("/traces/{trace_id}/steps", response_model=Step, status_code=201)
    def add_step(trace_id: str, payload: StepCreate) -> Step:
        _trace_or_404(trace_id)
        data = payload.model_dump()
        data["content"] = _redact(data["content"])
        data["evidence_chunks"] = _redact_all(data["evidence_chunks"])
        step = Step(trace_id=trace_id, **data)
        added = store.add_step(trace_id, step)
        assert added is not None  # trace existence checked above
        return added

    @app.post("/traces/{trace_id}/judge", response_model=Trace)
    def judge_trace(trace_id: str) -> Trace:
        return _judge_and_save(_trace_or_404(trace_id))

    def _judged_step_or_error(trace_id: str, step_id: str):
        trace = _trace_or_404(trace_id)
        step = next((s for s in trace.steps if s.id == step_id), None)
        if step is None:
            raise HTTPException(status_code=404, detail="Step not found")
        if step.judge_result is None or step.judge_result.passed is None:
            # There is no verdict to agree or disagree with yet.
            raise HTTPException(
                status_code=422,
                detail="Step has no judge verdict to label; judge the "
                "trace first",
            )
        return trace, step

    @app.post(
        "/traces/{trace_id}/steps/{step_id}/feedback", response_model=Step
    )
    def label_step_feedback(
        trace_id: str, step_id: str, payload: FeedbackCreate
    ) -> Step:
        """Record whether a human agrees with this step's judge verdict.

        One label per verdict (posting again replaces it); re-judging
        clears it, since the human labelled the old verdict. The note
        goes through the same secret/PII redaction as other ingestion.
        Agreement stats land in /metrics as ``human_feedback``.
        """
        trace, step = _judged_step_or_error(trace_id, step_id)
        step.judge_result.human_feedback = HumanFeedback(
            verdict=payload.verdict, note=_redact(payload.note)
        )
        store.save_trace(trace)
        return step

    @app.delete(
        "/traces/{trace_id}/steps/{step_id}/feedback", response_model=Step
    )
    def clear_step_feedback(trace_id: str, step_id: str) -> Step:
        """Remove the human label from a step's judge verdict."""
        trace, step = _judged_step_or_error(trace_id, step_id)
        step.judge_result.human_feedback = None
        store.save_trace(trace)
        return step

    @app.post(
        "/traces/{trace_id}/regression-test",
        response_model=RegressionTest,
        status_code=201,
    )
    def create_regression_test(
        trace_id: str, payload: RegressionTestCreate | None = None
    ) -> RegressionTest:
        trace = _trace_or_404(trace_id)
        # Judge first if needed so flagged claims are known. Re-fetch after
        # judging: with a persistent store the judged copy is a new object.
        if any(s.judge_result is None for s in trace.steps):
            trace = judge_trace(trace_id)
        flagged_claims = [
            flag.claim
            for step in trace.steps
            if step.judge_result
            for flag in step.judge_result.flagged_claims
        ]
        payload = payload or RegressionTestCreate()
        test = RegressionTest(
            trace_id=trace.id,
            agent_name=trace.agent_name,
            input=trace.input,
            expected_behavior=(
                _redact(payload.expected_behavior)
                if payload.expected_behavior else None
            ) or (
                "Agent answer must be fully supported by retrieved evidence; "
                "it must not repeat the flagged unsupported claim(s)."
            ),
            judge_criteria=(
                _redact(payload.judge_criteria)
                if payload.judge_criteria else None
            ) or (
                "Every claim in the output is supported by retrieved evidence "
                "(configured judge: no flagged claims, groundedness pass)."
            ),
            flagged_claims=flagged_claims,
        )
        return store.add_regression_test(test)

    @app.get("/regression-tests/health")
    def regression_tests_health(
        stale_days: int = Query(
            default=30, ge=1, le=3650,
            description="Days since last passing run before stale."),
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        limit: int = Query(default=20, ge=1, le=100,
                           description="Attention list size, worst first."),
    ) -> dict:
        """Regression-suite health: never-run, failing, stale, healthy.

        A saved failure test only guards anything if it is re-run:
        never-run proves nothing, a latest-run failure is an open bug,
        and a pass older than stale_days says nothing about today's
        prompt/model. Counts use never_run > failing > stale > healthy
        priority so they sum to the test total; no tests is its own
        verdict, never healthy.
        """
        return regression_health(
            store.list_regression_tests(), store.list_regression_runs(),
            stale_days=stale_days, agent_name=agent_name, limit=limit)

    @app.get("/regression-tests", response_model=list[RegressionTest])
    def list_regression_tests() -> list[RegressionTest]:
        return store.list_regression_tests()

    def _regression_test_or_404(test_id: str) -> RegressionTest:
        test = store.get_regression_test(test_id)
        if test is None:
            raise HTTPException(
                status_code=404, detail="Regression test not found"
            )
        return test

    @app.post(
        "/regression-tests/{test_id}/run",
        response_model=RegressionRun,
        status_code=201,
    )
    def run_regression(
        test_id: str, payload: RegressionRunCreate
    ) -> RegressionRun:
        """Verify a candidate answer against a regression test.

        ReplayLens does not call the agent; the caller supplies the
        candidate answer. Evidence defaults to the original trace's
        output-step evidence unless explicitly supplied. The run passes
        only if the configured judge passes the candidate and it repeats
        none of the originally flagged claims. Runs are persisted.
        """
        test = _regression_test_or_404(test_id)
        evidence = (
            payload.evidence_chunks
            if payload.evidence_chunks is not None
            else original_evidence(store.get_trace(test.trace_id))
        )
        run = run_regression_test(
            test, _redact(payload.content), _redact_all(evidence), judge)
        return store.add_regression_run(run)

    @app.post("/regression-tests/run-all")
    def run_regression_suite_endpoint(
        payload: RegressionSuiteCreate | None = None,
    ) -> dict:
        """Run the regression suite in one call (the CI question).

        Candidates are supplied per test id; ReplayLens does not call
        the agent. Every run is persisted like a single-test run. A
        selected test with no candidate is skipped and the suite is
        incomplete (never passed); candidate ids matching no selected
        test are rejected with 422 before anything runs.
        """
        payload = payload or RegressionSuiteCreate()
        selected = select_tests(
            store.list_regression_tests(), payload.agent_name)
        unknown = unknown_candidate_ids(selected, payload.candidates)
        if unknown:
            raise HTTPException(
                status_code=422,
                detail=(
                    "Candidate(s) for unknown or unselected regression "
                    f"test id(s): {', '.join(unknown)}; nothing was run"
                ),
            )
        return run_regression_suite(
            selected,
            payload.candidates,
            evidence_for=lambda test: original_evidence(
                store.get_trace(test.trace_id)),
            judge=judge,
            redact=_redact,
            redact_all=_redact_all,
            persist=store.add_regression_run,
        )

    @app.get(
        "/regression-tests/{test_id}/runs",
        response_model=list[RegressionRun],
    )
    def list_regression_runs(test_id: str) -> list[RegressionRun]:
        _regression_test_or_404(test_id)
        return store.list_regression_runs(test_id)

    @app.get("/metrics")
    def metrics() -> dict:
        def _avg_score(steps, field):
            # None scores (not applicable) are excluded, never averaged
            # as 0 or 1; null when nothing was scored.
            values = [
                getattr(s.judge_result, field) for s in steps
                if s.judge_result
                and getattr(s.judge_result, field) is not None
            ]
            return round(sum(values) / len(values), 3) if values else None

        traces = store.list_traces()
        steps = [s for t in traces for s in t.steps]
        judged = [
            s for s in steps
            if s.judge_result and s.judge_result.passed is not None
        ]
        flagged_steps = [
            s for s in judged if s.judge_result and s.judge_result.passed is False
        ]
        total_latency = sum(s.latency_ms for s in steps)
        total_cost = sum(s.cost for s in steps)
        return {
            "total_traces": len(traces),
            "total_steps": len(steps),
            "judged_output_steps": len(judged),
            "flagged_steps": len(flagged_steps),
            "pass_rate": (
                round((len(judged) - len(flagged_steps)) / len(judged), 3)
                if judged else None
            ),
            "avg_groundedness": _avg_score(judged, "groundedness_score"),
            "avg_relevance": _avg_score(judged, "relevance_score"),
            "avg_instruction_following": _avg_score(
                judged, "instruction_following_score"
            ),
            "avg_latency_ms_per_step": (
                round(total_latency / len(steps), 1) if steps else 0
            ),
            "total_cost_usd": round(total_cost, 6),
            "avg_cost_per_trace_usd": (
                round(total_cost / len(traces), 6) if traces else 0
            ),
            # Per-trace totals: averages hide the slow/expensive tail,
            # so report p50/p95/p99 too (nulls when nothing recorded;
            # step-less traces excluded, not counted as 0 ms runs).
            "latency_ms_per_trace": distribution(
                trace_totals(traces, "latency_ms"), ndigits=1
            ),
            "cost_usd_per_trace": distribution(
                trace_totals(traces, "cost"), ndigits=6
            ),
            # Human labels on judge verdicts: agreement rate is null
            # until someone labels a step (see app/feedback.py).
            "human_feedback": feedback_summary(traces),
            "regression_tests": len(store.list_regression_tests()),
            "regression_runs": len(store.list_regression_runs()),
            "regression_runs_passed": sum(
                1 for r in store.list_regression_runs() if r.passed
            ),
            "failure_types": {
                # Total kept for compatibility; kinds break it down.
                "unsupported_claim": sum(
                    len(s.judge_result.flagged_claims)
                    for s in flagged_steps
                    if s.judge_result
                ),
                **{
                    kind: sum(
                        1
                        for s in flagged_steps
                        if s.judge_result
                        for f in s.judge_result.flagged_claims
                        if f.kind == kind
                    )
                    for kind in (
                        "invented_entity", "unsupported_number",
                        "missing_evidence", "low_overlap", "low_relevance",
                        "instruction_violation", "negation_mismatch",
                        "llm_flagged",
                    )
                },
            },
        }



    @app.get("/metrics/steps")
    def metrics_steps(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Slowest/most-expensive steps."),
    ) -> dict:
        """Where latency and cost go, by step type.

        Per-type counts, totals, shares, p50/p95/p99 and judged/flagged
        counts, plus the slowest and most expensive individual steps
        with their share of their own trace. Values are as reported by
        the agent; shares are null when the total is zero.
        """
        return step_breakdown(store.list_traces(), agent_name=agent_name,
                              tag=tag, limit=limit)

    @app.get("/metrics/evidence")
    def metrics_evidence(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Most-unused-evidence steps."),
    ) -> dict:
        """Retrieved evidence vs evidence visibly used in answers.

        A chunk counts as used when at least two of its content tokens
        appear in the answer (one for very short chunks) -- a lexical
        tuning signal for top-k/reranking, not semantic proof.
        Utilisation is null when no evidence was retrieved; steps with
        no evidence are counted separately.
        """
        return evidence_utilisation(store.list_traces(),
                                    agent_name=agent_name, tag=tag,
                                    limit=limit)

    @app.get("/metrics/evidence-duplicates")
    def metrics_evidence_duplicates(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps / duplicated chunks."),
        threshold: float = Query(
            default=0.9, ge=0.5, le=1.0,
            description="Near-duplicate token Jaccard cutoff."),
    ) -> dict:
        """Duplicate evidence within one answer's retrieved chunks.

        A later chunk repeating an earlier chunk in the same output
        step (exact after case/whitespace/punctuation folding, or
        near-duplicate at the Jaccard threshold) is redundant: both
        copies sat in the same context. The same chunk across
        different traces is normal reuse and never counts. Rates are
        null when no evidence was retrieved.
        """
        return evidence_duplicates(store.list_traces(),
                                   agent_name=agent_name, tag=tag,
                                   limit=limit, threshold=threshold)

    @app.get("/metrics/evidence-contradictions")
    def metrics_evidence_contradictions(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        min_overlap: float = Query(
            default=0.5, ge=0.3, le=1.0,
            description="Token containment before two evidence "
                        "sentences count as the same statement."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Evidence contradictions: retrieved chunks disagreeing.

        The judge checks an answer against the union of its chunks,
        so an answer quoting either side of a conflict (30 days vs
        14 days, can vs cannot) can pass. This compares sentences
        across chunks of one output step for negation and quantity
        conflicts -- a knowledge-base review queue, not an agent
        verdict. Rate is null when no step carried 2+ chunks.
        """
        return evidence_contradictions(
            store.list_traces(), agent_name=agent_name, tag=tag,
            min_overlap=min_overlap, limit=limit)

    @app.get("/metrics/output-issues")
    def metrics_output_issues(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        min_sentence_repeats: int = Query(
            default=3, ge=2, le=100,
            description="Repeats of one sentence before it counts "
                        "as a generation loop."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Degenerate outputs: useless answers with no false claim.

        Empty outputs, placeholders inside grounded text, and repeated
        grounded sentences pass the judge cleanly; a bare refusal flags
        only as low_overlap/low_relevance, misnaming the problem. This
        scans output steps for empty/refusal/placeholder_leak/
        error_leak/repeated_sentence and reports the actual kind, with
        evidence count and judge verdict per worst step (refusing
        despite retrieved evidence is the suspicious case). Rate is
        null when no output steps were recorded.
        """
        return output_issues(store.list_traces(), agent_name=agent_name,
                             tag=tag,
                             min_sentence_repeats=min_sentence_repeats,
                             limit=limit)

    @app.get("/metrics/step-failures")
    def metrics_step_failures(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Tool/retrieval failures and what happened next.

        The judge checks the answer against evidence and cannot see a
        timed-out tool call or empty retrieval before it -- an agent
        answering from memory can pass judging on a broken data path.
        Scans tool/retrieval steps for failure markers and classifies
        each as recovered_retry, answered_after_failure (suspicious,
        especially when the answer passed judging), or
        no_output_after_failure. Rate is null with no work steps.
        """
        return step_failures(store.list_traces(), agent_name=agent_name,
                             tag=tag, limit=limit)

    @app.get("/metrics/citations")
    def metrics_citations(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Citation integrity: references that point at nothing.

        A dangling [3] (one chunk attached), a citation with no
        evidence at all, or a URL found nowhere in evidence/input/
        prompt makes an answer look sourced when it is not. The judge
        strips markers before claim checks (a valid [1] must not
        false-flag as an unsupported number), so these can pass
        judging -- worst steps show the judge verdict. This verifies
        references resolve, not that the cited chunk supports its
        sentence. Rate is null with no output steps.
        """
        return citations(store.list_traces(), agent_name=agent_name,
                         tag=tag, limit=limit)

    @app.get("/metrics/prompt-injection")
    def metrics_prompt_injection(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst sources to return."),
    ) -> dict:
        """Prompt injection: instructions hiding in untrusted content.

        Retrieved chunks and tool output are data, but they share the
        context window with instructions, so a poisoned document can
        steer the agent -- and the judge checks the answer against
        that same evidence, so obeying it can look grounded. Scans
        evidence/retrieval/tool text only (prompt steps and trace
        input are legitimate instruction sources) for override,
        role-impersonation, exfiltration, action, secrecy and
        dictated-reply shapes, and reports whether a later answer
        echoed a dictated payload. Rate is null when no untrusted
        sources were recorded.
        """
        return prompt_injection(store.list_traces(),
                                agent_name=agent_name, tag=tag,
                                limit=limit)

    @app.get("/metrics/arithmetic")
    def metrics_arithmetic(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Arithmetic: grounded numbers, wrong computation.

        The judge checks numbers against evidence but never
        recomputes them, so "30 + 12 = 45 seats" passes judging
        whenever 45 appears somewhere in the evidence. Stated
        expressions (normal precedence), percent-of, percent change,
        parts totals and share splits are recomputed; rounding to
        the decimals shown is honoured and approximate claims get 5%
        tolerance. Correct claims are counted, so the claim error
        rate is null when no arithmetic was stated.
        """
        return arithmetic(store.list_traces(), agent_name=agent_name,
                          tag=tag, limit=limit)

    @app.get("/metrics/date-claims")
    def metrics_date_claims(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Date claims: grounded dates, wrong calendar.

        The judge checks numbers against evidence but never consults
        a calendar, so "Thursday, 18 December 2026" passes judging
        when the evidence grounds the date -- even though it is a
        Friday. Weekday-next-to-date, nonexistent dates (31
        February), day/week offsets and durations between dates are
        recomputed; correct claims are counted, so the claim error
        rate is null when no checkable date claim was stated.
        """
        return date_claims(store.list_traces(), agent_name=agent_name,
                           tag=tag, limit=limit)

    @app.get("/metrics/quote-integrity")
    def metrics_quote_integrity(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        min_words: int = Query(
            default=4, ge=2, le=20,
            description="Minimum quoted words to check (skips scare quotes)."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Quote integrity: quotation marks promise verbatim words.

        The judge checks word overlap, not verbatim quotation, so a
        quote reworded from the evidence ("a full refund" where the
        policy never says "full") passes judging. Double-quoted spans
        and blockquote lines are checked verbatim (ellipsis fragments
        each verbatim) against recorded sources: evidence, input, and
        prompt/retrieval/tool text. Verbatim quotes are counted, so
        the rate is null when no quote was stated.
        """
        return quote_integrity(store.list_traces(),
                               agent_name=agent_name, tag=tag,
                               min_words=min_words, limit=limit)

    @app.get("/metrics/unit-conversions")
    def metrics_unit_conversions(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Unit conversions: grounded numbers, wrong conversion.

        The judge checks that numbers appear in evidence, never that
        a conversion between them is right, so "10 km, which is 5
        miles" passes judging when both numbers are grounded.
        Stated conversions (length, mass, volume, time, speed,
        temperature) are recomputed from exact factors; tolerance
        honours the decimals shown and widens for about/roughly/≈.
        Correct conversions are counted, so the rate is null when
        none was stated.
        """
        return unit_conversions(store.list_traces(),
                                agent_name=agent_name, tag=tag,
                                limit=limit)

    @app.get("/metrics/comparisons")
    def metrics_comparisons(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Comparisons: grounded numbers, wrong comparison.

        The judge checks that numbers appear in evidence, never how
        they compare, so "2 hours is shorter than 90 minutes"
        passes judging when both numbers are grounded. Stated
        comparisons and ratios (twice, N times, N% more/less) are
        recomputed, converting units with exact factors; claiming
        strictly more/less for equal quantities is wrong. Correct
        comparisons are counted, so the rate is null when none was
        stated.
        """
        return comparisons(store.list_traces(),
                           agent_name=agent_name, tag=tag,
                           limit=limit)

    @app.get("/metrics/ranges")
    def metrics_ranges(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Ranges: grounded numbers, wrong interval.

        The judge checks that numbers appear in evidence, never
        where they sit in an interval, so "15 seats is between 20
        and 30 seats" passes judging whenever the numbers are
        grounded. Stated ranges are recomputed: membership
        (between/within inclusive, strictly between excludes the
        ends), bounds stated high-to-low, span and midpoint, with
        unit conversion. Correct ranges are counted, so the rate
        is null when none was stated.
        """
        return ranges(store.list_traces(),
                      agent_name=agent_name, tag=tag, limit=limit)

    @app.get("/metrics/aggregates")
    def metrics_aggregates(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Aggregates: grounded numbers, wrong summary statistic.

        The judge checks that numbers appear in evidence, never how
        they summarise, so "the average of 10, 20 and 90 is 30"
        passes judging whenever 30 is grounded. Stated aggregates
        (average/median/mode/total/maximum/minimum of a listed set)
        are recomputed with unit conversion. Correct aggregates are
        counted, so the rate is null when none was stated.
        """
        return aggregates(store.list_traces(),
                          agent_name=agent_name, tag=tag, limit=limit)

    @app.get("/metrics/differences")
    def metrics_differences(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Differences: grounded numbers, wrong gap between them.

        The judge checks that numbers appear in evidence, never
        the gap, so "the difference between 100 seats and 60 seats
        is 30 seats" passes judging whenever 30 is grounded.
        Stated differences (between/gap-of, D more/less than,
        exceeds/falls short by) are recomputed with unit
        conversion; direction counts for excess/shortfall.
        Correct differences are counted, so the rate is null when
        none was stated.
        """
        return differences(store.list_traces(),
                           agent_name=agent_name, tag=tag, limit=limit)

    @app.get("/metrics/proportions")
    def metrics_proportions(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Proportions: grounded numbers, wrong share of the whole.

        The judge checks that numbers appear in evidence, never
        the share they make, so "3 out of 4 is 50%" passes judging
        whenever 50 is grounded. Stated proportions (out-of/in
        counts, fractions, percent-as-fraction) are recomputed as
        part/whole; a part larger than its whole is impossible.
        Correct proportions are counted, so the rate is null when
        none was stated.
        """
        return proportions(store.list_traces(),
                           agent_name=agent_name, tag=tag, limit=limit)

    @app.get("/metrics/list-counts")
    def metrics_list_counts(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """List counts: grounded numbers, miscounted list.

        The judge checks that numbers appear in evidence, never
        counts the list, so "3 tiers: Basic, Standard, Premium
        and Enterprise" passes judging whenever 3 is grounded.
        Stated counts (digits or spelled out) are recounted
        against their inline, bullet or numbered enumeration;
        a numbered list starting at 1 that skips or repeats a
        number is a numbering error. Correct lists are counted,
        so the rate is null when none was stated.
        """
        return list_counts(store.list_traces(),
                           agent_name=agent_name, tag=tag, limit=limit)

    @app.get("/metrics/superlatives")
    def metrics_superlatives(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Superlatives: grounded numbers, wrong "largest".

        The judge checks that numbers appear in evidence, never
        orders them, so "60 seats is the largest of 60, 100 and 40
        seats" passes judging whenever the numbers are grounded.
        Stated superlatives and ordinal rankings are recomputed
        against the set the answer itself states; a tied extreme
        claimed as the unique one is tied_superlative. Correct
        claims are counted, so the rate is null when none was
        stated.
        """
        return superlatives(store.list_traces(),
                            agent_name=agent_name, tag=tag, limit=limit)

    @app.get("/metrics/ratios")
    def metrics_ratios(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Ratios: grounded numbers, wrong ratio.

        The judge checks that numbers appear in evidence, never
        divides them, so "the ratio of 30 boys to 10 girls is 2:1"
        passes judging whenever the terms are grounded. Stated
        ratios are recomputed exactly; an equivalent unreduced
        ratio is clean unless claimed as "simplifies to"
        (not_simplest), and stated ratio splits of a total are
        recomputed part by part. Correct claims are counted, so
        the rate is null when none was stated.
        """
        return ratios(store.list_traces(),
                      agent_name=agent_name, tag=tag, limit=limit)

    @app.get("/metrics/clock-times")
    def metrics_clock_times(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Clock times: grounded times, wrong clock arithmetic.

        The judge checks that numbers appear in evidence, never
        does clock arithmetic, so "from 9:30 am to 11:15 am lasts
        2 hours 15 minutes" passes judging whenever its numbers
        are grounded. Stated durations, end/start times and
        12h/24h conversions are recomputed (overnight spans wrap
        past midnight); impossible times are flagged. Correct
        claims are counted, so the rate is null when none was
        stated.
        """
        return clock_times(store.list_traces(),
                           agent_name=agent_name, tag=tag, limit=limit)


    @app.get("/metrics/journeys")
    def metrics_journeys(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Journeys: grounded numbers, wrong speed/distance/time.

        The judge checks that numbers appear in evidence, never
        divides distance by speed, so "120 km at 40 km/h takes
        2 hours" passes judging whenever its numbers are grounded.
        Stated journey claims are recomputed as distance = speed x
        time with exact unit conversion; impossible journeys (zero
        speed, zero time) are flagged. Correct claims are counted,
        so the rate is null when none was stated.
        """
        return journeys(store.list_traces(),
                        agent_name=agent_name, tag=tag, limit=limit)

    @app.get("/metrics/interest")
    def metrics_interest(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Interest: grounded numbers, wrong interest maths.

        The judge checks that numbers appear in evidence, never
        applies an interest formula, so "simple interest on 10000
        at 5% per year for 2 years is 800" passes judging whenever
        its numbers are grounded. Stated simple/compound interest
        and total-amount claims are recomputed from principal,
        annual rate and time; negative interest at a positive
        rate is impossible. Correct claims are counted, so the
        rate is null when none was stated.
        """
        return interest(store.list_traces(),
                        agent_name=agent_name, tag=tag, limit=limit)

    @app.get("/metrics/pricing")
    def metrics_pricing(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Pricing: grounded numbers, wrong discount/tax maths.

        The judge checks that numbers appear in evidence, never
        applies a percentage to a price, so "a 20% discount on
        1000 means you pay 850" passes judging whenever its
        numbers are grounded. Stated discount/tax amounts and
        final prices are recomputed from price and rate; a
        discount above 100% is impossible. Correct claims are
        counted, so the rate is null when none was stated.
        """
        return pricing(store.list_traces(),
                       agent_name=agent_name, tag=tag, limit=limit)

    @app.get("/metrics/geometry")
    def metrics_geometry(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Geometry: grounded numbers, wrong area/perimeter maths.

        The judge checks that numbers appear in evidence, never
        applies a geometry formula, so "a rectangle 5 metres by
        4 metres has an area of 25 square metres" passes judging
        whenever its numbers are grounded. Stated rectangle/
        square/triangle/circle area, perimeter and circumference
        claims are recomputed with exact length-unit conversion;
        triangle sides violating the triangle inequality are
        impossible. Correct claims are counted, so the rate is
        null when none was stated.
        """
        return geometry(store.list_traces(),
                        agent_name=agent_name, tag=tag, limit=limit)

    @app.get("/metrics/probability")
    def metrics_probability(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Probability: grounded numbers, wrong probability maths.

        The judge checks that numbers appear in evidence, never
        divides favourable by total outcomes, so "3 favourable
        outcomes out of 10 total outcomes, the probability is 40%"
        passes judging whenever its numbers are grounded. Stated
        favourable/total, complement, independent-event both and
        mutually-exclusive either claims are recomputed; a
        probability above 100% is impossible. Correct claims are
        counted, so the rate is null when none was stated.
        """
        return probability(store.list_traces(),
                           agent_name=agent_name, tag=tag, limit=limit)

    @app.get("/metrics/percentage-change")
    def metrics_percentage_change(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Percentage change: grounded numbers, wrong-base percent.

        The judge checks that numbers appear in evidence, never
        divides the change by the starting value, so "grew from
        80 to 100, a 20% increase" passes judging whenever its
        numbers are grounded -- the increase is 25%. Stated
        from-to, increased-by and more/less-than claims are
        recomputed; a claimed increase when the value fell is
        the wrong direction, and a change from zero or a
        decrease above 100% to a non-negative value is
        impossible. Correct claims are counted, so the rate is
        null when none was stated.
        """
        return percentage_change(store.list_traces(),
                                 agent_name=agent_name, tag=tag,
                                 limit=limit)

    @app.get("/metrics/profit-loss")
    def metrics_profit_loss(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Profit/loss: grounded prices, wrong profit maths.

        The judge checks that numbers appear in evidence, never
        subtracts cost from selling price, so "bought for 800 and
        sold for 1000, so the profit is 20%" passes judging
        whenever its numbers are grounded -- the profit percent
        is 25%, 20% is the margin. Stated profit/loss amount and
        percent, margin and markup claims giving both prices are
        recomputed; a profit claimed on a loss-making sale is the
        wrong direction, and a margin or loss percent above 100%
        is impossible. Correct claims are counted, so the rate is
        null when none was stated.
        """
        return profit_loss(store.list_traces(),
                           agent_name=agent_name, tag=tag, limit=limit)

    @app.get("/metrics/work-time")
    def metrics_work_time(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Work-and-time: grounded times, wrong work rates.

        The judge checks that numbers appear in evidence, never
        adds work rates, so "alone in 10 days and alone in 15
        days, together in 5 days" passes judging whenever its
        numbers are grounded -- rates add (1/10 + 1/15 = 1/6),
        so together takes 6 days. Stated together, efficiency,
        percent-done/remaining and worker-count claims are
        recomputed; together slower than the fastest alone is
        impossible. Correct claims are counted, so the rate is
        null when none was stated.
        """
        return work_time(store.list_traces(),
                         agent_name=agent_name, tag=tag, limit=limit)

    @app.get("/metrics/mixtures")
    def metrics_mixtures(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Mixtures: grounded volumes, wrong concentration maths.

        The judge checks that numbers appear in evidence, never
        weights by volume, so "30 litres at 10% plus 10 litres
        at 20% gives 15%" passes judging whenever its numbers
        are grounded -- the plain average is wrong, the
        volume-weighted mixture is 12.5%. Stated mixture,
        dilution, pure-addition and solute-amount claims are
        recomputed; a mixture stronger than its strongest
        ingredient is impossible. Correct claims are counted,
        so the rate is null when none was stated.
        """
        return mixtures(store.list_traces(),
                        agent_name=agent_name, tag=tag, limit=limit)

    @app.get("/metrics/powers")
    def metrics_powers(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Powers & roots: grounded numbers, wrong exponent maths.

        The judge checks that numbers appear in evidence, never
        raises a number to a power, so "2 to the power of 10 is
        512" passes judging whenever its numbers are grounded --
        2^10 is 1024. Stated power, squared/cubed and root claims
        are recomputed; 0 to a negative power and an even root of
        a negative number are impossible. Correct claims are
        counted, so the rate is null when none was stated.
        """
        return powers(store.list_traces(),
                      agent_name=agent_name, tag=tag, limit=limit)

    @app.get("/metrics/logarithms")
    def metrics_logarithms(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Logarithms: grounded numbers, wrong log maths.

        The judge checks that numbers appear in evidence, never
        takes a logarithm, so "log base 2 of 8 is 4" passes
        judging whenever its numbers are grounded -- log2(8) is
        3. Stated log/ln claims are recomputed; log of zero or a
        negative number and base 1 are impossible, and bare
        log(x) is skipped as ambiguous. Correct claims are
        counted, so the rate is null when none was stated.
        """
        return logarithms(store.list_traces(),
                          agent_name=agent_name, tag=tag, limit=limit)

    @app.get("/metrics/combinatorics")
    def metrics_combinatorics(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Combinatorics: grounded numbers, wrong counting maths.

        The judge checks that numbers appear in evidence, never
        counts arrangements, so "5 factorial is 100" passes
        judging whenever its numbers are grounded -- 5! is 120,
        and 10 choose 3 is 120, not 720 (that is 10P3, where
        order matters). Stated factorial/combination/permutation
        claims are recomputed exactly; 0! is 1, choosing more
        than is available gives 0 ways, and a negative count is
        impossible. Correct claims are counted, so the rate is
        null when none was stated.
        """
        return combinatorics(store.list_traces(),
                             agent_name=agent_name, tag=tag,
                             limit=limit)

    @app.get("/metrics/trigonometry")
    def metrics_trigonometry(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Trigonometry: grounded numbers, wrong trig maths.

        The judge checks that numbers appear in evidence, never
        takes a sine, so "sin 30 degrees is 0.6" passes judging
        whenever its numbers are grounded -- sin 30 degrees is
        0.5, cos 90 degrees is 0, tan 45 degrees is 1, and
        tan 90 degrees is undefined. Stated sin/cos/tan/sec/
        csc/cot claims are recomputed; angles must carry a unit
        (degrees, radians or a pi fraction), a bare sin(30) is
        ambiguous and skipped. Correct claims are counted, so
        the rate is null when none was stated.
        """
        return trigonometry(store.list_traces(),
                            agent_name=agent_name, tag=tag,
                            limit=limit)


    @app.get("/metrics/variance")
    def metrics_variance(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Variance: grounded numbers, wrong spread maths.

        The judge checks that numbers appear in evidence, never
        squares a deviation, so "population variance of 2, 4, 4,
        4, 5, 5, 7 and 9 is 5" passes judging whenever its
        numbers are grounded -- it is 4 (sample 4.571429), its
        population standard deviation is 2, and the z-score of
        70 with mean 50 and standard deviation 10 is 2, not 3.
        Stated population/sample variance and standard
        deviation, the variance <-> standard-deviation relation
        and z-scores are recomputed; an unqualified variance is
        accepted under either convention. Correct claims are
        counted, so the rate is null when none was stated.
        """
        return variance(store.list_traces(),
                        agent_name=agent_name, tag=tag,
                        limit=limit)

    @app.get("/metrics/correlation")
    def metrics_correlation(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Correlation: grounded numbers, wrong relationship maths.

        The judge checks that numbers appear in evidence, never
        multiplies deviations, so "correlation between x values
        1, 2, 3, 4 and y values 2, 4, 6, 8 is 0.9" passes
        judging whenever its numbers are grounded -- y = 2x
        exactly, so it is 1, and population covariance is 2.5
        (sample 3.333333). Stated Pearson correlation and
        population/sample covariance of two series, r from
        covariance and both standard deviations, and r-squared
        are recomputed; a constant series has undefined
        correlation and |r| > 1 is impossible. Correct claims
        are counted, so the rate is null when none was stated.
        """
        return correlation(store.list_traces(),
                           agent_name=agent_name, tag=tag,
                           limit=limit)

    @app.get("/metrics/bayes")
    def metrics_bayes(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Bayes: grounded numbers, wrong posterior maths.

        The judge checks that numbers appear in evidence, never
        applies Bayes' theorem, so with prevalence 1%,
        sensitivity 99% and a 5% false positive rate, "the
        probability of disease given a positive test is 99%"
        passes judging whenever its numbers are grounded -- the
        posterior is 16.7%, not the 99% sensitivity. Stated
        P(A|B) from P(B|A)/P(A)/P(B), the medical
        prevalence/sensitivity/false-positive form, and prior +
        likelihood ratio are recomputed; conditioning on an
        impossible event is undefined and a probability outside
        0% to 100% is impossible. Correct claims are counted,
        so the rate is null when none was stated.
        """
        return bayes(store.list_traces(),
                     agent_name=agent_name, tag=tag,
                     limit=limit)

    @app.get("/metrics/sequences")
    def metrics_sequences(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Sequences: grounded numbers, wrong AP/GP maths.

        The judge checks that numbers appear in evidence, never
        applies a sequence formula, so for an arithmetic
        progression with first term 2 and common difference 3,
        "the 10th term is 32" passes judging whenever its
        numbers are grounded -- it is 2 + 9*3 = 29, not
        2 + 10*3. Stated nth terms and series sums of
        arithmetic/geometric progressions (stated parameters
        or a listed sequence) and GP sums to infinity are
        recomputed; a GP sum to infinity with |ratio| >= 1
        diverges. Correct claims are counted, so the rate is
        null when none was stated.
        """
        return sequences(store.list_traces(),
                         agent_name=agent_name, tag=tag,
                         limit=limit)

    @app.get("/metrics/classification")
    def metrics_classification(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Classification: grounded numbers, wrong metric maths.

        The judge checks that numbers appear in evidence, never
        divides one count by another, so with TP = 80, FP = 20
        and FN = 40, "the precision is 0.67" passes judging
        whenever its numbers are grounded -- precision is
        TP/(TP+FP) = 0.8; 0.67 is the recall. Stated
        precision/recall/specificity/accuracy/F1 claims are
        recomputed from the confusion counts stated with them
        (F1 also from stated precision + recall, as the
        harmonic mean); a zero denominator is undefined and a
        metric outside 0% to 100% is impossible. Correct
        claims are counted, so the rate is null when none was
        stated.
        """
        return classification(store.list_traces(),
                              agent_name=agent_name, tag=tag,
                              limit=limit)

    @app.get("/metrics/regression-metrics")
    def metrics_regression_metrics(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Regression metrics: grounded numbers, wrong error maths.

        The judge checks that numbers appear in evidence, never
        squares or averages errors, so with errors 2, -1 and 3,
        "the RMSE is 2.0" passes judging whenever its numbers
        are grounded -- 2 is the MAE; RMSE is sqrt((4+1+9)/3)
        = 2.16. Stated MAE/MSE/RMSE/R-squared claims are
        recomputed from the errors (or actual + predicted
        values) stated with them, RMSE also from a stated MSE;
        R-squared above 1 is impossible and undefined when
        every actual value is identical. Correct claims are
        counted, so the rate is null when none was stated.
        """
        return regression_metrics(store.list_traces(),
                                  agent_name=agent_name, tag=tag,
                                  limit=limit)

    @app.get("/metrics/vector-similarity")
    def metrics_vector_similarity(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Vector similarity: grounded numbers, wrong embedding maths.

        The judge checks that numbers appear in evidence, never
        multiplies components, so with a = [1, 0] and b = [1, 1],
        "the cosine similarity is 1.0" passes judging whenever
        its numbers are grounded -- cosine is dot/(|a||b|) =
        0.707; 1 is the dot product. Stated cosine/dot/
        magnitude/Euclidean-distance claims are recomputed from
        the bracketed vectors stated with them; cosine outside
        -1..1 is impossible and undefined for a zero vector.
        Correct claims are counted, so the rate is null when
        none was stated.
        """
        return vector_similarity(store.list_traces(),
                                 agent_name=agent_name, tag=tag,
                                 limit=limit)

    @app.get("/metrics/entropy")
    def metrics_entropy(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Entropy: grounded numbers, wrong uncertainty maths.

        The judge checks that numbers appear in evidence, never
        takes a logarithm, so with the distribution [0.5, 0.5],
        "the entropy is 0.5 bits" passes judging whenever its
        numbers are grounded -- a fair coin carries exactly
        1 bit. Stated entropy/cross-entropy/perplexity claims
        are recomputed from the bracketed distribution(s)
        stated with them; probabilities must sum to 1,
        cross-entropy is infinite when q assigns 0 to a
        possible outcome, and perplexity is never below 1.
        Correct claims are counted, so the rate is null when
        none was stated.
        """
        return entropy(store.list_traces(),
                       agent_name=agent_name, tag=tag,
                       limit=limit)

    @app.get("/metrics/kl-divergence")
    def metrics_kl_divergence(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """KL divergence: grounded numbers, wrong divergence.

        The judge checks that numbers appear in evidence, never
        takes a logarithm or a ratio, so with p = [0.5, 0.5]
        and q = [0.9, 0.1], "the KL divergence is 0.5 bits"
        passes judging whenever its numbers are grounded --
        D_KL(p || q) is about 0.737 bits. Stated KL claims are
        recomputed from the two bracketed distributions stated
        with them; KL is not symmetric (the reverse is about
        0.531 bits), never negative, 0 only when p = q, and
        infinite when q assigns 0 to a possible outcome.
        Correct claims are counted, so the rate is null when
        none was stated.
        """
        return kl_divergence(store.list_traces(),
                             agent_name=agent_name, tag=tag,
                             limit=limit)

    @app.get("/metrics/jensen-shannon")
    def metrics_jensen_shannon(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Jensen-Shannon: grounded numbers, wrong divergence.

        The judge checks that numbers appear in evidence, never
        averages distributions or takes a logarithm, so with
        p = [0.5, 0.5] and q = [0.9, 0.1], "the Jensen-Shannon
        divergence is 0.74 bits" passes judging whenever its
        numbers are grounded -- 0.74 is roughly the KL
        divergence; JSD is about 0.147 bits. Stated
        Jensen-Shannon divergence/distance claims are
        recomputed from the two bracketed distributions stated
        with them; JSD is symmetric, always finite, 0 only
        when p = q, and at most 1 bit. Correct claims are
        counted, so the rate is null when none was stated.
        """
        return jensen_shannon(store.list_traces(),
                              agent_name=agent_name, tag=tag,
                              limit=limit)

    @app.get("/metrics/mutual-information")
    def metrics_mutual_information(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Mutual information: grounded numbers, wrong shared info.

        The judge checks that numbers appear in evidence, never
        sums marginals or takes a logarithm, so with joint
        [[0.4, 0.1], [0.1, 0.4]], "the mutual information is
        0.72 bits" passes judging whenever its numbers are
        grounded -- 0.72 is the conditional entropy H(X|Y);
        I(X;Y) = H(X) + H(Y) - H(X,Y) is about 0.278 bits.
        Stated mutual-information/conditional-entropy claims
        are recomputed from the bracketed joint distribution
        stated with them; MI is 0 only when independent and
        never exceeds either marginal entropy. Correct
        claims are counted, so the rate is null when none
        was stated.
        """
        return mutual_information(store.list_traces(),
                                  agent_name=agent_name, tag=tag,
                                  limit=limit)

    @app.get("/metrics/softmax")
    def metrics_softmax(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Softmax: grounded numbers, wrong probabilities.

        The judge checks that numbers appear in evidence,
        never exponentiates or normalises, so with logits
        [1, 2, 3], "the softmax is [0.17, 0.33, 0.5]"
        passes judging whenever grounded -- that is each
        logit divided by the sum of the logits; softmax is
        exp(z)/sum(exp(z)), about [0.09, 0.2447, 0.6652].
        Stated softmax/log-softmax/sigmoid claims are
        recomputed from the logits stated with them,
        temperature included (it divides: higher flattens).
        Correct claims are counted, so the rate is null
        when none was stated.
        """
        return softmax(store.list_traces(),
                       agent_name=agent_name, tag=tag,
                       limit=limit)

    @app.get("/metrics/attention")
    def metrics_attention(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Attention: grounded numbers, wrong attention maths.

        The judge checks that numbers appear in evidence,
        never takes a dot product, so with query [2, 0]
        and keys [[1, 0], [0, 1]], "the attention
        weights are [0.88, 0.12]" passes judging whenever
        grounded -- that is softmax of the raw dot
        products; scaled dot-product attention divides by
        sqrt(d_k) first, giving about [0.804, 0.196].
        Stated attention weights/scores/output claims are
        recomputed from the query, keys and values stated
        with them. Correct claims are counted, so the
        rate is null when none was stated.
        """
        return attention(store.list_traces(),
                         agent_name=agent_name, tag=tag,
                         limit=limit)

    @app.get("/metrics/convolution")
    def metrics_convolution(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Convolution: grounded numbers, wrong layer maths.

        The judge checks that numbers appear in evidence,
        never applies the output-size formula, so with
        input 32x32, kernel 3x3, stride 1, padding 1,
        "the output size is 30x30" passes judging whenever
        grounded -- that forgets the padding;
        floor((32 + 2 - 3) / 1) + 1 = 32. Stated
        convolution/pooling output sizes and conv/linear
        parameter counts are recomputed from the
        configuration stated with them. Correct claims
        are counted, so the rate is null when none was
        stated.
        """
        return convolution(store.list_traces(),
                           agent_name=agent_name, tag=tag,
                           limit=limit)

    @app.get("/metrics/gradient")
    def metrics_gradient(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Gradient: grounded numbers, wrong descent maths.

        The judge checks that numbers appear in evidence,
        never applies the update rule, so with weight 2.0,
        gradient 0.5 and learning rate 0.1, "the updated
        weight is 2.05" passes judging whenever grounded
        -- that adds the step (gradient ascent);
        2.0 - 0.1*0.5 = 1.95. Stated weight updates and
        derivative claims are recomputed from the values
        stated with them. Correct claims are counted, so
        the rate is null when none was stated.
        """
        return gradient(store.list_traces(),
                        agent_name=agent_name, tag=tag,
                        limit=limit)

    @app.get("/metrics/activation")
    def metrics_activation(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Activation: grounded numbers, wrong activations.

        The judge checks that numbers appear in evidence,
        never applies the function, so "ReLU(-3) is -3"
        passes judging whenever -3 is grounded -- ReLU
        clips negatives to exactly 0. Stated ReLU/leaky
        ReLU/ELU/tanh values and activation derivatives
        are recomputed from the input stated with them.
        Correct claims are counted, so the rate is null
        when none was stated.
        """
        return activation(store.list_traces(),
                          agent_name=agent_name, tag=tag,
                          limit=limit)


    @app.get("/metrics/loss")
    def metrics_loss(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Loss: grounded numbers, wrong loss maths.

        The judge checks that numbers appear in evidence,
        never takes a logarithm, so "label 1, p 0.9, BCE
        loss 0.9" passes judging whenever 0.9 is grounded
        -- the loss is -ln(0.9) = 0.105. Stated binary
        cross-entropy / log loss, categorical
        cross-entropy and hinge loss values are recomputed
        from the label and probability/score stated with
        them. Correct claims are counted, so the rate is
        null when none was stated.
        """
        return loss(store.list_traces(),
                    agent_name=agent_name, tag=tag,
                    limit=limit)

    @app.get("/metrics/batch-norm")
    def metrics_batch_norm(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Batch norm: grounded numbers, wrong BN maths.

        The judge checks that numbers appear in evidence,
        never takes a square root, so "input 10, mean 6,
        variance 4, normalized value 1" passes judging
        whenever 1 is grounded -- x_hat divides by
        sqrt(variance + eps), so it is 2. Stated normalized
        values, gamma/beta outputs and running-statistic
        updates are recomputed from the values stated with
        them. Correct claims are counted, so the rate is
        null when none was stated.
        """
        return batch_norm(store.list_traces(),
                          agent_name=agent_name, tag=tag,
                          limit=limit)

    @app.get("/metrics/dropout")
    def metrics_dropout(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Dropout: grounded numbers, wrong dropout maths.

        The judge checks that numbers appear in evidence,
        never divides by a probability, so "input 10, keep
        probability 0.5, dropout output 5" passes judging
        whenever 5 is grounded -- inverted dropout scales
        a kept activation by 1 / keep_probability, so it
        is 20. Stated training outputs, expected outputs,
        kept counts, eval outputs and variances are
        recomputed from the input and keep/drop
        probability stated with them. Correct claims are
        counted, so the rate is null when none was stated.
        """
        return dropout(store.list_traces(),
                       agent_name=agent_name, tag=tag,
                       limit=limit)

    @app.get("/metrics/adam")
    def metrics_adam(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Adam: grounded numbers, wrong Adam maths.

        The judge checks that numbers appear in evidence,
        never recomputes an exponential average, so
        "gradient 2, beta1 0.9, first moment 1.8" passes
        judging whenever 1.8 is grounded -- m starts at
        zero, so it is (1 - beta1) * g = 0.2, and 1.8 is
        beta1 * g with the weights swapped. Stated first
        and second moments, bias corrections, updates and
        updated weights are recomputed from the values
        stated with them. Correct claims are counted, so
        the rate is null when none was stated.
        """
        return adam(store.list_traces(),
                    agent_name=agent_name, tag=tag,
                    limit=limit)

    @app.get("/metrics/rmsprop")
    def metrics_rmsprop(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """RMSprop: grounded numbers, wrong RMSprop maths.

        The judge checks that numbers appear in evidence,
        never recomputes a squared-gradient average, so
        "gradient 2, decay 0.9, cache 3.6" passes judging
        whenever 3.6 is grounded -- v starts at zero, so
        it is (1 - rho) * g^2 = 0.4, and 3.6 is rho * g^2
        with the weights swapped. Stated caches,
        effective learning rates, updates and updated
        weights are recomputed from the values stated
        with them; unlike Adam there is no first moment
        and no bias correction. Correct claims are
        counted, so the rate is null when none was stated.
        """
        return rmsprop(store.list_traces(),
                       agent_name=agent_name, tag=tag,
                       limit=limit)

    @app.get("/metrics/adagrad")
    def metrics_adagrad(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Adagrad: grounded numbers, wrong Adagrad maths.

        The judge checks that numbers appear in evidence,
        never recomputes an accumulated squared gradient,
        so "gradient 2, previous accumulator 1, accumulator
        4" passes judging whenever 4.0 is grounded -- G adds
        to its history, so it is 1 + 2^2 = 5, and 4 is the
        bare g^2 with the past forgotten. Stated
        accumulators, effective learning rates, updates
        and updated weights are recomputed from the values
        stated with them; nothing decays, unlike RMSprop,
        so the effective rate only ever shrinks. Correct
        claims are counted, so the rate is null when none
        was stated.
        """
        return adagrad(store.list_traces(),
                       agent_name=agent_name, tag=tag,
                       limit=limit)


    @app.get("/metrics/momentum")
    def metrics_momentum(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Momentum: grounded numbers, wrong momentum maths.

        The judge checks that numbers appear in evidence,
        never recomputes a velocity, so "gradient 2,
        momentum 0.9, velocity 1.8" passes judging whenever
        1.8 is grounded -- momentum multiplies the OLD
        velocity, so from zero v = 0.9 * 0 + 2 = 2, and 1.8
        is mu * g with the weights swapped. Stated
        velocities, steady-state velocities, updates and
        updated weights are recomputed from the values
        stated with them (PyTorch convention v = mu *
        v_prev + g); unlike Adam's first moment there is no
        (1 - mu) factor, so a constant gradient settles at
        g / (1 - mu). Correct claims are counted, so the
        rate is null when none was stated.
        """
        return momentum(store.list_traces(),
                        agent_name=agent_name, tag=tag,
                        limit=limit)

    @app.get("/metrics/lr-schedule")
    def metrics_lr_schedule(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """LR schedule: grounded numbers, wrong decay maths.

        The judge checks that numbers appear in evidence,
        never applies a schedule, so "initial learning
        rate 0.1, gamma 0.1, step decay every 10 epochs,
        at epoch 25 the scheduled learning rate is 0.01"
        passes judging whenever 0.01 is grounded -- epoch
        25 is past two drops, so the rate is 0.1 * 0.1 **
        2 = 0.001. Stated step-decay, exponential, cosine
        and linear-warmup rates are recomputed from the
        base rate, gamma, step size, total length,
        eta_min and warmup length stated with them.
        Correct claims are counted, so the rate is null
        when none was stated.
        """
        return lr_schedule(store.list_traces(),
                           agent_name=agent_name, tag=tag,
                           limit=limit)


    @app.get("/metrics/weight-decay")
    def metrics_weight_decay(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Weight decay: grounded numbers, wrong shrinkage.

        The judge checks that numbers appear in evidence,
        never applies decay, so "weight 4, gradient 2,
        learning rate 0.5, weight decay 0.1, the updated
        weight is 3.0" passes judging whenever 3.0 is
        grounded -- that is the decay-free SGD step; with
        decay the update is 4 - 0.5 * (2 + 0.4) = 2.8.
        Stated decay term (lambda * w), L2 penalty
        ((lambda / 2) * w ** 2), shrink factor
        (1 - lr * lambda), decayed weight, decay amount
        and updated weight are recomputed from the weight,
        gradient, learning rate and lambda stated with
        them. Correct claims are counted, so the rate is
        null when none was stated.
        """
        return weight_decay(store.list_traces(),
                            agent_name=agent_name, tag=tag,
                            limit=limit)


    @app.get("/metrics/gradient-clipping")
    def metrics_gradient_clipping(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Gradient clipping: grounded numbers, wrong clip.

        The judge checks that numbers appear in evidence,
        never clips, so "gradient 6, gradient norm 10,
        max norm 1, the clipped gradient is 1.0" passes
        judging whenever 1.0 is grounded -- that is value
        clipping; norm clipping rescales the whole vector
        by max_norm / norm = 0.1, so the component is 0.6
        and direction is preserved. Stated gradient norm
        (sqrt of sum of squares), clipping factor
        (min(1, max_norm / norm) -- clipping only shrinks,
        never scales up), clipped norm, clipped gradient
        (or clamp, when a clip value is stated) and
        updated weight are recomputed from the values
        stated with them. Correct claims are counted, so
        the rate is null when none was stated.
        """
        return gradient_clipping(store.list_traces(),
                                 agent_name=agent_name,
                                 tag=tag, limit=limit)

    @app.get("/metrics/gradient-accumulation")
    def metrics_gradient_accumulation(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Gradient accumulation: grounded, wrong accumulation.

        The judge checks that numbers appear in evidence,
        never accumulates, so "micro-batch size 8,
        accumulation steps 4, the effective batch size is
        12" passes judging whenever 12 is grounded --
        accumulation multiplies (8 * 4 = 32), it does not
        add. Stated effective batch size (micro * steps *
        world size), accumulated gradient (the mean of
        the micro-batch gradients -- each micro loss is
        scaled by 1/steps, so the summed gradient is
        steps times too large), scaled loss, optimizer
        steps (dataset / effective batch) vs micro steps
        (dataset / micro-batch) and updated weight are
        recomputed from the values stated with them.
        Correct claims are counted, so the rate is null
        when none was stated.
        """
        return gradient_accumulation(store.list_traces(),
                                     agent_name=agent_name,
                                     tag=tag, limit=limit)

    @app.get("/metrics/ema")
    def metrics_ema(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """EMA: grounded, wrong exponential moving average.

        The judge checks that numbers appear in evidence,
        never averages, so "EMA decay 0.999, the effective
        window is about 10 steps" passes judging whenever
        10 is grounded -- the window is 1 / (1 - 0.999) =
        1000 steps. Stated shadow weight (decay * old
        shadow + (1 - decay) * parameter; swapped weights
        named), effective window, newest-parameter weight
        (1 - decay), remaining initial weight (decay **
        steps), half-life (ln(0.5) / ln(decay)) and
        bias-corrected EMA are recomputed from the values
        stated with them. Correct claims are counted, so
        the rate is null when none was stated.
        """
        return ema(store.list_traces(),
                   agent_name=agent_name,
                   tag=tag, limit=limit)

    @app.get("/metrics/lora")
    def metrics_lora(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """LoRA: grounded, wrong low-rank adapter maths.

        The judge checks that numbers appear in evidence,
        never counts parameters, so "LoRA rank 8, input
        dimension 4096, output dimension 4096, trainable
        parameters are 8192" passes judging whenever 8192
        is grounded -- the adapter is two matrices, so
        trainable parameters are r * (d_in + d_out) =
        65,536. Stated trainable/full counts, trainable
        fraction, reduction factor, scaling factor
        (alpha / r), merged delta entry and total across
        layers are recomputed from the values stated with
        them. Correct claims are counted, so the rate is
        null when none was stated.
        """
        return lora(store.list_traces(),
                    agent_name=agent_name,
                    tag=tag, limit=limit)

    @app.get("/metrics/kv-cache")
    def metrics_kv_cache(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """KV cache: grounded, wrong cache-memory maths.

        The judge checks that numbers appear in evidence,
        never sizes a cache, so "32 layers, 8 kv heads,
        head dimension 128, sequence length 4096, fp16,
        the kv cache size is 268435456 bytes" passes
        judging whenever 268435456 is grounded -- every
        layer stores a key and a value per token, so the
        cache is 2 * 32 * 8 * 128 * 4096 * 2 =
        536,870,912 bytes (0.5 GiB). Stated total,
        per-token and per-layer sizes are recomputed
        from the values stated with them (decimal and
        binary units distinguished; query heads under
        GQA, bits counted as bytes and a forgotten batch
        named). Correct claims are counted, so the rate
        is null when none was stated.
        """
        return kv_cache(store.list_traces(),
                        agent_name=agent_name,
                        tag=tag, limit=limit)


    @app.get("/metrics/quantization")
    def metrics_quantization(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Quantization: grounded, wrong quantized-size maths.

        The judge checks that numbers appear in evidence,
        never sizes a quantized model, so "7 billion
        parameters quantized to int4, model size is 28 GB"
        passes judging whenever 28 is grounded -- int4 is
        half a byte, so the weights take 7e9 * 4 / 8 =
        3.5 GB. Stated quantized size, compression ratio,
        size saving, group count, scale overhead and total
        including scales are recomputed from the values
        stated with them (bits counted as bytes, the fp16
        size, the remaining share named as the saving and
        decimal/binary unit confusion named). Correct
        claims are counted, so the rate is null when none
        was stated.
        """
        return quantization(store.list_traces(),
                            agent_name=agent_name,
                            tag=tag, limit=limit)

    @app.get("/metrics/moe")
    def metrics_moe(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Mixture of experts: grounded, wrong MoE maths.

        The judge checks that numbers appear in evidence,
        never counts experts, so "8 experts, top-2, 1B per
        expert, 2B shared, 10B active parameters" passes
        judging whenever 10 is grounded -- 10B is the
        total (2 + 8*1); active per token is 2 + 2*1 =
        4B. Stated total/active parameters, active
        fraction, tokens per expert, expert capacity and
        routing assignments are recomputed from the values
        stated with them (total-as-active, shared or
        top-k forgotten, and the expert fraction named).
        Correct claims are counted, so the rate is null
        when none was stated.
        """
        return moe(store.list_traces(),
                   agent_name=agent_name,
                   tag=tag, limit=limit)

    @app.get("/metrics/speculative-decoding")
    def metrics_speculative_decoding(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Speculative decoding: grounded, wrong serving maths.

        The judge checks that numbers appear in evidence,
        never runs the geometric series, so "draft length
        5, acceptance rate 0.8, expected tokens per step
        is 4.0" passes judging whenever 4.0 is grounded -- 4
        is gamma * alpha; the expectation including the
        bonus token is (1 - alpha^(gamma+1)) / (1 -
        alpha) = 3.69. Stated expected/accepted tokens,
        all-accepted probability, speedup and throughput
        are recomputed from the values stated with them
        (linear guess, bonus-token-forgotten and
        drafting-time-ignored named). Correct claims are
        counted, so the rate is null when none was stated.
        """
        return speculative_decoding(store.list_traces(),
                                    agent_name=agent_name,
                                    tag=tag, limit=limit)


    @app.get("/metrics/flops")
    def metrics_flops(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """FLOPs/MFU: grounded, wrong training-compute maths.

        The judge checks that numbers appear in evidence,
        never multiplies 6 * N * D, so "7 billion
        parameters, 140 billion tokens, training compute
        1.96e21 FLOPs" passes judging whenever 1.96e21 is
        grounded -- that is 2 * N * D, the forward pass
        alone; training is 6 * N * D = 5.88e21. Stated
        training compute, per-token FLOPs (6 * N training
        vs 2 * N inference), MFU and training time are
        recomputed from the values stated with them
        (forward-only, GPU-count-forgotten and
        peak-assumed named). Correct claims are counted,
        so the rate is null when none was stated.
        """
        return flops(store.list_traces(),
                     agent_name=agent_name,
                     tag=tag, limit=limit)

    @app.get("/metrics/chinchilla")
    def metrics_chinchilla(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Chinchilla scaling: grounded, wrong optimal size.

        The judge checks that numbers appear in evidence,
        never multiplies by 20, so "7 billion parameters,
        Chinchilla-optimal token count 70 billion" passes
        judging whenever 70 billion is grounded -- that is
        10 tokens per parameter; the compute optimum is
        about 20, i.e. about 140 billion tokens. Stated
        optimal tokens/parameters (from parameters, tokens
        or a compute budget C = 6 * N * D), tokens per
        parameter and over/undertrained factors are
        recomputed from the values stated with them.
        Deliberate overtraining is never flagged for its
        ratio alone. Correct claims are counted, so the
        rate is null when none was stated.
        """
        return chinchilla(store.list_traces(),
                          agent_name=agent_name,
                          tag=tag, limit=limit)

    @app.get("/metrics/training-memory")
    def metrics_training_memory(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Training memory: grounded, wrong memory maths.

        The judge checks that numbers appear in evidence,
        never sizes training, so "training a 7 billion
        parameter model with Adam in mixed precision
        needs 14 GB" passes judging whenever 14 GB is
        grounded -- that is the fp16 weights alone;
        mixed-precision Adam holds 16 bytes per parameter
        (weights 2 + gradients 2 + master weights 4 +
        Adam m 4 + Adam v 4), at least 112 GB. Stated
        totals, bytes per parameter, optimizer-state and
        component sizes and max-parameters-in-budget are
        recomputed from the values stated with them. The
        static total is a lower bound (activations only
        add), so totals are flagged when understated and
        a maximum only when overstated. Correct claims
        are counted, so the rate is null when none was
        stated.
        """
        return training_memory(store.list_traces(),
                               agent_name=agent_name,
                               tag=tag, limit=limit)

    @app.get("/metrics/inference-latency")
    def metrics_inference_latency(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Inference latency: grounded, wrong latency maths.

        The judge checks that numbers appear in evidence,
        never adds up a generation, so "TTFT 200 ms, TPOT
        20 ms, 101 output tokens, total latency 2.0
        seconds" passes judging whenever 2.0 seconds is
        grounded -- that is the decode phase alone; the
        total is TTFT + (tokens - 1) * TPOT = 2,200 ms.
        Stated total latency, decode time, decode/overall
        throughput and max tokens in a latency budget are
        recomputed from the values stated with them
        (first-token-counted-twice, decode-rate-as-overall
        and TPOT-read-as-a-rate named). Correct claims are
        counted, so the rate is null when none was stated.
        """
        return inference_latency(store.list_traces(),
                                 agent_name=agent_name,
                                 tag=tag, limit=limit)

    @app.get("/metrics/api-cost")
    def metrics_api_cost(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """LLM API cost: grounded, wrong token-pricing maths.

        The judge checks that numbers appear in evidence,
        never multiplies a price by a token count, so
        "input $2.50 per 1M, output $10 per 1M, 4,000
        input and 500 output tokens, cost per request
        $15" passes judging whenever 15 is grounded --
        that reads the per-1M price as per-1K; the true
        cost is $0.015. Stated cost per request, input/
        output side costs, daily/monthly cost, max
        requests in a budget and requests per dollar are
        recomputed from the values stated with them
        (swapped prices and one-side-forgotten named).
        Correct claims are counted, so the rate is null
        when none was stated.
        """
        return api_cost(store.list_traces(),
                        agent_name=agent_name,
                        tag=tag, limit=limit)

    @app.get("/metrics/vector-store")
    def metrics_vector_store(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Vector-store memory: grounded, wrong index sizing.

        The judge checks that numbers appear in evidence,
        never multiplies a vector count by a dimension, so
        "1,000,000 vectors, 1,536 dimensions, float32,
        total memory 0.768 GB" passes judging whenever
        0.768 is grounded -- that reads the 32 bits as
        bytes; the raw vectors alone are 6.144 GB. Stated
        total memory, memory per vector, max vectors in a
        memory budget and vectors per GB are recomputed
        from the values stated with them (dimension-
        forgotten and wrong-precision named; decimal and
        binary units both parsed). Raw payload only --
        index overhead adds more. Correct claims are
        counted, so the rate is null when none was stated.
        """
        return vector_store(store.list_traces(),
                            agent_name=agent_name,
                            tag=tag, limit=limit)


    @app.get("/metrics/chunking")
    def metrics_chunking(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """RAG chunking: grounded numbers, wrong stride maths.

        The judge checks that numbers appear in evidence,
        never works out a stride, so "10,000-token
        document, chunk size 1,000, overlap 200, that is
        10 chunks" passes judging whenever 10 is grounded
        -- each new chunk only advances 800 tokens, so it
        needs 13 chunks; 10 forgets the overlap. Stated
        chunk count, stride, overlap percentage and total
        embedded tokens are recomputed from the values
        stated with them (overlap-forgotten, rounded-down
        and last-chunk-priced-full named). Fixed-size
        splitting only. Correct claims are counted, so
        the rate is null when none was stated.
        """
        return chunking(store.list_traces(),
                        agent_name=agent_name,
                        tag=tag, limit=limit)

    @app.get("/metrics/retrieval")
    def metrics_retrieval(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """RAG retrieval metrics: grounded, swapped precision/recall.

        The judge checks that numbers appear in evidence,
        never divides, so "top 10 chunks, 3 relevant among
        them, 5 relevant in total, precision@10 is 0.6"
        passes judging whenever 0.6 is grounded -- precision
        is 3/10 = 0.3; 0.6 is recall (3 of 5 found). Stated
        precision@k, recall@k, F1@k, reciprocal rank and
        hit@k are recomputed from the counts stated with
        them (the P/R swap, F1 as plain average, rank
        quoted as its reciprocal named). Binary relevance
        only. Correct claims are counted, so the rate is
        null when none was stated.
        """
        return retrieval(store.list_traces(),
                         agent_name=agent_name,
                         tag=tag, limit=limit)

    @app.get("/metrics/cross-validation")
    def metrics_cross_validation(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Cross-validation: grounded, swapped fold/training sizes.

        The judge checks that numbers appear in evidence,
        never divides, so "5-fold cross-validation on
        1,000 rows, each model trains on 200 rows" passes
        judging whenever 200 is grounded -- each model
        trains on the other four folds, 800 rows; 200 is
        the validation fold size. Stated fold size,
        training size, times tested/trained and models
        trained are recomputed from the N and k stated
        with them (the fold/training swap, tested k times,
        one model named; uneven folds differ by at most
        1). Stated N/k only; stratified/grouped/time-series
        splits and repeated/nested cross-validation are
        not parsed. Correct claims are counted, so the
        rate is null when none was stated.
        """
        return cross_validation(store.list_traces(),
                                agent_name=agent_name,
                                tag=tag, limit=limit)

    @app.get("/metrics/ndcg")
    def metrics_ndcg(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """nDCG: grounded numbers, unnormalized ranking score.

        The judge checks that numbers appear in evidence,
        never divides, so "for relevance grades
        [3, 2, 3, 0, 1, 2], the nDCG is 13.85" passes
        judging whenever 13.85 is grounded -- 13.85 is the
        raw DCG; nDCG divides by the ideal DCG (14.6) and
        lies in [0, 1], here 0.949. Stated DCG, IDCG and
        nDCG (including @k cutoffs) are recomputed from
        the grade list stated with them (undiscounted sum,
        sort-forgotten IDCG and inverted ratio named).
        Exponential gain 2^rel - 1 is the headline
        convention and linear gain is also accepted.
        Stated grade list only; unlisted documents, ties
        and averaging over queries are not parsed.
        Correct claims are counted, so the rate is null
        when none was stated.
        """
        return ndcg(store.list_traces(),
                    agent_name=agent_name,
                    tag=tag, limit=limit)

    @app.get("/metrics/kappa")
    def metrics_kappa(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Cohen's kappa: agreement is not kappa.

        The judge checks that numbers appear in evidence,
        never divides, so "both pass 40, judge only 10,
        human only 5, both fail 45, so Cohen's kappa is
        0.85" passes judging whenever 0.85 is grounded --
        0.85 is the raw observed agreement po; with chance
        agreement pe = 0.5 from the raters' marginals,
        kappa = (po - pe) / (1 - pe) = 0.7. Stated kappa,
        observed and expected agreement are recomputed
        from the agreement table stated with them (raw
        agreement, chance agreement and unnormalized
        po - pe named); a stated po/pe pair also has its
        kappa checked. Two raters, two labels only;
        weighted and Fleiss' kappa are not parsed, and
        pe = 1 makes kappa undefined, not 1. Correct
        claims are counted, so the rate is null when
        none was stated.
        """
        return kappa(store.list_traces(),
                     agent_name=agent_name,
                     tag=tag, limit=limit)


    @app.get("/metrics/mcc")
    def metrics_mcc(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """MCC: accuracy is not Matthews correlation.

        The judge checks that numbers appear in evidence,
        never divides, so "TP = 40, TN = 45, FP = 10,
        FN = 5, so the MCC is 0.85" passes judging
        whenever 0.85 is grounded -- 0.85 is the
        accuracy; MCC = (TP*TN - FP*FN) /
        sqrt((TP+FP)(TP+FN)(TN+FP)(TN+FN)) = 0.704, and
        balanced accuracy = (recall + specificity) / 2
        = 0.854. Stated MCC and balanced-accuracy claims
        are recomputed from the counts stated with them
        (accuracy, F1 and balanced accuracy named as
        traps). A zero marginal makes MCC undefined
        (0 accepted by convention, never 1). Binary
        only; multi-class MCC is not parsed. Correct
        claims are counted, so the rate is null when
        none was stated.
        """
        return mcc(store.list_traces(),
                   agent_name=agent_name,
                   tag=tag, limit=limit)

    @app.get("/metrics/roc-auc")
    def metrics_roc_auc(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """ROC AUC: the Gini coefficient is not the AUC.

        The judge checks that numbers appear in evidence,
        never ranks pairs, so "positive scores
        [0.9, 0.8, 0.4], negative scores [0.7, 0.3, 0.2],
        so the ROC AUC is 0.778" passes judging whenever
        0.778 is grounded -- 0.778 is the Gini
        coefficient 2*AUC - 1; 8 of 9 pairs rank
        correctly, so AUC = 0.889. Stated AUC/Gini claims
        are recomputed from score lists (Mann-Whitney,
        ties half) or ROC points (trapezoidal area);
        flipped-label 1 - AUC named as a trap. Below 0.5
        is worse than chance and real, above 1 is
        impossible. Partial and multi-class AUC are not
        parsed. Correct claims are counted, so the rate
        is null when none was stated.
        """
        return roc_auc(store.list_traces(),
                       agent_name=agent_name,
                       tag=tag, limit=limit)

    @app.get("/metrics/pr-auc")
    def metrics_pr_auc(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """PR AUC: average precision is not ROC AUC.

        The judge checks that numbers appear in evidence,
        never ranks scores, so "positive scores
        [0.9, 0.8, 0.4], negative scores [0.7, 0.3, 0.2],
        so average precision is 0.889" passes judging
        whenever 0.889 is grounded -- 0.889 is the ROC
        AUC; positives at ranks 1, 2, 4 with precisions
        1, 1, 0.75 give AP 0.917, trapezoidal PR AUC
        0.903 and prevalence baseline 0.5. Stated AP /
        PR AUC / baseline claims are recomputed from
        score lists (tied scores move together; PR AUC
        anchored at (0, 1), a stated convention). Mean
        average precision over queries is not parsed.
        Correct claims are counted, so the rate is null
        when none was stated.
        """
        return pr_auc(store.list_traces(),
                      agent_name=agent_name,
                      tag=tag, limit=limit)

    @app.get("/metrics/calibration")
    def metrics_calibration(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Calibration: Brier is a mean, ECE is binned.

        The judge checks that numbers appear in evidence,
        never averages squared errors, so "predicted
        probabilities [0.85, 0.82, 0.15, 0.12, 0.18],
        labels [1, 0, 0, 0, 0], so the Brier score is
        0.764" passes judging whenever 0.764 is grounded
        -- 0.764 is the un-divided sum; Brier is 0.153,
        log loss 0.473 nats (0.683 is bits) and ECE
        0.224 over 10 equal-width bins (0.284 is the
        MAE). A confidently wrong probability of exactly
        0 or 1 makes log loss infinite. Multi-class and
        quantile binning are not parsed. Correct claims
        are counted, so the rate is null when none was
        stated.
        """
        return calibration(store.list_traces(),
                           agent_name=agent_name,
                           tag=tag, limit=limit)

    @app.get("/metrics/ab-test")
    def metrics_ab_test(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """A/B test: a lift is not a percentage point.

        The judge checks that numbers appear in evidence,
        never divides by the control rate, so "control:
        400 conversions out of 10,000 visitors,
        treatment: 60 conversions out of 1,000 visitors,
        so the uplift is 2%" passes judging whenever 2%
        is grounded -- 2 percentage points is the
        absolute difference (4% to 6%); the relative
        uplift is 50%, the pooled z-statistic is 3.01
        and the two-sided p-value is 0.0026 (0.0013 is
        one-sided, 0.010 uses the unpooled standard
        error). Relative uplift is undefined at a 0%
        control rate. Chi-squared, t-tests, sequential
        corrections and multi-arm tests are not parsed.
        Correct claims are counted, so the rate is null
        when none was stated.
        """
        return ab_test(store.list_traces(),
                       agent_name=agent_name,
                       tag=tag, limit=limit)


    @app.get("/metrics/confidence-interval")
    def metrics_confidence_interval(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Confidence interval: SE is not SD.

        The judge checks that numbers appear in evidence,
        never divides by sqrt(n), so "mean 50, standard
        deviation 10, sample size 100, so the 95%
        confidence interval is [40, 60]" passes judging
        whenever 40 and 60 are grounded -- [40, 60] is
        mean +/- SD; the standard error is 1, the 95%
        margin of error is 1.96 and the interval is
        [48.04, 51.96] (margin 19.6 is z x SD, 3.92 is
        the full width). Normal/z interval only;
        t-intervals and proportion intervals are not
        parsed. Correct claims are counted, so the rate
        is null when none was stated.
        """
        return confidence_interval(store.list_traces(),
                                   agent_name=agent_name,
                                   tag=tag, limit=limit)


    @app.get("/metrics/sample-size")
    def metrics_sample_size(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Sample size: 384.16 respondents means 385.

        The judge checks that numbers appear in evidence,
        never rounds a sample size up, so "95%
        confidence, margin of error of 5%, required
        sample size is 384" passes judging whenever 384
        is grounded -- n0 = 384.16 must round up to 385
        (96 is the 10%-margin size, a population of
        1,000 corrects to 278, and a sample of 100
        achieves a 9.8% margin, not 5%). Normal
        approximation only; two-sample power and design
        effects are not parsed. Correct claims are
        counted, so the rate is null when none stated.
        """
        return sample_size(store.list_traces(),
                           agent_name=agent_name,
                           tag=tag, limit=limit)

    @app.get("/metrics/statistical-power")
    def metrics_statistical_power(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Statistical power: 32 per group is a coin flip.

        The judge checks that numbers appear in evidence,
        never recomputes power, so "effect size 0.5, 32
        per group, alpha 0.05, power is 80%" passes
        judging whenever 80% is grounded -- two-sided
        power there is about 52% (80% needs about 63 per
        group; 32 drops the factor of 2 for two groups,
        19% at 64 per group is beta, 88% is one-sided).
        Normal approximation, equal groups; paired and
        proportion power are not parsed. Correct claims
        are counted, so the rate is null when none stated.
        """
        return statistical_power(store.list_traces(),
                                 agent_name=agent_name,
                                 tag=tag, limit=limit)

    @app.get("/metrics/effect-size")
    def metrics_effect_size(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Cohen's d: divide by pooled SD, not variance.

        The judge checks that numbers appear in evidence,
        never recomputes d, so "means 10 and 8, SDs 4
        and 4, Cohen's d is 0.125" passes judging
        whenever 0.125 is grounded -- the pooled SD is
        4, so d = 0.5; 0.125 divides by the pooled
        variance (forgotten square root), and one
        group's SD alone, the sum/average of SDs and a
        flipped sign are named too. Stated group sizes
        switch to df-weighted pooling; clearly wrong
        small/medium/large labels are flagged. Paired
        d_z, Glass's delta and Hedges' g are not
        parsed. Correct claims are counted, so the
        rate is null when none stated.
        """
        return effect_size(store.list_traces(),
                           agent_name=agent_name,
                           tag=tag, limit=limit)

    @app.get("/metrics/t-test")
    def metrics_t_test(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """T-test: t is not Cohen's d, df is n1+n2-2.

        The judge checks that numbers appear in evidence,
        never recomputes t, so "means 10 and 8, SDs 4
        and 4, n1 = n2 = 25, t = 0.5" passes judging
        whenever 0.5 is grounded -- 0.5 is Cohen's d;
        t divides by SE = 4 x sqrt(2/25) = 1.131, so
        t = 1.77 on df = 48, p = 0.083 two-sided, not
        df = 50 and not p = 0.042 (one-sided quoted
        as two-sided). Welch sentences use each
        group's own variance and Welch-Satterthwaite
        df. Paired/one-sample tests are not parsed.
        Correct claims are counted, so the rate is
        null when none stated.
        """
        return t_test(store.list_traces(),
                      agent_name=agent_name,
                      tag=tag, limit=limit)

    @app.get("/metrics/chi-square")
    def metrics_chi_square(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Chi-square: df is (rows-1)(cols-1), not cells-1.

        The judge checks that numbers appear in evidence,
        never recomputes chi-square, so "observed
        [[40, 10], [20, 30]], chi-square = 20, df = 3"
        passes judging whenever those numbers are
        grounded -- expected counts are row total x
        column total / N = [[30, 20], [30, 20]], giving
        chi-square = 16.67 on df = 1, p = 0.000045; 20
        is the equal-split value and 3 is cells - 1.
        Yates sentences use the continuity correction.
        Goodness-of-fit/McNemar/Fisher are not parsed.
        Correct claims are counted, so the rate is
        null when none stated.
        """
        return chi_square(store.list_traces(),
                          agent_name=agent_name,
                          tag=tag, limit=limit)

    @app.get("/metrics/anova")
    def metrics_anova(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """ANOVA: F is MSB/MSW, not SSB/SSW.

        The judge checks that numbers appear in evidence,
        never recomputes ANOVA, so "group means 10, 12
        and 14, SDs 4, 4 and 4, n = 25 per group, so
        F = 0.17" passes judging whenever those numbers
        are grounded -- 0.17 is SSB/SSW (200/1152); each
        sum of squares is divided by its df first, so
        MSB = 100, MSW = 16, F = 6.25 on df (2, 72),
        p = 0.0031, eta-squared = 0.148. Two-way,
        repeated-measures, ANCOVA and MANOVA sentences
        are not parsed. Correct claims are counted, so
        the rate is null when none stated.
        """
        return anova(store.list_traces(),
                     agent_name=agent_name,
                     tag=tag, limit=limit)

    @app.get("/metrics/linear-regression")
    def metrics_linear_regression(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Linear regression: slope is Sxy/Sxx, not r.

        The judge checks that numbers appear in evidence,
        never recomputes regression, so "x values 1, 2,
        3, 4 and 5, y values 2, 4, 5, 4 and 5, so the
        slope is 0.77" passes judging whenever those
        numbers are grounded -- 0.77 is r; Sxy = 6,
        Sxx = 10, slope = 0.6, intercept = 2.2,
        R-squared = 0.6, prediction at x = 6 is 5.8.
        Multiple, logistic and polynomial regression
        sentences are not parsed. Correct claims are
        counted, so the rate is null when none stated.
        """
        return linear_regression(store.list_traces(),
                                 agent_name=agent_name,
                                 tag=tag, limit=limit)

    @app.get("/metrics/logistic-regression")
    def metrics_logistic_regression(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Logistic regression: odds are not probability.

        The judge checks that numbers appear in evidence,
        never recomputes the sigmoid, so "intercept -1,
        coefficient 0.5, x = 4, so the probability is
        2.72" passes judging whenever those numbers are
        grounded -- 2.72 is the odds; log-odds z = 1,
        probability sigmoid(1) = 0.731, odds exp(1) =
        2.718, odds ratio exp(0.5) = 1.649. Multinomial,
        ordinal and probit sentences are not parsed.
        Correct claims are counted, so the rate is null
        when none stated.
        """
        return logistic_regression(store.list_traces(),
                                   agent_name=agent_name,
                                   tag=tag, limit=limit)

    @app.get("/metrics/poisson")
    def metrics_poisson(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Poisson: the factorial is not optional.

        The judge checks that numbers appear in evidence,
        never recomputes the pmf, so "Poisson with
        lambda = 3, so P(X = 2) = 0.448" passes judging
        whenever those numbers are grounded -- 0.448
        drops the 2!; P(X = 2) = e^-3 * 9/2 = 0.224,
        mean = variance = lambda = 3, sd = sqrt(3) =
        1.732. Cumulative, binomial and normal-
        approximation sentences are not parsed. Correct
        claims are counted, so the rate is null when
        none stated.
        """
        return poisson(store.list_traces(),
                       agent_name=agent_name,
                       tag=tag, limit=limit)

    @app.get("/metrics/binomial")
    def metrics_binomial(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Binomial: the choose term is not optional.

        The judge checks that numbers appear in evidence,
        never recomputes the pmf, so "binomial with
        n = 10 and p = 0.3, so P(X = 3) = 0.0022" passes
        judging whenever those numbers are grounded --
        0.0022 drops C(10, 3) = 120; P(X = 3) = 0.267,
        mean = np = 3, variance = np(1 - p) = 2.1, sd =
        sqrt(2.1) = 1.449. Cumulative, Poisson and
        normal-approximation sentences are not parsed.
        Correct claims are counted, so the rate is null
        when none stated.
        """
        return binomial(store.list_traces(),
                        agent_name=agent_name,
                        tag=tag, limit=limit)

    @app.get("/metrics/normal")
    def metrics_normal(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Normal: sigma is not the variance.

        The judge checks that numbers appear in evidence,
        never recomputes Phi(z), so "normal with
        mu = 100 and sigma = 15, so P(X > 130) = 0.977"
        passes judging whenever those numbers are
        grounded -- 0.977 is the wrong tail; z = 2,
        P(X > 130) = 1 - Phi(2) = 0.0228, variance =
        sigma^2 = 225, not 15, and P(X = 130) = 0 for a
        continuous variable. Interval and empirical-rule
        sentences are not parsed. Correct claims are
        counted, so the rate is null when none stated.
        """
        return normal(store.list_traces(),
                      agent_name=agent_name,
                      tag=tag, limit=limit)

    @app.get("/metrics/exponential")
    def metrics_exponential(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Exponential: rate is not the mean.

        The judge checks that numbers appear in evidence,
        never recomputes e^(-lambda x), so "exponential
        with lambda = 0.5, so the mean is 0.5" passes
        judging whenever those numbers are grounded --
        lambda is the rate; the mean wait is 1 / lambda
        = 2, variance 1 / lambda^2 = 4, P(X > 2) = e^-1
        = 0.368, median ln(2) / lambda = 1.386, and
        P(X = 2) = 0 for a continuous variable.
        Memoryless, conditional and interval sentences
        are not parsed. Correct claims are counted, so
        the rate is null when none stated.
        """
        return exponential(store.list_traces(),
                           agent_name=agent_name,
                           tag=tag, limit=limit)

    @app.get("/metrics/uniform")
    def metrics_uniform(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Uniform: range is not the mean.

        The judge checks that numbers appear in evidence,
        never recomputes (x - a) / (b - a), so "uniform
        on [2, 8], so the mean is 6" passes judging
        whenever those numbers are grounded -- 6 is the
        range b - a; the mean is the midpoint
        (a + b) / 2 = 5, variance (b - a)^2 / 12 = 3,
        density 1 / (b - a) = 0.167, P(X <= 6) = 0.667,
        and P(X = 6) = 0 for a continuous variable.
        Discrete and conditional sentences are not
        parsed. Correct claims are counted, so the
        rate is null when none stated.
        """
        return uniform(store.list_traces(),
                       agent_name=agent_name,
                       tag=tag, limit=limit)

    @app.get("/metrics/geometric")
    def metrics_geometric(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Geometric: trials are not failures.

        The judge checks that numbers appear in evidence,
        never recomputes (1 - p)^(k - 1) p, so "geometric
        with p = 0.25, so the mean is 3" passes judging
        whenever those numbers are grounded -- 3 is the
        mean failures before the first success; the mean
        trials until it is 1 / p = 4, variance
        (1 - p) / p^2 = 12, P(X = 3) = 0.141 and
        P(X > 3) = 0.422. A "failures before" sentence is
        checked under that convention. Memoryless and
        conditional sentences are not parsed. Correct
        claims are counted, so the rate is null when
        none stated.
        """
        return geometric(store.list_traces(),
                         agent_name=agent_name,
                         tag=tag, limit=limit)

    @app.get("/metrics/negative-binomial")
    def metrics_negative_binomial(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Negative binomial: r successes, off by r.

        The judge never recomputes C(k - 1, r - 1)
        p^r (1 - p)^(k - r), so "negative binomial
        with r = 3, p = 0.5, so the mean is 3" passes
        judging whenever grounded -- 3 = r(1 - p) / p
        is mean failures before the 3rd success; mean
        trials until it is r / p = 6, variance
        r(1 - p) / p^2 = 6, P(X = 5) = 0.1875. A
        "failures before" sentence is checked under
        that convention. Conditional sentences are
        not parsed. Correct claims are counted, so
        the rate is null when none stated.
        """
        return negative_binomial(store.list_traces(),
                                 agent_name=agent_name,
                                 tag=tag, limit=limit)

    @app.get("/metrics/hypergeometric")
    def metrics_hypergeometric(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Hypergeometric: without replacement.

        The judge never recomputes C(K, k) C(N - K,
        n - k) / C(N, n), so "hypergeometric with
        N = 20, K = 5, n = 4, so the variance is
        0.75" passes judging whenever grounded --
        0.75 = n p (1 - p) is the binomial variance;
        without replacement the finite population
        correction (N - n) / (N - 1) shrinks it to
        0.632, mean n K / N = 1, P(X = 1) = 0.4696.
        Conditional sentences are not parsed. Correct
        claims are counted, so the rate is null when
        none stated.
        """
        return hypergeometric(store.list_traces(),
                              agent_name=agent_name,
                              tag=tag, limit=limit)

    @app.get("/metrics/beta")
    def metrics_beta(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Beta: a proportion on [0, 1].

        The judge never recomputes alpha /
        (alpha + beta) or I_x(alpha, beta), so
        "beta distribution with alpha = 2, beta = 5,
        so the mean is 0.4" passes judging whenever
        grounded -- 0.4 = alpha / beta is an
        odds-like ratio; the mean is 2/7 = 0.286,
        variance alpha beta / ((alpha + beta)^2
        (alpha + beta + 1)) = 0.0255, mode
        (alpha - 1) / (alpha + beta - 2) = 0.2,
        P(X <= 0.5) = 0.8906. Conditional sentences
        are not parsed. Correct claims are counted,
        so the rate is null when none stated.
        """
        return beta(store.list_traces(),
                    agent_name=agent_name,
                    tag=tag, limit=limit)

    @app.get("/metrics/gamma")
    def metrics_gamma(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Gamma: waiting time, shape times scale.

        The judge never recomputes k * theta or
        the incomplete gamma, so "gamma
        distribution with shape k = 2, scale
        theta = 3, so the mean is 0.6667" passes
        judging whenever grounded -- 0.6667 =
        k / theta treats the scale as a rate;
        the mean is k * theta = 6, variance
        k * theta^2 = 18, mode (k - 1) * theta
        = 3, P(X <= 6) = 0.594. A bare Gamma(a, b)
        pair is not parsed (scale/rate ambiguous);
        conditional sentences are not parsed.
        Correct claims are counted, so the rate
        is null when none stated.
        """
        return gamma(store.list_traces(),
                     agent_name=agent_name,
                     tag=tag, limit=limit)

    @app.get("/metrics/weibull")
    def metrics_weibull(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Weibull: characteristic life is not the mean.

        The judge never recomputes
        lambda * Gamma(1 + 1/k) or
        1 - exp(-(x/lambda)^k), so "weibull
        distribution with shape k = 2, scale
        lambda = 10, so the mean is 10" passes
        judging whenever grounded -- lambda is
        the characteristic life, the age by which
        63.2% have failed; the mean is 8.862,
        variance 21.46, median 8.326, mode 7.071,
        P(X <= 5) = 0.2212, hazard h(10) = 0.2.
        A bare Weibull(a, b) pair is not parsed
        (argument order varies); conditional
        sentences are not parsed. Correct claims
        are counted, so the rate is null when
        none stated.
        """
        return weibull(store.list_traces(),
                       agent_name=agent_name,
                       tag=tag, limit=limit)

    @app.get("/metrics/lognormal")
    def metrics_lognormal(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Lognormal: mu is the mean of ln X, not of X.

        The judge never recomputes
        exp(mu + sigma^2/2) or
        Phi((ln x - mu) / sigma), so "lognormal
        distribution with mu = 1, sigma = 0.5, so
        the mean is 1" passes judging whenever
        grounded -- mu describes ln X; the mean
        is 3.080, median exp(mu) = 2.718, mode
        exp(mu - sigma^2) = 2.117, variance
        2.695, P(X <= 4.482) = 0.8414. A bare
        Lognormal(a, b) pair is not parsed (some
        texts give mean/sd of X); conditional
        sentences are not parsed. Correct claims
        are counted, so the rate is null when
        none stated.
        """
        return lognormal(store.list_traces(),
                         agent_name=agent_name,
                         tag=tag, limit=limit)

    @app.get("/metrics/cauchy")
    def metrics_cauchy(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Cauchy: the mean does not exist.

        The judge never recomputes
        0.5 + arctan((x - x0) / gamma) / pi or
        whether a mean exists, so "Cauchy
        distribution with location x0 = 2, scale
        gamma = 3, so the mean is 2" passes
        judging whenever grounded -- the 1/x^2
        tails make the mean, variance and sd
        undefined; x0 is the median and mode,
        gamma the half-width at half maximum,
        P(X <= 5) = 0.75, f(2) = 0.1061. A bare
        Cauchy(a, b) pair is not parsed (some
        texts give the scale first); conditional
        sentences are not parsed. Correct claims
        are counted, so the rate is null when
        none stated.
        """
        return cauchy(store.list_traces(),
                      agent_name=agent_name,
                      tag=tag, limit=limit)

    @app.get("/metrics/laplace")
    def metrics_laplace(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Laplace: variance is 2b^2, not b^2.

        The judge never recomputes
        1 - 0.5 exp(-(x - mu) / b) or 2b^2, so
        "Laplace distribution with location
        mu = 2, scale b = 3, so the variance
        is 9" passes judging whenever grounded --
        each exponential tail contributes b^2,
        so variance = 18, sd = b*sqrt(2) =
        4.2426 (b is the mean absolute
        deviation), mean = median = mode = mu,
        P(X <= 5) = 0.8161, f(2) = 0.1667. A bare
        Laplace(a, b) pair is not parsed (some
        texts give the scale first); conditional
        sentences are not parsed. Correct claims
        are counted, so the rate is null when
        none stated.
        """
        return laplace(store.list_traces(),
                       agent_name=agent_name,
                       tag=tag, limit=limit)

    @app.get("/metrics/gumbel")
    def metrics_gumbel(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Gumbel: the mean is mu + gamma*beta, not mu.

        The judge never recomputes
        exp(-exp(-(x - mu) / beta)) or
        mu + gamma*beta, so "Gumbel distribution
        with location mu = 2, scale beta = 3, so
        the mean is 2" passes judging whenever
        grounded -- 2 is the mode; the right-skewed
        maximum distribution has median
        mu + 0.3665 beta = 3.0995, mean 3.7316,
        variance pi^2 beta^2 / 6 = 14.8044 (not
        beta^2 = 9), sd pi*beta/sqrt(6) = 3.8476,
        P(X <= 5) = 0.6922, f(2) = 0.1226. A bare
        Gumbel(a, b) pair is not parsed (some
        texts give the scale first) and the
        minimum (reverse) Gumbel is not
        distinguished; conditional sentences are
        not parsed. Correct claims are counted,
        so the rate is null when none stated.
        """
        return gumbel(store.list_traces(),
                      agent_name=agent_name,
                      tag=tag, limit=limit)

    @app.get("/metrics/pareto")
    def metrics_pareto(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Pareto: mean alpha*x_m/(alpha-1), not x_m.

        The judge never recomputes
        1 - (x_m / x)^alpha or
        alpha*x_m/(alpha-1), so "Pareto
        distribution with scale x_m = 2, shape
        alpha = 3, so the mean is 2" passes
        judging whenever grounded -- 2 is the
        mode/minimum; median x_m * 2^(1/alpha)
        = 2.5198, mean 3, variance
        alpha*x_m^2/((alpha-1)^2 (alpha-2)) = 3
        (not x_m^2 = 4), sd 1.7321,
        P(X <= 4) = 0.875, f(2) = 1.5. The mean
        exists only for alpha > 1 and the
        variance only for alpha > 2. A bare
        Pareto(a, b) pair is not parsed, because
        texts disagree on parameter order, and
        generalised/Lomax forms are not
        distinguished; conditional sentences are
        not parsed. Correct claims are counted,
        so the rate is null when none stated.
        """
        return pareto(store.list_traces(),
                      agent_name=agent_name,
                      tag=tag, limit=limit)

    @app.get("/metrics/rayleigh")
    def metrics_rayleigh(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Rayleigh: mean sigma*sqrt(pi/2), not sigma.

        The judge never recomputes
        1 - exp(-x^2 / (2 sigma^2)) or
        sigma*sqrt(pi/2), so "Rayleigh
        distribution with scale sigma = 2, so
        the mean is 2" passes judging whenever
        grounded -- 2 is the mode; median
        sigma*sqrt(2 ln 2) = 2.3548, mean
        2.5066, variance ((4 - pi) / 2) sigma^2
        = 1.7168 (not sigma^2 = 4), sd 1.3103,
        P(X <= 2) = 0.3935 (not 0.5), f(2) =
        0.3033. A bare Rayleigh(a) pair is not
        parsed, because some texts
        parameterise by sigma^2, and
        shifted/generalised forms are not
        distinguished; conditional sentences
        are not parsed. Correct claims are
        counted, so the rate is null when none
        stated.
        """
        return rayleigh(store.list_traces(),
                        agent_name=agent_name,
                        tag=tag, limit=limit)

    @app.get("/metrics/student-t")
    def metrics_student_t(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Student's t: variance nu/(nu-2), not 1.

        The judge never recomputes nu/(nu-2) or
        the t CDF, so "Student's t distribution
        with nu = 5 degrees of freedom, so the
        variance is 1" passes judging whenever
        grounded -- 1 is the standard normal
        variance; mean/median/mode 0, variance
        1.6667, sd 1.2910, P(X <= 1) = 0.8184
        (not normal 0.8413), f(0) = 0.3796.
        The mean exists only for nu > 1 and the
        variance only for nu > 2 (nu = 1 is
        Cauchy). A bare t(a) pair is not parsed,
        because t also names a test statistic,
        and location/scale forms are not
        distinguished; conditional sentences are
        not parsed. Correct claims are counted,
        so the rate is null when none stated.
        """
        return student_t(store.list_traces(),
                         agent_name=agent_name,
                         tag=tag, limit=limit)


    @app.get("/metrics/f-distribution")
    def metrics_f_distribution(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """F distribution: mean d2/(d2-2), not 1.0.

        The judge never recomputes d2/(d2-2) or
        the F CDF, so "F distribution with
        d1 = 5, d2 = 10, so the mean is 1.0"
        passes judging whenever grounded --
        mean 1.25, variance 1.3542, sd 1.1637,
        median 0.9319, mode 0.5, P(X <= 1) =
        0.5349 (not 0.50; median 1 only when
        d1 = d2), f(1) = 0.4955, no mass below
        0. The mean exists only for d2 > 2 and
        the variance only for d2 > 4. A bare
        F(5, 10) pair is not parsed, because F
        also names a test statistic, and
        noncentral forms are not distinguished;
        conditional sentences are not parsed.
        Correct claims are counted, so the rate
        is null when none stated.
        """
        return f_distribution(store.list_traces(),
                              agent_name=agent_name,
                              tag=tag, limit=limit)

    @app.get("/metrics/triangular")
    def metrics_triangular(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Triangular distribution: mean (a+b+c)/3.

        The judge never recomputes (a+b+c)/3 or
        the piecewise CDF, so "triangular
        distribution with a = 0, b = 10, c = 2,
        so the mean is 5" passes judging whenever
        grounded -- mean 4, variance 4.6667,
        sd 2.1602, median 3.6754, mode 2,
        P(X <= 5) = 0.6875, f(2) = 0.2; 5 is the
        midpoint, correct only when c is the
        midpoint, and no mass lies outside
        [a, b]. Conditional sentences are not
        parsed. Correct claims are counted, so
        the rate is null when none stated.
        """
        return triangular(store.list_traces(),
                          agent_name=agent_name,
                          tag=tag, limit=limit)

    @app.get("/metrics/logistic-distribution")
    def metrics_logistic_distribution(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Logistic distribution: variance pi^2 s^2/3.

        The judge never recomputes pi^2 s^2 / 3 or
        sigmoid((x - mu) / s), so "logistic
        distribution with mu = 0, s = 1, so the
        variance is 1" passes judging whenever
        grounded -- mean, median and mode mu = 0,
        variance 3.2899, sd 1.8138, P(X <= 1) =
        0.7311 (not the normal Phi(1) = 0.8413),
        f(0) = 0.25; s is only the scale, not the
        sd. A bare Logistic(a, b) pair is not
        parsed, because parameter order varies;
        "logistic regression" sentences (a
        classifier) and conditional sentences are
        not parsed. Correct claims are counted, so
        the rate is null when none stated.
        """
        return logistic_distribution(
            store.list_traces(), agent_name=agent_name,
            tag=tag, limit=limit)

    @app.get("/metrics/maxwell-boltzmann")
    def metrics_maxwell_boltzmann(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Maxwell-Boltzmann: mean 2a*sqrt(2/pi).

        The judge never recomputes 2a*sqrt(2/pi) or
        the erf CDF, so "Maxwell-Boltzmann
        distribution with a = 2, so the mean is
        2" passes judging whenever grounded --
        mode a*sqrt(2) = 2.8284, median 1.5382a
        = 3.0763, mean 3.1915, variance
        a^2(3pi - 8)/pi = 1.8141, sd 1.3469,
        P(X <= 2) = 0.1987 (not 0.5), f(2) =
        0.2420; a is only the scale, 3a^2 is
        E[X^2] and a*sqrt(3) the rms speed. A
        bare Maxwell(a) is not parsed, because
        some texts parameterise by temperature/
        mass; conditional sentences are not
        parsed. Correct claims are counted, so
        the rate is null when none stated.
        """
        return maxwell_boltzmann(
            store.list_traces(), agent_name=agent_name,
            tag=tag, limit=limit)

    @app.get("/metrics/chi-distribution")
    def metrics_chi_distribution(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Chi: mean sqrt(2)Gamma((k+1)/2)/Gamma(k/2).

        The judge never recomputes the gamma-ratio
        mean or incomplete-gamma CDF, so "chi
        distribution with k = 4, so the mean is
        2" passes judging whenever grounded --
        mode sqrt(k-1) = 1.7321, median 1.8321,
        mean 1.8800, variance k - mean^2 =
        0.4657, sd 0.6824, P(X <= 2) = 0.5940
        (not 0.5), f(2) = 0.5413; sqrt(k) is the
        rms length, k and 2k are the chi-square
        mean/variance of X^2. Chi-square and
        conditional sentences are not parsed.
        Correct claims are counted, so the rate
        is null when none stated.
        """
        return chi_distribution(
            store.list_traces(), agent_name=agent_name,
            tag=tag, limit=limit)

    @app.get("/metrics/nakagami")
    def metrics_nakagami(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Nakagami: omega is E[X^2], not the mean.

        The judge never recomputes the gamma-ratio
        mean or incomplete-gamma CDF, so "nakagami
        distribution with m = 2 and omega = 9, so
        the mean is 3" passes judging whenever
        grounded -- mode 2.5981, median 2.7482,
        mean Gamma(m+1/2)/Gamma(m) * sqrt(omega/m)
        = 2.8200, variance omega - mean^2 =
        1.0478, sd 1.0236, P(X <= 3) = 0.5940
        (not 0.5), f(3) = 0.3609; sqrt(omega) is
        the rms amplitude, omega itself is E[X^2].
        Conditional sentences are not parsed.
        Correct claims are counted, so the rate
        is null when none stated.
        """
        return nakagami(
            store.list_traces(), agent_name=agent_name,
            tag=tag, limit=limit)

    @app.get("/metrics/rice")
    def metrics_rice(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Rice: nu is line-of-sight, not the mean.

        The judge never recomputes the Laguerre/
        Bessel mean or Marcum-Q CDF, so "rice
        distribution with nu = 4 and sigma = 2, so
        the mean is 4" passes judging whenever
        grounded -- mode 4.4170, median 4.4916,
        mean sigma*sqrt(pi/2)*L_{1/2}(-nu^2/
        (2 sigma^2)) = 4.5448, variance 2 sigma^2
        + nu^2 - mean^2 = 3.3451, sd 1.8290,
        P(X <= 4) = 0.3965 (not 0.5), f(4) =
        0.2070; nu is the no-noise amplitude,
        sigma the per-component noise sd.
        Conditional sentences are not parsed.
        Correct claims are counted, so the rate
        is null when none stated.
        """
        return rice(
            store.list_traces(), agent_name=agent_name,
            tag=tag, limit=limit)

    @app.get("/metrics/inverse-gaussian")
    def metrics_inverse_gaussian(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Inverse Gaussian: mu is the mean, not the median.

        The judge never recomputes the two-Phi CDF
        or mu^3/lambda variance, so "inverse
        gaussian distribution with mu = 4 and
        lambda = 16, so the median is 4" passes
        judging whenever grounded -- mode 2.7720,
        median 3.5620, mean mu = 4, variance
        mu^3/lambda = 4, sd 2, P(X <= 4) = 0.5944
        (not 0.5), f(4) = 0.1995; "inverse" names
        the reciprocal cumulant relationship, not
        1/mu. Conditional sentences are not parsed.
        Correct claims are counted, so the rate
        is null when none stated.
        """
        return inverse_gaussian(
            store.list_traces(), agent_name=agent_name,
            tag=tag, limit=limit)

    @app.get("/metrics/levy")
    def metrics_levy(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Levy: no finite mean or variance exists.

        The judge never recomputes the erfc CDF
        or asks whether a mean exists, so "levy
        distribution with c = 3, so the mean
        is 3" passes judging whenever grounded
        -- mode c/3 = 1, median 2.1981c =
        6.5943, P(X <= 3) = 0.3173 (not 0.5),
        f(3) = 0.0807, and any finite mean,
        variance or sd is wrong because the
        x^(-3/2) tail diverges; saying the
        mean is infinite counts correct.
        Conditional sentences are not parsed.
        Correct claims are counted, so the rate
        is null when none stated.
        """
        return levy(
            store.list_traces(), agent_name=agent_name,
            tag=tag, limit=limit)

    @app.get("/metrics/frechet")
    def metrics_frechet(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Frechet: moments exist only for large alpha.

        The judge never recomputes the
        exp(-(x/s)^-alpha) CDF or asks whether
        a moment exists, so "frechet
        distribution with alpha = 3 and s = 2,
        so the mean is 2" passes judging
        whenever grounded -- mode 1.8171,
        median 2.2599, mean 2.7082, variance
        3.3812, P(X <= 2) = 0.3679 (not 0.5);
        for alpha <= 1 there is no finite
        mean, for alpha <= 2 no finite
        variance, and saying so counts
        correct. Conditional sentences are
        not parsed. Correct claims are
        counted, so the rate is null when
        none stated.
        """
        return frechet(
            store.list_traces(), agent_name=agent_name,
            tag=tag, limit=limit)

    @app.get("/metrics/log-logistic")
    def metrics_log_logistic(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Log-logistic: alpha is the median, not the mean.

        The judge never recomputes the
        1/(1+(x/alpha)^-beta) CDF or asks
        whether a moment exists, so
        "log-logistic distribution with
        alpha = 2 and beta = 3, so the mean
        is 2.0" passes judging whenever
        grounded -- mode 1.5874, median 2,
        mean 2.4184, variance 3.8249,
        P(X <= 2) = 0.5 exactly because
        alpha is the median; for beta <= 1
        there is no finite mean, for
        beta <= 2 no finite variance, and
        saying so counts correct.
        Conditional sentences are not
        parsed. Correct claims are counted,
        so the rate is null when none stated.
        """
        return log_logistic(
            store.list_traces(), agent_name=agent_name,
            tag=tag, limit=limit)

    @app.get("/metrics/burr")
    def metrics_burr(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Burr: scale s is not mean/median/mode.

        The judge never recomputes the
        1-(1+(x/s)^c)^-k CDF or asks
        whether a moment exists, so "burr
        distribution with c = 2, k = 2 and
        s = 2, so the mean is 2.0" passes
        judging whenever grounded -- mode
        0.8944, median 1.2872, mean
        1.5708, variance 1.5326,
        P(X <= 2) = 0.75 (not 0.5 at
        x = s); for k <= 1/c there is no
        finite mean, for k <= 2/c no
        finite variance, and saying so
        counts correct. Conditional
        sentences are not parsed. Correct
        claims are counted, so the rate
        is null when none stated.
        """
        return burr(
            store.list_traces(), agent_name=agent_name,
            tag=tag, limit=limit)

    @app.get("/metrics/dagum")
    def metrics_dagum(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Dagum: scale b is not mean/median/mode.

        The judge never recomputes the
        (1+(x/b)^-a)^-p CDF or asks
        whether a moment exists, so "dagum
        distribution with p = 2, a = 3 and
        b = 2, so the mean is 2.0" passes
        judging whenever grounded -- mode
        2.1544, median 2.6830, mean
        3.2245, variance 5.7251,
        P(X <= 2) = 0.25 (not 0.5 at
        x = b; that is only p = 1); for
        a <= 1 there is no finite mean,
        for a <= 2 no finite variance, and
        saying so counts correct.
        Conditional sentences are not
        parsed. Correct claims are
        counted, so the rate is null when
        none stated.
        """
        return dagum(
            store.list_traces(), agent_name=agent_name,
            tag=tag, limit=limit)

    @app.get("/metrics/kumaraswamy")
    def metrics_kumaraswamy(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Kumaraswamy: it is not Beta(a, b).

        The judge never recomputes the
        1-(1-x^a)^b CDF or asks whether
        this is Beta, so "kumaraswamy
        distribution with a = 2 and
        b = 3, so the mean is 0.4" passes
        judging whenever grounded -- 0.4
        is the Beta mean a/(a+b); mode
        0.4472, median 0.4542, mean
        0.4571, variance 0.0410,
        P(X <= 0.5) = 0.5781; bounded
        support means an infinite
        mean/variance claim is always
        wrong. Conditional sentences are
        not parsed. Correct claims are
        counted, so the rate is null when
        none stated.
        """
        return kumaraswamy(
            store.list_traces(), agent_name=agent_name,
            tag=tag, limit=limit)

    @app.get("/metrics/arcsine")
    def metrics_arcsine(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Arcsine: U-shaped, not uniform.

        The judge never recomputes the
        (2/pi)*arcsin CDF or asks whether
        this is uniform, so "arcsine
        distribution with a = 0 and
        b = 1, so the variance is 0.0833"
        passes judging whenever grounded --
        0.0833 is the uniform variance;
        mean/median 0.5, variance 0.125,
        sd 0.3536, P(X <= 0.25) = 0.3333,
        modes at both endpoints; bounded
        support means an infinite
        mean/variance claim is always
        wrong. Conditional sentences are
        not parsed. Correct claims are
        counted, so the rate is null when
        none stated.
        """
        return arcsine(
            store.list_traces(), agent_name=agent_name,
            tag=tag, limit=limit)

    @app.get("/metrics/pert")
    def metrics_pert(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """PERT: the /6 variance is approximate.

        The judge never recomputes the
        scaled-Beta CDF or asks whether
        ((b-a)/6)^2 is exact, so "PERT
        distribution with a = 2, m = 5
        and b = 14, so the variance is 4"
        passes judging whenever grounded --
        4 is the classic approximation;
        mean 6, mode 5, median 5.7657,
        exact variance 4.5714, sd 2.1381,
        P(X <= 6) = 0.5391; bounded
        support means an infinite
        mean/variance claim is always
        wrong. Conditional sentences are
        not parsed. Correct claims are
        counted, so the rate is null when
        none stated.
        """
        return pert(
            store.list_traces(), agent_name=agent_name,
            tag=tag, limit=limit)

    @app.get("/metrics/bernoulli")
    def metrics_bernoulli(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Bernoulli: variance is p(1-p), not p.

        The judge never recomputes p(1-p),
        so "Bernoulli distribution with
        p = 0.3, so the variance is 0.3"
        passes judging whenever grounded --
        0.3 is the mean (and Poisson
        variance); variance 0.21, sd
        0.4583, median and mode 0,
        P(X = 1) = 0.3, P(X <= 0) = 0.7;
        bounded support {0, 1} means an
        infinite mean/variance claim is
        always wrong. Conditional sentences
        are not parsed. Correct claims are
        counted, so the rate is null when
        none stated.
        """
        return bernoulli(
            store.list_traces(), agent_name=agent_name,
            tag=tag, limit=limit)

    @app.get("/metrics/rademacher")
    def metrics_rademacher(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Rademacher: variance is 4p(1-p), not p(1-p).

        The judge never recomputes 4p(1-p),
        so "Rademacher distribution with
        p = 0.7, so the variance is 0.21"
        passes judging whenever grounded --
        0.21 is the Bernoulli variance;
        mean 0.4, variance 0.84, sd
        0.9165, median and mode +1,
        P(X = 1) = 0.7, P(X <= 0) = 0.3;
        bounded support {-1, +1} means an
        infinite mean/variance claim is
        always wrong. Conditional sentences
        are not parsed. Correct claims are
        counted, so the rate is null when
        none stated.
        """
        return rademacher(
            store.list_traces(), agent_name=agent_name,
            tag=tag, limit=limit)

    @app.get("/metrics/skellam")
    def metrics_skellam(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Skellam: variance adds, mean subtracts.

        The judge never recomputes mu1 + mu2,
        so "Skellam distribution with
        mu1 = 5 and mu2 = 3, so the variance
        is 2" passes judging whenever
        grounded -- 2 is the mean; variance
        8, sd 2.8284, median and mode 2,
        P(X = 0) = 0.1131, P(X < 0) =
        0.1851; support is every integer, so
        an infinite mean/variance claim is
        always wrong. Conditional sentences
        are not parsed. Correct claims are
        counted, so the rate is null when
        none stated.
        """
        return skellam(
            store.list_traces(), agent_name=agent_name,
            tag=tag, limit=limit)

    @app.get("/metrics/discrete-uniform")
    def metrics_discrete_uniform(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Discrete uniform: n = b - a + 1 values.

        The judge never recomputes
        (n^2 - 1)/12, so "discrete uniform
        distribution with a = 1 and b = 6,
        so the variance is 2.0833" passes
        judging whenever grounded -- 2.0833
        is the continuous uniform variance;
        variance 2.9167, sd 1.7078, mean 3.5,
        any median in [3, 4], every support
        value a mode, P(X = 6) = 0.1667;
        bounded support, so an infinite
        mean/variance claim is always wrong.
        Conditional sentences are not
        parsed. Correct claims are counted,
        so the rate is null when none stated.
        """
        return discrete_uniform(
            store.list_traces(), agent_name=agent_name,
            tag=tag, limit=limit)

    @app.get("/metrics/zipf")
    def metrics_zipf(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Zipf: P(X = k) = k^-s / zeta(s).

        The judge never recomputes zeta(s),
        so "Zipf distribution with s = 2, so
        the mean is 2" passes judging
        whenever grounded -- the mean is
        infinite at s = 2 (finite only for
        s > 2; variance only for s > 3);
        P(X = 1) = 1/zeta(2) = 0.6079, not
        1/s = 0.5, median and mode 1.
        Conditional and Zipf-Mandelbrot
        sentences are not parsed. Correct
        claims are counted, so the rate is
        null when none stated.
        """
        return zipf(
            store.list_traces(), agent_name=agent_name,
            tag=tag, limit=limit)

    @app.get("/metrics/logarithmic")
    def metrics_logarithmic(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Logarithmic: P(X = k) = c p^k / k.

        The judge never recomputes
        c = -1/ln(1 - p), so "logarithmic
        distribution with p = 0.5, so the
        mean is 1" passes judging whenever
        grounded -- 1 is the geometric
        mean p/(1 - p); P(X = 1) = c p =
        0.7213 not p, mean 1.4427, variance
        0.804, median and mode 1. Support
        starts at 1 and every moment is
        finite. Conditional sentences are
        not parsed. Correct claims are
        counted, so the rate is null when
        none stated.
        """
        return logarithmic(
            store.list_traces(), agent_name=agent_name,
            tag=tag, limit=limit)

    @app.get("/metrics/erlang")
    def metrics_erlang(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Erlang: k exponential stages add.

        The judge never recomputes
        k/lambda, so "Erlang distribution
        with k = 4 and lambda = 2, so the
        mean is 0.5" passes judging whenever
        grounded -- 0.5 is the single-stage
        exponential mean 1/lambda; mean
        k/lambda = 2, variance k/lambda^2
        = 1, median about 1.836, mode
        (k - 1)/lambda = 1.5, P(X <= 2)
        = 0.5665 via the Poisson link.
        Scale-parametrised and conditional
        sentences are not parsed. Correct
        claims are counted, so the rate is
        null when none stated.
        """
        return erlang(
            store.list_traces(), agent_name=agent_name,
            tag=tag, limit=limit)

    @app.get("/metrics/half-normal")
    def metrics_half_normal(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Half-normal: folded normal.

        The judge never recomputes
        sigma*sqrt(2/pi), so "Half-normal
        distribution with sigma = 2, so the
        mean is 0" passes judging whenever
        grounded -- 0 is the unfolded normal
        mean; mean sigma*sqrt(2/pi)
        = 1.5958, variance
        sigma^2*(1 - 2/pi) = 1.4535, median
        sigma*0.6745 = 1.349, mode 0,
        P(X <= 2) = 0.6827 via
        erf(x/(sigma*sqrt(2))), not
        Phi(1) = 0.8413. Conditional
        sentences are not parsed. Correct
        claims are counted, so the rate is
        null when none stated.
        """
        return half_normal(
            store.list_traces(), agent_name=agent_name,
            tag=tag, limit=limit)

    @app.get("/metrics/half-logistic")
    def metrics_half_logistic(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Half-logistic: folded logistic.

        The judge never recomputes 2 s ln 2,
        so "Half-logistic distribution with
        s = 2, so the mean is 0" passes
        judging whenever grounded -- 0 is
        the unfolded logistic mean; mean
        2 s ln 2 = 2.7726, variance
        s^2*(pi^2/3 - 4 ln^2 2) = 5.4722,
        median s ln 3 = 2.1972, mode 0,
        P(X <= 2) = tanh(0.5) = 0.4621, not
        sigmoid(1) = 0.7311. Conditional
        sentences are not parsed. Correct
        claims are counted, so the rate is
        null when none stated.
        """
        return half_logistic(
            store.list_traces(), agent_name=agent_name,
            tag=tag, limit=limit)

    @app.get("/metrics/half-cauchy")
    def metrics_half_cauchy(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Half-Cauchy: folded Cauchy, no mean.

        The judge never recomputes
        (2/pi) arctan(x/gamma), so
        "Half-Cauchy distribution with
        gamma = 2, so the mean is 0" passes
        judging whenever grounded -- 0 is
        the unfolded Cauchy centre; the
        mean and variance do not exist,
        median gamma = 2, mode 0,
        P(X <= 2) = 0.5, not unfolded CDF
        0.75. Conditional sentences are not
        parsed. Correct claims are counted,
        so the rate is null when none stated.
        """
        return half_cauchy(
            store.list_traces(), agent_name=agent_name,
            tag=tag, limit=limit)

    @app.get("/metrics/folded-normal")
    def metrics_folded_normal(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Folded normal: X = |N(mu, sigma^2)|.

        The judge never recomputes
        Phi((x-mu)/sigma) - Phi((-x-mu)/sigma),
        so "Folded normal distribution with
        mu = 1 and sigma = 2, so the mean
        is 1" passes judging whenever
        grounded -- 1 is the unfolded
        normal mean; mean 1.7912, variance
        1.7917, median 1.5245, mode 0,
        P(X <= 2) = 0.6247, not Phi(0.5) =
        0.6915. Conditional sentences are
        not parsed. Correct claims are
        counted, so the rate is null when
        none stated.
        """
        return folded_normal(
            store.list_traces(), agent_name=agent_name,
            tag=tag, limit=limit)

    @app.get("/metrics/truncated-normal")
    def metrics_truncated_normal(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Truncated normal: N(mu, sigma^2) on [a, b].

        The judge never renormalises by
        Z = Phi(beta) - Phi(alpha), so
        "Truncated normal distribution with
        mu = 1 and sigma = 2 on [0, 4], so
        the mean is 1" passes judging
        whenever grounded -- 1 is the
        untruncated normal mean; mean
        1.7125, variance 1.1210, median
        1.6155, mode 1, P(X <= 2) = 0.6130,
        not Phi(0.5) = 0.6915. Conditional
        sentences are not parsed. Correct
        claims are counted, so the rate is
        null when none stated.
        """
        return truncated_normal(
            store.list_traces(), agent_name=agent_name,
            tag=tag, limit=limit)

    @app.get("/metrics/censored-normal")
    def metrics_censored_normal(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Censored normal: Y = clamp(X, a, b).

        The judge never piles the outside
        mass onto the bounds, so "Censored
        normal distribution with mu = 1 and
        sigma = 2 on [0, 4], so the mean is
        1" passes judging whenever grounded
        -- 1 is the uncensored normal mean;
        mean 1.3370, variance 1.8136, median
        1, P(X = 0) = 0.3085, P(X <= 2) =
        0.6915, not the truncated mean
        1.7125 or a zero atom at the bound.
        Conditional sentences are not
        parsed. Correct claims are counted,
        so the rate is null when none stated.
        """
        return censored_normal(
            store.list_traces(), agent_name=agent_name,
            tag=tag, limit=limit)

    @app.get("/metrics/rectified-normal")
    def metrics_rectified_normal(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Rectified normal: Y = max(0, X).

        The judge never piles the negative
        mass onto exactly 0, so "Rectified
        normal distribution with mu = 1 and
        sigma = 2, so the mean is 1" passes
        judging whenever grounded -- 1 is
        the unrectified normal mean; mean
        1.3956, variance 2.2138, median 1,
        P(X = 0) = 0.3085, P(X <= 2) =
        0.6915, not the folded mean 1.7912
        or a zero atom at 0. Conditional
        sentences are not parsed. Correct
        claims are counted, so the rate is
        null when none stated.
        """
        return rectified_normal(
            store.list_traces(), agent_name=agent_name,
            tag=tag, limit=limit)

    @app.get("/metrics/skew-normal")
    def metrics_skew_normal(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Skew-normal: xi is not the mean.

        The judge never shifts the location
        by the shape, so "Skew-normal
        distribution with xi = 1, omega = 2
        and alpha = 4, so the mean is 1"
        passes judging whenever grounded --
        1 is only the location xi; mean
        2.5481, variance 1.6033, sd 1.2662,
        skewness 0.7844, P(X <= 1) = 0.0780,
        not omega^2 = 4, alpha = 4 or the
        plain normal 0.5. The CDF is
        integrated numerically (no elementary
        form); median/mode claims are not
        checked. Conditional sentences are
        not parsed. Correct claims are
        counted, so the rate is null when
        none stated.
        """
        return skew_normal(
            store.list_traces(), agent_name=agent_name,
            tag=tag, limit=limit)

    @app.get("/metrics/two-piece-normal")
    def metrics_two_piece_normal(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Two-piece normal: mu is the mode, not the mean.

        The judge never splits mass by the
        scales, so "Two-piece normal
        distribution with mu = 1, sigma_left
        = 1 and sigma_right = 3, so the mean
        is 1" passes judging whenever
        grounded -- 1 is only the join;
        mean 2.5958, variance 4.4535, sd
        2.1103, median 2.2922, mode 1,
        P(X <= 1) = 0.25, not the
        averaged-scale variance 4,
        sigma_right^2 = 9 or 0.5.
        Conditional sentences are not
        parsed. Correct claims are counted,
        so the rate is null when none stated.
        """
        return two_piece_normal(
            store.list_traces(), agent_name=agent_name,
            tag=tag, limit=limit)

    @app.get("/metrics/generalized-normal")
    def metrics_generalized_normal(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Generalized normal: alpha is not the sd.

        The judge never applies the Gamma
        factor, so "Generalized normal
        distribution with mu = 1, alpha = 2
        and beta = 4, so the variance is 4"
        passes judging whenever grounded --
        4 is only alpha^2; mean/median/mode
        1, variance 1.3520, sd 1.1627,
        P(X <= 3) = 0.9660, not the
        plain-normal alpha^2/2 = 2, the
        Laplace 2*alpha^2 = 8 or alpha as
        the sd. beta = 1 is Laplace,
        beta = 2 is normal with sigma =
        alpha/sqrt(2). Conditional sentences
        are not parsed. Correct claims are
        counted, so the rate is null when
        none stated.
        """
        return generalized_normal(
            store.list_traces(), agent_name=agent_name,
            tag=tag, limit=limit)

    @app.get("/metrics/asymmetric-laplace")
    def metrics_asymmetric_laplace(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Asymmetric Laplace: mu is the mode.

        The judge never applies the kappa tilt,
        so "Asymmetric Laplace distribution
        with mu = 1, sigma = 2 and kappa = 2,
        so the mean is 1" passes judging
        whenever grounded -- 1 is only mu, the
        mode; mean -1.1213, median -0.3294,
        variance 8.5, sd 2.9155, P(X <= 1) =
        0.8, P(X <= 3) = 0.9882, not sigma^2
        = 4 as the variance, sigma as the sd
        or the symmetric 0.5 split. kappa = 1
        is the symmetric Laplace with b =
        sigma/sqrt(2). Conditional sentences
        are not parsed. Correct claims are
        counted, so the rate is null when
        none stated.
        """
        return asymmetric_laplace(
            store.list_traces(), agent_name=agent_name,
            tag=tag, limit=limit)

    @app.get("/metrics/birnbaum-saunders")
    def metrics_birnbaum_saunders(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Birnbaum-Saunders: beta is the median.

        The judge never applies the fatigue-life
        CDF, so "Birnbaum-Saunders distribution
        with alpha = 0.5 and beta = 2, so the
        mean is 2" passes judging whenever
        grounded -- 2 is only beta, the median;
        mean 2.25, mode 1.5370, variance
        1.3125, sd 1.1456, skewness 1.4548,
        P(X <= 2) = 0.5, P(X <= 4) = 0.9214,
        not (alpha*beta)^2 = 1 as the variance,
        alpha*beta as the sd, alpha as the
        skewness or the normal CDF with mean
        beta. Conditional sentences are not
        parsed. Correct claims are counted, so
        the rate is null when none stated.
        """
        return birnbaum_saunders(
            store.list_traces(), agent_name=agent_name,
            tag=tag, limit=limit)

    @app.get("/metrics/inverse-gamma")
    def metrics_inverse_gamma(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Inverse-gamma: moments need big alpha.

        The judge never applies the inverse-gamma
        CDF, so "inverse-gamma distribution with
        alpha = 5 and beta = 4, so the mean is
        0.8" passes judging whenever grounded --
        0.8 is only beta/alpha; mean 1, median
        0.8564, mode 0.6667, variance 0.3333, sd
        0.5774, skewness 3.4641, P(X <= 1) =
        0.6288, P(X <= 4) = 0.9963, not
        (beta/alpha)^2 = 0.64 as the variance,
        beta/alpha as the sd, alpha as the
        skewness, the plain gamma CDF or a
        finite mean at alpha <= 1, variance/sd
        at alpha <= 2 or skewness at alpha <= 3.
        Conditional sentences are not parsed.
        Correct claims are counted, so the rate
        is null when none stated.
        """
        return inverse_gamma(
            store.list_traces(), agent_name=agent_name,
            tag=tag, limit=limit)

    @app.get("/metrics/generalized-pareto")
    def metrics_generalized_pareto(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Generalized Pareto: xi sets the tail.

        The judge never applies the generalized
        Pareto CDF, so "generalized Pareto
        distribution with xi = 0.25 and
        sigma = 2, so the mean is 2" passes
        judging whenever grounded -- 2 is only
        sigma, the exponential mean; mean
        2.6667, median 1.5137, mode 0, variance
        14.2222, sd 3.7712, skewness 7.0711,
        P(X <= 2) = 0.5904, P(X > 2) = 0.4096,
        not sigma^2 = 4 as the variance,
        sigma*ln2 = 1.3863 as the median, 2 as
        the skewness, the plain Pareto or
        exponential CDF or a finite mean at
        xi >= 1, variance/sd at xi >= 1/2 or
        skewness at xi >= 1/3. Conditional
        sentences are not parsed. Correct
        claims are counted, so the rate is
        null when none stated.
        """
        return generalized_pareto(
            store.list_traces(), agent_name=agent_name,
            tag=tag, limit=limit)

    @app.get("/metrics/lindley")
    def metrics_lindley(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Lindley: not just an exponential.

        The judge never applies the Lindley CDF,
        so "Lindley distribution with theta = 2,
        so the mean is 0.5" passes judging
        whenever grounded -- 0.5 is only
        1/theta, the exponential mean; mean
        0.6667, median 0.4872, mode 0, variance
        0.3889, sd 0.6236, skewness 1.7563,
        P(X <= 1) = 0.7744, P(X > 1) = 0.2256,
        not 1/theta^2 = 0.25 as the variance,
        ln2/theta = 0.3466 as the median, 2 as
        the skewness, or the exponential or
        Gamma(2, theta) CDF. Conditional
        sentences are not parsed. Correct
        claims are counted, so the rate is
        null when none stated.
        """
        return lindley(
            store.list_traces(), agent_name=agent_name,
            tag=tag, limit=limit)

    @app.get("/metrics/gompertz")
    def metrics_gompertz(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Gompertz: hazard grows, not constant.

        Parameterization: shape a > 0, rate
        b > 0, density
        b*exp(a*x)*exp(-(b/a)*(exp(a*x)-1)),
        CDF 1 - exp(-(b/a)*(exp(a*x)-1)),
        x >= 0. The judge never applies the
        Gompertz CDF, so "Gompertz
        distribution with shape a = 1 and
        rate b = 0.5, so the mean is 2"
        passes judging whenever grounded --
        2 is only 1/b, the exponential mean;
        mean 0.9229, median 0.8697, mode
        0.6931, variance 0.3296, sd 0.5741,
        skewness 0.4342, P(X <= 1) = 0.5765,
        P(X > 1) = 0.4235, not 1/b^2 = 4 as
        the variance, ln2/b = 1.3863 as the
        median, 0 as the mode, 2 as the
        skewness, or the exponential(rate b)
        CDF (only the a -> 0 limit).
        Conditional sentences are not
        parsed. Correct claims are counted,
        so the rate is null when none stated.
        """
        return gompertz(
            store.list_traces(), agent_name=agent_name,
            tag=tag, limit=limit)

    @app.get("/metrics/inverse-weibull")
    def metrics_inverse_weibull(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Inverse Weibull: not the plain Weibull.

        Parameterization: shape c > 0, scale
        lambda > 0, density
        (c/lambda)*(lambda/x)^(c+1)*
        exp(-(lambda/x)^c), CDF
        1 - exp(-(lambda/x)^c), x > 0. The
        judge never applies the inverse
        Weibull CDF, so "Inverse Weibull
        distribution with shape c = 2 and
        scale lambda = 1, so the mean is
        0.8862" passes judging whenever
        grounded -- 0.8862 is only the plain
        Weibull mean Gamma(1.5); mean
        Gamma(0.5) = 1.7725, median 1.2011,
        mode 0.8165, P(X <= 2) = 0.2212,
        P(X > 2) = 0.7788, not the Weibull
        median 0.8326, mode 0.7071 or CDF
        0.9817, and no finite variance at
        c = 2, mean at c <= 1 or skewness
        at c <= 3. Conditional sentences
        are not parsed. Correct claims are
        counted, so the rate is null when
        none stated.
        """
        return inverse_weibull(
            store.list_traces(), agent_name=agent_name,
            tag=tag, limit=limit)

    @app.get("/metrics/lomax")
    def metrics_lomax(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Lomax: Pareto type II, shifted to zero.

        Parameterization: shape alpha > 0, scale
        lambda > 0, density
        (alpha/lambda)*(1+x/lambda)^-(alpha+1),
        CDF 1 - (lambda/(lambda+x))^alpha,
        x >= 0. The judge never applies the
        Lomax CDF, so "Lomax distribution with
        shape alpha = 4 and scale lambda = 2,
        so the mean is 2.6667" passes judging
        whenever grounded -- 2.6667 is only
        the plain Pareto mean; Lomax mean
        0.6667, median 0.3784, mode 0,
        P(X <= 2) = 0.9375, P(X > 2) = 0.0625,
        not the Pareto median 2.3784 or mode
        2, and no finite variance at
        alpha <= 2, mean at alpha <= 1 or
        skewness at alpha <= 3. Conditional
        sentences are not parsed. Correct
        claims are counted, so the rate is
        null when none stated.
        """
        return lomax(
            store.list_traces(), agent_name=agent_name,
            tag=tag, limit=limit)

    @app.get("/metrics/inverse-rayleigh")
    def metrics_inverse_rayleigh(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Inverse Rayleigh: reciprocal, heavy tail.

        Parameterization: scale sigma > 0,
        density (2 sigma^2/x^3) exp(-sigma^2/x^2),
        CDF exp(-sigma^2/x^2), x > 0. The judge
        never applies that CDF, so "Inverse
        Rayleigh distribution with scale
        sigma = 1, so the mean is 1.2533" passes
        judging whenever grounded -- 1.2533 is
        only the plain Rayleigh mean; inverse
        Rayleigh mean 1.7725, median 1.2011,
        mode 0.8165, P(X <= 2) = 0.7788,
        P(X > 2) = 0.2212, not the Rayleigh
        median 1.1774, mode 1 or CDF 0.8647,
        and no finite variance, sd or skewness
        at any sigma (E[X^2] diverges).
        Conditional sentences are not parsed.
        Correct claims are counted, so the rate
        is null when none stated.
        """
        return inverse_rayleigh(
            store.list_traces(), agent_name=agent_name,
            tag=tag, limit=limit)

    @app.get("/metrics/half-t")
    def metrics_half_t(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Half-t: folded Student's t, X = sigma*|T_nu|.

        Parameterization: degrees of freedom
        nu > 0, scale sigma > 0, density
        2*t_pdf(x/sigma; nu)/sigma, CDF
        2*T_nu(x/sigma) - 1, x >= 0. The judge
        never applies that CDF, so "Half-t
        distribution with degrees of freedom
        nu = 3 and scale sigma = 1, so the
        mean is 0.7979" passes judging
        whenever grounded -- 0.7979 is only
        the half-normal mean; half-t mean
        1.1027, variance 1.7841, sd 1.3357,
        median 0.7649, mode 0,
        P(X <= 1) = 0.6090, P(X > 1) = 0.3910,
        not the plain Student's t mean/median
        0 or CDF 0.8045, and no finite mean
        at nu <= 1, variance/sd at nu <= 2 or
        skewness at nu <= 3. Conditional
        sentences are not parsed. Correct
        claims are counted, so the rate is
        null when none stated.
        """
        return half_t(
            store.list_traces(), agent_name=agent_name,
            tag=tag, limit=limit)

    @app.get("/metrics/moyal")
    def metrics_moyal(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Moyal: right-skewed, mode at mu.

        Parameterization: location mu, scale
        sigma > 0, density
        exp(-(z + exp(-z))/2)/(sqrt(2 pi)
        sigma), CDF erfc(exp(-z/2)/sqrt(2)),
        z = (x - mu)/sigma. The judge never
        applies that CDF, so "Moyal
        distribution with location mu = 0
        and scale sigma = 1, so the mean is
        0.5772" passes judging whenever
        grounded -- 0.5772 is only the
        Gumbel mean; Moyal mean 1.2704,
        variance 4.9348, sd 2.2214, median
        0.7876, mode 0, skewness 1.5351,
        P(X <= 1) = 0.5442, P(X > 1) =
        0.4558, not the normal mean/median
        0, skewness 0 or CDF 0.8413, and not
        the Gumbel variance 1.6449, median
        0.3665, skewness 1.1395 or CDF
        0.6922. Conditional sentences are
        not parsed. Correct claims are
        counted, so the rate is null when
        none stated.
        """
        return moyal(
            store.list_traces(), agent_name=agent_name,
            tag=tag, limit=limit)

    @app.get("/metrics/semicircle")
    def metrics_semicircle(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Wigner semicircle: bounded, symmetric.

        Parameterization: centre mu, radius
        R > 0, support [mu - R, mu + R],
        density 2 sqrt(R^2 - (x - mu)^2)
        /(pi R^2), CDF 1/2 +
        [t sqrt(1 - t^2) + asin(t)]/pi,
        t = (x - mu)/R clamped. The judge
        never applies that CDF, so "Wigner
        semicircle distribution with centre
        mu = 0 and radius R = 2, so the
        variance is 1.3333" passes judging
        whenever grounded -- 1.3333 is only
        the uniform variance on the same
        support; semicircle mean, median
        and mode 0, variance 1, sd 1,
        skewness 0, P(X <= 1) = 0.8045,
        P(X > 1) = 0.1955, not the uniform
        sd 1.1547 or CDF 0.75, and not the
        arcsine variance 2, sd 1.4142 or
        CDF 0.6667. Conditional sentences
        are not parsed. Correct claims are
        counted, so the rate is null when
        none stated.
        """
        return semicircle(
            store.list_traces(), agent_name=agent_name,
            tag=tag, limit=limit)

    @app.get("/metrics/raised-cosine")
    def metrics_raised_cosine(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst steps to return."),
    ) -> dict:
        """Raised cosine: bounded, symmetric.

        Parameterization: centre mu, scale
        s > 0, support [mu - s, mu + s],
        density [1 + cos(pi (x - mu)/s)]/(2s),
        CDF 1/2 [1 + t + sin(pi t)/pi],
        t = (x - mu)/s clamped. The judge
        never applies that CDF, so "raised
        cosine distribution with centre
        mu = 0 and scale s = 2, so the
        variance is 0.6667" passes judging
        whenever grounded -- 0.6667 is only
        the triangular variance on the same
        support; raised cosine mean, median
        and mode 0, variance 0.5228, sd
        0.7230, skewness 0, P(X <= 1) =
        0.9092, P(X > 1) = 0.0908, not the
        semicircle variance 1, sd 1 or CDF
        0.8045, and not the uniform variance
        1.3333, sd 1.1547 or CDF 0.75.
        Conditional sentences are not
        parsed. Correct claims are counted,
        so the rate is null when none stated.
        """
        return raised_cosine(
            store.list_traces(), agent_name=agent_name,
            tag=tag, limit=limit)

    @app.get("/metrics/step-repeats")
    def metrics_step_repeats(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        min_repeats: int = Query(
            default=2, ge=2, le=100,
            description="Occurrences of one step before it counts."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst traces to return."),
    ) -> dict:
        """Repeated steps within one run: possible agent loops.

        Same type + same normalised content repeated in one trace;
        later copies are redundant and their reported latency/cost is
        wasted. Consecutive repeats suggest a stuck loop, scattered
        repeats may be a legitimate re-check -- positions are shown.
        Rates are null with no traces, never a clean 0%.
        """
        return step_repeats(store.list_traces(), agent_name=agent_name,
                            tag=tag, min_repeats=min_repeats, limit=limit)

    @app.get("/metrics/step-sequence")
    def metrics_step_sequence(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        skew_tolerance_ms: float = Query(
            default=1000, ge=0, le=86400000,
            description="Timestamp skew ignored before flagging."),
        limit: int = Query(default=10, ge=1, le=100,
                           description="Worst traces to return."),
    ) -> dict:
        """Step-sequence integrity: does each trace replay believably?

        Flags output recorded before its prompt, work after the final
        output, multiple outputs in one trace, step timestamps going
        backwards, and steps predating their trace (beyond the skew
        tolerance). A review queue, not a verdict; missing prompts or
        outputs are instrumentation coverage, not counted here. The
        issue rate is null with no traces, never a clean 0%.
        """
        return step_sequence(store.list_traces(), agent_name=agent_name,
                             tag=tag,
                             skew_tolerance_ms=skew_tolerance_ms,
                             limit=limit)

    @app.get("/metrics/flakiness")
    def metrics_flakiness(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        min_runs: int = Query(default=2, ge=2, le=100,
                              description="Minimum repeats per group."),
        limit: int = Query(default=20, ge=1, le=100,
                           description="Groups to return, worst first."),
    ) -> dict:
        """Repeat-run flakiness: same agent + same input, verdict split.

        Groups exact (normalised) input repeats; inconsistency is the
        minority-verdict share and needs two judged runs. Unjudged runs
        never count as pass/fail; the inconsistent-group rate is null
        when no repeated input is comparable, not evidence of stability.
        """
        return flakiness(store.list_traces(), agent_name=agent_name,
                         tag=tag, min_runs=min_runs, limit=limit)

    @app.get("/metrics/drift")
    def metrics_drift(
        window_days: int = Query(default=7, ge=1, le=90,
                                 description="Days per window; current "
                                 "window vs the one before it."),
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        min_judged: int = Query(default=5, ge=1, le=100000,
                                description="Judged steps each window "
                                "needs before a verdict is called."),
    ) -> dict:
        """Quality drift: recent window vs the previous equal window.

        Pass-rate/groundedness/latency/cost deltas plus a
        two-proportion z-test: verdict is regressed/improved only for
        a >=5-point move at p<0.05, watch for a material but noisy
        move, and insufficient_data (never stable) when either
        window has too few judged steps.
        """
        return quality_drift(store.list_traces(), window_days=window_days,
                             agent_name=agent_name, tag=tag,
                             min_judged=min_judged)


    @app.get("/metrics/instrumentation")
    def metrics_instrumentation(
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=5, ge=1, le=50,
                           description="Example traces per gap."),
    ) -> dict:
        """Instrumentation coverage: can the recorded traces be trusted?

        Per-check recording completeness (steps/prompt/output,
        evidence on outputs, judged share, latency/cost reported,
        tags) with example traces for core gaps. Verdict ignores
        latency/cost, which can legitimately be zero locally; rates
        are null on empty denominators, never invented 100%.
        """
        return instrumentation_coverage(
            store.list_traces(), agent_name=agent_name, tag=tag,
            limit=limit)

    @app.get("/dataset/export")
    def export_dataset(
        verdict: str = Query(
            default="judged",
            pattern="^(judged|passed|flagged|unjudged|all)$",
            description="Which output steps to include; judged (default) "
            "is the labelled eval set.",
        ),
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent substring."),
        tag: str | None = Query(
            default=None, description="Exact tag match."),
        limit: int = Query(default=1000, ge=1, le=10000,
                           description="Max rows, oldest first."),
    ) -> Response:
        """Export output steps as a JSONL eval dataset (one row per step).

        Each row carries input, output, evidence, verdict, judge scores,
        flagged claims and any human feedback label, oldest first so the
        dataset order is stable as new traces arrive. Rows are what was
        stored (redacted at ingestion when redaction is on); unjudged
        rows have a null judge block, never an invented label.
        """
        rows = dataset_rows(
            store.list_traces(), agent_name=agent_name, tag=tag,
            verdict=verdict, limit=limit,
        )
        return Response(
            content=to_jsonl(rows),
            media_type="application/x-ndjson",
            headers={
                "Content-Disposition":
                    'attachment; filename="replaylens-dataset.jsonl"',
                "X-ReplayLens-Rows": str(len(rows)),
            },
        )

    @app.get("/metrics/trend")
    def metrics_trend_endpoint(
        bucket: str = Query(default="day", description="day or hour"),
        limit: int = Query(default=14, ge=1, le=90,
                           description="Most recent buckets to return"),
    ) -> dict:
        """Pass rate / groundedness / latency / cost over time.

        Traces bucket by recorded created_at (UTC), empty buckets in
        range included; quality is null until output steps are judged.
        """
        if bucket not in BUCKETS:
            raise HTTPException(
                status_code=422,
                detail=f"bucket must be one of: {', '.join(sorted(BUCKETS))}",
            )
        return metrics_trend(store.list_traces(), bucket=bucket, limit=limit)

    @app.get("/quality-gate")
    def quality_gate(
        agent_name: str | None = Query(
            default=None, description="Only traces whose agent name "
            "contains this (case-insensitive)."),
        last_n_traces: int | None = Query(
            default=None, ge=1, le=1000,
            description="Only the most recent N traces in scope."),
        min_pass_rate: float | None = Query(default=0.8, ge=0, le=1),
        min_avg_groundedness: float | None = Query(
            default=0.7, ge=0, le=1),
        max_flagged_claims: int | None = Query(default=None, ge=0),
        min_regression_pass_rate: float | None = Query(
            default=None, ge=0, le=1),
        max_avg_latency_ms_per_step: float | None = Query(
            default=None, ge=0),
        max_avg_cost_per_trace_usd: float | None = Query(
            default=None, ge=0),
        min_judged_output_steps: int = Query(default=1, ge=0, le=100000),
    ) -> dict:
        """CI quality gate over recent judged traces.

        Each threshold set becomes a named check; status is passed
        only when every check passes, failed when any fails, and
        insufficient_data when a check cannot be evaluated (e.g.
        nothing judged yet) — the gate never passes on missing data.
        Defaults: pass rate at least 0.8, groundedness at least 0.7;
        set a minimum to 0 to effectively disable that check.
        examples/quality_gate.py turns this into a CI exit code
        (0 passed, 1 failed, 2 insufficient data/unreachable).
        """
        return evaluate_quality_gate(
            store.list_traces(),
            store.list_regression_runs(),
            agent_name=agent_name,
            last_n_traces=last_n_traces,
            min_pass_rate=min_pass_rate,
            min_avg_groundedness=min_avg_groundedness,
            max_flagged_claims=max_flagged_claims,
            min_regression_pass_rate=min_regression_pass_rate,
            max_avg_latency_ms_per_step=max_avg_latency_ms_per_step,
            max_avg_cost_per_trace_usd=max_avg_cost_per_trace_usd,
            min_judged_output_steps=min_judged_output_steps,
        )

    @app.get("/agents/comparison")
    def agents_comparison(
        sort: str = Query(
            default="pass_rate",
            description="Sort agents by: " + ", ".join(sorted(SORTS)) + ".",
        ),
    ) -> list[dict]:
        """Compare agents side by side, aggregated from recorded traces.

        One row per agent_name: trace/step counts, judge pass rate and
        average groundedness (null until output steps are judged),
        flagged-claim kinds, latency/cost as reported by the agent, and
        regression test/run outcomes. Quality sorts put unjudged agents
        last rather than treating them as best or worst.
        """
        if sort not in SORTS:
            raise HTTPException(
                status_code=422,
                detail=f"sort must be one of: {', '.join(sorted(SORTS))}",
            )
        return compare_agents(
            store.list_traces(),
            store.list_regression_tests(),
            store.list_regression_runs(),
            sort=sort,
        )


    @app.get("/failures")
    def failures(
        kind: str | None = Query(
            default=None, description="Only this flagged-claim kind."),
        agent_name: str | None = Query(
            default=None, description="Only traces whose agent name "
            "contains this (case-insensitive)."),
        tag: str | None = Query(
            default=None, description="Only traces with this exact tag "
            "(normalised, as stored)."),
        min_occurrences: int = Query(default=1, ge=1, le=100000),
        limit: int = Query(default=20, ge=1, le=200),
    ) -> dict:
        """Repeated flagged claims grouped into triage clusters.

        The same claim flagged across many traces is one bug: clusters
        group by kind + normalised claim text (numbers/entities kept,
        so different wrong answers stay separate), most frequent first,
        with distinct traces/agents, first/last seen, and whether a
        regression test already covers the claim.
        """
        if kind is not None and kind not in FAILURE_KINDS:
            raise HTTPException(
                status_code=422,
                detail=f"kind must be one of: {', '.join(sorted(FAILURE_KINDS))}",
            )
        return cluster_failures(
            store.list_traces(),
            store.list_regression_tests(),
            kind=kind,
            agent_name=agent_name,
            tag=tag,
            min_occurrences=min_occurrences,
            limit=limit,
        )

    @app.get("/tags")
    def tags_summary(
        sort: str = Query(
            default="traces",
            description="Sort tags by: " + ", ".join(sorted(TAG_SORTS)) + ".",
        ),
        limit: int = Query(default=50, ge=1, le=200),
    ) -> dict:
        """Compare tagged groups (prod vs prompt-v2) side by side.

        Per tag: traces, agents, judge pass rate and average
        groundedness over judged output steps (null until judged),
        flagged claims, latency/cost as reported, last seen. A trace
        with several tags counts once in each tag; untagged traces are
        counted separately. Quality sorts put unjudged tags last.
        """
        if sort not in TAG_SORTS:
            raise HTTPException(
                status_code=422,
                detail=f"sort must be one of: {', '.join(sorted(TAG_SORTS))}",
            )
        return summarize_tags(store.list_traces(), sort=sort, limit=limit)

    @app.get("/judge/disagreements")
    def judge_disagreements(
        direction: str | None = Query(
            default=None,
            pattern="^(suspected_false_positive|suspected_false_negative)$",
            description="Only one direction: suspected_false_positive "
            "(human overruled a flag) or suspected_false_negative "
            "(human overruled a pass).",
        ),
        agent_name: str | None = Query(
            default=None, description="Case-insensitive agent-name substring."
        ),
        tag: str | None = Query(
            default=None, description="Exact tag match (normalised)."
        ),
        limit: int = Query(default=50, ge=1, le=200),
    ) -> dict:
        """Review queue of judge verdicts a human overruled.

        /metrics reports the agreement rate; this returns the actual
        disagree cases (answer, evidence, flagged claims, human note)
        newest label first, split into suspected false positives and
        false negatives, so judge fixes start from real examples.
        """
        return disagreement_queue(
            store.list_traces(), direction=direction,
            agent_name=agent_name, tag=tag, limit=limit)

    @app.get("/judge/evaluation")
    def judge_evaluation() -> dict:
        """Score the rule-based judge on hand-labelled synthetic cases.

        Always the deterministic rule judge, even when an LLM judge is
        configured: evaluating the LLM judge would spend provider calls
        per request. Small synthetic dataset — a regression guard, not
        a real-world accuracy claim (see app/judge_eval.py).
        """
        return evaluate_judge(RuleBasedJudge())

    @app.get("/", include_in_schema=False)
    def dashboard() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    return app


# The runnable app persists to SQLite by default (override the location
# with REPLAYLENS_DB_PATH). Set REPLAYLENS_DATABASE_URL to a PostgreSQL
# URL to use PostgresStore instead (pip install -r
# requirements-postgres.txt); it takes precedence over the SQLite path.
app = create_app(
    seed=True,
    db_path=os.environ.get("REPLAYLENS_DB_PATH") or ("/tmp/replaylens.db" if os.environ.get("VERCEL") else "replaylens.db"),
    database_url=os.environ.get("REPLAYLENS_DATABASE_URL") or None,
)
