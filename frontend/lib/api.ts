export const API_URL =
  process.env.NEXT_PUBLIC_API_URL?.replace(/\/$/, "") ??
  (process.env.NODE_ENV === "production" ? "" : "http://127.0.0.1:8000");

export interface FlaggedClaim {
  claim: string;
  overlap: number;
  reason: string;
  kind: string;
}

export interface HumanFeedback {
  verdict: "agree" | "disagree";
  note: string;
  created_at: string;
}

export interface JudgeResult {
  step_id: string;
  groundedness_score: number | null;
  relevance_score: number | null;
  instruction_following_score: number | null;
  flagged_claims: FlaggedClaim[];
  passed: boolean | null;
  judge: string;
  human_feedback: HumanFeedback | null;
}

export interface Step {
  id: string;
  trace_id: string;
  type: "prompt" | "tool" | "retrieval" | "output";
  content: string;
  evidence_chunks: string[];
  latency_ms: number;
  cost: number;
  created_at: string;
  judge_result: JudgeResult | null;
}

export interface Trace {
  id: string;
  agent_name: string;
  input: string;
  status: string;
  tags: string[];
  created_at: string;
  steps: Step[];
}

export interface RegressionTest {
  id: string;
  trace_id: string;
  agent_name: string;
  input: string;
  expected_behavior: string;
  judge_criteria: string;
  flagged_claims: string[];
  created_at: string;
}

export interface RegressionRun {
  id: string;
  regression_test_id: string;
  trace_id: string;
  content: string;
  evidence_chunks: string[];
  judge_result: JudgeResult;
  repeated_flagged_claims: string[];
  passed: boolean;
  created_at: string;
}

export interface RegressionSuiteResult {
  status: "passed" | "failed" | "incomplete" | "empty";
  suite_passed: boolean;
  total_selected: number;
  run_count: number;
  passed: number;
  failed: number;
  skipped_missing_candidate: number;
  pass_rate: number | null;
  results: {
    regression_test_id: string;
    agent_name: string;
    status: string;
    run: RegressionRun | null;
  }[];
  note: string;
}

export interface Health {
  ok: boolean;
  service: string;
  version: string;
  judge: string;
  store: string;
  auth: string;
  redaction: string;
  alerts: string;
}

const API_KEY_STORAGE = "replaylens-api-key";

/** Optional API key, kept only in this browser's localStorage. */
export function getApiKey(): string {
  if (typeof window === "undefined") return "";
  return window.localStorage.getItem(API_KEY_STORAGE) ?? "";
}

export function setApiKey(key: string): void {
  if (typeof window === "undefined") return;
  if (key.trim()) window.localStorage.setItem(API_KEY_STORAGE, key.trim());
  else window.localStorage.removeItem(API_KEY_STORAGE);
}

export interface Distribution {
  count: number;
  min: number | null;
  p50: number | null;
  p95: number | null;
  p99: number | null;
  max: number | null;
}

export interface Metrics {
  total_traces: number;
  total_steps: number;
  judged_output_steps: number;
  flagged_steps: number;
  pass_rate: number | null;
  avg_latency_ms_per_step: number;
  total_cost_usd: number;
  avg_cost_per_trace_usd: number;
  latency_ms_per_trace: Distribution;
  cost_usd_per_trace: Distribution;
  regression_tests: number;
  regression_runs: number;
  regression_runs_passed: number;
  failure_types: Record<string, number>;
  human_feedback: {
    labelled_steps: number;
    agree: number;
    disagree: number;
    agreement_rate: number | null;
    disagreed_with_pass: number;
    disagreed_with_flag: number;
  };
}

export interface TrendBucket {
  bucket_start: string;
  traces: number;
  judged_output_steps: number;
  flagged_steps: number;
  flagged_claims: number;
  pass_rate: number | null;
  avg_groundedness: number | null;
  avg_latency_ms_per_step: number | null;
  total_cost_usd: number;
}

export interface MetricsTrend {
  bucket: string;
  bucketed_by: string;
  buckets: TrendBucket[];
}

export interface AgentComparison {
  agent_name: string;
  traces: number;
  steps: number;
  judged_output_steps: number;
  flagged_steps: number;
  pass_rate: number | null;
  avg_groundedness: number | null;
  avg_relevance: number | null;
  avg_instruction_following: number | null;
  flagged_claims: number;
  failure_types: Record<string, number>;
  total_latency_ms: number;
  avg_latency_ms_per_trace: number;
  total_cost_usd: number;
  avg_cost_per_trace_usd: number;
  p50_latency_ms_per_trace: number | null;
  p95_latency_ms_per_trace: number | null;
  p95_cost_per_trace_usd: number | null;
  regression_tests: number;
  regression_runs: number;
  regression_runs_passed: number;
  regression_pass_rate: number | null;
}

export interface BatchJudgeResult {
  judge: string;
  only_unjudged: boolean;
  limit: number;
  considered: number;
  judged: number;
  passed: number;
  flagged: number;
  flagged_claims: number;
  skipped_already_judged: number;
  skipped_no_output_steps: number;
  remaining_unjudged: number;
  results: { trace_id: string; agent_name: string; status: string; flagged_claims: number }[];
}

export interface QualityGateCheck {
  name: string;
  threshold: number;
  actual: number | null;
  passed: boolean | null;
  detail: string;
}

export interface QualityGate {
  status: "passed" | "failed" | "insufficient_data";
  passed: boolean;
  scope: {
    agent_name: string | null;
    last_n_traces: number | null;
    traces: number;
    judged_output_steps: number;
    flagged_claims: number;
    pass_rate: number | null;
    avg_groundedness: number | null;
  };
  checks: QualityGateCheck[];
  note: string;
}

export interface FailureCluster {
  kind: string;
  claim: string;
  occurrences: number;
  trace_count: number;
  trace_ids: string[];
  agents: string[];
  reasons: string[];
  first_seen: string;
  last_seen: string;
  covered_by_regression_test: boolean;
  regression_test_ids: string[];
}

export interface FailureClusters {
  total_flagged_claims: number;
  total_clusters: number;
  returned: number;
  clusters: FailureCluster[];
  note: string;
}

export interface TagSummaryRow {
  tag: string;
  traces: number;
  agents: string[];
  judged_output_steps: number;
  passed_steps: number;
  flagged_steps: number;
  flagged_claims: number;
  pass_rate: number | null;
  avg_groundedness: number | null;
  total_latency_ms: number;
  total_cost_usd: number;
  last_seen: string;
}

export interface TagSummary {
  total_tags: number;
  total_traces: number;
  untagged_traces: number;
  returned: number;
  tags: TagSummaryRow[];
  note: string;
}

export interface StepTypeRow {
  type: string;
  steps: number;
  traces: number;
  total_latency_ms: number;
  latency_share: number | null;
  avg_latency_ms: number | null;
  latency_ms: { count: number; p50: number | null; p95: number | null };
  total_cost_usd: number;
  cost_share: number | null;
  judged_steps: number;
  flagged_steps: number;
  flagged_claims: number;
}

export interface StepBreakdown {
  total_traces: number;
  total_steps: number;
  total_latency_ms: number;
  total_cost_usd: number;
  by_type: StepTypeRow[];
  slowest_steps: {
    trace_id: string; agent_name: string; type: string;
    content_preview: string; latency_ms: number; cost_usd: number;
    share_of_trace_latency: number | null; flagged: boolean;
  }[];
  note: string;
}

export interface EvidenceUtilisation {
  total_traces: number;
  output_steps: number;
  steps_with_evidence: number;
  steps_without_evidence: number;
  total_chunks: number;
  used_chunks: number;
  unused_chunks: number;
  utilisation_rate: number | null;
  avg_chunks_per_output_step: number | null;
  avg_chunk_coverage: number | null;
  by_agent: {
    agent_name: string; output_steps: number; total_chunks: number;
    used_chunks: number; unused_chunks: number;
    utilisation_rate: number | null;
    steps_without_evidence: number;
  }[];
  most_unused_steps: {
    trace_id: string; agent_name: string; content_preview: string;
    chunks: number; used_chunks: number; unused_chunks: number;
    utilisation_rate: number | null; flagged: boolean;
  }[];
  note: string;
}

export interface EvidenceDuplicates {
  total_traces: number; threshold: number;
  output_steps: number; steps_with_duplicates: number;
  total_chunks: number; redundant_chunks: number;
  exact_duplicates: number; near_duplicates: number;
  redundant_rate: number | null;
  redundant_chars: number; redundant_char_rate: number | null;
  by_agent: { agent_name: string; total_chunks: number;
    redundant_chunks: number; redundant_rate: number | null }[];
  most_duplicated_chunks: { preview: string;
    redundant_occurrences: number; redundant_chars: number;
    traces: number; agents: string[] }[];
  note: string;
}

export interface StepRepeats {
  verdict: string; min_repeats: number;
  total_traces: number; traces_with_repeats: number;
  repeat_rate: number | null;
  total_steps: number; repeat_groups: number; redundant_steps: number;
  redundant_step_rate: number | null;
  max_occurrences: number; longest_consecutive_run: number;
  wasted_latency_ms: number; wasted_cost_usd: number;
  by_agent: { agent_name: string; traces: number;
    traces_with_repeats: number; repeat_rate: number;
    redundant_steps: number }[];
  worst_traces: { trace_id: string; agent_name: string;
    input_preview: string; steps: number; redundant_steps: number;
    max_occurrences: number; longest_consecutive_run: number;
    wasted_latency_ms: number; wasted_cost_usd: number;
    groups: { type: string; preview: string; occurrences: number;
      positions: number[]; consecutive: boolean }[] }[];
  note: string;
}

export interface StepSequence {
  verdict: string; skew_tolerance_ms: number;
  total_traces: number; traces_with_issues: number;
  issue_rate: number | null; total_issues: number;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; traces: number;
    traces_with_issues: number; issue_rate: number; issues: number }[];
  worst_traces: { trace_id: string; agent_name: string;
    input_preview: string; steps: number; issue_count: number;
    issue_kinds: string[];
    issues: { kind: string; positions: number[]; detail: string }[] }[];
  note: string;
}

export interface EvidenceContradictions {
  verdict: string; min_overlap: number;
  total_traces: number; traces_with_contradictions: number;
  steps_checked: number; steps_with_contradictions: number;
  contradiction_rate: number | null;
  total_contradictions: number;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_contradictions: number; contradictions: number;
    contradiction_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string; agent_name: string;
    input_preview: string; evidence_chunks: number;
    contradiction_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; detail: string; chunk_a: number;
      chunk_b: number; sentence_a: string; sentence_b: string;
      overlap: number }[] }[];
  note: string;
}

export interface OutputIssues {
  verdict: string; min_sentence_repeats: number;
  total_traces: number; traces_with_issues: number;
  steps_checked: number; steps_with_issues: number;
  issue_rate: number | null;
  total_issues: number;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_issues: number; issues: number;
    issue_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string; agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    issue_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; detail: string }[] }[];
  note: string;
}

export interface StepFailures {
  verdict: string;
  total_traces: number; traces_with_failures: number;
  steps_checked: number; steps_failed: number;
  failure_rate: number | null; total_failures: number;
  by_kind: Record<string, number>;
  outcomes: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_failed: number; failures: number;
    answered_after_failure: number;
    failure_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string; agent_name: string;
    input_preview: string; step_type: string; position: number;
    content_preview: string; failure_count: number; kinds: string[];
    outcome: string; answer_judge_passed: boolean | null;
    examples: { kind: string; detail: string }[] }[];
  note: string;
}

export interface Citations {
  verdict: string;
  total_traces: number; traces_with_issues: number;
  steps_checked: number; steps_with_citations: number;
  citations_total: number; citations_valid: number;
  urls_total: number; urls_supported: number;
  steps_with_issues: number; issue_rate: number | null;
  total_issues: number;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_issues: number; issues: number;
    issue_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string; agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number; citations: number[];
    issue_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; detail: string }[] }[];
  note: string;
}

export interface PromptInjection {
  verdict: string;
  total_traces: number; traces_with_attempts: number;
  traces_with_echo: number;
  sources_checked: number; sources_with_attempts: number;
  attempt_rate: number | null; total_attempts: number;
  by_kind: Record<string, number>;
  sources_with_attempts_by_source: Record<string, number>;
  by_agent: { agent_name: string; sources_checked: number;
    sources_with_attempts: number; attempts: number; echoes: number;
    attempt_rate: number | null }[];
  worst_sources: { trace_id: string; step_id: string;
    agent_name: string; input_preview: string; source: string;
    position: number; source_preview: string; attempt_count: number;
    kinds: string[]; output_echoed: boolean | null;
    answer_judge_passed: boolean | null;
    examples: { kind: string; detail: string; matched: string }[] }[];
  note: string;
}

export interface Arithmetic {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number; steps_with_claims: number;
  claims_checked: number; claims_correct: number;
  steps_with_errors: number; total_errors: number;
  claim_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number; claims_checked: number; errors: number;
    claim_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string; agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number; claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; matched: string; claimed: string;
      expected: string; detail: string }[] }[];
  note: string;
}

export type DateClaims = Arithmetic;

export interface QuoteIntegrity {
  verdict: string; min_words: number;
  total_traces: number; traces_with_errors: number;
  steps_checked: number; steps_with_quotes: number;
  quotes_checked: number; quotes_verbatim: number;
  steps_with_errors: number; total_errors: number;
  quote_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number; quotes_checked: number; errors: number;
    quote_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string; agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number; quotes_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; quote: string;
      best_source_word_overlap: number;
      closest_source_preview: string | null; detail: string }[] }[];
  note: string;
}

export interface UnitConversions {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number; steps_with_conversions: number;
  conversions_checked: number; conversions_correct: number;
  steps_with_errors: number; total_errors: number;
  conversion_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number; conversions_checked: number;
    errors: number; conversion_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string; agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number; conversions_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string; claimed: number;
      expected: number | null; detail: string }[] }[];
  note: string;
}

export interface Comparisons {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number; steps_with_comparisons: number;
  comparisons_checked: number; comparisons_correct: number;
  steps_with_errors: number; total_errors: number;
  comparison_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number; comparisons_checked: number;
    errors: number; comparison_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string; agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number; comparisons_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string; detail: string }[] }[];
  note: string;
}

export interface Ranges {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number; steps_with_ranges: number;
  ranges_checked: number; ranges_correct: number;
  steps_with_errors: number; total_errors: number;
  range_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number; ranges_checked: number;
    errors: number; range_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string; agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number; ranges_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string; detail: string }[] }[];
  note: string;
}

export interface Aggregates {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number; steps_with_aggregates: number;
  aggregates_checked: number; aggregates_correct: number;
  steps_with_errors: number; total_errors: number;
  aggregate_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number; aggregates_checked: number;
    errors: number; aggregate_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string; agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number; aggregates_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string; detail: string }[] }[];
  note: string;
}

export interface Differences {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number; steps_with_differences: number;
  differences_checked: number; differences_correct: number;
  steps_with_errors: number; total_errors: number;
  difference_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number; differences_checked: number;
    errors: number; difference_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string; agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number; differences_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string; detail: string }[] }[];
  note: string;
}

export interface Proportions {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number; steps_with_proportions: number;
  proportions_checked: number; proportions_correct: number;
  steps_with_errors: number; total_errors: number;
  proportion_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number; proportions_checked: number;
    errors: number; proportion_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string; agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number; proportions_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string; detail: string }[] }[];
  note: string;
}

export interface ListCounts {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number; steps_with_list_counts: number;
  list_counts_checked: number; list_counts_correct: number;
  steps_with_errors: number; total_errors: number;
  list_count_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number; list_counts_checked: number;
    errors: number; list_count_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string; agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number; list_counts_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string; detail: string }[] }[];
  note: string;
}

export interface Superlatives {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number; steps_with_superlatives: number;
  superlatives_checked: number; superlatives_correct: number;
  steps_with_errors: number; total_errors: number;
  superlative_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number; superlatives_checked: number;
    errors: number; superlative_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string; agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number; superlatives_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string; detail: string }[] }[];
  note: string;
}

export interface Ratios {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number; steps_with_ratios: number;
  ratios_checked: number; ratios_correct: number;
  steps_with_errors: number; total_errors: number;
  ratio_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number; ratios_checked: number;
    errors: number; ratio_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string; agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number; ratios_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string; detail: string }[] }[];
  note: string;
}

export interface ClockTimes {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number; steps_with_clock_times: number;
  clock_times_checked: number; clock_times_correct: number;
  steps_with_errors: number; total_errors: number;
  clock_time_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number; clock_times_checked: number;
    errors: number; clock_time_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string; agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number; clock_times_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string; detail: string }[] }[];
  note: string;
}

export interface Journeys {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number; steps_with_journeys: number;
  journeys_checked: number; journeys_correct: number;
  steps_with_errors: number; total_errors: number;
  journey_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number; journeys_checked: number;
    errors: number; journey_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string; agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number; journeys_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string; detail: string }[] }[];
  note: string;
}

export interface Interest {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number; steps_with_interest_claims: number;
  interest_claims_checked: number; interest_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  interest_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number; interest_claims_checked: number;
    errors: number; interest_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string; agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number; interest_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string; detail: string }[] }[];
  note: string;
}

export interface Pricing {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number; steps_with_pricing_claims: number;
  pricing_claims_checked: number; pricing_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  pricing_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number; pricing_claims_checked: number;
    errors: number; pricing_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string; agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number; pricing_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string; detail: string }[] }[];
  note: string;
}

export interface Geometry {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number; steps_with_geometry_claims: number;
  geometry_claims_checked: number; geometry_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  geometry_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number; geometry_claims_checked: number;
    errors: number; geometry_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string; agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number; geometry_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string; detail: string }[] }[];
  note: string;
}

export interface Probability {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number; steps_with_probability_claims: number;
  probability_claims_checked: number; probability_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  probability_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number; probability_claims_checked: number;
    errors: number; probability_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string; agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number; probability_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string; detail: string }[] }[];
  note: string;
}

export interface PercentageChange {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number; steps_with_percentage_change_claims: number;
  percentage_change_claims_checked: number;
  percentage_change_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  percentage_change_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number; percentage_change_claims_checked: number;
    errors: number; percentage_change_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string; agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number; percentage_change_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string; detail: string }[] }[];
  note: string;
}

export interface ProfitLoss {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number; steps_with_profit_loss_claims: number;
  profit_loss_claims_checked: number;
  profit_loss_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  profit_loss_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number; profit_loss_claims_checked: number;
    errors: number; profit_loss_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string; agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number; profit_loss_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string; detail: string }[] }[];
  note: string;
}

export interface WorkTime {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number; steps_with_work_time_claims: number;
  work_time_claims_checked: number;
  work_time_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  work_time_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number; work_time_claims_checked: number;
    errors: number; work_time_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string; agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number; work_time_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string; detail: string }[] }[];
  note: string;
}

export interface Mixtures {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number; steps_with_mixture_claims: number;
  mixture_claims_checked: number;
  mixture_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  mixture_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number; mixture_claims_checked: number;
    errors: number; mixture_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string; agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number; mixture_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string; detail: string }[] }[];
  note: string;
}

export interface Powers {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number; steps_with_power_claims: number;
  power_claims_checked: number;
  power_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  power_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number; power_claims_checked: number;
    errors: number; power_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string; agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number; power_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string; detail: string }[] }[];
  note: string;
}


export interface Logarithms {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number; steps_with_logarithm_claims: number;
  logarithm_claims_checked: number;
  logarithm_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  logarithm_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number; logarithm_claims_checked: number;
    errors: number; logarithm_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string; agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number; logarithm_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string; detail: string }[] }[];
  note: string;
}

export interface Combinatorics {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number; steps_with_combinatorics_claims: number;
  combinatorics_claims_checked: number;
  combinatorics_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  combinatorics_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number; combinatorics_claims_checked: number;
    errors: number; combinatorics_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string; agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number; combinatorics_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string; detail: string }[] }[];
  note: string;
}

export interface Trigonometry {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number; steps_with_trigonometry_claims: number;
  trigonometry_claims_checked: number;
  trigonometry_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  trigonometry_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number; trigonometry_claims_checked: number;
    errors: number; trigonometry_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string; agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number; trigonometry_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string; detail: string }[] }[];
  note: string;
}

export interface Variance {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number; steps_with_variance_claims: number;
  variance_claims_checked: number;
  variance_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  variance_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number; variance_claims_checked: number;
    errors: number; variance_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string; agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number; variance_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string; detail: string }[] }[];
  note: string;
}

export interface Correlation {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number; steps_with_correlation_claims: number;
  correlation_claims_checked: number;
  correlation_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  correlation_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number; correlation_claims_checked: number;
    errors: number; correlation_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string; agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number; correlation_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string; detail: string }[] }[];
  note: string;
}

export interface Bayes {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number; steps_with_bayes_claims: number;
  bayes_claims_checked: number;
  bayes_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  bayes_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number; bayes_claims_checked: number;
    errors: number; bayes_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string; agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number; bayes_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string; detail: string }[] }[];
  note: string;
}

export interface Classification {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number; steps_with_classification_claims: number;
  classification_claims_checked: number;
  classification_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  classification_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number; classification_claims_checked: number;
    errors: number; classification_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string; agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number; classification_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string; detail: string }[] }[];
  note: string;
}

export interface RegressionMetrics {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number; steps_with_regression_claims: number;
  regression_claims_checked: number;
  regression_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  regression_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number; regression_claims_checked: number;
    errors: number; regression_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string; agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number; regression_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string; detail: string }[] }[];
  note: string;
}

export interface VectorSimilarity {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number; steps_with_vector_claims: number;
  vector_claims_checked: number;
  vector_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  vector_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number; vector_claims_checked: number;
    errors: number; vector_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string; agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number; vector_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string; detail: string }[] }[];
  note: string;
}

export interface Entropy {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number; steps_with_entropy_claims: number;
  entropy_claims_checked: number;
  entropy_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  entropy_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number; entropy_claims_checked: number;
    errors: number; entropy_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string; agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number; entropy_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string; detail: string }[] }[];
  note: string;
}

export interface KlDivergence {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number; steps_with_kl_claims: number;
  kl_claims_checked: number;
  kl_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  kl_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number; kl_claims_checked: number;
    errors: number; kl_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string; agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number; kl_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string; detail: string }[] }[];
  note: string;
}

export interface JensenShannon {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number; steps_with_js_claims: number;
  js_claims_checked: number;
  js_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  js_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number; js_claims_checked: number;
    errors: number; js_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string; agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number; js_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string; detail: string }[] }[];
  note: string;
}

export interface MutualInformation {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number; steps_with_mi_claims: number;
  mi_claims_checked: number;
  mi_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  mi_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number; mi_claims_checked: number;
    errors: number; mi_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string; agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number; mi_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string; detail: string }[] }[];
  note: string;
}


export interface Softmax {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number; steps_with_softmax_claims: number;
  softmax_claims_checked: number;
  softmax_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  softmax_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number; softmax_claims_checked: number;
    errors: number; softmax_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string; agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number; softmax_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string; detail: string }[] }[];
  note: string;
}

export interface Attention {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number; steps_with_attention_claims: number;
  attention_claims_checked: number;
  attention_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  attention_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number; attention_claims_checked: number;
    errors: number; attention_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string; agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number; attention_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string; detail: string }[] }[];
  note: string;
}

export interface Convolution {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number; steps_with_convolution_claims: number;
  convolution_claims_checked: number;
  convolution_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  convolution_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number; convolution_claims_checked: number;
    errors: number; convolution_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string; agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number; convolution_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string; detail: string }[] }[];
  note: string;
}

export interface Gradient {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number; steps_with_gradient_claims: number;
  gradient_claims_checked: number;
  gradient_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  gradient_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number; gradient_claims_checked: number;
    errors: number; gradient_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string; agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number; gradient_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string; detail: string }[] }[];
  note: string;
}

export interface Activation {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number; steps_with_activation_claims: number;
  activation_claims_checked: number;
  activation_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  activation_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number; activation_claims_checked: number;
    errors: number; activation_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string; agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number; activation_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string; detail: string }[] }[];
  note: string;
}

export interface Loss {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number; steps_with_loss_claims: number;
  loss_claims_checked: number;
  loss_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  loss_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number; loss_claims_checked: number;
    errors: number; loss_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string; agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number; loss_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string; detail: string }[] }[];
  note: string;
}

export interface BatchNorm {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number; steps_with_batch_norm_claims: number;
  batch_norm_claims_checked: number;
  batch_norm_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  batch_norm_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number; batch_norm_claims_checked: number;
    errors: number; batch_norm_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string; agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number; batch_norm_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string; detail: string }[] }[];
  note: string;
}

export interface Dropout {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number; steps_with_dropout_claims: number;
  dropout_claims_checked: number;
  dropout_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  dropout_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number; dropout_claims_checked: number;
    errors: number; dropout_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string; agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number; dropout_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string; detail: string }[] }[];
  note: string;
}

export interface Adam {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number; steps_with_adam_claims: number;
  adam_claims_checked: number;
  adam_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  adam_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number; adam_claims_checked: number;
    errors: number; adam_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string; agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number; adam_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string; detail: string }[] }[];
  note: string;
}

export interface Rmsprop {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number; steps_with_rmsprop_claims: number;
  rmsprop_claims_checked: number;
  rmsprop_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  rmsprop_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number; rmsprop_claims_checked: number;
    errors: number; rmsprop_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string; agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number; rmsprop_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string; detail: string }[] }[];
  note: string;
}

export interface Adagrad {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number; steps_with_adagrad_claims: number;
  adagrad_claims_checked: number;
  adagrad_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  adagrad_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number; adagrad_claims_checked: number;
    errors: number; adagrad_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string; agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number; adagrad_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string; detail: string }[] }[];
  note: string;
}

export interface Momentum {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number; steps_with_momentum_claims: number;
  momentum_claims_checked: number;
  momentum_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  momentum_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number; momentum_claims_checked: number;
    errors: number; momentum_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string; agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number; momentum_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string; detail: string }[] }[];
  note: string;
}

export interface LrSchedule {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number; steps_with_lr_schedule_claims: number;
  lr_schedule_claims_checked: number;
  lr_schedule_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  lr_schedule_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number; lr_schedule_claims_checked: number;
    errors: number; lr_schedule_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string; agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number; lr_schedule_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string; detail: string }[] }[];
  note: string;
}

export interface WeightDecay {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number; steps_with_weight_decay_claims: number;
  weight_decay_claims_checked: number;
  weight_decay_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  weight_decay_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number; weight_decay_claims_checked: number;
    errors: number; weight_decay_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string; agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number; weight_decay_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string; detail: string }[] }[];
  note: string;
}

export interface GradientClipping {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number; steps_with_gradient_clipping_claims: number;
  gradient_clipping_claims_checked: number;
  gradient_clipping_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  gradient_clipping_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number; gradient_clipping_claims_checked: number;
    errors: number; gradient_clipping_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string; agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number; gradient_clipping_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string; detail: string }[] }[];
  note: string;
}

export interface GradientAccumulation {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_gradient_accumulation_claims: number;
  gradient_accumulation_claims_checked: number;
  gradient_accumulation_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  gradient_accumulation_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    gradient_accumulation_claims_checked: number;
    errors: number;
    gradient_accumulation_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    gradient_accumulation_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}

export interface Ema {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_ema_claims: number;
  ema_claims_checked: number;
  ema_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  ema_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    ema_claims_checked: number;
    errors: number;
    ema_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    ema_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}

export interface Lora {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_lora_claims: number;
  lora_claims_checked: number;
  lora_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  lora_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    lora_claims_checked: number;
    errors: number;
    lora_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    lora_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}

export interface KvCache {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_kv_cache_claims: number;
  kv_cache_claims_checked: number;
  kv_cache_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  kv_cache_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    kv_cache_claims_checked: number;
    errors: number;
    kv_cache_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    kv_cache_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}

export interface Quantization {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_quantization_claims: number;
  quantization_claims_checked: number;
  quantization_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  quantization_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    quantization_claims_checked: number;
    errors: number;
    quantization_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    quantization_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}

export interface Moe {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_moe_claims: number;
  moe_claims_checked: number;
  moe_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  moe_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    moe_claims_checked: number;
    errors: number;
    moe_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    moe_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}

export interface SpeculativeDecoding {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_speculative_decoding_claims: number;
  speculative_decoding_claims_checked: number;
  speculative_decoding_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  speculative_decoding_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    speculative_decoding_claims_checked: number;
    errors: number;
    speculative_decoding_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    speculative_decoding_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}


export interface Flops {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_flops_claims: number;
  flops_claims_checked: number;
  flops_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  flops_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    flops_claims_checked: number;
    errors: number;
    flops_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    flops_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}

export interface Chinchilla {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_chinchilla_claims: number;
  chinchilla_claims_checked: number;
  chinchilla_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  chinchilla_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    chinchilla_claims_checked: number;
    errors: number;
    chinchilla_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    chinchilla_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}

export interface TrainingMemory {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_training_memory_claims: number;
  training_memory_claims_checked: number;
  training_memory_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  training_memory_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    training_memory_claims_checked: number;
    errors: number;
    training_memory_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    training_memory_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}

export interface InferenceLatency {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_inference_latency_claims: number;
  inference_latency_claims_checked: number;
  inference_latency_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  inference_latency_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    inference_latency_claims_checked: number;
    errors: number;
    inference_latency_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    inference_latency_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}

export interface ApiCost {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_api_cost_claims: number;
  api_cost_claims_checked: number;
  api_cost_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  api_cost_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    api_cost_claims_checked: number;
    errors: number;
    api_cost_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    api_cost_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}

export interface VectorStore {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_vector_store_claims: number;
  vector_store_claims_checked: number;
  vector_store_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  vector_store_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    vector_store_claims_checked: number;
    errors: number;
    vector_store_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    vector_store_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}

export interface Chunking {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_chunking_claims: number;
  chunking_claims_checked: number;
  chunking_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  chunking_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    chunking_claims_checked: number;
    errors: number;
    chunking_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    chunking_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}

export interface Retrieval {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_retrieval_claims: number;
  retrieval_claims_checked: number;
  retrieval_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  retrieval_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    retrieval_claims_checked: number;
    errors: number;
    retrieval_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    retrieval_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}

export interface CrossValidation {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_cross_validation_claims: number;
  cross_validation_claims_checked: number;
  cross_validation_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  cross_validation_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    cross_validation_claims_checked: number;
    errors: number;
    cross_validation_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    cross_validation_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}

export interface Ndcg {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_ndcg_claims: number;
  ndcg_claims_checked: number;
  ndcg_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  ndcg_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    ndcg_claims_checked: number;
    errors: number;
    ndcg_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    ndcg_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}

export interface Kappa {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_kappa_claims: number;
  kappa_claims_checked: number;
  kappa_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  kappa_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    kappa_claims_checked: number;
    errors: number;
    kappa_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    kappa_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}

export interface Mcc {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_mcc_claims: number;
  mcc_claims_checked: number;
  mcc_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  mcc_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    mcc_claims_checked: number;
    errors: number;
    mcc_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    mcc_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}

export interface RocAuc {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_roc_auc_claims: number;
  roc_auc_claims_checked: number;
  roc_auc_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  roc_auc_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    roc_auc_claims_checked: number;
    errors: number;
    roc_auc_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    roc_auc_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}

export interface PrAuc {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_pr_auc_claims: number;
  pr_auc_claims_checked: number;
  pr_auc_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  pr_auc_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    pr_auc_claims_checked: number;
    errors: number;
    pr_auc_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    pr_auc_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}

export interface Calibration {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_calibration_claims: number;
  calibration_claims_checked: number;
  calibration_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  calibration_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    calibration_claims_checked: number;
    errors: number;
    calibration_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    calibration_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}

export interface AbTest {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_ab_test_claims: number;
  ab_test_claims_checked: number;
  ab_test_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  ab_test_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    ab_test_claims_checked: number;
    errors: number;
    ab_test_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    ab_test_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}

export interface ConfidenceInterval {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_confidence_interval_claims: number;
  confidence_interval_claims_checked: number;
  confidence_interval_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  confidence_interval_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    confidence_interval_claims_checked: number;
    errors: number;
    confidence_interval_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    confidence_interval_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}

export interface SampleSize {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_sample_size_claims: number;
  sample_size_claims_checked: number;
  sample_size_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  sample_size_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    sample_size_claims_checked: number;
    errors: number;
    sample_size_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    sample_size_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}

export interface StatisticalPower {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_statistical_power_claims: number;
  statistical_power_claims_checked: number;
  statistical_power_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  statistical_power_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    statistical_power_claims_checked: number;
    errors: number;
    statistical_power_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    statistical_power_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}


export interface EffectSize {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_effect_size_claims: number;
  effect_size_claims_checked: number;
  effect_size_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  effect_size_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    effect_size_claims_checked: number;
    errors: number;
    effect_size_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    effect_size_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}

export interface TTest {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_t_test_claims: number;
  t_test_claims_checked: number;
  t_test_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  t_test_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    t_test_claims_checked: number;
    errors: number;
    t_test_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    t_test_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}

export interface ChiSquare {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_chi_square_claims: number;
  chi_square_claims_checked: number;
  chi_square_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  chi_square_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    chi_square_claims_checked: number;
    errors: number;
    chi_square_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    chi_square_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}

export interface Anova {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_anova_claims: number;
  anova_claims_checked: number;
  anova_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  anova_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    anova_claims_checked: number;
    errors: number;
    anova_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    anova_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}

export interface LinearRegression {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_linear_regression_claims: number;
  linear_regression_claims_checked: number;
  linear_regression_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  linear_regression_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    linear_regression_claims_checked: number;
    errors: number;
    linear_regression_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    linear_regression_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}

export interface LogisticRegression {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_logistic_regression_claims: number;
  logistic_regression_claims_checked: number;
  logistic_regression_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  logistic_regression_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    logistic_regression_claims_checked: number;
    errors: number;
    logistic_regression_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    logistic_regression_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}

export interface Poisson {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_poisson_claims: number;
  poisson_claims_checked: number;
  poisson_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  poisson_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    poisson_claims_checked: number;
    errors: number;
    poisson_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    poisson_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}

export interface Binomial {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_binomial_claims: number;
  binomial_claims_checked: number;
  binomial_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  binomial_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    binomial_claims_checked: number;
    errors: number;
    binomial_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    binomial_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}

export interface Normal {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_normal_claims: number;
  normal_claims_checked: number;
  normal_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  normal_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    normal_claims_checked: number;
    errors: number;
    normal_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    normal_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}

export interface Exponential {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_exponential_claims: number;
  exponential_claims_checked: number;
  exponential_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  exponential_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    exponential_claims_checked: number;
    errors: number;
    exponential_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    exponential_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}

export interface Uniform {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_uniform_claims: number;
  uniform_claims_checked: number;
  uniform_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  uniform_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    uniform_claims_checked: number;
    errors: number;
    uniform_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    uniform_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}

export interface Geometric {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_geometric_claims: number;
  geometric_claims_checked: number;
  geometric_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  geometric_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    geometric_claims_checked: number;
    errors: number;
    geometric_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    geometric_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}

export interface NegativeBinomial {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_negative_binomial_claims: number;
  negative_binomial_claims_checked: number;
  negative_binomial_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  negative_binomial_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    negative_binomial_claims_checked: number;
    errors: number;
    negative_binomial_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    negative_binomial_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}

export interface Hypergeometric {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_hypergeometric_claims: number;
  hypergeometric_claims_checked: number;
  hypergeometric_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  hypergeometric_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    hypergeometric_claims_checked: number;
    errors: number;
    hypergeometric_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    hypergeometric_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}

export interface Beta {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_beta_claims: number;
  beta_claims_checked: number;
  beta_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  beta_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    beta_claims_checked: number;
    errors: number;
    beta_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    beta_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}

export interface Gamma {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_gamma_claims: number;
  gamma_claims_checked: number;
  gamma_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  gamma_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    gamma_claims_checked: number;
    errors: number;
    gamma_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    gamma_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}

export interface Weibull {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_weibull_claims: number;
  weibull_claims_checked: number;
  weibull_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  weibull_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    weibull_claims_checked: number;
    errors: number;
    weibull_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    weibull_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}

export interface Lognormal {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_lognormal_claims: number;
  lognormal_claims_checked: number;
  lognormal_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  lognormal_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    lognormal_claims_checked: number;
    errors: number;
    lognormal_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    lognormal_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}

export interface Cauchy {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_cauchy_claims: number;
  cauchy_claims_checked: number;
  cauchy_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  cauchy_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    cauchy_claims_checked: number;
    errors: number;
    cauchy_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    cauchy_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}

export interface Laplace {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_laplace_claims: number;
  laplace_claims_checked: number;
  laplace_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  laplace_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    laplace_claims_checked: number;
    errors: number;
    laplace_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    laplace_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}

export interface Gumbel {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_gumbel_claims: number;
  gumbel_claims_checked: number;
  gumbel_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  gumbel_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    gumbel_claims_checked: number;
    errors: number;
    gumbel_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    gumbel_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}

export interface Pareto {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_pareto_claims: number;
  pareto_claims_checked: number;
  pareto_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  pareto_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    pareto_claims_checked: number;
    errors: number;
    pareto_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    pareto_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}

export interface Rayleigh {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_rayleigh_claims: number;
  rayleigh_claims_checked: number;
  rayleigh_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  rayleigh_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    rayleigh_claims_checked: number;
    errors: number;
    rayleigh_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    rayleigh_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}

export interface StudentT {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_student_t_claims: number;
  student_t_claims_checked: number;
  student_t_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  student_t_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    student_t_claims_checked: number;
    errors: number;
    student_t_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    student_t_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}


export interface FDistribution {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_f_distribution_claims: number;
  f_distribution_claims_checked: number;
  f_distribution_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  f_distribution_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    f_distribution_claims_checked: number;
    errors: number;
    f_distribution_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    f_distribution_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}

export interface Triangular {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_triangular_claims: number;
  triangular_claims_checked: number;
  triangular_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  triangular_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    triangular_claims_checked: number;
    errors: number;
    triangular_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    triangular_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}

export interface LogisticDistribution {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_logistic_distribution_claims: number;
  logistic_distribution_claims_checked: number;
  logistic_distribution_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  logistic_distribution_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    logistic_distribution_claims_checked: number;
    errors: number;
    logistic_distribution_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    logistic_distribution_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}

export interface MaxwellBoltzmann {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_maxwell_boltzmann_claims: number;
  maxwell_boltzmann_claims_checked: number;
  maxwell_boltzmann_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  maxwell_boltzmann_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    maxwell_boltzmann_claims_checked: number;
    errors: number;
    maxwell_boltzmann_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    maxwell_boltzmann_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}

export interface ChiDistribution {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_chi_claims: number;
  chi_claims_checked: number;
  chi_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  chi_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    chi_claims_checked: number;
    errors: number;
    chi_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    chi_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}

export interface Nakagami {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_nakagami_claims: number;
  nakagami_claims_checked: number;
  nakagami_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  nakagami_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    nakagami_claims_checked: number;
    errors: number;
    nakagami_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    nakagami_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}

export interface Rice {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_rice_claims: number;
  rice_claims_checked: number;
  rice_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  rice_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    rice_claims_checked: number;
    errors: number;
    rice_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    rice_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}

export interface InverseGaussian {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_inverse_gaussian_claims: number;
  inverse_gaussian_claims_checked: number;
  inverse_gaussian_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  inverse_gaussian_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    inverse_gaussian_claims_checked: number;
    errors: number;
    inverse_gaussian_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    inverse_gaussian_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}

export interface Levy {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_levy_claims: number;
  levy_claims_checked: number;
  levy_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  levy_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    levy_claims_checked: number;
    errors: number;
    levy_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    levy_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}

export interface Frechet {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_frechet_claims: number;
  frechet_claims_checked: number;
  frechet_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  frechet_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    frechet_claims_checked: number;
    errors: number;
    frechet_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    frechet_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}

export interface LogLogistic {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_log_logistic_claims: number;
  log_logistic_claims_checked: number;
  log_logistic_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  log_logistic_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    log_logistic_claims_checked: number;
    errors: number;
    log_logistic_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    log_logistic_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}

export interface Burr {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_burr_claims: number;
  burr_claims_checked: number;
  burr_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  burr_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    burr_claims_checked: number;
    errors: number;
    burr_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    burr_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}

export interface Dagum {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_dagum_claims: number;
  dagum_claims_checked: number;
  dagum_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  dagum_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    dagum_claims_checked: number;
    errors: number;
    dagum_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    dagum_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}

export interface Kumaraswamy {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_kumaraswamy_claims: number;
  kumaraswamy_claims_checked: number;
  kumaraswamy_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  kumaraswamy_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    kumaraswamy_claims_checked: number;
    errors: number;
    kumaraswamy_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    kumaraswamy_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}

export interface Arcsine {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_arcsine_claims: number;
  arcsine_claims_checked: number;
  arcsine_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  arcsine_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    arcsine_claims_checked: number;
    errors: number;
    arcsine_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    arcsine_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}

export interface Pert {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_pert_claims: number;
  pert_claims_checked: number;
  pert_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  pert_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    pert_claims_checked: number;
    errors: number;
    pert_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    pert_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}

export interface Bernoulli {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_bernoulli_claims: number;
  bernoulli_claims_checked: number;
  bernoulli_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  bernoulli_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    bernoulli_claims_checked: number;
    errors: number;
    bernoulli_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    bernoulli_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}

export interface Rademacher {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_rademacher_claims: number;
  rademacher_claims_checked: number;
  rademacher_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  rademacher_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    rademacher_claims_checked: number;
    errors: number;
    rademacher_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    rademacher_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}

export interface Skellam {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_skellam_claims: number;
  skellam_claims_checked: number;
  skellam_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  skellam_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    skellam_claims_checked: number;
    errors: number;
    skellam_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    skellam_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}

export interface DiscreteUniform {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_discrete_uniform_claims: number;
  discrete_uniform_claims_checked: number;
  discrete_uniform_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  discrete_uniform_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    discrete_uniform_claims_checked: number;
    errors: number;
    discrete_uniform_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    discrete_uniform_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}

export interface Zipf {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_zipf_claims: number;
  zipf_claims_checked: number;
  zipf_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  zipf_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    zipf_claims_checked: number;
    errors: number;
    zipf_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    zipf_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}

export interface Logarithmic {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_logarithmic_claims: number;
  logarithmic_claims_checked: number;
  logarithmic_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  logarithmic_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    logarithmic_claims_checked: number;
    errors: number;
    logarithmic_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    logarithmic_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}

export interface Erlang {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_erlang_claims: number;
  erlang_claims_checked: number;
  erlang_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  erlang_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    erlang_claims_checked: number;
    errors: number;
    erlang_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    erlang_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}

export interface HalfNormal {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_half_normal_claims: number;
  half_normal_claims_checked: number;
  half_normal_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  half_normal_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    half_normal_claims_checked: number;
    errors: number;
    half_normal_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    half_normal_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}

export interface HalfLogistic {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_half_logistic_claims: number;
  half_logistic_claims_checked: number;
  half_logistic_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  half_logistic_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    half_logistic_claims_checked: number;
    errors: number;
    half_logistic_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    half_logistic_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}

export interface HalfCauchy {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_half_cauchy_claims: number;
  half_cauchy_claims_checked: number;
  half_cauchy_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  half_cauchy_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    half_cauchy_claims_checked: number;
    errors: number;
    half_cauchy_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    half_cauchy_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}

export interface FoldedNormal {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_folded_normal_claims: number;
  folded_normal_claims_checked: number;
  folded_normal_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  folded_normal_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    folded_normal_claims_checked: number;
    errors: number;
    folded_normal_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    folded_normal_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}

export interface TruncatedNormal {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_truncated_normal_claims: number;
  truncated_normal_claims_checked: number;
  truncated_normal_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  truncated_normal_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    truncated_normal_claims_checked: number;
    errors: number;
    truncated_normal_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    truncated_normal_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}

export interface CensoredNormal {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_censored_normal_claims: number;
  censored_normal_claims_checked: number;
  censored_normal_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  censored_normal_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    censored_normal_claims_checked: number;
    errors: number;
    censored_normal_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    censored_normal_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}

export interface RectifiedNormal {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_rectified_normal_claims: number;
  rectified_normal_claims_checked: number;
  rectified_normal_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  rectified_normal_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    rectified_normal_claims_checked: number;
    errors: number;
    rectified_normal_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    rectified_normal_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}

export interface SkewNormal {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_skew_normal_claims: number;
  skew_normal_claims_checked: number;
  skew_normal_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  skew_normal_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    skew_normal_claims_checked: number;
    errors: number;
    skew_normal_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    skew_normal_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}

export interface TwoPieceNormal {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_two_piece_normal_claims: number;
  two_piece_normal_claims_checked: number;
  two_piece_normal_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  two_piece_normal_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    two_piece_normal_claims_checked: number;
    errors: number;
    two_piece_normal_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    two_piece_normal_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}

export interface GeneralizedNormal {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_generalized_normal_claims: number;
  generalized_normal_claims_checked: number;
  generalized_normal_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  generalized_normal_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    generalized_normal_claims_checked: number;
    errors: number;
    generalized_normal_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    generalized_normal_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}

export interface AsymmetricLaplace {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_asymmetric_laplace_claims: number;
  asymmetric_laplace_claims_checked: number;
  asymmetric_laplace_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  asymmetric_laplace_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    asymmetric_laplace_claims_checked: number;
    errors: number;
    asymmetric_laplace_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    asymmetric_laplace_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}

export interface BirnbaumSaunders {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_birnbaum_saunders_claims: number;
  birnbaum_saunders_claims_checked: number;
  birnbaum_saunders_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  birnbaum_saunders_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    birnbaum_saunders_claims_checked: number;
    errors: number;
    birnbaum_saunders_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    birnbaum_saunders_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}

export interface InverseGamma {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_inverse_gamma_claims: number;
  inverse_gamma_claims_checked: number;
  inverse_gamma_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  inverse_gamma_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    inverse_gamma_claims_checked: number;
    errors: number;
    inverse_gamma_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    inverse_gamma_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}

export interface GeneralizedPareto {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_generalized_pareto_claims: number;
  generalized_pareto_claims_checked: number;
  generalized_pareto_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  generalized_pareto_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    generalized_pareto_claims_checked: number;
    errors: number;
    generalized_pareto_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    generalized_pareto_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}

export interface Lindley {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_lindley_claims: number;
  lindley_claims_checked: number;
  lindley_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  lindley_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    lindley_claims_checked: number;
    errors: number;
    lindley_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    lindley_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}

export interface Gompertz {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_gompertz_claims: number;
  gompertz_claims_checked: number;
  gompertz_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  gompertz_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    gompertz_claims_checked: number;
    errors: number;
    gompertz_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    gompertz_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}

export interface InverseWeibull {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_inverse_weibull_claims: number;
  inverse_weibull_claims_checked: number;
  inverse_weibull_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  inverse_weibull_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    inverse_weibull_claims_checked: number;
    errors: number;
    inverse_weibull_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    inverse_weibull_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}

export interface Lomax {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_lomax_claims: number;
  lomax_claims_checked: number;
  lomax_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  lomax_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    lomax_claims_checked: number;
    errors: number;
    lomax_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    lomax_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}

export interface InverseRayleigh {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_inverse_rayleigh_claims: number;
  inverse_rayleigh_claims_checked: number;
  inverse_rayleigh_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  inverse_rayleigh_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    inverse_rayleigh_claims_checked: number;
    errors: number;
    inverse_rayleigh_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    inverse_rayleigh_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}

export interface HalfT {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_half_t_claims: number;
  half_t_claims_checked: number;
  half_t_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  half_t_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    half_t_claims_checked: number;
    errors: number;
    half_t_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    half_t_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}

export interface Moyal {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_moyal_claims: number;
  moyal_claims_checked: number;
  moyal_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  moyal_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    moyal_claims_checked: number;
    errors: number;
    moyal_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    moyal_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}

export interface Semicircle {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_semicircle_claims: number;
  semicircle_claims_checked: number;
  semicircle_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  semicircle_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    semicircle_claims_checked: number;
    errors: number;
    semicircle_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    semicircle_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}

export interface RaisedCosine {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number;
  steps_with_raised_cosine_claims: number;
  raised_cosine_claims_checked: number;
  raised_cosine_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  raised_cosine_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number;
    raised_cosine_claims_checked: number;
    errors: number;
    raised_cosine_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string;
    agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number;
    raised_cosine_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string;
      detail: string }[] }[];
  note: string;
}

export interface Sequences {
  verdict: string;
  total_traces: number; traces_with_errors: number;
  steps_checked: number; steps_with_sequence_claims: number;
  sequence_claims_checked: number;
  sequence_claims_correct: number;
  steps_with_errors: number; total_errors: number;
  sequence_error_rate: number | null;
  by_kind: Record<string, number>;
  by_agent: { agent_name: string; steps_checked: number;
    steps_with_errors: number; sequence_claims_checked: number;
    errors: number; sequence_error_rate: number | null }[];
  worst_steps: { trace_id: string; step_id: string; agent_name: string;
    input_preview: string; output_preview: string;
    evidence_chunks: number; sequence_claims_checked: number;
    error_count: number; kinds: string[];
    judge_passed: boolean | null;
    examples: { kind: string; claim: string; detail: string }[] }[];
  note: string;
}

export interface RegressionHealth {
  verdict: string; stale_days: number; tests: number;
  never_run: number; failing: number; stale: number; healthy: number;
  needs_attention: number; healthy_rate: number | null; total_runs: number;
  by_agent: { agent_name: string; tests: number; never_run: number;
    failing: number; stale: number; healthy: number }[];
  attention: { test_id: string; agent_name: string; input_preview: string;
    status: string; runs: number; pass_rate: number | null;
    consecutive_failures: number; days_since_last_run: number | null;
    age_days: number }[];
  note: string;
}

export interface Flakiness {
  total_traces: number;
  repeated_groups: number;
  traces_in_repeated_groups: number;
  comparable_groups: number;
  inconsistent_groups: number;
  inconsistent_group_rate: number | null;
  groups: {
    agent_name: string; input_preview: string; runs: number;
    judged_runs: number; passed_runs: number; flagged_runs: number;
    unjudged_runs: number; pass_rate: number | null;
    inconsistency: number | null; inconsistent: boolean;
    distinct_answers: number;
    groundedness: { min: number | null; max: number | null; spread: number | null };
  }[];
  note: string;
}

export interface JudgeDisagreements {
  labelled_steps: number;
  agreement_rate: number | null;
  disagreements: number;
  suspected_false_positives: number;
  suspected_false_negatives: number;
  items: {
    trace_id: string; step_id: string; agent_name: string;
    trace_input: string; tags: string[];
    direction: "suspected_false_positive" | "suspected_false_negative";
    judge: string; judge_passed: boolean;
    groundedness_score: number | null;
    answer: string; evidence_chunks: string[];
    flagged_claims: { claim: string; kind: string; reason: string }[];
    human_note: string; labelled_at: string;
  }[];
  note: string;
}

export interface QualityDrift {
  window_days: number;
  verdict: "regressed" | "improved" | "watch" | "stable" | "insufficient_data";
  current_window: {
    traces: number; judged_output_steps: number;
    pass_rate: number | null; avg_groundedness: number | null;
  };
  previous_window: {
    traces: number; judged_output_steps: number;
    pass_rate: number | null; avg_groundedness: number | null;
  };
  deltas: {
    pass_rate: number | null;
    avg_groundedness: number | null;
    avg_latency_pct_change: number | null;
    avg_cost_pct_change: number | null;
  };
  pass_rate_p_value: number | null;
  pass_rate_significant: boolean;
  failure_kind_shifts: {
    kind: string; previous: number; current: number; delta: number;
  }[];
  note: string;
}

export interface InstrumentationCoverage {
  traces: number; steps: number; output_steps: number;
  verdict: "complete" | "gaps_found" | "no_traces";
  checks: { key: string; label: string; covered: number; total: number;
    rate: number | null; core: boolean }[];
  agents: { agent_name: string; traces: number;
    output_evidence_rate: number | null; judged_rate: number | null;
    output_rate: number | null }[];
  note: string;
}

export interface JudgeEvaluation {
  judge: string;
  dataset: string;
  cases: number;
  confusion: { tp: number; fp: number; fn: number; tn: number };
  accuracy: number | null;
  precision: number | null;
  recall: number | null;
  f1: number | null;
  mismatches: string[];
}

export interface TraceDiffStep {
  index: number;
  change: "unchanged" | "changed" | "added" | "removed";
  type_a: string | null;
  type_b: string | null;
  content_a: string | null;
  content_b: string | null;
  evidence_changed: boolean;
  latency_delta_ms: number;
  cost_delta_usd: number;
  judge_a: { passed: boolean | null; groundedness_score: number | null; flagged_kinds: string[] };
  judge_b: { passed: boolean | null; groundedness_score: number | null; flagged_kinds: string[] };
}

export interface TraceDiff {
  alignment: string;
  agent_changed: boolean;
  input_changed: boolean;
  status_a: string;
  status_b: string;
  a: { id: string; agent_name: string; flagged_claims: number; avg_groundedness: number | null };
  b: { id: string; agent_name: string; flagged_claims: number; avg_groundedness: number | null };
  deltas: {
    steps: number;
    total_latency_ms: number;
    total_cost_usd: number;
    flagged_claims: number;
    avg_groundedness: number | null;
  };
  steps: TraceDiffStep[];
  changed_steps: number;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${API_URL}${path}`, {
      ...init,
      headers: {
        "Content-Type": "application/json",
        ...(getApiKey() ? { "X-API-Key": getApiKey() } : {}),
        ...(init?.headers ?? {}),
      },
      cache: "no-store",
    });
  } catch {
    throw new Error(
      `Cannot reach the ReplayLens API at ${API_URL}. Start the backend first: uvicorn app.main:app --reload (from the repository root), then reload this page.`
    );
  }
  if (!res.ok) {
    if (res.status === 401) {
      throw new Error(
        "API key required or invalid (401). Enter the server's REPLAYLENS_API_KEY in the API key box at the top of this page."
      );
    }
    const body = await res.text().catch(() => "");
    throw new Error(`API ${res.status} on ${path}${body ? `: ${body}` : ""}`);
  }
  return (await res.json()) as T;
}

async function requestText(path: string): Promise<string> {
  let res: Response;
  try {
    res = await fetch(`${API_URL}${path}`, {
      headers: getApiKey() ? { "X-API-Key": getApiKey() } : {},
      cache: "no-store",
    });
  } catch {
    throw new Error(
      `Cannot reach the ReplayLens API at ${API_URL}. Start the backend first: uvicorn app.main:app --reload (from the repository root), then reload this page.`
    );
  }
  if (!res.ok) {
    if (res.status === 401) {
      throw new Error(
        "API key required or invalid (401). Enter the server's REPLAYLENS_API_KEY in the API key box at the top of this page."
      );
    }
    throw new Error(`API ${res.status} on ${path}`);
  }
  return res.text();
}

export interface TraceFilters {
  q?: string;
  status?: string;
  flaggedOnly?: boolean;
  tag?: string;
  flagKind?: string;
}

export const api = {
  health: () => request<Health>("/health"),
  metrics: () => request<Metrics>("/metrics"),
  metricsTrend: () => request<MetricsTrend>("/metrics/trend?bucket=day&limit=14"),
  traces: (filters: TraceFilters = {}) => {
    const params = new URLSearchParams();
    if (filters.q?.trim()) params.set("q", filters.q.trim());
    if (filters.status) params.set("status", filters.status);
    if (filters.flaggedOnly) params.set("flagged_only", "true");
    if (filters.tag?.trim()) params.set("tag", filters.tag.trim());
    if (filters.flagKind) params.set("flag_kind", filters.flagKind);
    const qs = params.toString();
    return request<Trace[]>(`/traces${qs ? `?${qs}` : ""}`);
  },
  trace: (id: string) => request<Trace>(`/traces/${id}`),
  exportDataset: () => requestText("/dataset/export?verdict=judged"),
  exportTrace: (id: string) =>
    request<Record<string, unknown>>(`/traces/${id}/export`),
  exportTraceOtel: (id: string) =>
    request<Record<string, unknown>>(`/traces/${id}/otel`),
  traceReport: (id: string) => requestText(`/traces/${id}/report`),
  importTrace: (envelope: unknown) =>
    request<Trace>("/traces/import", {
      method: "POST",
      body: JSON.stringify(envelope),
    }),
  importOtel: (payload: unknown) =>
    request<{
      imported: number;
      skipped_duplicates: number;
      traces: { trace_id: string; agent_name: string; steps: number }[];
    }>("/otel/import", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  labelFeedback: (traceId: string, stepId: string, verdict: "agree" | "disagree") =>
    request<Step>(`/traces/${traceId}/steps/${stepId}/feedback`, {
      method: "POST",
      body: JSON.stringify({ verdict }),
    }),
  clearFeedback: (traceId: string, stepId: string) =>
    request<Step>(`/traces/${traceId}/steps/${stepId}/feedback`, {
      method: "DELETE",
    }),
  deleteTrace: (id: string) =>
    request<{ deleted: boolean; steps: number; regression_tests: number }>(
      `/traces/${id}`,
      { method: "DELETE" }
    ),
  judgeTrace: (id: string) =>
    request<Trace>(`/traces/${id}/judge`, { method: "POST" }),
  judgeAll: () =>
    request<BatchJudgeResult>("/traces/judge-all", {
      method: "POST",
      body: JSON.stringify({}),
    }),
  createRegressionTest: (traceId: string) =>
    request<RegressionTest>(`/traces/${traceId}/regression-test`, {
      method: "POST",
      body: JSON.stringify({}),
    }),
  regressionTests: () => request<RegressionTest[]>("/regression-tests"),
  runRegressionSuite: (candidates: Record<string, string>) =>
    request<RegressionSuiteResult>("/regression-tests/run-all", {
      method: "POST",
      body: JSON.stringify({
        candidates: Object.fromEntries(
          Object.entries(candidates).map(([id, content]) => [id, { content }])
        ),
      }),
    }),
  runRegressionTest: (testId: string, content: string) =>
    request<RegressionRun>(`/regression-tests/${testId}/run`, {
      method: "POST",
      body: JSON.stringify({ content }),
    }),
  judgeEvaluation: () => request<JudgeEvaluation>("/judge/evaluation"),
  qualityGate: () => request<QualityGate>("/quality-gate"),
  failures: () => request<FailureClusters>("/failures?limit=10"),
  tagSummary: () => request<TagSummary>("/tags?sort=traces&limit=20"),
  stepBreakdown: () => request<StepBreakdown>("/metrics/steps?limit=5"),
  evidenceUtilisation: () =>
    request<EvidenceUtilisation>("/metrics/evidence?limit=5"),
  evidenceDuplicates: () =>
    request<EvidenceDuplicates>("/metrics/evidence-duplicates?limit=5"),
  regressionHealth: () =>
    request<RegressionHealth>("/regression-tests/health?limit=5"),
  stepRepeats: () =>
    request<StepRepeats>("/metrics/step-repeats?limit=5"),
  stepSequence: () =>
    request<StepSequence>("/metrics/step-sequence?limit=5"),
  evidenceContradictions: () =>
    request<EvidenceContradictions>(
      "/metrics/evidence-contradictions?limit=5"),
  outputIssues: () =>
    request<OutputIssues>("/metrics/output-issues?limit=5"),
  stepFailures: () =>
    request<StepFailures>("/metrics/step-failures?limit=5"),
  citations: () => request<Citations>("/metrics/citations?limit=5"),
  promptInjection: () =>
    request<PromptInjection>("/metrics/prompt-injection?limit=5"),
  arithmetic: () => request<Arithmetic>("/metrics/arithmetic?limit=5"),
  dateClaims: () => request<DateClaims>("/metrics/date-claims?limit=5"),
  quoteIntegrity: () =>
    request<QuoteIntegrity>("/metrics/quote-integrity?limit=5"),
  unitConversions: () =>
    request<UnitConversions>("/metrics/unit-conversions?limit=5"),
  comparisons: () =>
    request<Comparisons>("/metrics/comparisons?limit=5"),
  ranges: () => request<Ranges>("/metrics/ranges?limit=5"),
  aggregates: () =>
    request<Aggregates>("/metrics/aggregates?limit=5"),
  differences: () =>
    request<Differences>("/metrics/differences?limit=5"),
  proportions: () =>
    request<Proportions>("/metrics/proportions?limit=5"),
  listCounts: () =>
    request<ListCounts>("/metrics/list-counts?limit=5"),
  superlatives: () =>
    request<Superlatives>("/metrics/superlatives?limit=5"),
  ratios: () =>
    request<Ratios>("/metrics/ratios?limit=5"),
  clockTimes: () =>
    request<ClockTimes>("/metrics/clock-times?limit=5"),
  journeys: () =>
    request<Journeys>("/metrics/journeys?limit=5"),
  interest: () =>
    request<Interest>("/metrics/interest?limit=5"),
  pricing: () =>
    request<Pricing>("/metrics/pricing?limit=5"),
  geometry: () =>
    request<Geometry>("/metrics/geometry?limit=5"),
  probability: () =>
    request<Probability>("/metrics/probability?limit=5"),
  percentageChange: () =>
    request<PercentageChange>("/metrics/percentage-change?limit=5"),
  profitLoss: () =>
    request<ProfitLoss>("/metrics/profit-loss?limit=5"),
  workTime: () =>
    request<WorkTime>("/metrics/work-time?limit=5"),
  mixtures: () =>
    request<Mixtures>("/metrics/mixtures?limit=5"),
  powers: () =>
    request<Powers>("/metrics/powers?limit=5"),
  logarithms: () =>
    request<Logarithms>("/metrics/logarithms?limit=5"),
  combinatorics: () =>
    request<Combinatorics>("/metrics/combinatorics?limit=5"),
  trigonometry: () =>
    request<Trigonometry>("/metrics/trigonometry?limit=5"),
  variance: () =>
    request<Variance>("/metrics/variance?limit=5"),
  correlation: () =>
    request<Correlation>("/metrics/correlation?limit=5"),
  bayes: () =>
    request<Bayes>("/metrics/bayes?limit=5"),
  sequences: () =>
    request<Sequences>("/metrics/sequences?limit=5"),
  classification: () =>
    request<Classification>("/metrics/classification?limit=5"),
  regressionMetrics: () =>
    request<RegressionMetrics>("/metrics/regression-metrics?limit=5"),
  vectorSimilarity: () =>
    request<VectorSimilarity>("/metrics/vector-similarity?limit=5"),
  entropy: () =>
    request<Entropy>("/metrics/entropy?limit=5"),
  klDivergence: () =>
    request<KlDivergence>("/metrics/kl-divergence?limit=5"),
  jensenShannon: () =>
    request<JensenShannon>("/metrics/jensen-shannon?limit=5"),
  mutualInformation: () =>
    request<MutualInformation>("/metrics/mutual-information?limit=5"),
  softmax: () =>
    request<Softmax>("/metrics/softmax?limit=5"),
  attention: () =>
    request<Attention>("/metrics/attention?limit=5"),
  convolution: () =>
    request<Convolution>("/metrics/convolution?limit=5"),
  gradient: () =>
    request<Gradient>("/metrics/gradient?limit=5"),
  activation: () =>
    request<Activation>("/metrics/activation?limit=5"),
  loss: () =>
    request<Loss>("/metrics/loss?limit=5"),
  batchNorm: () =>
    request<BatchNorm>("/metrics/batch-norm?limit=5"),
  dropout: () =>
    request<Dropout>("/metrics/dropout?limit=5"),
  adam: () =>
    request<Adam>("/metrics/adam?limit=5"),
  rmsprop: () =>
    request<Rmsprop>("/metrics/rmsprop?limit=5"),
  adagrad: () =>
    request<Adagrad>("/metrics/adagrad?limit=5"),
  momentum: () =>
    request<Momentum>("/metrics/momentum?limit=5"),
  lrSchedule: () =>
    request<LrSchedule>("/metrics/lr-schedule?limit=5"),
  weightDecay: () =>
    request<WeightDecay>("/metrics/weight-decay?limit=5"),
  gradientClipping: () =>
    request<GradientClipping>("/metrics/gradient-clipping?limit=5"),
  gradientAccumulation: () =>
    request<GradientAccumulation>(
      "/metrics/gradient-accumulation?limit=5"),
  ema: () => request<Ema>("/metrics/ema?limit=5"),
  lora: () => request<Lora>("/metrics/lora?limit=5"),
  kvCache: () =>
    request<KvCache>("/metrics/kv-cache?limit=5"),
  quantization: () =>
    request<Quantization>("/metrics/quantization?limit=5"),
  moe: () => request<Moe>("/metrics/moe?limit=5"),
  speculativeDecoding: () =>
    request<SpeculativeDecoding>(
      "/metrics/speculative-decoding?limit=5"),
  flops: () => request<Flops>("/metrics/flops?limit=5"),
  chinchilla: () =>
    request<Chinchilla>("/metrics/chinchilla?limit=5"),
  trainingMemory: () =>
    request<TrainingMemory>(
      "/metrics/training-memory?limit=5"),
  inferenceLatency: () =>
    request<InferenceLatency>(
      "/metrics/inference-latency?limit=5"),
  apiCost: () =>
    request<ApiCost>("/metrics/api-cost?limit=5"),
  vectorStore: () =>
    request<VectorStore>("/metrics/vector-store?limit=5"),
  chunking: () =>
    request<Chunking>("/metrics/chunking?limit=5"),
  retrieval: () =>
    request<Retrieval>("/metrics/retrieval?limit=5"),
  crossValidation: () =>
    request<CrossValidation>(
      "/metrics/cross-validation?limit=5"),
  ndcg: () =>
    request<Ndcg>("/metrics/ndcg?limit=5"),
  kappa: () =>
    request<Kappa>("/metrics/kappa?limit=5"),
  mcc: () =>
    request<Mcc>("/metrics/mcc?limit=5"),
  rocAuc: () =>
    request<RocAuc>("/metrics/roc-auc?limit=5"),
  prAuc: () =>
    request<PrAuc>("/metrics/pr-auc?limit=5"),
  calibration: () =>
    request<Calibration>("/metrics/calibration?limit=5"),
  abTest: () =>
    request<AbTest>("/metrics/ab-test?limit=5"),
  confidenceInterval: () =>
    request<ConfidenceInterval>(
      "/metrics/confidence-interval?limit=5"),
  sampleSize: () =>
    request<SampleSize>("/metrics/sample-size?limit=5"),
  statisticalPower: () =>
    request<StatisticalPower>(
      "/metrics/statistical-power?limit=5"),
  effectSize: () =>
    request<EffectSize>("/metrics/effect-size?limit=5"),
  tTest: () =>
    request<TTest>("/metrics/t-test?limit=5"),
  chiSquare: () =>
    request<ChiSquare>("/metrics/chi-square?limit=5"),
  anova: () =>
    request<Anova>("/metrics/anova?limit=5"),
  linearRegression: () =>
    request<LinearRegression>(
      "/metrics/linear-regression?limit=5"),
  logisticRegression: () =>
    request<LogisticRegression>(
      "/metrics/logistic-regression?limit=5"),
  poisson: () =>
    request<Poisson>("/metrics/poisson?limit=5"),
  binomial: () =>
    request<Binomial>("/metrics/binomial?limit=5"),
  normal: () =>
    request<Normal>("/metrics/normal?limit=5"),
  exponential: () =>
    request<Exponential>("/metrics/exponential?limit=5"),
  uniform: () =>
    request<Uniform>("/metrics/uniform?limit=5"),
  geometric: () =>
    request<Geometric>("/metrics/geometric?limit=5"),
  negativeBinomial: () =>
    request<NegativeBinomial>(
      "/metrics/negative-binomial?limit=5"),
  hypergeometric: () =>
    request<Hypergeometric>(
      "/metrics/hypergeometric?limit=5"),
  beta: () =>
    request<Beta>("/metrics/beta?limit=5"),
  gamma: () =>
    request<Gamma>("/metrics/gamma?limit=5"),
  weibull: () =>
    request<Weibull>("/metrics/weibull?limit=5"),
  lognormal: () =>
    request<Lognormal>("/metrics/lognormal?limit=5"),
  cauchy: () =>
    request<Cauchy>("/metrics/cauchy?limit=5"),
  laplace: () =>
    request<Laplace>("/metrics/laplace?limit=5"),
  gumbel: () =>
    request<Gumbel>("/metrics/gumbel?limit=5"),
  pareto: () =>
    request<Pareto>("/metrics/pareto?limit=5"),
  rayleigh: () =>
    request<Rayleigh>("/metrics/rayleigh?limit=5"),
  studentT: () =>
    request<StudentT>("/metrics/student-t?limit=5"),
  fDistribution: () =>
    request<FDistribution>("/metrics/f-distribution?limit=5"),
  triangular: () =>
    request<Triangular>("/metrics/triangular?limit=5"),
  logisticDistribution: () =>
    request<LogisticDistribution>(
      "/metrics/logistic-distribution?limit=5"),
  maxwellBoltzmann: () =>
    request<MaxwellBoltzmann>(
      "/metrics/maxwell-boltzmann?limit=5"),
  chiDistribution: () =>
    request<ChiDistribution>(
      "/metrics/chi-distribution?limit=5"),
  nakagami: () =>
    request<Nakagami>(
      "/metrics/nakagami?limit=5"),
  rice: () =>
    request<Rice>(
      "/metrics/rice?limit=5"),
  inverseGaussian: () =>
    request<InverseGaussian>(
      "/metrics/inverse-gaussian?limit=5"),
  levy: () =>
    request<Levy>(
      "/metrics/levy?limit=5"),
  frechet: () =>
    request<Frechet>(
      "/metrics/frechet?limit=5"),
  logLogistic: () =>
    request<LogLogistic>(
      "/metrics/log-logistic?limit=5"),
  burr: () =>
    request<Burr>(
      "/metrics/burr?limit=5"),
  dagum: () =>
    request<Dagum>(
      "/metrics/dagum?limit=5"),
  kumaraswamy: () =>
    request<Kumaraswamy>(
      "/metrics/kumaraswamy?limit=5"),
  arcsine: () =>
    request<Arcsine>(
      "/metrics/arcsine?limit=5"),
  pert: () =>
    request<Pert>(
      "/metrics/pert?limit=5"),
  bernoulli: () =>
    request<Bernoulli>(
      "/metrics/bernoulli?limit=5"),
  rademacher: () =>
    request<Rademacher>(
      "/metrics/rademacher?limit=5"),
  skellam: () =>
    request<Skellam>(
      "/metrics/skellam?limit=5"),
  discreteUniform: () =>
    request<DiscreteUniform>(
      "/metrics/discrete-uniform?limit=5"),
  zipf: () =>
    request<Zipf>(
      "/metrics/zipf?limit=5"),
  logarithmic: () =>
    request<Logarithmic>(
      "/metrics/logarithmic?limit=5"),
  erlang: () =>
    request<Erlang>(
      "/metrics/erlang?limit=5"),
  halfNormal: () =>
    request<HalfNormal>(
      "/metrics/half-normal?limit=5"),
  halfLogistic: () =>
    request<HalfLogistic>(
      "/metrics/half-logistic?limit=5"),
  halfCauchy: () =>
    request<HalfCauchy>(
      "/metrics/half-cauchy?limit=5"),
  foldedNormal: () =>
    request<FoldedNormal>(
      "/metrics/folded-normal?limit=5"),
  truncatedNormal: () =>
    request<TruncatedNormal>(
      "/metrics/truncated-normal?limit=5"),
  censoredNormal: () =>
    request<CensoredNormal>(
      "/metrics/censored-normal?limit=5"),
  rectifiedNormal: () =>
    request<RectifiedNormal>(
      "/metrics/rectified-normal?limit=5"),
  skewNormal: () =>
    request<SkewNormal>(
      "/metrics/skew-normal?limit=5"),
  twoPieceNormal: () =>
    request<TwoPieceNormal>(
      "/metrics/two-piece-normal?limit=5"),
  generalizedNormal: () =>
    request<GeneralizedNormal>(
      "/metrics/generalized-normal?limit=5"),
  asymmetricLaplace: () =>
    request<AsymmetricLaplace>(
      "/metrics/asymmetric-laplace?limit=5"),
  birnbaumSaunders: () =>
    request<BirnbaumSaunders>(
      "/metrics/birnbaum-saunders?limit=5"),
  inverseGamma: () =>
    request<InverseGamma>(
      "/metrics/inverse-gamma?limit=5"),
  generalizedPareto: () =>
    request<GeneralizedPareto>(
      "/metrics/generalized-pareto?limit=5"),
  lindley: () =>
    request<Lindley>("/metrics/lindley?limit=5"),
  gompertz: () =>
    request<Gompertz>("/metrics/gompertz?limit=5"),
  inverseWeibull: () =>
    request<InverseWeibull>("/metrics/inverse-weibull?limit=5"),
  lomax: () =>
    request<Lomax>("/metrics/lomax?limit=5"),
  inverseRayleigh: () =>
    request<InverseRayleigh>(
      "/metrics/inverse-rayleigh?limit=5"),
  halfT: () =>
    request<HalfT>("/metrics/half-t?limit=5"),
  moyal: () =>
    request<Moyal>("/metrics/moyal?limit=5"),
  semicircle: () =>
    request<Semicircle>("/metrics/semicircle?limit=5"),
  raisedCosine: () =>
    request<RaisedCosine>("/metrics/raised-cosine?limit=5"),
  flakiness: () => request<Flakiness>("/metrics/flakiness?limit=5"),
  judgeDisagreements: () =>
    request<JudgeDisagreements>("/judge/disagreements?limit=5"),
  qualityDrift: () =>
    request<QualityDrift>("/metrics/drift?window_days=7"),
  instrumentation: () =>
    request<InstrumentationCoverage>("/metrics/instrumentation"),
  compareTraces: (traceAId: string, traceBId: string) =>
    request<TraceDiff>("/traces/compare", {
      method: "POST",
      body: JSON.stringify({ trace_a_id: traceAId, trace_b_id: traceBId }),
    }),
  agentComparison: (sort = "pass_rate") =>
    request<AgentComparison[]>(`/agents/comparison?sort=${sort}`),
  regressionRuns: (testId: string) =>
    request<RegressionRun[]>(`/regression-tests/${testId}/runs`),
};
