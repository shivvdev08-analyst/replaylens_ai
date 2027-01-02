"use client";

import { useCallback, useEffect, useMemo, useState } from "react";
import {
  API_URL,
  api,
  setApiKey,
  type AgentComparison,
  type FailureClusters,
  type JudgeEvaluation,
  type Health,
  type Metrics,
  type MetricsTrend,
  type QualityGate,
  type EvidenceUtilisation,
  type EvidenceDuplicates,
  type EvidenceContradictions,
  type OutputIssues,
  type StepFailures,
  type Citations,
  type PromptInjection,
  type Arithmetic,
  type DateClaims,
  type QuoteIntegrity,
  type UnitConversions,
  type Comparisons,
  type Ranges,
  type Aggregates,
  type Differences,
  type Proportions,
  type ListCounts,
  type Superlatives,
  type Ratios,
  type ClockTimes,
  type Journeys,
  type Interest,
  type Pricing,
  type Geometry,
  type Probability,
  type PercentageChange,
  type ProfitLoss,
  type WorkTime,
  type Mixtures,
  type Powers,
  type Logarithms,
  type Combinatorics,
  type Trigonometry,
  type Variance,
  type Correlation,
  type Bayes,
  type Sequences,
  type Classification,
  type RegressionMetrics,
  type VectorSimilarity,
  type Entropy,
  type KlDivergence,
  type JensenShannon,
  type MutualInformation,
  type Softmax,
  type Attention,
  type Convolution,
  type Gradient,
  type Activation,
  type Loss,
  type BatchNorm,
  type Dropout,
  type Adam,
  type Rmsprop,
  type Adagrad,
  type Momentum,
  type LrSchedule,
  type WeightDecay,
  type GradientClipping,
  type GradientAccumulation,
  type Ema,
  type Lora,
  type KvCache,
  type Quantization,
  type Moe,
  type SpeculativeDecoding,
  type Flops,
  type Chinchilla,
  type TrainingMemory,
  type InferenceLatency,
  type ApiCost,
  type VectorStore,
  type Chunking,
  type Retrieval,
  type CrossValidation,
  type Kappa,
  type Mcc,
  type RocAuc,
  type PrAuc,
  type Calibration,
  type AbTest,
  type ConfidenceInterval,
  type SampleSize,
  type StatisticalPower,
  type EffectSize,
  type TTest,
  type ChiSquare,
  type Anova,
  type LinearRegression,
  type LogisticRegression,
  type Poisson,
  type Binomial,
  type Normal,
  type Exponential,
  type Uniform,
  type Geometric,
  type NegativeBinomial,
  type Hypergeometric,
  type Beta,
  type Gamma,
  type Weibull,
  type Lognormal,
  type Cauchy,
  type Laplace,
  type Gumbel,
  type Pareto,
  type Rayleigh,
  type StudentT,
  type FDistribution,
  type Triangular,
  type LogisticDistribution,
  type MaxwellBoltzmann,
  type ChiDistribution,
  type Nakagami,
  type Rice,
  type InverseGaussian,
  type Levy,
  type Frechet,
  type LogLogistic,
  type Burr,
  type Dagum,
  type Kumaraswamy,
  type Arcsine,
  type Pert,
  type Bernoulli,
  type Rademacher,
  type Skellam,
  type DiscreteUniform,
  type Zipf,
  type Logarithmic,
  type Erlang,
  type HalfNormal,
  type HalfLogistic,
  type HalfCauchy,
  type FoldedNormal,
  type TruncatedNormal,
  type CensoredNormal,
  type RectifiedNormal,
  type SkewNormal,
  type TwoPieceNormal,
  type GeneralizedNormal,
  type AsymmetricLaplace,
  type BirnbaumSaunders,
  type InverseGamma,
  type GeneralizedPareto,
  type Lindley,
  type Gompertz,
  type InverseWeibull,
  type Lomax,
  type InverseRayleigh,
  type HalfT,
  type Moyal,
  type Semicircle,
  type RaisedCosine,
  Ndcg,
  type Flakiness,
  type JudgeDisagreements,
  type QualityDrift,
  type InstrumentationCoverage,
  type RegressionHealth,
  type StepRepeats,
  type StepSequence,
  type StepBreakdown,
  type TagSummary,
  type RegressionRun,
  type RegressionSuiteResult,
  type RegressionTest,
  type Trace,
  type TraceDiff,
} from "@/lib/api";

function fmtDate(iso: string): string {
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? iso : d.toLocaleString();
}

function flaggedCount(trace: Trace): number {
  return trace.steps.reduce(
    (n, s) => n + (s.judge_result?.flagged_claims.length ?? 0),
    0
  );
}

export default function Home() {
  const [health, setHealth] = useState<Health | null>(null);
  const [metrics, setMetrics] = useState<Metrics | null>(null);
  const [agents, setAgents] = useState<AgentComparison[]>([]);
  const [judgeEval, setJudgeEval] = useState<JudgeEvaluation | null>(null);
  const [trend, setTrend] = useState<MetricsTrend | null>(null);
  const [gate, setGate] = useState<QualityGate | null>(null);
  const [failures, setFailures] = useState<FailureClusters | null>(null);
  const [tagSummary, setTagSummary] = useState<TagSummary | null>(null);
  const [stepBreakdown, setStepBreakdown] = useState<StepBreakdown | null>(null);
  const [evidence, setEvidence] = useState<EvidenceUtilisation | null>(null);
  const [evidenceDupes, setEvidenceDupes] =
    useState<EvidenceDuplicates | null>(null);
  const [flakiness, setFlakiness] = useState<Flakiness | null>(null);
  const [disagreements, setDisagreements] =
    useState<JudgeDisagreements | null>(null);
  const [drift, setDrift] = useState<QualityDrift | null>(null);
  const [coverage, setCoverage] =
    useState<InstrumentationCoverage | null>(null);
  const [regHealth, setRegHealth] = useState<RegressionHealth | null>(null);
  const [stepRepeats, setStepRepeats] = useState<StepRepeats | null>(null);
  const [stepSequence, setStepSequence] = useState<StepSequence | null>(null);
  const [evidenceConflicts, setEvidenceConflicts] =
    useState<EvidenceContradictions | null>(null);
  const [outputIssues, setOutputIssues] =
    useState<OutputIssues | null>(null);
  const [stepFailures, setStepFailures] =
    useState<StepFailures | null>(null);
  const [citations, setCitations] = useState<Citations | null>(null);
  const [injection, setInjection] =
    useState<PromptInjection | null>(null);
  const [arithmetic, setArithmetic] =
    useState<Arithmetic | null>(null);
  const [dateClaims, setDateClaims] =
    useState<DateClaims | null>(null);
  const [quotes, setQuotes] =
    useState<QuoteIntegrity | null>(null);
  const [conversions, setConversions] =
    useState<UnitConversions | null>(null);
  const [comparisons, setComparisons] =
    useState<Comparisons | null>(null);
  const [ranges, setRanges] = useState<Ranges | null>(null);
  const [aggregates, setAggregates] =
    useState<Aggregates | null>(null);
  const [differences, setDifferences] =
    useState<Differences | null>(null);
  const [proportions, setProportions] =
    useState<Proportions | null>(null);
  const [listCounts, setListCounts] =
    useState<ListCounts | null>(null);
  const [superlatives, setSuperlatives] =
    useState<Superlatives | null>(null);
  const [ratios, setRatios] = useState<Ratios | null>(null);
  const [clockTimes, setClockTimes] =
    useState<ClockTimes | null>(null);
  const [journeys, setJourneys] =
    useState<Journeys | null>(null);
  const [interest, setInterest] =
    useState<Interest | null>(null);
  const [pricing, setPricing] =
    useState<Pricing | null>(null);
  const [geometry, setGeometry] =
    useState<Geometry | null>(null);
  const [probability, setProbability] =
    useState<Probability | null>(null);
  const [percentageChange, setPercentageChange] =
    useState<PercentageChange | null>(null);
  const [profitLoss, setProfitLoss] =
    useState<ProfitLoss | null>(null);
  const [workTime, setWorkTime] =
    useState<WorkTime | null>(null);
  const [mixtures, setMixtures] =
    useState<Mixtures | null>(null);
  const [powers, setPowers] =
    useState<Powers | null>(null);
  const [logarithms, setLogarithms] =
    useState<Logarithms | null>(null);
  const [combinatorics, setCombinatorics] =
    useState<Combinatorics | null>(null);
  const [trigonometry, setTrigonometry] =
    useState<Trigonometry | null>(null);
  const [variance, setVariance] =
    useState<Variance | null>(null);
  const [correlation, setCorrelation] =
    useState<Correlation | null>(null);
  const [bayes, setBayes] =
    useState<Bayes | null>(null);
  const [sequences, setSequences] =
    useState<Sequences | null>(null);
  const [classification, setClassification] =
    useState<Classification | null>(null);
  const [regressionMetrics, setRegressionMetrics] =
    useState<RegressionMetrics | null>(null);
  const [vectorSimilarity, setVectorSimilarity] =
    useState<VectorSimilarity | null>(null);
  const [entropy, setEntropy] =
    useState<Entropy | null>(null);
  const [klDivergence, setKlDivergence] =
    useState<KlDivergence | null>(null);
  const [jensenShannon, setJensenShannon] =
    useState<JensenShannon | null>(null);
  const [mutualInformation, setMutualInformation] =
    useState<MutualInformation | null>(null);
  const [softmax, setSoftmax] =
    useState<Softmax | null>(null);
  const [attention, setAttention] =
    useState<Attention | null>(null);
  const [convolution, setConvolution] =
    useState<Convolution | null>(null);
  const [gradient, setGradient] =
    useState<Gradient | null>(null);
  const [activation, setActivation] =
    useState<Activation | null>(null);
  const [loss, setLoss] =
    useState<Loss | null>(null);
  const [batchNorm, setBatchNorm] =
    useState<BatchNorm | null>(null);
  const [dropout, setDropout] =
    useState<Dropout | null>(null);
  const [adam, setAdam] =
    useState<Adam | null>(null);
  const [rmsprop, setRmsprop] =
    useState<Rmsprop | null>(null);
  const [adagrad, setAdagrad] =
    useState<Adagrad | null>(null);
  const [momentum, setMomentum] =
    useState<Momentum | null>(null);
  const [lrSchedule, setLrSchedule] =
    useState<LrSchedule | null>(null);
  const [weightDecay, setWeightDecay] =
    useState<WeightDecay | null>(null);
  const [gradientClipping, setGradientClipping] =
    useState<GradientClipping | null>(null);
  const [gradientAccumulation, setGradientAccumulation] =
    useState<GradientAccumulation | null>(null);
  const [ema, setEma] = useState<Ema | null>(null);
  const [lora, setLora] = useState<Lora | null>(null);
  const [kvCache, setKvCache] =
    useState<KvCache | null>(null);
  const [quantization, setQuantization] =
    useState<Quantization | null>(null);
  const [moe, setMoe] = useState<Moe | null>(null);
  const [speculativeDecoding, setSpeculativeDecoding] =
    useState<SpeculativeDecoding | null>(null);
  const [flops, setFlops] = useState<Flops | null>(null);
  const [chinchilla, setChinchilla] =
    useState<Chinchilla | null>(null);
  const [trainingMemory, setTrainingMemory] =
    useState<TrainingMemory | null>(null);
  const [inferenceLatency, setInferenceLatency] =
    useState<InferenceLatency | null>(null);
  const [apiCost, setApiCost] =
    useState<ApiCost | null>(null);
  const [vectorStore, setVectorStore] =
    useState<VectorStore | null>(null);
  const [chunking, setChunking] =
    useState<Chunking | null>(null);
  const [retrieval, setRetrieval] =
    useState<Retrieval | null>(null);
  const [crossValidation, setCrossValidation] =
    useState<CrossValidation | null>(null);
  const [ndcg, setNdcg] =
    useState<Ndcg | null>(null);
  const [kappa, setKappa] =
    useState<Kappa | null>(null);
  const [mcc, setMcc] =
    useState<Mcc | null>(null);
  const [rocAuc, setRocAuc] =
    useState<RocAuc | null>(null);
  const [prAuc, setPrAuc] =
    useState<PrAuc | null>(null);
  const [calibration, setCalibration] =
    useState<Calibration | null>(null);
  const [abTest, setAbTest] =
    useState<AbTest | null>(null);
  const [confidenceInterval, setConfidenceInterval] =
    useState<ConfidenceInterval | null>(null);
  const [sampleSize, setSampleSize] =
    useState<SampleSize | null>(null);
  const [statisticalPower, setStatisticalPower] =
    useState<StatisticalPower | null>(null);
  const [effectSize, setEffectSize] =
    useState<EffectSize | null>(null);
  const [tTest, setTTest] =
    useState<TTest | null>(null);
  const [chiSquare, setChiSquare] =
    useState<ChiSquare | null>(null);
  const [anova, setAnova] =
    useState<Anova | null>(null);
  const [linearRegression, setLinearRegression] =
    useState<LinearRegression | null>(null);
  const [logisticRegression, setLogisticRegression] =
    useState<LogisticRegression | null>(null);
  const [poisson, setPoisson] =
    useState<Poisson | null>(null);
  const [binomial, setBinomial] =
    useState<Binomial | null>(null);
  const [normal, setNormal] =
    useState<Normal | null>(null);
  const [exponential, setExponential] =
    useState<Exponential | null>(null);
  const [uniform, setUniform] =
    useState<Uniform | null>(null);
  const [geometric, setGeometric] =
    useState<Geometric | null>(null);
  const [negativeBinomial, setNegativeBinomial] =
    useState<NegativeBinomial | null>(null);
  const [hypergeometric, setHypergeometric] =
    useState<Hypergeometric | null>(null);
  const [beta, setBeta] =
    useState<Beta | null>(null);
  const [gamma, setGamma] =
    useState<Gamma | null>(null);
  const [weibull, setWeibull] =
    useState<Weibull | null>(null);
  const [lognormal, setLognormal] =
    useState<Lognormal | null>(null);
  const [cauchy, setCauchy] =
    useState<Cauchy | null>(null);
  const [laplace, setLaplace] =
    useState<Laplace | null>(null);
  const [gumbel, setGumbel] =
    useState<Gumbel | null>(null);
  const [pareto, setPareto] =
    useState<Pareto | null>(null);
  const [rayleigh, setRayleigh] =
    useState<Rayleigh | null>(null);
  const [studentT, setStudentT] =
    useState<StudentT | null>(null);
  const [fDistribution, setFDistribution] =
    useState<FDistribution | null>(null);
  const [triangular, setTriangular] =
    useState<Triangular | null>(null);
  const [logisticDistribution, setLogisticDistribution] =
    useState<LogisticDistribution | null>(null);
  const [maxwellBoltzmann, setMaxwellBoltzmann] =
    useState<MaxwellBoltzmann | null>(null);
  const [chiDistribution, setChiDistribution] =
    useState<ChiDistribution | null>(null);
  const [nakagami, setNakagami] =
    useState<Nakagami | null>(null);
  const [rice, setRice] =
    useState<Rice | null>(null);
  const [inverseGaussian, setInverseGaussian] =
    useState<InverseGaussian | null>(null);
  const [levy, setLevy] =
    useState<Levy | null>(null);
  const [frechet, setFrechet] =
    useState<Frechet | null>(null);
  const [logLogistic, setLogLogistic] =
    useState<LogLogistic | null>(null);
  const [burr, setBurr] =
    useState<Burr | null>(null);
  const [dagum, setDagum] =
    useState<Dagum | null>(null);
  const [kumaraswamy, setKumaraswamy] =
    useState<Kumaraswamy | null>(null);
  const [arcsine, setArcsine] =
    useState<Arcsine | null>(null);
  const [pert, setPert] =
    useState<Pert | null>(null);
  const [bernoulli, setBernoulli] =
    useState<Bernoulli | null>(null);
  const [rademacher, setRademacher] =
    useState<Rademacher | null>(null);
  const [skellam, setSkellam] =
    useState<Skellam | null>(null);
  const [discreteUniform, setDiscreteUniform] =
    useState<DiscreteUniform | null>(null);
  const [zipf, setZipf] =
    useState<Zipf | null>(null);
  const [logarithmic, setLogarithmic] =
    useState<Logarithmic | null>(null);
  const [erlang, setErlang] =
    useState<Erlang | null>(null);
  const [halfNormal, setHalfNormal] =
    useState<HalfNormal | null>(null);
  const [halfLogistic, setHalfLogistic] =
    useState<HalfLogistic | null>(null);
  const [halfCauchy, setHalfCauchy] =
    useState<HalfCauchy | null>(null);
  const [foldedNormal, setFoldedNormal] =
    useState<FoldedNormal | null>(null);
  const [truncatedNormal, setTruncatedNormal] =
    useState<TruncatedNormal | null>(null);
  const [censoredNormal, setCensoredNormal] =
    useState<CensoredNormal | null>(null);
  const [rectifiedNormal, setRectifiedNormal] =
    useState<RectifiedNormal | null>(null);
  const [skewNormal, setSkewNormal] =
    useState<SkewNormal | null>(null);
  const [twoPieceNormal, setTwoPieceNormal] =
    useState<TwoPieceNormal | null>(null);
  const [generalizedNormal, setGeneralizedNormal] =
    useState<GeneralizedNormal | null>(null);
  const [asymmetricLaplace, setAsymmetricLaplace] =
    useState<AsymmetricLaplace | null>(null);
  const [birnbaumSaunders, setBirnbaumSaunders] =
    useState<BirnbaumSaunders | null>(null);
  const [inverseGamma, setInverseGamma] =
    useState<InverseGamma | null>(null);
  const [generalizedPareto, setGeneralizedPareto] =
    useState<GeneralizedPareto | null>(null);
  const [lindley, setLindley] =
    useState<Lindley | null>(null);
  const [gompertz, setGompertz] =
    useState<Gompertz | null>(null);
  const [inverseWeibull, setInverseWeibull] =
    useState<InverseWeibull | null>(null);
  const [lomax, setLomax] =
    useState<Lomax | null>(null);
  const [inverseRayleigh, setInverseRayleigh] =
    useState<InverseRayleigh | null>(null);
  const [halfT, setHalfT] =
    useState<HalfT | null>(null);
  const [moyal, setMoyal] =
    useState<Moyal | null>(null);
  const [semicircle, setSemicircle] =
    useState<Semicircle | null>(null);
  const [raisedCosine, setRaisedCosine] =
    useState<RaisedCosine | null>(null);
  const [agentSort, setAgentSort] = useState("pass_rate");
  const [traces, setTraces] = useState<Trace[]>([]);
  const [tests, setTests] = useState<RegressionTest[]>([]);
  const [runs, setRuns] = useState<Record<string, RegressionRun[]>>({});
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [query, setQuery] = useState("");
  const [status, setStatus] = useState("");
  const [flaggedOnly, setFlaggedOnly] = useState(false);
  const [tag, setTag] = useState("");
  const [flagKind, setFlagKind] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [candidates, setCandidates] = useState<Record<string, string>>({});
  const [suite, setSuite] = useState<RegressionSuiteResult | null>(null);
  const [loading, setLoading] = useState(true);
  const [apiKeyInput, setApiKeyInput] = useState("");
  const [diffA, setDiffA] = useState("");
  const [diffB, setDiffB] = useState("");
  const [traceDiff, setTraceDiff] = useState<TraceDiff | null>(null);

  const selected = useMemo(
    () => traces.find((t) => t.id === selectedId) ?? traces[0] ?? null,
    [traces, selectedId]
  );

  const refresh = useCallback(async () => {
    const [h, m, t, rt, ag, je, tr, qg, fc, ts, sb, ev, ed, fl, jd, qd, cov, rh, sr, ss, ec, oi, sf, ci, pi, ar, dc, qi, uc, cmp, rng, agg, dif, prop, lc, sup, rat, clk, jou, intr, pri, geo, prob, pctChg, profLoss, wrkTime, mix, pow, logs, comb, trig, varc, corr, bay, seq, cls, regM, vecSim, ent, kl, js, mi, sm, att, conv, grad, act, lossM, bnM, dropM, adamM, rmsM, adaM, momM, lrSchedM, wdM, gcM, gaM, emaM, loraM, kvCacheM, quantizationM, moeM, speculativeDecodingM, flopsM, chinchillaM, trainingMemoryM, inferenceLatencyM, apiCostM, vectorStoreM, chunkingM, retrievalM, crossValidationM, ndcgM, kappaM, mccM, rocAucM, prAucM, calibrationM, abTestM, confidenceIntervalM, sampleSizeM, statisticalPowerM, effectSizeM, tTestM, chiSquareM, anovaM, linearRegressionM, logisticRegressionM, poissonM, binomialM, normalM, exponentialM, uniformM, geometricM, negativeBinomialM, hypergeometricM, betaM, gammaM, weibullM, lognormalM, cauchyM, laplaceM, gumbelM, paretoM, rayleighM, studentTM, fDistributionM, triangularM, logisticDistributionM, maxwellBoltzmannM, chiDistributionM, nakagamiM, riceM, inverseGaussianM, levyM, frechetM, logLogisticM, burrM, dagumM, kumaraswamyM, arcsineM, pertM, bernoulliM, rademacherM, skellamM, discreteUniformM, zipfM, logarithmicM, erlangM, halfNormalM, halfLogisticM, halfCauchyM, foldedNormalM, truncatedNormalM, censoredNormalM, rectifiedNormalM, skewNormalM, twoPieceNormalM, generalizedNormalM, asymmetricLaplaceM, birnbaumSaundersM, inverseGammaM, generalizedParetoM, lindleyM, gompertzM, inverseWeibullM, lomaxM, inverseRayleighM, halfTM, moyalM, semicircleM, raisedCosineM] = await Promise.all([
      api.health(),
      api.metrics(),
      api.traces({ q: query, status, flaggedOnly, tag, flagKind }),
      api.regressionTests(),
      api.agentComparison(agentSort),
      api.judgeEvaluation(),
      api.metricsTrend(),
      api.qualityGate(),
      api.failures(),
      api.tagSummary(),
      api.stepBreakdown(),
      api.evidenceUtilisation(),
      api.evidenceDuplicates(),
      api.flakiness(),
      api.judgeDisagreements(),
      api.qualityDrift(),
      api.instrumentation(),
      api.regressionHealth(),
      api.stepRepeats(),
      api.stepSequence(),
      api.evidenceContradictions(),
      api.outputIssues(),
      api.stepFailures(),
      api.citations(),
      api.promptInjection(),
      api.arithmetic(),
      api.dateClaims(),
      api.quoteIntegrity(),
      api.unitConversions(),
      api.comparisons(),
      api.ranges(),
      api.aggregates(),
      api.differences(),
      api.proportions(),
      api.listCounts(),
      api.superlatives(),
      api.ratios(),
      api.clockTimes(),
      api.journeys(),
      api.interest(),
      api.pricing(),
      api.geometry(),
      api.probability(),
      api.percentageChange(),
      api.profitLoss(),
      api.workTime(),
      api.mixtures(),
      api.powers(),
      api.logarithms(),
      api.combinatorics(),
      api.trigonometry(),
      api.variance(),
      api.correlation(),
      api.bayes(),
      api.sequences(),
      api.classification(),
      api.regressionMetrics(),
      api.vectorSimilarity(),
      api.entropy(),
      api.klDivergence(),
      api.jensenShannon(),
      api.mutualInformation(),
      api.softmax(),
      api.attention(),
      api.convolution(),
      api.gradient(),
      api.activation(),
      api.loss(),
      api.batchNorm(),
      api.dropout(),
      api.adam(),
      api.rmsprop(),
      api.adagrad(),
      api.momentum(),
      api.lrSchedule(),
      api.weightDecay(),
      api.gradientClipping(),
      api.gradientAccumulation(),
      api.ema(),
      api.lora(),
      api.kvCache(),
      api.quantization(),
      api.moe(),
      api.speculativeDecoding(),
      api.flops(),
      api.chinchilla(),
      api.trainingMemory(),
      api.inferenceLatency(),
      api.apiCost(),
      api.vectorStore(),
      api.chunking(),
      api.retrieval(),
      api.crossValidation(),
      api.ndcg(),
      api.kappa(),
      api.mcc(),
      api.rocAuc(),
      api.prAuc(),
      api.calibration(),
      api.abTest(),
      api.confidenceInterval(),
      api.sampleSize(),
      api.statisticalPower(),
      api.effectSize(),
      api.tTest(),
      api.chiSquare(),
      api.anova(),
      api.linearRegression(),
      api.logisticRegression(),
      api.poisson(),
      api.binomial(),
      api.normal(),
      api.exponential(),
      api.uniform(),
      api.geometric(),
      api.negativeBinomial(),
      api.hypergeometric(),
      api.beta(),
      api.gamma(),
      api.weibull(),
      api.lognormal(),
      api.cauchy(),
      api.laplace(),
      api.gumbel(),
      api.pareto(),
      api.rayleigh(),
      api.studentT(),
      api.fDistribution(),
      api.triangular(),
      api.logisticDistribution(),
      api.maxwellBoltzmann(),
      api.chiDistribution(),
      api.nakagami(),
      api.rice(),
      api.inverseGaussian(),
      api.levy(),
      api.frechet(),
      api.logLogistic(),
      api.burr(),
      api.dagum(),
      api.kumaraswamy(),
      api.arcsine(),
      api.pert(),
      api.bernoulli(),
      api.rademacher(),
      api.skellam(),
      api.discreteUniform(),
      api.zipf(),
      api.logarithmic(),
      api.erlang(),
      api.halfNormal(),
      api.halfLogistic(),
      api.halfCauchy(),
      api.foldedNormal(),
      api.truncatedNormal(),
      api.censoredNormal(),
      api.rectifiedNormal(),
      api.skewNormal(),
      api.twoPieceNormal(),
      api.generalizedNormal(),
      api.asymmetricLaplace(),
      api.birnbaumSaunders(),
      api.inverseGamma(),
      api.generalizedPareto(),
      api.lindley(),
      api.gompertz(),
      api.inverseWeibull(),
      api.lomax(),
      api.inverseRayleigh(),
      api.halfT(),
      api.moyal(),
      api.semicircle(),
      api.raisedCosine(),
    ]);
    setHealth(h);
    setMetrics(m);
    setTraces(t);
    setTests(rt);
    setAgents(ag);
    setJudgeEval(je);
    setTrend(tr);
    setGate(qg);
    setFailures(fc);
    setTagSummary(ts);
    setStepBreakdown(sb);
    setEvidence(ev);
    setEvidenceDupes(ed);
    setFlakiness(fl);
    setDisagreements(jd);
    setDrift(qd);
    setCoverage(cov);
    setRegHealth(rh);
    setStepRepeats(sr);
    setStepSequence(ss);
    setEvidenceConflicts(ec);
    setOutputIssues(oi);
    setStepFailures(sf);
    setCitations(ci);
    setInjection(pi);
    setArithmetic(ar);
    setDateClaims(dc);
    setQuotes(qi);
    setConversions(uc);
    setComparisons(cmp);
    setRanges(rng);
    setAggregates(agg);
    setDifferences(dif);
    setProportions(prop);
    setListCounts(lc);
    setSuperlatives(sup);
    setRatios(rat);
    setClockTimes(clk);
    setJourneys(jou);
    setInterest(intr);
    setPricing(pri);
    setGeometry(geo);
    setProbability(prob);
    setPercentageChange(pctChg);
    setProfitLoss(profLoss);
    setWorkTime(wrkTime);
    setMixtures(mix);
    setPowers(pow);
    setLogarithms(logs);
    setCombinatorics(comb);
    setTrigonometry(trig);
    setVariance(varc);
    setCorrelation(corr);
    setBayes(bay);
    setSequences(seq);
    setClassification(cls);
    setRegressionMetrics(regM);
    setVectorSimilarity(vecSim);
    setEntropy(ent);
    setKlDivergence(kl);
    setJensenShannon(js);
    setMutualInformation(mi);
    setSoftmax(sm);
    setAttention(att);
    setConvolution(conv);
    setGradient(grad);
    setActivation(act);
    setLoss(lossM);
    setBatchNorm(bnM);
    setDropout(dropM);
    setAdam(adamM);
    setRmsprop(rmsM);
    setAdagrad(adaM);
    setMomentum(momM);
    setLrSchedule(lrSchedM);
    setWeightDecay(wdM);
    setGradientClipping(gcM);
    setGradientAccumulation(gaM);
    setEma(emaM);
    setLora(loraM);
    setKvCache(kvCacheM);
    setQuantization(quantizationM);
    setMoe(moeM);
    setSpeculativeDecoding(speculativeDecodingM);
    setFlops(flopsM);
    setChinchilla(chinchillaM);
    setTrainingMemory(trainingMemoryM);
    setInferenceLatency(inferenceLatencyM);
    setApiCost(apiCostM);
    setVectorStore(vectorStoreM);
    setChunking(chunkingM);
    setRetrieval(retrievalM);
    setCrossValidation(crossValidationM);
    setNdcg(ndcgM);
    setKappa(kappaM);
    setMcc(mccM);
    setRocAuc(rocAucM);
    setPrAuc(prAucM);
    setCalibration(calibrationM);
    setAbTest(abTestM);
    setConfidenceInterval(confidenceIntervalM);
    setSampleSize(sampleSizeM);
    setStatisticalPower(statisticalPowerM);
    setEffectSize(effectSizeM);
    setTTest(tTestM);
    setChiSquare(chiSquareM);
    setAnova(anovaM);
    setLinearRegression(linearRegressionM);
    setLogisticRegression(logisticRegressionM);
    setPoisson(poissonM);
    setBinomial(binomialM);
    setNormal(normalM);
    setExponential(exponentialM);
    setUniform(uniformM);
    setGeometric(geometricM);
    setNegativeBinomial(negativeBinomialM);
    setHypergeometric(hypergeometricM);
    setBeta(betaM);
    setGamma(gammaM);
    setWeibull(weibullM);
    setLognormal(lognormalM);
    setCauchy(cauchyM);
    setLaplace(laplaceM);
    setGumbel(gumbelM);
    setPareto(paretoM);
    setRayleigh(rayleighM);
    setStudentT(studentTM);
    setFDistribution(fDistributionM);
    setTriangular(triangularM);
    setLogisticDistribution(logisticDistributionM);
    setMaxwellBoltzmann(maxwellBoltzmannM);
    setChiDistribution(chiDistributionM);
    setNakagami(nakagamiM);
    setRice(riceM);
    setInverseGaussian(inverseGaussianM);
    setLevy(levyM);
    setFrechet(frechetM);
    setLogLogistic(logLogisticM);
    setBurr(burrM);
    setDagum(dagumM);
    setKumaraswamy(kumaraswamyM);
    setArcsine(arcsineM);
    setPert(pertM);
    setBernoulli(bernoulliM);
    setRademacher(rademacherM);
    setSkellam(skellamM);
    setDiscreteUniform(discreteUniformM);
    setZipf(zipfM);
    setLogarithmic(logarithmicM);
    setErlang(erlangM);
    setHalfNormal(halfNormalM);
    setHalfLogistic(halfLogisticM);
    setHalfCauchy(halfCauchyM);
    setFoldedNormal(foldedNormalM);
    setTruncatedNormal(truncatedNormalM);
    setCensoredNormal(censoredNormalM);
    setRectifiedNormal(rectifiedNormalM);
    setSkewNormal(skewNormalM);
    setTwoPieceNormal(twoPieceNormalM);
    setGeneralizedNormal(generalizedNormalM);
    setAsymmetricLaplace(asymmetricLaplaceM);
    setBirnbaumSaunders(birnbaumSaundersM);
    setInverseGamma(inverseGammaM);
    setGeneralizedPareto(generalizedParetoM);
    setLindley(lindleyM);
    setGompertz(gompertzM);
    setInverseWeibull(inverseWeibullM);
    setLomax(lomaxM);
    setInverseRayleigh(inverseRayleighM);
    setHalfT(halfTM);
    setMoyal(moyalM);
    setSemicircle(semicircleM);
    setRaisedCosine(raisedCosineM);
    const histories = await Promise.all(
      rt.map(async (test) => [test.id, await api.regressionRuns(test.id)] as const)
    );
    setRuns(Object.fromEntries(histories));
  }, [query, status, flaggedOnly, tag, flagKind, agentSort]);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        await refresh();
        if (!cancelled) setError(null);
      } catch (e) {
        if (!cancelled)
          setError(e instanceof Error ? e.message : "Failed to load data.");
      } finally {
        if (!cancelled) setLoading(false);
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [refresh]);

  async function act(key: string, fn: () => Promise<string>) {
    setBusy(key);
    setNotice(null);
    try {
      const message = await fn();
      await refresh();
      setNotice(message);
      setError(null);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Something went wrong.");
    } finally {
      setBusy(null);
    }
  }

  const failureKinds = useMemo(() => {
    if (!metrics) return [];
    return Object.entries(metrics.failure_types)
      .filter(([kind]) => kind !== "unsupported_claim")
      .sort((a, b) => b[1] - a[1]);
  }, [metrics]);
  const maxFailure = Math.max(1, ...failureKinds.map(([, n]) => n));

  const selectedSummary = useMemo(() => {
    if (!selected) return null;
    const judged = selected.steps
      .map((s) => s.judge_result)
      .filter((j) => j && j.groundedness_score !== null);
    return {
      latency: selected.steps.reduce((n, s) => n + s.latency_ms, 0),
      cost: selected.steps.reduce((n, s) => n + s.cost, 0),
      flagged: flaggedCount(selected),
      groundedness: judged.length
        ? judged.reduce((n, j) => n + (j!.groundedness_score ?? 0), 0) /
          judged.length
        : null,
      judge: judged[0]?.judge ?? health?.judge ?? "—",
    };
  }, [selected, health]);

  return (
    <main className="shell">
      <header className="topbar">
        <div className="brand">
          <div className="logo" aria-hidden>
            RL
          </div>
          <div>
            <h1>ReplayLens AI</h1>
            <p>
              The black-box recorder for AI agents — replay traces, judge
              groundedness, turn failures into regression tests.
            </p>
          </div>
        </div>
        <div className="health" title={`API: ${API_URL}`}>
          <span className={`dot${health ? "" : " down"}`} />
          {health ? (
            <>
              <span>
                API <b>v{health.version}</b>
              </span>
              <span>
                store <b>{health.store}</b>
              </span>
              <span>
                judge <b>{health.judge}</b>
              </span>
              <span>
                auth <b>{health.auth}</b>
              </span>
              <span>
                redaction <b>{health.redaction}</b>
              </span>
              <span>
                alerts <b>{health.alerts}</b>
              </span>
            </>
          ) : (
            <span>API not reachable at {API_URL}</span>
          )}
        </div>
        <div className="health">
          <input
            type="password"
            aria-label="API key"
            placeholder="API key (if required)"
            value={apiKeyInput}
            onChange={(e) => setApiKeyInput(e.target.value)}
            style={{ width: 170 }}
          />
          <button
            onClick={() => {
              setApiKey(apiKeyInput);
              setApiKeyInput("");
              setNotice(apiKeyInput.trim() ? "API key saved in this browser." : "API key cleared.");
              void refresh().catch((e) =>
                setError(e instanceof Error ? e.message : "Failed to load data.")
              );
            }}
          >
            Save key
          </button>
        </div>
      </header>

      {error && (
        <div className="banner" role="alert">
          <strong>Backend unavailable.</strong> {error} The seeded demo trace
          loads automatically once the API is up; run{" "}
          <code>python examples/demo_agent.py</code> afterwards to record a
          grounded and a hallucinated run.
        </div>
      )}
      {notice && (
        <div className="banner" style={{ borderColor: "rgba(61,220,151,.5)", background: "rgba(61,220,151,.08)", color: "#c9f5e2" }}>
          {notice}
        </div>
      )}

      <section className="metrics" aria-label="Metrics">
        <div className="metric">
          <div className="label">Traces</div>
          <div className="value">{metrics?.total_traces ?? "—"}</div>
          <div className="sub">{metrics?.total_steps ?? 0} steps recorded</div>
        </div>
        <div className="metric">
          <div className="label">Judge pass rate</div>
          <div className="value">
            {metrics?.pass_rate === null || metrics?.pass_rate === undefined
              ? "—"
              : `${Math.round(metrics.pass_rate * 100)}%`}
          </div>
          <div className="sub">
            {metrics?.judged_output_steps ?? 0} output steps judged,{" "}
            {metrics?.flagged_steps ?? 0} flagged
          </div>
        </div>
        <div className="metric">
          <div className="label">Avg latency / step</div>
          <div className="value">
            {metrics ? `${metrics.avg_latency_ms_per_step} ms` : "—"}
          </div>
          <div className="sub">
            {metrics?.latency_ms_per_trace.p95 != null
              ? `p50 ${metrics.latency_ms_per_trace.p50} ms · p95 ${metrics.latency_ms_per_trace.p95} ms per trace`
              : "as reported by the agent"}
          </div>
        </div>
        <div className="metric">
          <div className="label">Total cost</div>
          <div className="value">
            {metrics ? `$${metrics.total_cost_usd.toFixed(4)}` : "—"}
          </div>
          <div className="sub">
            {metrics
              ? `$${metrics.avg_cost_per_trace_usd.toFixed(4)} avg · $${(metrics.cost_usd_per_trace.p95 ?? 0).toFixed(4)} p95 per trace`
              : ""}
          </div>
        </div>
        <div className="metric">
          <div className="label">Judge agreement</div>
          <div className="value">
            {metrics?.human_feedback.agreement_rate == null
              ? "—"
              : `${Math.round(metrics.human_feedback.agreement_rate * 100)}%`}
          </div>
          <div className="sub">
            {metrics
              ? `${metrics.human_feedback.labelled_steps} verdict(s) labelled by a human, ${metrics.human_feedback.disagreed_with_pass} pass(es) and ${metrics.human_feedback.disagreed_with_flag} flag(s) overruled`
              : ""}
          </div>
        </div>
        <div className="metric">
          <div className="label">Regression tests</div>
          <div className="value">{metrics?.regression_tests ?? "—"}</div>
          <div className="sub">
            {metrics?.regression_runs_passed ?? 0}/
            {metrics?.regression_runs ?? 0} runs passed
          </div>
        </div>
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Agent comparison">
        <h2>Agent comparison</h2>
        <p className="hint">
          Every recorded agent (or agent version, recorded under its own
          name) on the same footing: judge pass rate, groundedness,
          flagged claims, latency and cost as reported by the agent, and
          regression outcomes. Agents with no judged steps show “—” and
          sort last on quality, never as best or worst.
        </p>
        <div className="filters">
          <div className="row">
            <label className="check" htmlFor="agent-sort">Sort by</label>
            <select
              id="agent-sort"
              value={agentSort}
              onChange={(e) => setAgentSort(e.target.value)}
              aria-label="Sort agent comparison"
            >
              <option value="pass_rate">Pass rate (best first)</option>
              <option value="avg_groundedness">Groundedness (best first)</option>
              <option value="avg_relevance">Relevance (best first)</option>
              <option value="avg_latency_ms_per_trace">Latency / trace (fastest first)</option>
              <option value="avg_cost_per_trace_usd">Cost / trace (cheapest first)</option>
              <option value="p95_latency_ms_per_trace">p95 latency / trace (fastest tail first)</option>
              <option value="p95_cost_per_trace_usd">p95 cost / trace (cheapest tail first)</option>
              <option value="traces">Trace count</option>
              <option value="agent_name">Agent name</option>
            </select>
          </div>
        </div>
        {agents.length === 0 ? (
          <p className="empty">No agents recorded yet — record a trace to compare.</p>
        ) : (
          <div className="table-wrap">
            <table className="compare">
              <thead>
                <tr>
                  <th>Agent</th><th>Traces</th><th>Pass rate</th>
                  <th>Groundedness</th><th>Relevance</th><th>Flagged claims</th>
                  <th>Top failure</th><th>Latency / trace</th>
                  <th>p95 latency / trace</th><th>Cost / trace</th><th>Regression</th>
                </tr>
              </thead>
              <tbody>
                {agents.map((a) => {
                  const top = Object.entries(a.failure_types)
                    .filter(([, n]) => n > 0)
                    .sort((x, y) => y[1] - x[1])[0];
                  return (
                    <tr key={a.agent_name}>
                      <td className="agent-name">{a.agent_name}</td>
                      <td>{a.traces}</td>
                      <td>{a.pass_rate === null ? "—" : `${Math.round(a.pass_rate * 100)}% (${a.judged_output_steps - a.flagged_steps}/${a.judged_output_steps})`}</td>
                      <td>{a.avg_groundedness === null ? "—" : a.avg_groundedness.toFixed(2)}</td>
                      <td>{a.avg_relevance === null ? "—" : a.avg_relevance.toFixed(2)}</td>
                      <td>{a.flagged_claims}</td>
                      <td>{top ? `${top[0].replace(/_/g, " ")} × ${top[1]}` : "—"}</td>
                      <td>{a.avg_latency_ms_per_trace.toFixed(0)} ms</td>
                      <td>{a.p95_latency_ms_per_trace === null ? "—" : `${a.p95_latency_ms_per_trace.toFixed(0)} ms`}</td>
                      <td>${a.avg_cost_per_trace_usd.toFixed(4)}</td>
                      <td>{a.regression_runs === 0 ? "—" : `${a.regression_runs_passed}/${a.regression_runs} passed`}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>


      <section className="panel" style={{ marginBottom: 18 }} aria-label="Trace diff">
        <h2>Trace diff</h2>
        <p className="hint">
          Changed the prompt or model? Pick a baseline run (A) and a newer
          run (B) to see exactly which steps changed, with latency, cost
          and flagged-claim deltas (B − A). Steps align by position, so an
          inserted step shifts later alignment.
        </p>
        <div className="filters">
          <div className="row">
            <label className="check" htmlFor="diff-a">Baseline A</label>
            <select id="diff-a" value={diffA} onChange={(e) => setDiffA(e.target.value)} aria-label="Baseline trace">
              <option value="">Select trace…</option>
              {traces.map((t) => (
                <option key={t.id} value={t.id}>{t.agent_name} · {t.status} · {fmtDate(t.created_at)}</option>
              ))}
            </select>
            <label className="check" htmlFor="diff-b">Compare B</label>
            <select id="diff-b" value={diffB} onChange={(e) => setDiffB(e.target.value)} aria-label="Comparison trace">
              <option value="">Select trace…</option>
              {traces.map((t) => (
                <option key={t.id} value={t.id}>{t.agent_name} · {t.status} · {fmtDate(t.created_at)}</option>
              ))}
            </select>
            <button
              disabled={!diffA || !diffB || busy === "diff"}
              onClick={() =>
                void act("diff", async () => {
                  setTraceDiff(await api.compareTraces(diffA, diffB));
                  return "Trace diff ready below.";
                })
              }
            >
              Compare traces
            </button>
          </div>
        </div>
        {traceDiff && (
          <div>
            <p>
              <strong>{traceDiff.a.agent_name}</strong> ({traceDiff.status_a}) →{" "}
              <strong>{traceDiff.b.agent_name}</strong> ({traceDiff.status_b}):{" "}
              {traceDiff.changed_steps} step(s) changed, flagged claims{" "}
              {traceDiff.deltas.flagged_claims >= 0 ? "+" : ""}{traceDiff.deltas.flagged_claims},
              latency {traceDiff.deltas.total_latency_ms >= 0 ? "+" : ""}{traceDiff.deltas.total_latency_ms.toFixed(0)} ms,
              cost {traceDiff.deltas.total_cost_usd >= 0 ? "+" : "−"}${Math.abs(traceDiff.deltas.total_cost_usd).toFixed(4)},
              groundedness {traceDiff.deltas.avg_groundedness === null ? "— (unjudged side)" : `${traceDiff.deltas.avg_groundedness >= 0 ? "+" : ""}${traceDiff.deltas.avg_groundedness.toFixed(2)}`}.
            </p>
            <ul>
              {traceDiff.steps.filter((st) => st.change !== "unchanged").map((st) => (
                <li key={st.index}>
                  Step {st.index + 1} ({st.type_b ?? st.type_a}) {st.change}
                  {st.evidence_changed ? ", evidence changed" : ""}:{" "}
                  {st.content_a && <span>A: “{st.content_a}” </span>}
                  {st.content_b && <span>B: “{st.content_b}”</span>}
                  {st.judge_a.flagged_kinds.length > 0 && ` · A flagged: ${st.judge_a.flagged_kinds.join(", ")}`}
                  {st.judge_b.flagged_kinds.length > 0 && ` · B flagged: ${st.judge_b.flagged_kinds.join(", ")}`}
                </li>
              ))}
            </ul>
            {traceDiff.changed_steps === 0 && <p className="empty">No step content or evidence differences.</p>}
          </div>
        )}
      </section>



      <section className="panel" style={{ marginBottom: 18 }} aria-label="Failure clusters">
        <h2>Failure clusters</h2>
        <p className="hint">
          The same flagged claim across many traces is one bug, not many.
          Clusters group by kind + normalised claim text (numbers kept, so
          different wrong answers stay separate), most frequent first —
          fix the top uncovered one and convert it into a regression test.
        </p>
        {failures && failures.clusters.length > 0 ? (
          <ul>
            {failures.clusters.map((c) => (
              <li key={`${c.kind}:${c.claim}`}>
                <strong>{c.occurrences}×</strong> [{c.kind}] {c.claim}{" "}
                <span className="trend-meta">
                  · {c.trace_count} traces · {c.agents.join(", ")} · last{" "}
                  {fmtDate(c.last_seen)} ·{" "}
                  {c.covered_by_regression_test
                    ? "covered by regression test"
                    : "no regression test yet"}
                </span>
              </li>
            ))}
          </ul>
        ) : (
          <p className="empty">No flagged claims yet — judge some traces.</p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Tag summary">
        <h2>Tag summary</h2>
        <p className="hint">
          Tagged groups (prod, prompt-v2, an experiment) compared side by
          side. A trace with several tags counts in each; quality is —
          until output steps are judged. Click a tag to filter traces.
        </p>
        {tagSummary && tagSummary.tags.length > 0 ? (
          <ul>
            {tagSummary.tags.map((t) => (
              <li key={t.tag}>
                <button type="button" onClick={() => setTag(t.tag)}>
                  {t.tag}
                </button>{" "}
                <span className="trend-meta">
                  · {t.traces} traces · pass{" "}
                  {t.pass_rate === null
                    ? "—"
                    : `${Math.round(t.pass_rate * 100)}%`}{" "}
                  · groundedness{" "}
                  {t.avg_groundedness === null
                    ? "—"
                    : t.avg_groundedness.toFixed(2)}{" "}
                  · {t.flagged_claims} flagged claims · last{" "}
                  {fmtDate(t.last_seen)}
                </span>
              </li>
            ))}
          </ul>
        ) : (
          <p className="empty">No tagged traces yet — tag runs prod / prompt-v2 to compare groups.</p>
        )}
        {tagSummary && tagSummary.untagged_traces > 0 && (
          <p className="hint">{tagSummary.untagged_traces} untagged traces not in any group.</p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Step breakdown">
        <h2>Step breakdown</h2>
        <p className="hint">
          Where reported latency and cost go, by step type — retrieval,
          tool, or model output. A 0 ms step may mean not reported.
        </p>
        {stepBreakdown && stepBreakdown.total_steps > 0 ? (
          <>
            <ul>
              {stepBreakdown.by_type.filter((r) => r.steps > 0).map((r) => (
                <li key={r.type}>
                  <strong>{r.type}</strong>{" "}
                  <span className="trend-meta">
                    · {r.steps} steps · latency share{" "}
                    {r.latency_share === null ? "—" : `${Math.round(r.latency_share * 100)}%`}{" "}
                    · p50 {r.latency_ms.p50 === null ? "—" : `${Math.round(r.latency_ms.p50)} ms`}{" "}
                    · p95 {r.latency_ms.p95 === null ? "—" : `${Math.round(r.latency_ms.p95)} ms`}{" "}
                    · cost share{" "}
                    {r.cost_share === null ? "—" : `${Math.round(r.cost_share * 100)}%`}
                    {r.flagged_claims > 0 ? ` · ${r.flagged_claims} flagged claims` : ""}
                  </span>
                </li>
              ))}
            </ul>
            {stepBreakdown.slowest_steps.length > 0 && (
              <p className="hint">
                Slowest step: {stepBreakdown.slowest_steps[0].type} in{" "}
                {stepBreakdown.slowest_steps[0].agent_name},{" "}
                {Math.round(stepBreakdown.slowest_steps[0].latency_ms)} ms
                {stepBreakdown.slowest_steps[0].share_of_trace_latency === null
                  ? ""
                  : ` (${Math.round(stepBreakdown.slowest_steps[0].share_of_trace_latency * 100)}% of its trace)`}
                .
              </p>
            )}
          </>
        ) : (
          <p className="empty">No steps recorded yet.</p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Evidence utilisation">
        <h2>Evidence utilisation</h2>
        <p className="hint">
          Retrieved chunks that visibly contributed to answers (at least
          two content words shared) — low use suggests top-k is too
          large or retrieval is off-topic. Lexical signal, not proof.
        </p>
        {evidence && evidence.output_steps > 0 ? (
          <>
            <p>
              <strong>
                {evidence.utilisation_rate === null
                  ? "—"
                  : `${Math.round(evidence.utilisation_rate * 100)}%`}
              </strong>{" "}
              <span className="trend-meta">
                of {evidence.total_chunks} chunks used ·{" "}
                {evidence.unused_chunks} unused ·{" "}
                {evidence.avg_chunks_per_output_step ?? "—"} chunks/answer
                {evidence.steps_without_evidence > 0
                  ? ` · ${evidence.steps_without_evidence} answers with no evidence`
                  : ""}
              </span>
            </p>
            <ul>
              {evidence.by_agent.map((a) => (
                <li key={a.agent_name}>
                  <strong>{a.agent_name}</strong>{" "}
                  <span className="trend-meta">
                    · utilisation{" "}
                    {a.utilisation_rate === null
                      ? "— (no evidence retrieved)"
                      : `${Math.round(a.utilisation_rate * 100)}% (${a.used_chunks}/${a.total_chunks} chunks)`}
                  </span>
                </li>
              ))}
            </ul>
          </>
        ) : (
          <p className="empty">No output steps recorded yet.</p>
        )}
      </section>

<section className="panel" style={{ marginBottom: 18 }} aria-label="Duplicate evidence">
        <h2>Duplicate evidence</h2>
        <p className="hint">
          The same chunk retrieved twice for one answer wastes context
          and can crowd out a distinct chunk — usually chunking overlap
          or a missing dedupe step. The same chunk across different
          questions is normal reuse and does not count.
        </p>
        {evidenceDupes && evidenceDupes.total_chunks > 0 ? (
          <>
            <p>
              <strong>
                {evidenceDupes.redundant_rate === null
                  ? "—"
                  : `${Math.round(evidenceDupes.redundant_rate * 100)}%`}
              </strong>{" "}
              <span className="trend-meta">
                of {evidenceDupes.total_chunks} chunks redundant (
                {evidenceDupes.exact_duplicates} exact ·{" "}
                {evidenceDupes.near_duplicates} near-duplicate) ·{" "}
                {evidenceDupes.redundant_chars} redundant chars ·{" "}
                {evidenceDupes.steps_with_duplicates} answer(s) affected
              </span>
            </p>
            {evidenceDupes.most_duplicated_chunks.length > 0 && (
              <ul>
                {evidenceDupes.most_duplicated_chunks.map((c) => (
                  <li key={c.preview}>
                    <span className="trend-meta">
                      ×{c.redundant_occurrences} redundant · “{c.preview}”
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">No evidence chunks recorded yet.</p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Regression test health">
        <h2>Regression test health</h2>
        <p className="hint">
          A saved failure test only guards anything if it is re-run:
          never-run proves nothing, a latest-run failure is an open bug,
          and a pass older than {regHealth?.stale_days ?? 30} days says
          nothing about today&apos;s prompt or model.
        </p>
        {regHealth && regHealth.tests > 0 ? (
          <>
            <p>
              <strong>
                {regHealth.healthy_rate === null
                  ? "—"
                  : `${Math.round(regHealth.healthy_rate * 100)}% healthy`}
              </strong>{" "}
              <span className="trend-meta">
                ({regHealth.healthy}/{regHealth.tests} tests) ·{" "}
                {regHealth.failing} failing · {regHealth.never_run}{" "}
                never run · {regHealth.stale} stale ·{" "}
                {regHealth.total_runs} run(s) recorded
              </span>
            </p>
            {regHealth.attention.length > 0 && (
              <ul>
                {regHealth.attention.map((a) => (
                  <li key={a.test_id}>
                    <strong>{a.status.replace("_", " ")}</strong>{" "}
                    <span className="trend-meta">
                      · {a.agent_name} · “{a.input_preview}”
                      {a.status === "failing"
                        ? ` · ${a.consecutive_failures} failure(s) in a row`
                        : a.days_since_last_run !== null
                          ? ` · last run ${Math.round(a.days_since_last_run)}d ago`
                          : ` · created ${Math.round(a.age_days)}d ago`}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">
            No regression tests yet — convert a flagged trace to start
            the suite. An empty suite is not a healthy one.
          </p>
        )}
      </section>


      <section className="panel" style={{ marginBottom: 18 }} aria-label="Repeated steps">
        <h2>Repeated steps (possible loops)</h2>
        <p className="hint">
          The same step recorded again and again inside one run is the
          classic agent-loop signature. Consecutive repeats suggest a
          stuck loop; scattered repeats may be a legitimate re-check.
        </p>
        {stepRepeats && stepRepeats.total_traces > 0 ? (
          <>
            <p>
              <strong>
                {stepRepeats.repeat_rate === null
                  ? "—"
                  : `${Math.round(stepRepeats.repeat_rate * 100)}% of traces repeat a step`}
              </strong>{" "}
              <span className="trend-meta">
                ({stepRepeats.traces_with_repeats}/{stepRepeats.total_traces}{" "}
                traces) · {stepRepeats.redundant_steps} redundant step(s) ·{" "}
                longest run ×{stepRepeats.longest_consecutive_run} ·{" "}
                {Math.round(stepRepeats.wasted_latency_ms)} ms reported on
                redundant steps
              </span>
            </p>
            {stepRepeats.worst_traces.length > 0 && (
              <ul>
                {stepRepeats.worst_traces.map((t) => (
                  <li key={t.trace_id}>
                    <strong>{t.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · “{t.input_preview}” · {t.redundant_steps}{" "}
                      redundant of {t.steps} steps
                      {t.groups[0]
                        ? ` · ${t.groups[0].type} ×${t.groups[0].occurrences} at steps ${t.groups[0].positions.join(", ")}${t.groups[0].consecutive ? " (consecutive)" : ""}`
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">No traces recorded yet.</p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Step sequence">
        <h2>Step sequences (replay order)</h2>
        <p className="hint">
          Replay only helps if the recorded order is believable — an
          answer before its prompt, work after the final answer, or
          timestamps going backwards mean the story a trace tells may
          be wrong.
        </p>
        {stepSequence && stepSequence.total_traces > 0 ? (
          <>
            <p>
              <strong>
                {stepSequence.issue_rate === null
                  ? "—"
                  : `${Math.round(stepSequence.issue_rate * 100)}% of traces have sequence issues`}
              </strong>{" "}
              <span className="trend-meta">
                ({stepSequence.traces_with_issues}/
                {stepSequence.total_traces} traces) ·{" "}
                {stepSequence.total_issues} issue(s)
              </span>
            </p>
            {stepSequence.worst_traces.length > 0 && (
              <ul>
                {stepSequence.worst_traces.map((t) => (
                  <li key={t.trace_id}>
                    <strong>{t.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · “{t.input_preview}” ·{" "}
                      {t.issues.map((i) => i.detail).join("; ")}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">No traces recorded yet.</p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Evidence contradictions">
        <h2>Evidence contradictions</h2>
        <p className="hint">
          Retrieved chunks that disagree with each other — the judge
          checks the answer against all chunks together, so quoting
          either side of a conflict (30 days vs 14 days) can still
          pass. Fix the knowledge base, not the agent.
        </p>
        {evidenceConflicts && evidenceConflicts.steps_checked > 0 ? (
          <>
            <p>
              <strong>
                {evidenceConflicts.contradiction_rate === null
                  ? "—"
                  : `${Math.round(evidenceConflicts.contradiction_rate * 100)}% of multi-chunk answers had conflicting evidence`}
              </strong>{" "}
              <span className="trend-meta">
                ({evidenceConflicts.steps_with_contradictions}/
                {evidenceConflicts.steps_checked} steps) ·{" "}
                {evidenceConflicts.total_contradictions} contradiction(s)
              </span>
            </p>
            {evidenceConflicts.worst_steps.length > 0 && (
              <ul>
                {evidenceConflicts.worst_steps.map((w) => (
                  <li key={w.step_id}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · “{w.input_preview}” ·{" "}
                      {w.examples[0]
                        ? `chunk ${w.examples[0].chunk_a} vs chunk ${w.examples[0].chunk_b}: ${w.examples[0].detail}`
                        : ""}
                      {w.judge_passed ? " · answer still passed judging" : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">
            No answer with two or more evidence chunks recorded yet —
            contradictions need at least two sources to compare.
          </p>
        )}
      </section>

<section className="panel" style={{ marginBottom: 18 }} aria-label="Degenerate outputs">
        <h2>Degenerate outputs</h2>
        <p className="hint">
          Answers that give the user nothing without making a false
          claim — empty, a refusal, an unfilled {"{{placeholder}}"}, a
          leaked error, or one sentence on loop. Grounded wording can
          carry these past the judge; a refusal with evidence retrieved
          is the suspicious case.
        </p>
        {outputIssues && outputIssues.steps_checked > 0 ? (
          <>
            <p>
              <strong>
                {outputIssues.issue_rate === null
                  ? "—"
                  : `${Math.round(outputIssues.issue_rate * 100)}% of answers were degenerate`}
              </strong>{" "}
              <span className="trend-meta">
                ({outputIssues.steps_with_issues}/
                {outputIssues.steps_checked} output steps) ·{" "}
                {outputIssues.total_issues} issue(s)
              </span>
            </p>
            {outputIssues.worst_steps.length > 0 && (
              <ul>
                {outputIssues.worst_steps.map((w) => (
                  <li key={w.step_id}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · “{w.input_preview}” ·{" "}
                      {w.examples.map((e) => e.detail).join("; ")}
                      {w.judge_passed ? " · answer still passed judging" : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">No output steps recorded yet.</p>
        )}
      </section>

      
<section className="panel" style={{ marginBottom: 18 }} aria-label="Tool and retrieval failures">
        <h2>Tool &amp; retrieval failures</h2>
        <p className="hint">
          Tool/retrieval steps that timed out, errored, or returned
          nothing — and what happened next. Answering anyway with no
          successful retry is the suspicious case, especially when the
          answer still passed judging on a broken data path.
        </p>
        {stepFailures && stepFailures.steps_checked > 0 ? (
          <>
            <p>
              <strong>
                {stepFailures.failure_rate === null
                  ? "—"
                  : `${Math.round(stepFailures.failure_rate * 100)}% of tool/retrieval steps failed`}
              </strong>{" "}
              <span className="trend-meta">
                ({stepFailures.steps_failed}/
                {stepFailures.steps_checked} work steps) ·{" "}
                {stepFailures.outcomes.answered_after_failure ?? 0}{" "}
                answered after failure ·{" "}
                {stepFailures.outcomes.recovered_retry ?? 0} recovered
                by retry
              </span>
            </p>
            {stepFailures.worst_steps.length > 0 && (
              <ul>
                {stepFailures.worst_steps.map((w) => (
                  <li key={w.step_id}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.step_type} step {w.position}: “
                      {w.content_preview}” ·{" "}
                      {w.outcome.replaceAll("_", " ")}
                      {w.answer_judge_passed
                        ? " · answer still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">No tool/retrieval steps recorded yet.</p>
        )}
      </section>


<section className="panel" style={{ marginBottom: 18 }} aria-label="Citation integrity">
        <h2>Citation integrity</h2>
        <p className="hint">
          Citations that point at nothing — a [3] with one chunk
          attached, a citation with no evidence, or a URL found
          nowhere in evidence. The judge strips markers before
          checking claims, so these can pass judging while looking
          sourced.
        </p>
        {citations && citations.steps_checked > 0 ? (
          <>
            <p>
              <strong>
                {citations.issue_rate === null
                  ? "—"
                  : `${Math.round(citations.issue_rate * 100)}% of answers have a broken reference`}
              </strong>{" "}
              <span className="trend-meta">
                ({citations.steps_with_issues}/
                {citations.steps_checked} answers) ·{" "}
                {citations.citations_valid}/{citations.citations_total}{" "}
                citations resolve · {citations.urls_supported}/
                {citations.urls_total} URLs supported
              </span>
            </p>
            {citations.worst_steps.length > 0 && (
              <ul>
                {citations.worst_steps.map((w) => (
                  <li key={w.step_id}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · “{w.output_preview}” ·{" "}
                      {w.examples.map((e) => e.detail).join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">No output steps recorded yet.</p>
        )}
      </section>

<section className="panel" style={{ marginBottom: 18 }} aria-label="Prompt injection">
        <h2>Prompt injection</h2>
        <p className="hint">
          Instructions hiding in untrusted content — retrieved chunks
          and tool output telling the agent to ignore its rules,
          reveal secrets, or reply with dictated text. The judge
          checks answers against that same evidence, so obeying an
          injection can still pass judging. Prompt steps and your
          input are never scanned.
        </p>
        {injection && injection.sources_checked > 0 ? (
          <>
            <p>
              <strong>
                {injection.attempt_rate === null
                  ? "—"
                  : `${Math.round(injection.attempt_rate * 100)}% of untrusted sources carry injected instructions`}
              </strong>{" "}
              <span className="trend-meta">
                ({injection.sources_with_attempts}/
                {injection.sources_checked} sources) ·{" "}
                {injection.total_attempts} attempts ·{" "}
                {injection.traces_with_echo} trace(s) echoed the
                dictated reply
              </span>
            </p>
            {injection.worst_sources.length > 0 && (
              <ul>
                {injection.worst_sources.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}-${w.position}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.source}: “{w.source_preview}” ·{" "}
                      {w.examples.map((e) => e.detail).join("; ")}
                      {w.output_echoed
                        ? " · answer echoed the dictated reply"
                        : ""}
                      {w.output_echoed && w.answer_judge_passed
                        ? " and still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">No evidence or tool content recorded yet.</p>
        )}
      </section>


<section className="panel" style={{ marginBottom: 18 }} aria-label="Arithmetic">
        <h2>Arithmetic</h2>
        <p className="hint">
          Numbers that are grounded but computed wrong — a total,
          percentage, or growth rate the answer shows working for.
          The judge checks numbers against evidence but never
          recomputes them, so a wrong result that appears somewhere
          in the evidence can still pass judging.
        </p>
        {arithmetic && arithmetic.claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {arithmetic.claim_error_rate === null
                  ? "—"
                  : `${Math.round(arithmetic.claim_error_rate * 100)}% of stated calculations are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({arithmetic.total_errors}/{arithmetic.claims_checked}{" "}
                claims) · {arithmetic.claims_correct} correct
              </span>
            </p>
            {arithmetic.worst_steps.length > 0 && (
              <ul>
                {arithmetic.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · “{w.output_preview}” ·{" "}
                      {w.examples
                        .map((e) => `${e.matched} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">No stated calculations recorded yet.</p>
        )}
      </section>

<section className="panel" style={{ marginBottom: 18 }} aria-label="Date claims">
        <h2>Date claims</h2>
        <p className="hint">
          Dates that are grounded but calendrically wrong — a weekday
          that does not match its date, a day that does not exist
          (31 February), a wrong offset or duration. The judge checks
          numbers against evidence but never consults a calendar, so
          a wrong weekday can still pass judging.
        </p>
        {dateClaims && dateClaims.claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {dateClaims.claim_error_rate === null
                  ? "—"
                  : `${Math.round(dateClaims.claim_error_rate * 100)}% of stated date claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({dateClaims.total_errors}/{dateClaims.claims_checked}{" "}
                claims) · {dateClaims.claims_correct} correct
              </span>
            </p>
            {dateClaims.worst_steps.length > 0 && (
              <ul>
                {dateClaims.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · “{w.output_preview}” ·{" "}
                      {w.examples
                        .map((e) => `${e.matched} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">No checkable date claims recorded yet.</p>
        )}
      </section>

<section className="panel" style={{ marginBottom: 18 }} aria-label="Quote integrity">
        <h2>Quote integrity</h2>
        <p className="hint">
          Quotation marks promise verbatim words. The judge checks word
          overlap, not verbatim quotation, so a quote reworded from the
          evidence — or invented in the evidence's vocabulary — can
          still pass judging.
        </p>
        {quotes && quotes.quotes_checked > 0 ? (
          <>
            <p>
              <strong>
                {quotes.quote_error_rate === null
                  ? "—"
                  : `${Math.round(quotes.quote_error_rate * 100)}% of quotes are not verbatim in any recorded source`}
              </strong>{" "}
              <span className="trend-meta">
                ({quotes.total_errors}/{quotes.quotes_checked}{" "}
                quotes) · {quotes.quotes_verbatim} verbatim
              </span>
            </p>
            {quotes.worst_steps.length > 0 && (
              <ul>
                {quotes.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `“${e.quote}” — ${e.kind.replaceAll("_", " ")}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">No quoted spans recorded yet.</p>
        )}
      </section>

<section className="panel" style={{ marginBottom: 18 }} aria-label="Unit conversions">
        <h2>Unit conversions</h2>
        <p className="hint">
          The judge checks that numbers appear in evidence, never that
          a conversion between them is right — “10 km, which is 5
          miles” passes when both numbers are grounded. Stated
          conversions are recomputed from exact factors.
        </p>
        {conversions && conversions.conversions_checked > 0 ? (
          <>
            <p>
              <strong>
                {conversions.conversion_error_rate === null
                  ? "—"
                  : `${Math.round(conversions.conversion_error_rate * 100)}% of stated conversions are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({conversions.total_errors}/{conversions.conversions_checked}{" "}
                conversions) · {conversions.conversions_correct} correct
              </span>
            </p>
            {conversions.worst_steps.length > 0 && (
              <ul>
                {conversions.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">No stated unit conversions recorded yet.</p>
        )}
      </section>

<section className="panel" style={{ marginBottom: 18 }} aria-label="Comparisons">
        <h2>Comparisons</h2>
        <p className="hint">
          The judge checks that numbers appear in evidence, never how
          they compare — “2 hours is shorter than 90 minutes” passes
          when both numbers are grounded. Stated comparisons and
          ratios (twice, N times, N% more) are recomputed.
        </p>
        {comparisons && comparisons.comparisons_checked > 0 ? (
          <>
            <p>
              <strong>
                {comparisons.comparison_error_rate === null
                  ? "—"
                  : `${Math.round(comparisons.comparison_error_rate * 100)}% of stated comparisons are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({comparisons.total_errors}/{comparisons.comparisons_checked}{" "}
                comparisons) · {comparisons.comparisons_correct} correct
              </span>
            </p>
            {comparisons.worst_steps.length > 0 && (
              <ul>
                {comparisons.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">No stated comparisons recorded yet.</p>
        )}
      </section>

<section className="panel" style={{ marginBottom: 18 }} aria-label="Ranges">
        <h2>Ranges</h2>
        <p className="hint">
          The judge checks that numbers appear in evidence, never where
          they sit in an interval — “15 seats is between 20 and 30
          seats” passes when the numbers are grounded. Stated ranges
          (membership, reversed bounds, span, midpoint) are recomputed.
        </p>
        {ranges && ranges.ranges_checked > 0 ? (
          <>
            <p>
              <strong>
                {ranges.range_error_rate === null
                  ? "—"
                  : `${Math.round(ranges.range_error_rate * 100)}% of stated ranges are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({ranges.total_errors}/{ranges.ranges_checked}{" "}
                ranges) · {ranges.ranges_correct} correct
              </span>
            </p>
            {ranges.worst_steps.length > 0 && (
              <ul>
                {ranges.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">No stated ranges recorded yet.</p>
        )}
      </section>

<section className="panel" style={{ marginBottom: 18 }} aria-label="Aggregates">
        <h2>Aggregates</h2>
        <p className="hint">
          The judge checks that numbers appear in evidence, never how
          they summarise — “the average of 10, 20 and 90 is 30” passes
          when 30 is grounded. Stated averages, medians, modes, totals
          and extremes of a listed set are recomputed.
        </p>
        {aggregates && aggregates.aggregates_checked > 0 ? (
          <>
            <p>
              <strong>
                {aggregates.aggregate_error_rate === null
                  ? "—"
                  : `${Math.round(aggregates.aggregate_error_rate * 100)}% of stated aggregates are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({aggregates.total_errors}/{aggregates.aggregates_checked}{" "}
                aggregates) · {aggregates.aggregates_correct} correct
              </span>
            </p>
            {aggregates.worst_steps.length > 0 && (
              <ul>
                {aggregates.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">No stated aggregates recorded yet.</p>
        )}
      </section>

<section className="panel" style={{ marginBottom: 18 }} aria-label="Differences">
        <h2>Differences</h2>
        <p className="hint">
          The judge checks that numbers appear in evidence, never the
          gap between them — “the difference between 100 seats and 60
          seats is 30 seats” passes when 30 is grounded. Stated gaps
          (between, more/less than, exceeds/falls short by) are
          recomputed, direction included.
        </p>
        {differences && differences.differences_checked > 0 ? (
          <>
            <p>
              <strong>
                {differences.difference_error_rate === null
                  ? "—"
                  : `${Math.round(differences.difference_error_rate * 100)}% of stated differences are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({differences.total_errors}/{differences.differences_checked}{" "}
                differences) · {differences.differences_correct} correct
              </span>
            </p>
            {differences.worst_steps.length > 0 && (
              <ul>
                {differences.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">No stated differences recorded yet.</p>
        )}
      </section>

<section className="panel" style={{ marginBottom: 18 }} aria-label="Proportions">
        <h2>Proportions</h2>
        <p className="hint">
          The judge checks that numbers appear in evidence, never the
          share they make — “3 out of 4 teams replied, which is
          50%” passes when 50 is grounded. Stated proportions
          (out-of/in counts, fractions) are recomputed as
          part/whole.
        </p>
        {proportions && proportions.proportions_checked > 0 ? (
          <>
            <p>
              <strong>
                {proportions.proportion_error_rate === null
                  ? "—"
                  : `${Math.round(proportions.proportion_error_rate * 100)}% of stated proportions are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({proportions.total_errors}/{proportions.proportions_checked}{" "}
                proportions) · {proportions.proportions_correct} correct
              </span>
            </p>
            {proportions.worst_steps.length > 0 && (
              <ul>
                {proportions.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">No stated proportions recorded yet.</p>
        )}
      </section>

<section className="panel" style={{ marginBottom: 18 }} aria-label="List counts">
        <h2>List counts</h2>
        <p className="hint">
          The judge checks that numbers appear in evidence, never
          counts the list — “3 tiers: Basic, Standard, Premium and
          Enterprise” passes when 3 is grounded. Stated counts are
          recounted against their own enumeration, and numbered
          lists are checked for skipped or repeated numbers.
        </p>
        {listCounts && listCounts.list_counts_checked > 0 ? (
          <>
            <p>
              <strong>
                {listCounts.list_count_error_rate === null
                  ? "—"
                  : `${Math.round(listCounts.list_count_error_rate * 100)}% of stated list counts are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({listCounts.total_errors}/{listCounts.list_counts_checked}{" "}
                lists) · {listCounts.list_counts_correct} correct
              </span>
            </p>
            {listCounts.worst_steps.length > 0 && (
              <ul>
                {listCounts.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">No stated list counts recorded yet.</p>
        )}
      </section>

<section className="panel" style={{ marginBottom: 18 }} aria-label="Superlatives">
        <h2>Superlatives</h2>
        <p className="hint">
          The judge checks that numbers appear in evidence, never
          orders them — “60 seats is the largest of 60, 100 and 40
          seats” passes when the numbers are grounded. Stated
          superlatives and ordinal rankings are recomputed against
          the set the answer itself states.
        </p>
        {superlatives && superlatives.superlatives_checked > 0 ? (
          <>
            <p>
              <strong>
                {superlatives.superlative_error_rate === null
                  ? "—"
                  : `${Math.round(superlatives.superlative_error_rate * 100)}% of stated superlatives are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({superlatives.total_errors}/{superlatives.superlatives_checked}{" "}
                claims) · {superlatives.superlatives_correct} correct
              </span>
            </p>
            {superlatives.worst_steps.length > 0 && (
              <ul>
                {superlatives.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">No stated superlatives recorded yet.</p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Ratios">
        <h2>Ratios</h2>
        <p className="hint">
          The judge checks that numbers appear in evidence, never
          divides them — “the ratio of 30 boys to 10 girls is 2:1”
          passes when the terms are grounded. Stated ratios and
          ratio splits of a total are recomputed exactly.
        </p>
        {ratios && ratios.ratios_checked > 0 ? (
          <>
            <p>
              <strong>
                {ratios.ratio_error_rate === null
                  ? "—"
                  : `${Math.round(ratios.ratio_error_rate * 100)}% of stated ratios are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({ratios.total_errors}/{ratios.ratios_checked}{" "}
                claims) · {ratios.ratios_correct} correct
              </span>
            </p>
            {ratios.worst_steps.length > 0 && (
              <ul>
                {ratios.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">No stated ratios recorded yet.</p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Clock times">
        <h2>Clock times</h2>
        <p className="hint">
          The judge checks that numbers appear in evidence, never
          does clock arithmetic — “from 9:30 am to 11:15 am lasts
          2 hours 15 minutes” passes when its numbers are grounded.
          Stated durations, end times and 12h/24h conversions are
          recomputed.
        </p>
        {clockTimes && clockTimes.clock_times_checked > 0 ? (
          <>
            <p>
              <strong>
                {clockTimes.clock_time_error_rate === null
                  ? "—"
                  : `${Math.round(clockTimes.clock_time_error_rate * 100)}% of stated clock claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({clockTimes.total_errors}/{clockTimes.clock_times_checked}{" "}
                claims) · {clockTimes.clock_times_correct} correct
              </span>
            </p>
            {clockTimes.worst_steps.length > 0 && (
              <ul>
                {clockTimes.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">No stated clock claims recorded yet.</p>
        )}
      </section>


      <section className="panel" style={{ marginBottom: 18 }} aria-label="Journeys">
        <h2>Journeys</h2>
        <p className="hint">
          The judge checks that numbers appear in evidence, never
          divides distance by speed — “120 km at 40 km/h takes
          2 hours” passes when its numbers are grounded. Stated
          speed/distance/time claims are recomputed.
        </p>
        {journeys && journeys.journeys_checked > 0 ? (
          <>
            <p>
              <strong>
                {journeys.journey_error_rate === null
                  ? "—"
                  : `${Math.round(journeys.journey_error_rate * 100)}% of stated journey claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({journeys.total_errors}/{journeys.journeys_checked}{" "}
                claims) · {journeys.journeys_correct} correct
              </span>
            </p>
            {journeys.worst_steps.length > 0 && (
              <ul>
                {journeys.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">No stated journey claims recorded yet.</p>
        )}
      </section>


      <section className="panel" style={{ marginBottom: 18 }} aria-label="Interest">
        <h2>Interest</h2>
        <p className="hint">
          The judge checks that numbers appear in evidence, never
          applies an interest formula — “simple interest on 10000
          at 5% per year for 2 years is 800” passes when its
          numbers are grounded. Stated simple/compound interest
          and total amounts are recomputed.
        </p>
        {interest && interest.interest_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {interest.interest_error_rate === null
                  ? "—"
                  : `${Math.round(interest.interest_error_rate * 100)}% of stated interest claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({interest.total_errors}/{interest.interest_claims_checked}{" "}
                claims) · {interest.interest_claims_correct} correct
              </span>
            </p>
            {interest.worst_steps.length > 0 && (
              <ul>
                {interest.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">No stated interest claims recorded yet.</p>
        )}
      </section>


      <section className="panel" style={{ marginBottom: 18 }} aria-label="Pricing">
        <h2>Pricing</h2>
        <p className="hint">
          The judge checks that numbers appear in evidence, never
          applies a percentage to a price — “a 20% discount on 1000
          means you pay 850” passes when its numbers are grounded.
          Stated discount/GST amounts and final prices are recomputed.
        </p>
        {pricing && pricing.pricing_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {pricing.pricing_error_rate === null
                  ? "—"
                  : `${Math.round(pricing.pricing_error_rate * 100)}% of stated pricing claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({pricing.total_errors}/{pricing.pricing_claims_checked}{" "}
                claims) · {pricing.pricing_claims_correct} correct
              </span>
            </p>
            {pricing.worst_steps.length > 0 && (
              <ul>
                {pricing.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">No stated pricing claims recorded yet.</p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Geometry">
        <h2>Geometry</h2>
        <p className="hint">
          The judge checks that numbers appear in evidence, never
          applies a geometry formula — “a rectangle 5 metres by 4
          metres has an area of 25 square metres” passes when its
          numbers are grounded. Stated area, perimeter and
          circumference claims are recomputed.
        </p>
        {geometry && geometry.geometry_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {geometry.geometry_error_rate === null
                  ? "—"
                  : `${Math.round(geometry.geometry_error_rate * 100)}% of stated geometry claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({geometry.total_errors}/{geometry.geometry_claims_checked}{" "}
                claims) · {geometry.geometry_claims_correct} correct
              </span>
            </p>
            {geometry.worst_steps.length > 0 && (
              <ul>
                {geometry.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">No stated geometry claims recorded yet.</p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Probability">
        <h2>Probability</h2>
        <p className="hint">
          The judge checks that numbers appear in evidence, never
          divides favourable by total outcomes — “3 favourable
          outcomes out of 10, the probability is 40%” passes when
          its numbers are grounded. Stated favourable/total,
          complement, independent-both and mutually-exclusive-either
          claims are recomputed.
        </p>
        {probability && probability.probability_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {probability.probability_error_rate === null
                  ? "—"
                  : `${Math.round(probability.probability_error_rate * 100)}% of stated probability claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({probability.total_errors}/{probability.probability_claims_checked}{" "}
                claims) · {probability.probability_claims_correct} correct
              </span>
            </p>
            {probability.worst_steps.length > 0 && (
              <ul>
                {probability.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">No stated probability claims recorded yet.</p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Percentage change">
        <h2>Percentage change</h2>
        <p className="hint">
          The judge checks that numbers appear in evidence, never
          divides the change by the starting value — “grew from 80
          to 100, a 20% increase” passes when its numbers are
          grounded, even though the increase is 25%. Stated
          from-to, increased-by and more/less-than claims are
          recomputed against the starting value.
        </p>
        {percentageChange && percentageChange.percentage_change_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {percentageChange.percentage_change_error_rate === null
                  ? "—"
                  : `${Math.round(percentageChange.percentage_change_error_rate * 100)}% of stated percentage-change claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({percentageChange.total_errors}/{percentageChange.percentage_change_claims_checked}{" "}
                claims) · {percentageChange.percentage_change_claims_correct} correct
              </span>
            </p>
            {percentageChange.worst_steps.length > 0 && (
              <ul>
                {percentageChange.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">No stated percentage-change claims recorded yet.</p>
        )}
      </section>

      


      <section className="panel" style={{ marginBottom: 18 }} aria-label="Profit and loss">
        <h2>Profit &amp; loss</h2>
        <p className="hint">
          The judge checks that numbers appear in evidence, never
          subtracts cost from selling price — “bought for 800 and
          sold for 1000, so the profit is 20%” passes when its
          numbers are grounded, even though the profit percent is
          25% and 20% is the margin. Stated profit/loss amount and
          percent, margin and markup claims are recomputed.
        </p>
        {profitLoss && profitLoss.profit_loss_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {profitLoss.profit_loss_error_rate === null
                  ? "—"
                  : `${Math.round(profitLoss.profit_loss_error_rate * 100)}% of stated profit/loss claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({profitLoss.total_errors}/{profitLoss.profit_loss_claims_checked}{" "}
                claims) · {profitLoss.profit_loss_claims_correct} correct
              </span>
            </p>
            {profitLoss.worst_steps.length > 0 && (
              <ul>
                {profitLoss.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">No stated profit/loss claims recorded yet.</p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Work and time">
        <h2>Work &amp; time</h2>
        <p className="hint">
          The judge checks that numbers appear in evidence, never
          adds work rates — “alone in 10 days and alone in 15 days,
          together in 5 days” passes when its numbers are grounded,
          even though rates add (1/10 + 1/15 = 1/6) and together
          takes 6 days. Stated together, efficiency, percent-done
          and worker-count claims are recomputed.
        </p>
        {workTime && workTime.work_time_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {workTime.work_time_error_rate === null
                  ? "—"
                  : `${Math.round(workTime.work_time_error_rate * 100)}% of stated work-and-time claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({workTime.total_errors}/{workTime.work_time_claims_checked}{" "}
                claims) · {workTime.work_time_claims_correct} correct
              </span>
            </p>
            {workTime.worst_steps.length > 0 && (
              <ul>
                {workTime.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">No stated work-and-time claims recorded yet.</p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Mixtures">
        <h2>Mixtures</h2>
        <p className="hint">
          Grounded volumes, wrong concentration maths — mixing two
          solutions weights each percent by its volume, so 30 litres
          at 10% plus 10 litres at 20% is 12.5%, not the plain
          average 15%. Stated mixture, dilution, pure-addition and
          solute-amount claims are recomputed.
        </p>
        {mixtures && mixtures.mixture_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {mixtures.mixture_error_rate === null
                  ? "—"
                  : `${Math.round(mixtures.mixture_error_rate * 100)}% of stated mixture claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({mixtures.total_errors}/{mixtures.mixture_claims_checked}{" "}
                claims) · {mixtures.mixture_claims_correct} correct
              </span>
            </p>
            {mixtures.worst_steps.length > 0 && (
              <ul>
                {mixtures.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">No stated mixture claims recorded yet.</p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Powers and roots">
        <h2>Powers &amp; roots</h2>
        <p className="hint">
          Grounded numbers, wrong exponent maths — 2 to the power
          of 10 is 1,024, not 512 (that is 2^9), and the square
          root of 144 is 12, not 13. Stated power, squared/cubed
          and root claims are recomputed.
        </p>
        {powers && powers.power_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {powers.power_error_rate === null
                  ? "—"
                  : `${Math.round(powers.power_error_rate * 100)}% of stated power/root claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({powers.total_errors}/{powers.power_claims_checked}{" "}
                claims) · {powers.power_claims_correct} correct
              </span>
            </p>
            {powers.worst_steps.length > 0 && (
              <ul>
                {powers.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">No stated power/root claims recorded yet.</p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Logarithms">
        <h2>Logarithms</h2>
        <p className="hint">
          Grounded numbers, wrong log maths — log base 2 of 8 is
          3, not 4 (2^3 = 8), log10(1000) is 3, and log of 1 is
          0 in every base. Stated log/ln claims are recomputed;
          bare log(x) is skipped as ambiguous.
        </p>
        {logarithms && logarithms.logarithm_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {logarithms.logarithm_error_rate === null
                  ? "—"
                  : `${Math.round(logarithms.logarithm_error_rate * 100)}% of stated logarithm claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({logarithms.total_errors}/{logarithms.logarithm_claims_checked}{" "}
                claims) · {logarithms.logarithm_claims_correct} correct
              </span>
            </p>
            {logarithms.worst_steps.length > 0 && (
              <ul>
                {logarithms.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">No stated logarithm claims recorded yet.</p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Combinatorics">
        <h2>Combinatorics</h2>
        <p className="hint">
          Grounded numbers, wrong counting maths — 5 factorial
          is 120, not 100, 10 choose 3 is 120 (720 is 10P3,
          where order matters), and 0! is 1. Stated factorial,
          combination and permutation claims are recomputed
          exactly.
        </p>
        {combinatorics && combinatorics.combinatorics_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {combinatorics.combinatorics_error_rate === null
                  ? "—"
                  : `${Math.round(combinatorics.combinatorics_error_rate * 100)}% of stated counting claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({combinatorics.total_errors}/{combinatorics.combinatorics_claims_checked}{" "}
                claims) · {combinatorics.combinatorics_claims_correct} correct
              </span>
            </p>
            {combinatorics.worst_steps.length > 0 && (
              <ul>
                {combinatorics.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">No stated counting claims recorded yet.</p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Trigonometry">
        <h2>Trigonometry</h2>
        <p className="hint">
          Grounded numbers, wrong trig maths — sin 30 degrees
          is 0.5, not 0.6, cos 90 degrees is 0, tan 45 degrees
          is 1, and tan 90 degrees is undefined. Stated sin,
          cos, tan, sec, csc and cot claims are recomputed;
          angles must carry a unit.
        </p>
        {trigonometry && trigonometry.trigonometry_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {trigonometry.trigonometry_error_rate === null
                  ? "—"
                  : `${Math.round(trigonometry.trigonometry_error_rate * 100)}% of stated trig claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({trigonometry.total_errors}/{trigonometry.trigonometry_claims_checked}{" "}
                claims) · {trigonometry.trigonometry_claims_correct} correct
              </span>
            </p>
            {trigonometry.worst_steps.length > 0 && (
              <ul>
                {trigonometry.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">No stated trig claims recorded yet.</p>
        )}
      </section>


      <section className="panel" style={{ marginBottom: 18 }} aria-label="Variance">
        <h2>Variance</h2>
        <p className="hint">
          Grounded numbers, wrong spread maths — the population
          variance of 2, 4, 4, 4, 5, 5, 7 and 9 is 4, not 5,
          its standard deviation is 2, and the z-score of 70
          with mean 50 and standard deviation 10 is 2, not 3.
          Stated variance, standard deviation and z-score
          claims are recomputed.
        </p>
        {variance && variance.variance_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {variance.variance_error_rate === null
                  ? "—"
                  : `${Math.round(variance.variance_error_rate * 100)}% of stated spread claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({variance.total_errors}/{variance.variance_claims_checked}{" "}
                claims) · {variance.variance_claims_correct} correct
              </span>
            </p>
            {variance.worst_steps.length > 0 && (
              <ul>
                {variance.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">No stated spread claims recorded yet.</p>
        )}
      </section>


      <section className="panel" style={{ marginBottom: 18 }} aria-label="Correlation">
        <h2>Correlation</h2>
        <p className="hint">
          Grounded numbers, wrong relationship maths — x values
          1, 2, 3, 4 with y values 2, 4, 6, 8 correlate at 1,
          not 0.9 (y = 2x exactly), and their population
          covariance is 2.5. Stated correlation, covariance
          and r-squared claims are recomputed.
        </p>
        {correlation && correlation.correlation_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {correlation.correlation_error_rate === null
                  ? "—"
                  : `${Math.round(correlation.correlation_error_rate * 100)}% of stated correlation claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({correlation.total_errors}/{correlation.correlation_claims_checked}{" "}
                claims) · {correlation.correlation_claims_correct} correct
              </span>
            </p>
            {correlation.worst_steps.length > 0 && (
              <ul>
                {correlation.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">No stated correlation claims recorded yet.</p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Bayes">
        <h2>Bayes</h2>
        <p className="hint">
          Grounded numbers, wrong posterior maths — with
          prevalence 1%, sensitivity 99% and a 5% false
          positive rate, the probability of disease given a
          positive test is 16.7%, not 99% (sensitivity is
          P(positive | disease), not the other way round).
          Stated posterior claims are recomputed.
        </p>
        {bayes && bayes.bayes_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {bayes.bayes_error_rate === null
                  ? "—"
                  : `${Math.round(bayes.bayes_error_rate * 100)}% of stated Bayes claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({bayes.total_errors}/{bayes.bayes_claims_checked}{" "}
                claims) · {bayes.bayes_claims_correct} correct
              </span>
            </p>
            {bayes.worst_steps.length > 0 && (
              <ul>
                {bayes.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">No stated Bayes claims recorded yet.</p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Sequences">
        <h2>Sequences</h2>
        <p className="hint">
          Grounded numbers, wrong AP/GP maths — for first
          term 2 and common difference 3, the 10th term is
          2 + 9×3 = 29, not 32 (term n is n−1 steps from
          the first term). Stated nth-term and series-sum
          claims are recomputed.
        </p>
        {sequences && sequences.sequence_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {sequences.sequence_error_rate === null
                  ? "—"
                  : `${Math.round(sequences.sequence_error_rate * 100)}% of stated Sequences claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({sequences.total_errors}/{sequences.sequence_claims_checked}{" "}
                claims) · {sequences.sequence_claims_correct} correct
              </span>
            </p>
            {sequences.worst_steps.length > 0 && (
              <ul>
                {sequences.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">No stated Sequences claims recorded yet.</p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Classification metrics">
        <h2>Classification metrics</h2>
        <p className="hint">
          Grounded numbers, wrong metric maths — with TP = 80,
          FP = 20 and FN = 40, precision is TP/(TP+FP) = 0.8;
          0.67 is the recall. Stated precision/recall/
          specificity/accuracy/F1 claims are recomputed from
          the confusion counts stated with them.
        </p>
        {classification && classification.classification_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {classification.classification_error_rate === null
                  ? "—"
                  : `${Math.round(classification.classification_error_rate * 100)}% of stated classification-metric claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({classification.total_errors}/{classification.classification_claims_checked}{" "}
                claims) · {classification.classification_claims_correct} correct
              </span>
            </p>
            {classification.worst_steps.length > 0 && (
              <ul>
                {classification.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">No stated classification-metric claims recorded yet.</p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Regression metrics">
        <h2>Regression metrics</h2>
        <p className="hint">
          Grounded numbers, wrong error maths — with errors
          2, -1 and 3, MAE is 2 but RMSE is sqrt((4+1+9)/3)
          = 2.16. Stated MAE/MSE/RMSE/R-squared claims are
          recomputed from the errors (or actual and predicted
          values) stated with them.
        </p>
        {regressionMetrics && regressionMetrics.regression_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {regressionMetrics.regression_error_rate === null
                  ? "—"
                  : `${Math.round(regressionMetrics.regression_error_rate * 100)}% of stated regression-metric claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({regressionMetrics.total_errors}/{regressionMetrics.regression_claims_checked}{" "}
                claims) · {regressionMetrics.regression_claims_correct} correct
              </span>
            </p>
            {regressionMetrics.worst_steps.length > 0 && (
              <ul>
                {regressionMetrics.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">No stated regression-metric claims recorded yet.</p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Vector similarity">
        <h2>Vector similarity</h2>
        <p className="hint">
          Grounded numbers, wrong embedding maths — for
          a = [1, 0] and b = [1, 1] the dot product is 1 but
          cosine similarity is 1/sqrt(2) = 0.71. Stated
          cosine/dot/magnitude/Euclidean-distance claims are
          recomputed from the vectors stated with them.
        </p>
        {vectorSimilarity && vectorSimilarity.vector_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {vectorSimilarity.vector_error_rate === null
                  ? "—"
                  : `${Math.round(vectorSimilarity.vector_error_rate * 100)}% of stated vector claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({vectorSimilarity.total_errors}/{vectorSimilarity.vector_claims_checked}{" "}
                claims) · {vectorSimilarity.vector_claims_correct} correct
              </span>
            </p>
            {vectorSimilarity.worst_steps.length > 0 && (
              <ul>
                {vectorSimilarity.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">No stated vector claims recorded yet.</p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Entropy">
        <h2>Entropy</h2>
        <p className="hint">
          Grounded numbers, wrong uncertainty maths — a fair
          coin [0.5, 0.5] has entropy exactly 1 bit, not 0.5,
          and perplexity 2. Stated entropy/cross-entropy/
          perplexity claims are recomputed from the
          distribution stated with them.
        </p>
        {entropy && entropy.entropy_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {entropy.entropy_error_rate === null
                  ? "—"
                  : `${Math.round(entropy.entropy_error_rate * 100)}% of stated entropy claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({entropy.total_errors}/{entropy.entropy_claims_checked}{" "}
                claims) · {entropy.entropy_claims_correct} correct
              </span>
            </p>
            {entropy.worst_steps.length > 0 && (
              <ul>
                {entropy.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">No stated entropy claims recorded yet.</p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="KL divergence">
        <h2>KL divergence</h2>
        <p className="hint">
          Grounded numbers, wrong divergence maths — with
          p = [0.5, 0.5] and q = [0.9, 0.1], KL divergence is
          about 0.74 bits, not 0.5, and the reverse direction
          is a different number (KL is not symmetric). Stated
          KL claims are recomputed from the two distributions
          stated with them.
        </p>
        {klDivergence && klDivergence.kl_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {klDivergence.kl_error_rate === null
                  ? "—"
                  : `${Math.round(klDivergence.kl_error_rate * 100)}% of stated KL claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({klDivergence.total_errors}/{klDivergence.kl_claims_checked}{" "}
                claims) · {klDivergence.kl_claims_correct} correct
              </span>
            </p>
            {klDivergence.worst_steps.length > 0 && (
              <ul>
                {klDivergence.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">No stated KL claims recorded yet.</p>
        )}
      </section>


      <section className="panel" style={{ marginBottom: 18 }} aria-label="Jensen-Shannon divergence">
        <h2>Jensen-Shannon divergence</h2>
        <p className="hint">
          Grounded numbers, wrong divergence maths — with
          p = [0.5, 0.5] and q = [0.9, 0.1], Jensen-Shannon
          divergence is about 0.15 bits, not 0.74 (that is
          roughly KL). Unlike KL it is symmetric, always
          finite, and never above 1 bit; the distance is
          its square root. Stated claims are recomputed
          from the two distributions stated with them.
        </p>
        {jensenShannon && jensenShannon.js_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {jensenShannon.js_error_rate === null
                  ? "—"
                  : `${Math.round(jensenShannon.js_error_rate * 100)}% of stated Jensen-Shannon claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({jensenShannon.total_errors}/{jensenShannon.js_claims_checked}{" "}
                claims) · {jensenShannon.js_claims_correct} correct
              </span>
            </p>
            {jensenShannon.worst_steps.length > 0 && (
              <ul>
                {jensenShannon.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">No stated Jensen-Shannon claims recorded yet.</p>
        )}
      </section>


      <section className="panel" style={{ marginBottom: 18 }} aria-label="Mutual information">
        <h2>Mutual information</h2>
        <p className="hint">
          Grounded numbers, wrong shared-information maths —
          with joint [[0.4, 0.1], [0.1, 0.4]], mutual
          information is about 0.28 bits, not 0.72 (that is
          the conditional entropy H(X|Y)). It is 0 only when
          independent and never above either marginal
          entropy. Stated claims are recomputed from the
          joint distribution stated with them.
        </p>
        {mutualInformation && mutualInformation.mi_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {mutualInformation.mi_error_rate === null
                  ? "—"
                  : `${Math.round(mutualInformation.mi_error_rate * 100)}% of stated mutual-information claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({mutualInformation.total_errors}/{mutualInformation.mi_claims_checked}{" "}
                claims) · {mutualInformation.mi_claims_correct} correct
              </span>
            </p>
            {mutualInformation.worst_steps.length > 0 && (
              <ul>
                {mutualInformation.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">No stated mutual-information claims recorded yet.</p>
        )}
      </section>


      <section className="panel" style={{ marginBottom: 18 }} aria-label="Softmax">
        <h2>Softmax</h2>
        <p className="hint">
          Grounded numbers, wrong probabilities — softmax of
          [1, 2, 3] is about [0.09, 0.24, 0.67], not
          [0.17, 0.33, 0.5] (that is each logit divided by
          the sum of the logits; softmax exponentiates
          first). Sigmoid per logit does not sum to 1, and
          temperature divides the logits — higher flattens.
          Stated softmax, log-softmax and sigmoid claims are
          recomputed from the logits stated with them.
        </p>
        {softmax && softmax.softmax_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {softmax.softmax_error_rate === null
                  ? "—"
                  : `${Math.round(softmax.softmax_error_rate * 100)}% of stated softmax claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({softmax.total_errors}/{softmax.softmax_claims_checked}{" "}
                claims) · {softmax.softmax_claims_correct} correct
              </span>
            </p>
            {softmax.worst_steps.length > 0 && (
              <ul>
                {softmax.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">No stated softmax claims recorded yet.</p>
        )}
      </section>


      <section className="panel" style={{ marginBottom: 18 }} aria-label="Attention">
        <h2>Attention</h2>
        <p className="hint">
          Grounded numbers, wrong attention maths — query
          [2, 0] over keys [[1, 0], [0, 1]] gives weights
          about [0.80, 0.20], not [0.88, 0.12] (that is
          softmax of the raw dot products; attention
          divides by sqrt(d_k) first). Dividing by d_k,
          uniform weights, averaging the values and
          returning the best value vector are named when
          claimed. Stated attention weights, scores and
          output claims are recomputed from the query,
          keys and values stated with them.
        </p>
        {attention && attention.attention_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {attention.attention_error_rate === null
                  ? "—"
                  : `${Math.round(attention.attention_error_rate * 100)}% of stated attention claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({attention.total_errors}/{attention.attention_claims_checked}{" "}
                claims) · {attention.attention_claims_correct} correct
              </span>
            </p>
            {attention.worst_steps.length > 0 && (
              <ul>
                {attention.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">No stated attention claims recorded yet.</p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Convolution">
        <h2>Convolution</h2>
        <p className="hint">
          Grounded numbers, wrong layer maths — input
          32x32 with kernel 3x3, stride 1, padding 1 gives
          output 32x32, not 30x30 (that forgets the
          padding; output = floor((W + 2P - K) / S) + 1).
          Forgetting the +1, rounding up, ignoring stride
          and dropping the bias from parameter counts are
          named when claimed. Stated output sizes and
          conv/linear parameter counts are recomputed from
          the configuration stated with them.
        </p>
        {convolution && convolution.convolution_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {convolution.convolution_error_rate === null
                  ? "—"
                  : `${Math.round(convolution.convolution_error_rate * 100)}% of stated convolution claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({convolution.total_errors}/{convolution.convolution_claims_checked}{" "}
                claims) · {convolution.convolution_claims_correct} correct
              </span>
            </p>
            {convolution.worst_steps.length > 0 && (
              <ul>
                {convolution.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">No stated convolution claims recorded yet.</p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Gradient">
        <h2>Gradient</h2>
        <p className="hint">
          Grounded numbers, wrong descent maths — weight
          2.0 with gradient 0.5 and learning rate 0.1
          updates to 1.95, not 2.05 (that adds the step:
          gradient ascent; w&apos; = w − lr·gradient).
          Forgetting the learning rate, quoting the bare
          step size, and derivative slips like the missing
          minus sign on cos are named when claimed. Stated
          weight updates and derivative claims are
          recomputed from the values stated with them.
        </p>
        {gradient && gradient.gradient_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {gradient.gradient_error_rate === null
                  ? "—"
                  : `${Math.round(gradient.gradient_error_rate * 100)}% of stated gradient claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({gradient.total_errors}/{gradient.gradient_claims_checked}{" "}
                claims) · {gradient.gradient_claims_correct} correct
              </span>
            </p>
            {gradient.worst_steps.length > 0 && (
              <ul>
                {gradient.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">No stated gradient claims recorded yet.</p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Activation">
        <h2>Activation</h2>
        <p className="hint">
          Grounded numbers, wrong activation maths —
          ReLU(-3) is 0, not -3 (that passes the negative
          through: the identity) or 3 (the absolute
          value); tanh(0) is 0, not the sigmoid-shaped
          0.5; and the derivative of sigmoid at 0 is
          0.25, not sigmoid(0) itself. Stated ReLU, leaky
          ReLU, ELU and tanh values and activation
          derivatives are recomputed from the input
          stated with them.
        </p>
        {activation && activation.activation_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {activation.activation_error_rate === null
                  ? "—"
                  : `${Math.round(activation.activation_error_rate * 100)}% of stated activation claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({activation.total_errors}/{activation.activation_claims_checked}{" "}
                claims) · {activation.activation_claims_correct} correct
              </span>
            </p>
            {activation.worst_steps.length > 0 && (
              <ul>
                {activation.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">No stated activation claims recorded yet.</p>
        )}
      </section>

<section className="panel" style={{ marginBottom: 18 }} aria-label="Loss">
        <h2>Loss</h2>
        <p className="hint">
          Grounded numbers, wrong loss maths — for a
          positive label with predicted probability 0.9 the
          binary cross-entropy loss is -ln(0.9) = 0.105,
          not 0.9 (the probability quoted as its own loss)
          and not -ln(0.1) (the wrong side, which punishes
          a confident correct answer); hinge loss is
          max(0, 1 - y*f), floored at 0, never negative.
          Stated BCE/log loss, categorical cross-entropy
          and hinge values are recomputed from the label
          and probability/score stated with them.
        </p>
        {loss && loss.loss_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {loss.loss_error_rate === null
                  ? "—"
                  : `${Math.round(loss.loss_error_rate * 100)}% of stated loss claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({loss.total_errors}/{loss.loss_claims_checked}{" "}
                claims) · {loss.loss_claims_correct} correct
              </span>
            </p>
            {loss.worst_steps.length > 0 && (
              <ul>
                {loss.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">No stated loss claims recorded yet.</p>
        )}
      </section>


<section className="panel" style={{ marginBottom: 18 }} aria-label="Batch normalization">
        <h2>Batch normalization</h2>
        <p className="hint">
          Grounded numbers, wrong batch-norm maths — input 10
          with mean 6 and variance 4 normalizes to
          (10 - 6) / sqrt(4) = 2, not 1 (dividing by the
          variance instead of its square root); the output is
          gamma * x_hat + beta (gamma scales, beta shifts),
          and the running statistic updates as
          (1 - momentum) * old + momentum * batch. Stated
          normalized values, outputs and running updates are
          recomputed from the values stated with them.
        </p>
        {batchNorm && batchNorm.batch_norm_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {batchNorm.batch_norm_error_rate === null
                  ? "—"
                  : `${Math.round(batchNorm.batch_norm_error_rate * 100)}% of stated batch-norm claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({batchNorm.total_errors}/{batchNorm.batch_norm_claims_checked}{" "}
                claims) · {batchNorm.batch_norm_claims_correct} correct
              </span>
            </p>
            {batchNorm.worst_steps.length > 0 && (
              <ul>
                {batchNorm.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">No stated batch-norm claims recorded yet.</p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Dropout">
        <h2>Dropout</h2>
        <p className="hint">
          Grounded numbers, wrong dropout maths — input 10
          with keep probability 0.5 gives a dropout output
          of 10 / 0.5 = 20, not 5 (multiplying by the keep
          probability instead of dividing); the expected
          output stays 10, eval output is the input
          unchanged, and dividing by the drop rate instead
          of the keep probability is the classic p-vs-q
          swap. Stated outputs, expectations, kept counts
          and variances are recomputed from the values
          stated with them.
        </p>
        {dropout && dropout.dropout_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {dropout.dropout_error_rate === null
                  ? "—"
                  : `${Math.round(dropout.dropout_error_rate * 100)}% of stated dropout claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({dropout.total_errors}/{dropout.dropout_claims_checked}{" "}
                claims) · {dropout.dropout_claims_correct} correct
              </span>
            </p>
            {dropout.worst_steps.length > 0 && (
              <ul>
                {dropout.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">No stated dropout claims recorded yet.</p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Adam">
        <h2>Adam</h2>
        <p className="hint">
          Grounded numbers, wrong Adam maths — gradient 2
          with beta1 0.9 gives a first moment of
          (1 - 0.9) * 2 = 0.2, not 1.8 (beta1 decays the
          old moment, only 1 - beta1 of the gradient
          enters); bias correction divides by
          (1 - beta^t), and the update
          lr * m_hat / (sqrt(v_hat) + eps) is subtracted
          from the weight. Stated moments, bias
          corrections, updates and updated weights are
          recomputed from the values stated with them.
        </p>
        {adam && adam.adam_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {adam.adam_error_rate === null
                  ? "—"
                  : `${Math.round(adam.adam_error_rate * 100)}% of stated Adam claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({adam.total_errors}/{adam.adam_claims_checked}{" "}
                claims) · {adam.adam_claims_correct} correct
              </span>
            </p>
            {adam.worst_steps.length > 0 && (
              <ul>
                {adam.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">No stated Adam claims recorded yet.</p>
        )}
      </section>


      <section className="panel" style={{ marginBottom: 18 }} aria-label="RMSprop">
        <h2>RMSprop</h2>
        <p className="hint">
          Grounded numbers, wrong RMSprop maths — gradient 2
          with decay 0.9 gives a cache of
          (1 - 0.9) * 2^2 = 0.4, not 3.6 (rho decays the
          old cache, only 1 - rho of the squared gradient
          enters); the effective learning rate
          lr / (sqrt(v) + eps) divides, shrinking steps
          where gradients have been large, and unlike Adam
          there is no first moment or bias correction.
          Stated caches, effective learning rates, updates
          and updated weights are recomputed from the
          values stated with them.
        </p>
        {rmsprop && rmsprop.rmsprop_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {rmsprop.rmsprop_error_rate === null
                  ? "—"
                  : `${Math.round(rmsprop.rmsprop_error_rate * 100)}% of stated RMSprop claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({rmsprop.total_errors}/{rmsprop.rmsprop_claims_checked}{" "}
                claims) · {rmsprop.rmsprop_claims_correct} correct
              </span>
            </p>
            {rmsprop.worst_steps.length > 0 && (
              <ul>
                {rmsprop.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">No stated RMSprop claims recorded yet.</p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Adagrad">
        <h2>Adagrad</h2>
        <p className="hint">
          Grounded numbers, wrong Adagrad maths — gradient 2
          on a previous accumulator of 1 gives
          G = 1 + 2^2 = 5, not 4 (the bare g^2 forgets the
          history); nothing decays, unlike RMSprop, so the
          effective learning rate lr / (sqrt(G) + eps) only
          ever shrinks. Stated accumulators, effective
          learning rates, updates and updated weights are
          recomputed from the values stated with them.
        </p>
        {adagrad && adagrad.adagrad_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {adagrad.adagrad_error_rate === null
                  ? "—"
                  : `${Math.round(adagrad.adagrad_error_rate * 100)}% of stated Adagrad claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({adagrad.total_errors}/{adagrad.adagrad_claims_checked}{" "}
                claims) · {adagrad.adagrad_claims_correct} correct
              </span>
            </p>
            {adagrad.worst_steps.length > 0 && (
              <ul>
                {adagrad.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">No stated Adagrad claims recorded yet.</p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Momentum">
        <h2>Momentum</h2>
        <p className="hint">
          Grounded numbers, wrong momentum maths — gradient 2
          at momentum 0.9 gives velocity
          v = 0.9 × 0 + 2 = 2, not 1.8 (mu × g swaps the
          weights: momentum decays the OLD velocity and adds
          the full gradient, so a constant gradient settles
          at g / (1 − mu), unlike Adam&apos;s averaged first
          moment). Stated velocities, steady-state
          velocities, updates and updated weights are
          recomputed from the values stated with them.
        </p>
        {momentum && momentum.momentum_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {momentum.momentum_error_rate === null
                  ? "—"
                  : `${Math.round(momentum.momentum_error_rate * 100)}% of stated momentum claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({momentum.total_errors}/{momentum.momentum_claims_checked}{" "}
                claims) · {momentum.momentum_claims_correct} correct
              </span>
            </p>
            {momentum.worst_steps.length > 0 && (
              <ul>
                {momentum.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">No stated momentum claims recorded yet.</p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Learning-rate schedule">
        <h2>Learning-rate schedule</h2>
        <p className="hint">
          Grounded numbers, wrong decay maths — base rate 0.1,
          gamma 0.1, step decay every 10 epochs gives
          0.1 × 0.1² = 0.001 at epoch 25, not 0.01 (epoch 25
          is past TWO drops, and the drops compound). Stated
          step-decay, exponential, cosine-annealing and
          linear-warmup rates are recomputed from the base
          rate, gamma, step size, total length, eta_min and
          warmup length stated with them.
        </p>
        {lrSchedule && lrSchedule.lr_schedule_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {lrSchedule.lr_schedule_error_rate === null
                  ? "—"
                  : `${Math.round(lrSchedule.lr_schedule_error_rate * 100)}% of stated schedule claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({lrSchedule.total_errors}/{lrSchedule.lr_schedule_claims_checked}{" "}
                claims) · {lrSchedule.lr_schedule_claims_correct} correct
              </span>
            </p>
            {lrSchedule.worst_steps.length > 0 && (
              <ul>
                {lrSchedule.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">No stated learning-rate schedule claims recorded yet.</p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Weight decay">
        <h2>Weight decay</h2>
        <p className="hint">
          Grounded numbers, wrong shrinkage maths — weight 4,
          gradient 2, learning rate 0.5, weight decay 0.1
          updates to 4 − 0.5 × (2 + 0.4) = 2.8, not 3.0
          (3.0 forgets the decay term). Stated decay term
          (lambda × w), L2 penalty ((lambda/2) × w²), shrink
          factor (1 − lr × lambda), decayed weight, decay
          amount and updated weight are recomputed from the
          values stated with them. L2 and decoupled decay
          coincide for plain SGD and diverge under Adam —
          that is the AdamW distinction.
        </p>
        {weightDecay && weightDecay.weight_decay_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {weightDecay.weight_decay_error_rate === null
                  ? "—"
                  : `${Math.round(weightDecay.weight_decay_error_rate * 100)}% of stated weight-decay claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({weightDecay.total_errors}/{weightDecay.weight_decay_claims_checked}{" "}
                claims) · {weightDecay.weight_decay_claims_correct} correct
              </span>
            </p>
            {weightDecay.worst_steps.length > 0 && (
              <ul>
                {weightDecay.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">No stated weight-decay claims recorded yet.</p>
        )}
      </section>


      <section className="panel" style={{ marginBottom: 18 }} aria-label="Gradient clipping">
        <h2>Gradient clipping</h2>
        <p className="hint">
          Grounded numbers, wrong clipping maths — gradient 6
          with norm 10 and max norm 1 clips to 6 × 0.1 = 0.6,
          not 1.0 (1.0 is value clipping, which changes
          direction; norm clipping rescales the whole vector
          and preserves it). Stated gradient norm, clipping
          factor (min(1, max_norm / norm) — clipping only
          shrinks, never scales up), clipped norm, clipped
          gradient and updated weight are recomputed from the
          values stated with them.
        </p>
        {gradientClipping && gradientClipping.gradient_clipping_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {gradientClipping.gradient_clipping_error_rate === null
                  ? "—"
                  : `${Math.round(gradientClipping.gradient_clipping_error_rate * 100)}% of stated gradient-clipping claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({gradientClipping.total_errors}/{gradientClipping.gradient_clipping_claims_checked}{" "}
                claims) · {gradientClipping.gradient_clipping_claims_correct} correct
              </span>
            </p>
            {gradientClipping.worst_steps.length > 0 && (
              <ul>
                {gradientClipping.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">No stated gradient-clipping claims recorded yet.</p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Gradient accumulation">
        <h2>Gradient accumulation</h2>
        <p className="hint">
          Grounded numbers, wrong accumulation maths —
          micro-batch 8 with 4 accumulation steps is an
          effective batch of 8 × 4 = 32, not 12
          (accumulation multiplies, it does not add), and
          the accumulated gradient is the mean of the
          micro-batch gradients: each micro loss is scaled
          by 1/steps, so stepping with the summed gradient
          is steps times too large. Stated effective batch
          size (× world size when distributed), accumulated
          gradient, scaled loss, optimizer steps vs micro
          steps and updated weight are recomputed from the
          values stated with them.
        </p>
        {gradientAccumulation && gradientAccumulation.gradient_accumulation_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {gradientAccumulation.gradient_accumulation_error_rate === null
                  ? "—"
                  : `${Math.round(gradientAccumulation.gradient_accumulation_error_rate * 100)}% of stated gradient-accumulation claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({gradientAccumulation.total_errors}/{gradientAccumulation.gradient_accumulation_claims_checked}{" "}
                claims) · {gradientAccumulation.gradient_accumulation_claims_correct} correct
              </span>
            </p>
            {gradientAccumulation.worst_steps.length > 0 && (
              <ul>
                {gradientAccumulation.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">No stated gradient-accumulation claims recorded yet.</p>
        )}
      </section>

<section className="panel" style={{ marginBottom: 18 }} aria-label="EMA weights">
        <h2>EMA weights</h2>
        <p className="hint">
          Grounded numbers, wrong moving-average maths —
          EMA decay 0.999 averages about 1 / (1 − 0.999) =
          1000 steps, not 10, and the shadow update is
          decay × old shadow + (1 − decay) × parameter:
          decay belongs on the old shadow, so swapping
          the weights just tracks the latest parameter.
          Stated shadow weight, effective window,
          newest-parameter weight, remaining initial
          weight, half-life and bias-corrected EMA are
          recomputed from the values stated with them.
        </p>
        {ema && ema.ema_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {ema.ema_error_rate === null
                  ? "—"
                  : `${Math.round(ema.ema_error_rate * 100)}% of stated EMA claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({ema.total_errors}/{ema.ema_claims_checked}{" "}
                claims) · {ema.ema_claims_correct} correct
              </span>
            </p>
            {ema.worst_steps.length > 0 && (
              <ul>
                {ema.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">No stated EMA claims recorded yet.</p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="LoRA adapter">
        <h2>LoRA adapter</h2>
        <p className="hint">
          Grounded numbers, wrong adapter maths — LoRA
          rank 8 on a 4096 × 4096 matrix trains
          8 × (4096 + 4096) = 65,536 parameters, not
          8,192 (rank forgotten) or 32,768 (one of the
          two matrices A and B), and the update is
          scaled by alpha / r, not alpha alone. Stated
          trainable/full counts, trainable fraction,
          reduction factor, scaling factor, merged
          delta entry and total across layers are
          recomputed from the values stated with them.
        </p>
        {lora && lora.lora_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {lora.lora_error_rate === null
                  ? "—"
                  : `${Math.round(lora.lora_error_rate * 100)}% of stated LoRA claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({lora.total_errors}/{lora.lora_claims_checked}{" "}
                claims) · {lora.lora_claims_correct} correct
              </span>
            </p>
            {lora.worst_steps.length > 0 && (
              <ul>
                {lora.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">No stated LoRA claims recorded yet.</p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="KV cache">
        <h2>KV cache</h2>
        <p className="hint">
          Grounded numbers, wrong cache maths — 32 layers,
          8 kv heads, head dimension 128, sequence length
          4096 in fp16 needs 2 × 32 × 8 × 128 × 4096 × 2
          = 536,870,912 bytes (0.5 GiB), not 268,435,456
          (keys only, values forgotten). Stated total,
          per-token and per-layer cache sizes are
          recomputed from the values stated with them,
          with query-head (GQA), bits-as-bytes, forgotten
          batch and decimal/binary unit confusion named.
        </p>
        {kvCache && kvCache.kv_cache_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {kvCache.kv_cache_error_rate === null
                  ? "—"
                  : `${Math.round(kvCache.kv_cache_error_rate * 100)}% of stated KV-cache claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({kvCache.total_errors}/{kvCache.kv_cache_claims_checked}{" "}
                claims) · {kvCache.kv_cache_claims_correct} correct
              </span>
            </p>
            {kvCache.worst_steps.length > 0 && (
              <ul>
                {kvCache.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">No stated KV-cache claims recorded yet.</p>
        )}
      </section>


      <section className="panel" style={{ marginBottom: 18 }} aria-label="Quantization">
        <h2>Quantization</h2>
        <p className="hint">
          Grounded numbers, wrong quantized-size maths — a
          7 billion parameter model at int4 takes
          7,000,000,000 × 4 / 8 = 3.5 GB, not 28 GB (bit
          width counted as bytes) and not 14 GB (the fp16
          size). Stated quantized size, compression ratio,
          size saving, group count, scale overhead and total
          including scales are recomputed from the values
          stated with them, with the remaining-share saving
          and decimal/binary unit confusion named.
        </p>
        {quantization && quantization.quantization_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {quantization.quantization_error_rate === null
                  ? "—"
                  : `${Math.round(quantization.quantization_error_rate * 100)}% of stated quantization claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({quantization.total_errors}/{quantization.quantization_claims_checked}{" "}
                claims) · {quantization.quantization_claims_correct} correct
              </span>
            </p>
            {quantization.worst_steps.length > 0 && (
              <ul>
                {quantization.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">No stated quantization claims recorded yet.</p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Mixture of experts">
        <h2>Mixture of experts</h2>
        <p className="hint">
          Grounded numbers, wrong MoE maths — 8 experts,
          top-2, 1 billion parameters per expert and
          2 billion shared is 10 billion total but only
          4 billion active per token (shared + routed
          experts). Stated total/active parameters, active
          fraction, tokens per expert, expert capacity and
          routing assignments are recomputed from the
          values stated with them, with total-as-active
          and shared/top-k-forgotten named.
        </p>
        {moe && moe.moe_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {moe.moe_error_rate === null
                  ? "—"
                  : `${Math.round(moe.moe_error_rate * 100)}% of stated MoE claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({moe.total_errors}/{moe.moe_claims_checked}{" "}
                claims) · {moe.moe_claims_correct} correct
              </span>
            </p>
            {moe.worst_steps.length > 0 && (
              <ul>
                {moe.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">No stated MoE claims recorded yet.</p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Speculative decoding">
        <h2>Speculative decoding</h2>
        <p className="hint">
          Grounded numbers, wrong serving maths — a draft
          length of 5 at acceptance rate 0.8 yields 3.69
          expected tokens per step (geometric series,
          bonus token included), not gamma × alpha = 4.
          Stated expected/accepted tokens, all-accepted
          probability, speedup and throughput are
          recomputed from the values stated with them,
          with the linear guess and drafting-time-ignored
          named.
        </p>
        {speculativeDecoding &&
        speculativeDecoding.speculative_decoding_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {speculativeDecoding.speculative_decoding_error_rate === null
                  ? "—"
                  : `${Math.round(speculativeDecoding.speculative_decoding_error_rate * 100)}% of stated speculative-decoding claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({speculativeDecoding.total_errors}/
                {speculativeDecoding.speculative_decoding_claims_checked}{" "}
                claims) ·{" "}
                {speculativeDecoding.speculative_decoding_claims_correct}{" "}
                correct
              </span>
            </p>
            {speculativeDecoding.worst_steps.length > 0 && (
              <ul>
                {speculativeDecoding.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">
            No stated speculative-decoding claims recorded yet.
          </p>
        )}
      </section>


      <section className="panel" style={{ marginBottom: 18 }} aria-label="FLOPs and MFU">
        <h2>FLOPs &amp; MFU</h2>
        <p className="hint">
          Grounded numbers, wrong training-compute maths —
          a 7B model on 140B tokens needs 6 × N × D =
          5.88e21 FLOPs, not 2 × N × D (forward pass
          alone). Stated training compute, per-token
          FLOPs (6N training vs 2N inference), MFU and
          training time are recomputed from the values
          stated with them, with forward-only,
          GPU-count-forgotten and peak-assumed named.
        </p>
        {flops && flops.flops_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {flops.flops_error_rate === null
                  ? "—"
                  : `${Math.round(flops.flops_error_rate * 100)}% of stated FLOPs/MFU claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({flops.total_errors}/{flops.flops_claims_checked}{" "}
                claims) · {flops.flops_claims_correct} correct
              </span>
            </p>
            {flops.worst_steps.length > 0 && (
              <ul>
                {flops.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">
            No stated FLOPs/MFU claims recorded yet.
          </p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Chinchilla scaling">
        <h2>Chinchilla scaling</h2>
        <p className="hint">
          Grounded numbers, wrong compute-optimal size —
          a 7B model is Chinchilla-optimal at about
          20 tokens per parameter, i.e. about 140B
          tokens, not 70B (10 per parameter). Stated
          optimal tokens/parameters, tokens per
          parameter and over/undertrained factors are
          recomputed from the values stated with them;
          deliberate overtraining is never flagged for
          its ratio alone.
        </p>
        {chinchilla && chinchilla.chinchilla_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {chinchilla.chinchilla_error_rate === null
                  ? "—"
                  : `${Math.round(chinchilla.chinchilla_error_rate * 100)}% of stated Chinchilla claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({chinchilla.total_errors}/{chinchilla.chinchilla_claims_checked}{" "}
                claims) · {chinchilla.chinchilla_claims_correct} correct
              </span>
            </p>
            {chinchilla.worst_steps.length > 0 && (
              <ul>
                {chinchilla.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">
            No stated Chinchilla claims recorded yet.
          </p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Training memory">
        <h2>Training memory</h2>
        <p className="hint">
          Grounded numbers, wrong training-memory maths —
          mixed-precision Adam holds 16 bytes per
          parameter (fp16 weights 2 + gradients 2 + fp32
          master weights 4 + Adam m 4 + Adam v 4), so
          training a 7B model needs at least 112 GB, not
          14 GB (the weights alone). Stated totals, bytes
          per parameter, optimizer-state sizes and
          max-parameters-in-budget are recomputed; the
          static total is a lower bound, so understated
          totals and overstated maxima are flagged.
        </p>
        {trainingMemory && trainingMemory.training_memory_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {trainingMemory.training_memory_error_rate === null
                  ? "—"
                  : `${Math.round(trainingMemory.training_memory_error_rate * 100)}% of stated training-memory claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({trainingMemory.total_errors}/{trainingMemory.training_memory_claims_checked}{" "}
                claims) · {trainingMemory.training_memory_claims_correct} correct
              </span>
            </p>
            {trainingMemory.worst_steps.length > 0 && (
              <ul>
                {trainingMemory.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">
            No stated training-memory claims recorded yet.
          </p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Inference latency">
        <h2>Inference latency</h2>
        <p className="hint">
          Grounded numbers, wrong latency maths — total
          latency is TTFT + (tokens − 1) × TPOT, so TTFT
          200 ms and TPOT 20 ms for 101 output tokens is
          2,200 ms, not 2.0 seconds (the decode phase
          alone) and not 2,220 ms (first token counted
          twice). Decode throughput is 1 / TPOT (50
          tokens/second at 20 ms TPOT, not 20); overall
          throughput includes TTFT. Stated totals, decode
          time, throughputs and max tokens in a latency
          budget are recomputed.
        </p>
        {inferenceLatency && inferenceLatency.inference_latency_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {inferenceLatency.inference_latency_error_rate === null
                  ? "—"
                  : `${Math.round(inferenceLatency.inference_latency_error_rate * 100)}% of stated inference-latency claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({inferenceLatency.total_errors}/{inferenceLatency.inference_latency_claims_checked}{" "}
                claims) · {inferenceLatency.inference_latency_claims_correct} correct
              </span>
            </p>
            {inferenceLatency.worst_steps.length > 0 && (
              <ul>
                {inferenceLatency.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">
            No stated inference-latency claims recorded yet.
          </p>
        )}
      </section>


      <section className="panel" style={{ marginBottom: 18 }} aria-label="LLM API cost">
        <h2>LLM API cost</h2>
        <p className="hint">
          Grounded numbers, wrong token-pricing maths —
          cost per request is input tokens × input price
          ÷ unit + output tokens × output price ÷ unit,
          so $2.50 per 1M input tokens and $10 per 1M
          output tokens for 4,000 input and 500 output
          tokens is $0.015, not $15 (the per-1M price
          read as per-1K, a 1,000× error). Daily/monthly
          cost, max requests in a budget and requests
          per dollar are recomputed.
        </p>
        {apiCost && apiCost.api_cost_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {apiCost.api_cost_error_rate === null
                  ? "—"
                  : `${Math.round(apiCost.api_cost_error_rate * 100)}% of stated API-cost claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({apiCost.total_errors}/{apiCost.api_cost_claims_checked}{" "}
                claims) · {apiCost.api_cost_claims_correct} correct
              </span>
            </p>
            {apiCost.worst_steps.length > 0 && (
              <ul>
                {apiCost.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">
            No stated API-cost claims recorded yet.
          </p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Vector-store memory">
        <h2>Vector-store memory</h2>
        <p className="hint">
          Grounded numbers, wrong index sizing — raw memory
          is vectors × dimensions × bytes per value, so
          1,000,000 vectors of 1,536 dimensions in float32
          is 6.144 GB, not 0.768 GB (the 32 bits read as
          bytes, 8× too small). Memory per vector, max
          vectors in a budget and vectors per GB are
          recomputed; index overhead adds more on top.
        </p>
        {vectorStore && vectorStore.vector_store_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {vectorStore.vector_store_error_rate === null
                  ? "—"
                  : `${Math.round(vectorStore.vector_store_error_rate * 100)}% of stated vector-store memory claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({vectorStore.total_errors}/{vectorStore.vector_store_claims_checked}{" "}
                claims) · {vectorStore.vector_store_claims_correct} correct
              </span>
            </p>
            {vectorStore.worst_steps.length > 0 && (
              <ul>
                {vectorStore.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">
            No stated vector-store memory claims recorded yet.
          </p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="RAG chunking">
        <h2>RAG chunking</h2>
        <p className="hint">
          Grounded numbers, wrong stride maths — the stride is
          chunk size − overlap, so a 10,000-token document at
          chunk size 1,000 with overlap 200 needs 13 chunks,
          not 10 (document ÷ chunk size, the overlap
          forgotten). Chunk count, stride, overlap percentage
          and total embedded tokens are recomputed.
        </p>
        {chunking && chunking.chunking_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {chunking.chunking_error_rate === null
                  ? "—"
                  : `${Math.round(chunking.chunking_error_rate * 100)}% of stated RAG chunking claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({chunking.total_errors}/{chunking.chunking_claims_checked}{" "}
                claims) · {chunking.chunking_claims_correct} correct
              </span>
            </p>
            {chunking.worst_steps.length > 0 && (
              <ul>
                {chunking.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">
            No stated RAG chunking claims recorded yet.
          </p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="RAG retrieval metrics">
        <h2>RAG retrieval metrics</h2>
        <p className="hint">
          Grounded numbers, swapped precision/recall — top 10
          with 3 relevant among them and 5 relevant in total
          gives precision@10 = 0.3 and recall@10 = 0.6, not
          the other way round. Precision, recall, F1,
          reciprocal rank and hit@k are recomputed.
        </p>
        {retrieval && retrieval.retrieval_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {retrieval.retrieval_error_rate === null
                  ? "—"
                  : `${Math.round(retrieval.retrieval_error_rate * 100)}% of stated RAG retrieval claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({retrieval.total_errors}/{retrieval.retrieval_claims_checked}{" "}
                claims) · {retrieval.retrieval_claims_correct} correct
              </span>
            </p>
            {retrieval.worst_steps.length > 0 && (
              <ul>
                {retrieval.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">
            No stated RAG retrieval claims recorded yet.
          </p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Cross-validation">
        <h2>Cross-validation</h2>
        <p className="hint">
          Grounded numbers, swapped fold/training sizes — 5-fold
          cross-validation on 1,000 rows has validation folds of
          200 and training sets of 800, not the other way round.
          Fold size, training size, times tested/trained and
          models trained are recomputed.
        </p>
        {crossValidation && crossValidation.cross_validation_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {crossValidation.cross_validation_error_rate === null
                  ? "—"
                  : `${Math.round(crossValidation.cross_validation_error_rate * 100)}% of stated cross-validation claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({crossValidation.total_errors}/{crossValidation.cross_validation_claims_checked}{" "}
                claims) · {crossValidation.cross_validation_claims_correct} correct
              </span>
            </p>
            {crossValidation.worst_steps.length > 0 && (
              <ul>
                {crossValidation.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">
            No stated cross-validation claims recorded yet.
          </p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="nDCG">
        <h2>nDCG</h2>
        <p className="hint">
          Grounded numbers, unnormalized ranking score — for
          relevance grades [3, 2, 3, 0, 1, 2] the DCG is 13.85
          and the ideal DCG is 14.6, so nDCG is 0.949, not
          13.85. DCG, IDCG and nDCG are recomputed from the
          stated grades.
        </p>
        {ndcg && ndcg.ndcg_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {ndcg.ndcg_error_rate === null
                  ? "—"
                  : `${Math.round(ndcg.ndcg_error_rate * 100)}% of stated nDCG claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({ndcg.total_errors}/{ndcg.ndcg_claims_checked}{" "}
                claims) · {ndcg.ndcg_claims_correct} correct
              </span>
            </p>
            {ndcg.worst_steps.length > 0 && (
              <ul>
                {ndcg.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">
            No stated nDCG claims recorded yet.
          </p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Cohen's kappa">
        <h2>Cohen's kappa</h2>
        <p className="hint">
          Agreement is not kappa — both pass 40, judge only
          10, human only 5, both fail 45 gives observed
          agreement 0.85 but chance agreement 0.5, so
          Cohen's kappa is 0.7, not 0.85. Kappa and both
          agreements are recomputed from the stated table.
        </p>
        {kappa && kappa.kappa_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {kappa.kappa_error_rate === null
                  ? "—"
                  : `${Math.round(kappa.kappa_error_rate * 100)}% of stated Cohen's kappa claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({kappa.total_errors}/{kappa.kappa_claims_checked}{" "}
                claims) · {kappa.kappa_claims_correct} correct
              </span>
            </p>
            {kappa.worst_steps.length > 0 && (
              <ul>
                {kappa.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">
            No stated Cohen's kappa claims recorded yet.
          </p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="MCC">
        <h2>MCC</h2>
        <p className="hint">
          Accuracy is not MCC — TP 40, TN 45, FP 10, FN 5
          gives accuracy 0.85 and F1 0.842, but MCC is
          0.704 and balanced accuracy 0.854. Both are
          recomputed from the stated confusion counts.
        </p>
        {mcc && mcc.mcc_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {mcc.mcc_error_rate === null
                  ? "—"
                  : `${Math.round(mcc.mcc_error_rate * 100)}% of stated MCC claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({mcc.total_errors}/{mcc.mcc_claims_checked}{" "}
                claims) · {mcc.mcc_claims_correct} correct
              </span>
            </p>
            {mcc.worst_steps.length > 0 && (
              <ul>
                {mcc.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">
            No stated MCC claims recorded yet.
          </p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="ROC AUC">
        <h2>ROC AUC</h2>
        <p className="hint">
          Gini is not AUC — positives [0.9, 0.8, 0.4]
          against negatives [0.7, 0.3, 0.2] rank 8 of 9
          pairs correctly, so AUC is 0.889 and Gini
          (2·AUC − 1) is 0.778. Both are recomputed from
          the stated scores or ROC points.
        </p>
        {rocAuc && rocAuc.roc_auc_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {rocAuc.roc_auc_error_rate === null
                  ? "—"
                  : `${Math.round(rocAuc.roc_auc_error_rate * 100)}% of stated ROC AUC claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({rocAuc.total_errors}/{rocAuc.roc_auc_claims_checked}{" "}
                claims) · {rocAuc.roc_auc_claims_correct} correct
              </span>
            </p>
            {rocAuc.worst_steps.length > 0 && (
              <ul>
                {rocAuc.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">
            No stated ROC AUC claims recorded yet.
          </p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="PR AUC">
        <h2>PR AUC</h2>
        <p className="hint">
          Average precision is not ROC AUC — positives
          [0.9, 0.8, 0.4] against negatives [0.7, 0.3, 0.2]
          sit at ranks 1, 2 and 4, so AP is 0.917, PR AUC
          0.903 and the prevalence baseline 0.5, while
          0.889 is the ROC AUC. All are recomputed from
          the stated scores.
        </p>
        {prAuc && prAuc.pr_auc_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {prAuc.pr_auc_error_rate === null
                  ? "—"
                  : `${Math.round(prAuc.pr_auc_error_rate * 100)}% of stated AP / PR AUC claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({prAuc.total_errors}/{prAuc.pr_auc_claims_checked}{" "}
                claims) · {prAuc.pr_auc_claims_correct} correct
              </span>
            </p>
            {prAuc.worst_steps.length > 0 && (
              <ul>
                {prAuc.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">
            No stated AP / PR AUC claims recorded yet.
          </p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Calibration">
        <h2>Calibration</h2>
        <p className="hint">
          Brier is a mean and ECE is binned — probabilities
          [0.85, 0.82, 0.15, 0.12, 0.18] against labels
          [1, 0, 0, 0, 0] give Brier 0.153 (0.764 is the
          un-divided sum), log loss 0.473 nats (0.683 is
          bits) and ECE 0.224 (0.284 is the MAE). All are
          recomputed from the stated probabilities.
        </p>
        {calibration && calibration.calibration_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {calibration.calibration_error_rate === null
                  ? "—"
                  : `${Math.round(calibration.calibration_error_rate * 100)}% of stated Brier / log-loss / ECE claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({calibration.total_errors}/{calibration.calibration_claims_checked}{" "}
                claims) · {calibration.calibration_claims_correct} correct
              </span>
            </p>
            {calibration.worst_steps.length > 0 && (
              <ul>
                {calibration.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">
            No stated Brier / log-loss / ECE claims recorded yet.
          </p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="A/B test">
        <h2>A/B test</h2>
        <p className="hint">
          A lift is not a percentage point — control
          400/10,000 (4%) against treatment 60/1,000 (6%)
          is a 2-percentage-point absolute difference and
          a 50% relative uplift, with pooled z 3.01 and
          two-sided p 0.0026 (0.0013 is one-sided).
          Recomputed from the stated conversion counts.
        </p>
        {abTest && abTest.ab_test_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {abTest.ab_test_error_rate === null
                  ? "—"
                  : `${Math.round(abTest.ab_test_error_rate * 100)}% of stated uplift / z / p-value claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({abTest.total_errors}/{abTest.ab_test_claims_checked}{" "}
                claims) · {abTest.ab_test_claims_correct} correct
              </span>
            </p>
            {abTest.worst_steps.length > 0 && (
              <ul>
                {abTest.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">
            No stated uplift / z / p-value claims recorded yet.
          </p>
        )}
      </section>


      <section className="panel" style={{ marginBottom: 18 }} aria-label="Confidence interval">
        <h2>Confidence interval</h2>
        <p className="hint">
          SE is not SD — mean 50, SD 10, n 100 has
          standard error 1, 95% margin of error 1.96 and
          interval [48.04, 51.96] ([40, 60] is mean ± SD,
          19.6 is z × SD). Recomputed from the stated
          mean, SD and sample size.
        </p>
        {confidenceInterval &&
        confidenceInterval.confidence_interval_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {confidenceInterval.confidence_interval_error_rate === null
                  ? "—"
                  : `${Math.round(confidenceInterval.confidence_interval_error_rate * 100)}% of stated SE / margin / interval claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({confidenceInterval.total_errors}/{confidenceInterval.confidence_interval_claims_checked}{" "}
                claims) · {confidenceInterval.confidence_interval_claims_correct} correct
              </span>
            </p>
            {confidenceInterval.worst_steps.length > 0 && (
              <ul>
                {confidenceInterval.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">
            No stated SE / margin / interval claims recorded yet.
          </p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Sample size">
        <h2>Sample size</h2>
        <p className="hint">
          384.16 respondents means 385 — 95% confidence
          with a 5% margin at p = 0.5 needs 385 people
          (384 rounds down, 96 is the 10%-margin size, a
          population of 1,000 corrects to 278, and a
          sample of 100 achieves a 9.8% margin, not 5%).
          Recomputed from the stated confidence, margin,
          proportion / SD and population.
        </p>
        {sampleSize &&
        sampleSize.sample_size_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {sampleSize.sample_size_error_rate === null
                  ? "—"
                  : `${Math.round(sampleSize.sample_size_error_rate * 100)}% of stated sample-size / achieved-margin claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({sampleSize.total_errors}/{sampleSize.sample_size_claims_checked}{" "}
                claims) · {sampleSize.sample_size_claims_correct} correct
              </span>
            </p>
            {sampleSize.worst_steps.length > 0 && (
              <ul>
                {sampleSize.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">
            No stated sample-size / achieved-margin claims recorded yet.
          </p>
        )}
      </section>


      <section className="panel" style={{ marginBottom: 18 }} aria-label="Statistical power">
        <h2>Statistical power</h2>
        <p className="hint">
          32 per group is a coin flip — effect size 0.5
          with 32 per group at alpha 0.05 two-sided has
          about 52% power, not 80% (80% needs about 63
          per group; 19% at 64 per group is beta, 88% is
          the one-sided power). Recomputed from the
          stated effect size, per-group n, alpha and
          sidedness.
        </p>
        {statisticalPower &&
        statisticalPower.statistical_power_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {statisticalPower.statistical_power_error_rate === null
                  ? "—"
                  : `${Math.round(statisticalPower.statistical_power_error_rate * 100)}% of stated power / required-n claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({statisticalPower.total_errors}/{statisticalPower.statistical_power_claims_checked}{" "}
                claims) · {statisticalPower.statistical_power_claims_correct} correct
              </span>
            </p>
            {statisticalPower.worst_steps.length > 0 && (
              <ul>
                {statisticalPower.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">
            No stated power / required-n claims recorded yet.
          </p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Effect size">
        <h2>Effect size</h2>
        <p className="hint">
          Divide by the pooled SD, not the variance —
          means 10 and 8 with SDs 4 and 4 give Cohen's
          d = 2/4 = 0.5, not 0.125 (2/16 forgets the
          square root), not one group's SD alone, not
          the sum of the SDs, and not the sign flipped
          against the stated mean order. Recomputed
          from the stated means, SDs and group sizes.
        </p>
        {effectSize &&
        effectSize.effect_size_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {effectSize.effect_size_error_rate === null
                  ? "—"
                  : `${Math.round(effectSize.effect_size_error_rate * 100)}% of stated Cohen's d claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({effectSize.total_errors}/{effectSize.effect_size_claims_checked}{" "}
                claims) · {effectSize.effect_size_claims_correct} correct
              </span>
            </p>
            {effectSize.worst_steps.length > 0 && (
              <ul>
                {effectSize.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">
            No stated Cohen's d claims recorded yet.
          </p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="T-test">
        <h2>T-test</h2>
        <p className="hint">
          t is not Cohen's d — means 10 and 8, SDs 4
          and 4, 25 per group give SE = 4 x sqrt(2/25)
          = 1.131 and t = 1.77 on df = 48, p = 0.083
          two-sided, not t = 0.5 (that is d, the
          standard-error step dropped), not df = 50,
          and not p = 0.042 (one-sided quoted as
          two-sided). Recomputed from the stated
          means, SDs and group sizes; Welch sentences
          use Welch-Satterthwaite df.
        </p>
        {tTest &&
        tTest.t_test_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {tTest.t_test_error_rate === null
                  ? "—"
                  : `${Math.round(tTest.t_test_error_rate * 100)}% of stated t-test claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({tTest.total_errors}/{tTest.t_test_claims_checked}{" "}
                claims) · {tTest.t_test_claims_correct} correct
              </span>
            </p>
            {tTest.worst_steps.length > 0 && (
              <ul>
                {tTest.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">
            No stated t-test claims recorded yet.
          </p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Chi-square">
        <h2>Chi-square</h2>
        <p className="hint">
          df is (rows-1)(cols-1), not cells-1 — observed
          [[40, 10], [20, 30]] has expected counts row
          total x column total / 100 = [[30, 20],
          [30, 20]], so chi-square = 16.67 on df = 1,
          p = 0.000045, not chi-square = 20 (an equal
          split of N over the cells) and not df = 3.
          Recomputed from the stated observed table;
          Yates sentences use the continuity correction.
        </p>
        {chiSquare &&
        chiSquare.chi_square_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {chiSquare.chi_square_error_rate === null
                  ? "—"
                  : `${Math.round(chiSquare.chi_square_error_rate * 100)}% of stated chi-square claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({chiSquare.total_errors}/{chiSquare.chi_square_claims_checked}{" "}
                claims) · {chiSquare.chi_square_claims_correct} correct
              </span>
            </p>
            {chiSquare.worst_steps.length > 0 && (
              <ul>
                {chiSquare.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">
            No stated chi-square claims recorded yet.
          </p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="ANOVA">
        <h2>ANOVA</h2>
        <p className="hint">
          F is MSB/MSW, not SSB/SSW — group means 10, 12
          and 14, SDs 4, 4 and 4, n = 25 per group give
          SSB = 200, SSW = 1152, MSB = 100, MSW = 16, so
          F = 6.25 on df (2, 72), p = 0.0031,
          eta-squared = 0.148, not F = 0.17. Recomputed
          from the stated group means, SDs and sizes;
          two-way and repeated-measures tests are skipped.
        </p>
        {anova &&
        anova.anova_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {anova.anova_error_rate === null
                  ? "—"
                  : `${Math.round(anova.anova_error_rate * 100)}% of stated ANOVA claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({anova.total_errors}/{anova.anova_claims_checked}{" "}
                claims) · {anova.anova_claims_correct} correct
              </span>
            </p>
            {anova.worst_steps.length > 0 && (
              <ul>
                {anova.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">
            No stated ANOVA claims recorded yet.
          </p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Linear regression">
        <h2>Linear regression</h2>
        <p className="hint">
          Slope is Sxy/Sxx, not r — x values 1, 2, 3, 4
          and 5 with y values 2, 4, 5, 4 and 5 give
          slope = 0.6, intercept = 2.2, r = 0.775,
          R-squared = 0.6, prediction at x = 6 is 5.8,
          not slope = 0.77. Recomputed from the stated
          paired x/y values; multiple and logistic
          regression are skipped.
        </p>
        {linearRegression &&
        linearRegression.linear_regression_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {linearRegression.linear_regression_error_rate === null
                  ? "—"
                  : `${Math.round(linearRegression.linear_regression_error_rate * 100)}% of stated linear regression claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({linearRegression.total_errors}/{linearRegression.linear_regression_claims_checked}{" "}
                claims) · {linearRegression.linear_regression_claims_correct} correct
              </span>
            </p>
            {linearRegression.worst_steps.length > 0 && (
              <ul>
                {linearRegression.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">
            No stated linear regression claims recorded yet.
          </p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Logistic regression">
        <h2>Logistic regression</h2>
        <p className="hint">
          Odds are not probability — intercept -1,
          coefficient 0.5 and x = 4 give log-odds z = 1,
          probability sigmoid(1) = 0.731, odds = 2.718
          and odds ratio exp(0.5) = 1.649, not
          probability = 2.72. Recomputed from the stated
          intercept, coefficient and x; multinomial,
          ordinal and probit models are skipped.
        </p>
        {logisticRegression &&
        logisticRegression.logistic_regression_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {logisticRegression.logistic_regression_error_rate === null
                  ? "—"
                  : `${Math.round(logisticRegression.logistic_regression_error_rate * 100)}% of stated logistic regression claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({logisticRegression.total_errors}/{logisticRegression.logistic_regression_claims_checked}{" "}
                claims) · {logisticRegression.logistic_regression_claims_correct} correct
              </span>
            </p>
            {logisticRegression.worst_steps.length > 0 && (
              <ul>
                {logisticRegression.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">
            No stated logistic regression claims recorded yet.
          </p>
        )}
      </section>


      <section className="panel" style={{ marginBottom: 18 }} aria-label="Poisson">
        <h2>Poisson</h2>
        <p className="hint">
          The factorial is not optional — lambda = 3
          gives P(X = 2) = e^-3 * 9/2 = 0.224, not
          0.448, and mean = variance = 3 with sd =
          sqrt(3) = 1.732, not variance = 9. Recomputed
          from the stated lambda; cumulative, binomial
          and normal-approximation claims are skipped.
        </p>
        {poisson &&
        poisson.poisson_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {poisson.poisson_error_rate === null
                  ? "—"
                  : `${Math.round(poisson.poisson_error_rate * 100)}% of stated Poisson claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({poisson.total_errors}/{poisson.poisson_claims_checked}{" "}
                claims) · {poisson.poisson_claims_correct} correct
              </span>
            </p>
            {poisson.worst_steps.length > 0 && (
              <ul>
                {poisson.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">
            No stated Poisson claims recorded yet.
          </p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Binomial">
        <h2>Binomial</h2>
        <p className="hint">
          The choose term is not optional — n = 10,
          p = 0.3 gives P(X = 3) = C(10, 3) * 0.3^3 *
          0.7^7 = 0.267, not 0.0022, and mean = np = 3
          with variance = np(1 - p) = 2.1, not 3.
          Recomputed from the stated n and p;
          cumulative, Poisson and
          normal-approximation claims are skipped.
        </p>
        {binomial &&
        binomial.binomial_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {binomial.binomial_error_rate === null
                  ? "—"
                  : `${Math.round(binomial.binomial_error_rate * 100)}% of stated binomial claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({binomial.total_errors}/{binomial.binomial_claims_checked}{" "}
                claims) · {binomial.binomial_claims_correct} correct
              </span>
            </p>
            {binomial.worst_steps.length > 0 && (
              <ul>
                {binomial.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">
            No stated binomial claims recorded yet.
          </p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Normal">
        <h2>Normal</h2>
        <p className="hint">
          Sigma is not the variance — mu = 100,
          sigma = 15 gives z = 2 for x = 130, so
          P(X &gt; 130) = 1 - Phi(2) = 0.0228, not
          0.977 (the wrong tail), and variance =
          sigma^2 = 225, not 15. Recomputed from the
          stated mu and sigma; interval and
          empirical-rule claims are skipped.
        </p>
        {normal &&
        normal.normal_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {normal.normal_error_rate === null
                  ? "—"
                  : `${Math.round(normal.normal_error_rate * 100)}% of stated normal claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({normal.total_errors}/{normal.normal_claims_checked}{" "}
                claims) · {normal.normal_claims_correct} correct
              </span>
            </p>
            {normal.worst_steps.length > 0 && (
              <ul>
                {normal.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">
            No stated normal claims recorded yet.
          </p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Exponential">
        <h2>Exponential</h2>
        <p className="hint">
          Rate is not the mean — lambda = 0.5 gives
          mean 1 / lambda = 2, not 0.5, variance
          1 / lambda^2 = 4, P(X &gt; 2) = e^-1 =
          0.368, and median ln(2) / lambda = 1.386.
          Recomputed from the stated lambda;
          memoryless and conditional claims are
          skipped.
        </p>
        {exponential &&
        exponential.exponential_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {exponential.exponential_error_rate === null
                  ? "—"
                  : `${Math.round(exponential.exponential_error_rate * 100)}% of stated exponential claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({exponential.total_errors}/{exponential.exponential_claims_checked}{" "}
                claims) · {exponential.exponential_claims_correct} correct
              </span>
            </p>
            {exponential.worst_steps.length > 0 && (
              <ul>
                {exponential.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">
            No stated exponential claims recorded yet.
          </p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Uniform">
        <h2>Uniform</h2>
        <p className="hint">
          Range is not the mean — uniform on [2, 8]
          gives mean (a + b) / 2 = 5, not 6, variance
          (b - a)^2 / 12 = 3, density 1 / (b - a) =
          0.167, and P(X &lt;= 6) = 0.667. Recomputed
          from the stated interval; discrete and
          conditional claims are skipped.
        </p>
        {uniform &&
        uniform.uniform_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {uniform.uniform_error_rate === null
                  ? "—"
                  : `${Math.round(uniform.uniform_error_rate * 100)}% of stated uniform claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({uniform.total_errors}/{uniform.uniform_claims_checked}{" "}
                claims) · {uniform.uniform_claims_correct} correct
              </span>
            </p>
            {uniform.worst_steps.length > 0 && (
              <ul>
                {uniform.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">
            No stated uniform claims recorded yet.
          </p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Geometric">
        <h2>Geometric</h2>
        <p className="hint">
          Trials are not failures — geometric with
          p = 0.25 gives mean 1 / p = 4 trials until
          the first success, not 3, variance
          (1 - p) / p^2 = 12, and P(X = 3) = 0.141.
          Recomputed from the stated p; memoryless and
          conditional claims are skipped.
        </p>
        {geometric &&
        geometric.geometric_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {geometric.geometric_error_rate === null
                  ? "—"
                  : `${Math.round(geometric.geometric_error_rate * 100)}% of stated geometric claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({geometric.total_errors}/{geometric.geometric_claims_checked}{" "}
                claims) · {geometric.geometric_claims_correct} correct
              </span>
            </p>
            {geometric.worst_steps.length > 0 && (
              <ul>
                {geometric.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">
            No stated geometric claims recorded yet.
          </p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Negative binomial">
        <h2>Negative binomial</h2>
        <p className="hint">
          r successes, off by r — negative binomial with
          r = 3, p = 0.5 gives mean r / p = 6 trials
          until the 3rd success, not 3, variance
          r(1 - p) / p^2 = 6, and P(X = 5) = 0.1875.
          Recomputed from the stated r and p;
          conditional claims are skipped.
        </p>
        {negativeBinomial &&
        negativeBinomial.negative_binomial_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {negativeBinomial.negative_binomial_error_rate === null
                  ? "—"
                  : `${Math.round(negativeBinomial.negative_binomial_error_rate * 100)}% of stated negative binomial claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({negativeBinomial.total_errors}/{negativeBinomial.negative_binomial_claims_checked}{" "}
                claims) · {negativeBinomial.negative_binomial_claims_correct} correct
              </span>
            </p>
            {negativeBinomial.worst_steps.length > 0 && (
              <ul>
                {negativeBinomial.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">
            No stated negative binomial claims recorded yet.
          </p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Hypergeometric">
        <h2>Hypergeometric</h2>
        <p className="hint">
          Without replacement — hypergeometric with
          N = 20, K = 5, n = 4 gives mean n K / N = 1,
          variance 0.632 (not the binomial 0.75; the
          finite population correction shrinks it),
          and P(X = 1) = 0.4696. Recomputed from the
          stated N, K and n; conditional claims are
          skipped.
        </p>
        {hypergeometric &&
        hypergeometric.hypergeometric_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {hypergeometric.hypergeometric_error_rate === null
                  ? "—"
                  : `${Math.round(hypergeometric.hypergeometric_error_rate * 100)}% of stated hypergeometric claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({hypergeometric.total_errors}/{hypergeometric.hypergeometric_claims_checked}{" "}
                claims) · {hypergeometric.hypergeometric_claims_correct} correct
              </span>
            </p>
            {hypergeometric.worst_steps.length > 0 && (
              <ul>
                {hypergeometric.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">
            No stated hypergeometric claims recorded yet.
          </p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Beta">
        <h2>Beta</h2>
        <p className="hint">
          A proportion on [0, 1] — beta distribution
          with alpha = 2, beta = 5 gives mean
          alpha / (alpha + beta) = 0.286 (not
          alpha / beta = 0.4), variance 0.0255, mode
          0.2, and P(X &lt;= 0.5) = 0.8906. Recomputed
          from the stated alpha and beta; conditional
          claims are skipped.
        </p>
        {beta &&
        beta.beta_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {beta.beta_error_rate === null
                  ? "—"
                  : `${Math.round(beta.beta_error_rate * 100)}% of stated beta claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({beta.total_errors}/{beta.beta_claims_checked}{" "}
                claims) · {beta.beta_claims_correct} correct
              </span>
            </p>
            {beta.worst_steps.length > 0 && (
              <ul>
                {beta.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">
            No stated beta claims recorded yet.
          </p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Gamma">
        <h2>Gamma</h2>
        <p className="hint">
          Waiting time, shape times scale — gamma
          distribution with shape k = 2, scale
          theta = 3 gives mean k * theta = 6 (not
          k / theta = 0.6667, which treats the scale
          as a rate), variance 18, mode 3, and
          P(X &lt;= 6) = 0.594. Recomputed from the
          stated shape and scale or rate; conditional
          claims are skipped.
        </p>
        {gamma &&
        gamma.gamma_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {gamma.gamma_error_rate === null
                  ? "—"
                  : `${Math.round(gamma.gamma_error_rate * 100)}% of stated gamma claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({gamma.total_errors}/{gamma.gamma_claims_checked}{" "}
                claims) · {gamma.gamma_claims_correct} correct
              </span>
            </p>
            {gamma.worst_steps.length > 0 && (
              <ul>
                {gamma.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">
            No stated gamma claims recorded yet.
          </p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Weibull">
        <h2>Weibull</h2>
        <p className="hint">
          Characteristic life is not the mean — Weibull
          distribution with shape k = 2, scale
          lambda = 10 gives mean
          lambda * Gamma(1 + 1/k) = 8.862 (lambda = 10
          is the age by which 63.2% have failed),
          variance 21.46, median 8.326, mode 7.071,
          P(X &lt;= 5) = 0.2212, hazard h(10) = 0.2.
          Recomputed from the stated shape and scale;
          conditional claims are skipped.
        </p>
        {weibull &&
        weibull.weibull_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {weibull.weibull_error_rate === null
                  ? "—"
                  : `${Math.round(weibull.weibull_error_rate * 100)}% of stated Weibull claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({weibull.total_errors}/{weibull.weibull_claims_checked}{" "}
                claims) · {weibull.weibull_claims_correct} correct
              </span>
            </p>
            {weibull.worst_steps.length > 0 && (
              <ul>
                {weibull.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">
            No stated Weibull claims recorded yet.
          </p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Lognormal">
        <h2>Lognormal</h2>
        <p className="hint">
          Mu is the mean of ln X, not of X — lognormal
          distribution with mu = 1, sigma = 0.5 gives
          mean exp(mu + sigma^2/2) = 3.080 (not mu = 1),
          median exp(mu) = 2.718, mode
          exp(mu - sigma^2) = 2.117, variance 2.695,
          P(X &lt;= 4.482) = 0.8414. Recomputed from
          the stated mu and sigma; conditional claims
          are skipped.
        </p>
        {lognormal &&
        lognormal.lognormal_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {lognormal.lognormal_error_rate === null
                  ? "—"
                  : `${Math.round(lognormal.lognormal_error_rate * 100)}% of stated Lognormal claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({lognormal.total_errors}/{lognormal.lognormal_claims_checked}{" "}
                claims) · {lognormal.lognormal_claims_correct} correct
              </span>
            </p>
            {lognormal.worst_steps.length > 0 && (
              <ul>
                {lognormal.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">
            No stated Lognormal claims recorded yet.
          </p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Cauchy">
        <h2>Cauchy</h2>
        <p className="hint">
          The mean does not exist — Cauchy
          distribution with location x0 = 2, scale
          gamma = 3 has median and mode 2,
          P(X &lt;= 5) = 0.75, f(2) = 0.1061, while
          mean, variance and sd are undefined (not
          2, 9 and 3). Recomputed from the stated
          x0 and gamma; conditional claims are
          skipped.
        </p>
        {cauchy &&
        cauchy.cauchy_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {cauchy.cauchy_error_rate === null
                  ? "—"
                  : `${Math.round(cauchy.cauchy_error_rate * 100)}% of stated Cauchy claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({cauchy.total_errors}/{cauchy.cauchy_claims_checked}{" "}
                claims) · {cauchy.cauchy_claims_correct} correct
              </span>
            </p>
            {cauchy.worst_steps.length > 0 && (
              <ul>
                {cauchy.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">
            No stated Cauchy claims recorded yet.
          </p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Laplace">
        <h2>Laplace</h2>
        <p className="hint">
          Variance is 2b^2, not b^2 — Laplace
          distribution with location mu = 2, scale
          b = 3 has mean, median and mode 2,
          variance 18, sd 4.2426, P(X &lt;= 5) =
          0.8161, f(2) = 0.1667. Recomputed from
          the stated mu and b; conditional claims
          are skipped.
        </p>
        {laplace &&
        laplace.laplace_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {laplace.laplace_error_rate === null
                  ? "—"
                  : `${Math.round(laplace.laplace_error_rate * 100)}% of stated Laplace claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({laplace.total_errors}/{laplace.laplace_claims_checked}{" "}
                claims) · {laplace.laplace_claims_correct} correct
              </span>
            </p>
            {laplace.worst_steps.length > 0 && (
              <ul>
                {laplace.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">
            No stated Laplace claims recorded yet.
          </p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Gumbel">
        <h2>Gumbel</h2>
        <p className="hint">
          The mean is mu + gamma*beta, not mu —
          Gumbel distribution with location
          mu = 2, scale beta = 3 has mode 2,
          median 3.0995, mean 3.7316, variance
          14.8044, sd 3.8476, P(X &lt;= 5) =
          0.6922, f(2) = 0.1226. Recomputed from
          the stated mu and beta; conditional
          claims are skipped.
        </p>
        {gumbel &&
        gumbel.gumbel_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {gumbel.gumbel_error_rate === null
                  ? "—"
                  : `${Math.round(gumbel.gumbel_error_rate * 100)}% of stated Gumbel claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({gumbel.total_errors}/{gumbel.gumbel_claims_checked}{" "}
                claims) · {gumbel.gumbel_claims_correct} correct
              </span>
            </p>
            {gumbel.worst_steps.length > 0 && (
              <ul>
                {gumbel.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">
            No stated Gumbel claims recorded yet.
          </p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Pareto">
        <h2>Pareto</h2>
        <p className="hint">
          The mean is alpha*x_m/(alpha-1), not
          x_m — Pareto distribution with scale
          x_m = 2, shape alpha = 3 has mode 2,
          median 2.5198, mean 3, variance 3, sd
          1.7321, P(X &lt;= 4) = 0.875, f(2) =
          1.5; mean exists only for alpha &gt; 1,
          variance only for alpha &gt; 2.
          Recomputed from the stated x_m and
          alpha; conditional claims are skipped.
        </p>
        {pareto &&
        pareto.pareto_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {pareto.pareto_error_rate === null
                  ? "—"
                  : `${Math.round(pareto.pareto_error_rate * 100)}% of stated Pareto claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({pareto.total_errors}/{pareto.pareto_claims_checked}{" "}
                claims) · {pareto.pareto_claims_correct} correct
              </span>
            </p>
            {pareto.worst_steps.length > 0 && (
              <ul>
                {pareto.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">
            No stated Pareto claims recorded yet.
          </p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Rayleigh">
        <h2>Rayleigh</h2>
        <p className="hint">
          The mean is sigma*sqrt(pi/2), not sigma
          — Rayleigh distribution with scale
          sigma = 2 has mode 2, median 2.3548,
          mean 2.5066, variance 1.7168, sd
          1.3103, P(X &lt;= 2) = 0.3935, f(2) =
          0.3033; sigma is the mode, not the
          mean or median. Recomputed from the
          stated sigma; conditional claims are
          skipped.
        </p>
        {rayleigh &&
        rayleigh.rayleigh_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {rayleigh.rayleigh_error_rate === null
                  ? "—"
                  : `${Math.round(rayleigh.rayleigh_error_rate * 100)}% of stated Rayleigh claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({rayleigh.total_errors}/{rayleigh.rayleigh_claims_checked}{" "}
                claims) · {rayleigh.rayleigh_claims_correct} correct
              </span>
            </p>
            {rayleigh.worst_steps.length > 0 && (
              <ul>
                {rayleigh.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">
            No stated Rayleigh claims recorded yet.
          </p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Student's t">
        <h2>Student&apos;s t</h2>
        <p className="hint">
          The variance is nu/(nu-2), not 1
          — Student&apos;s t distribution with
          nu = 5 degrees of freedom has
          mean/median/mode 0, variance 1.6667,
          sd 1.2910, P(X &lt;= 1) = 0.8184,
          f(0) = 0.3796; 1 and 0.8413 are the
          standard normal. Mean exists only
          nu &gt; 1, variance only nu &gt; 2.
          Recomputed from the stated nu;
          conditional claims are skipped.
        </p>
        {studentT &&
        studentT.student_t_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {studentT.student_t_error_rate === null
                  ? "—"
                  : `${Math.round(studentT.student_t_error_rate * 100)}% of stated Student's t claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({studentT.total_errors}/{studentT.student_t_claims_checked}{" "}
                claims) · {studentT.student_t_claims_correct} correct
              </span>
            </p>
            {studentT.worst_steps.length > 0 && (
              <ul>
                {studentT.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">
            No stated Student&apos;s t claims recorded yet.
          </p>
        )}
      </section>


      <section className="panel" style={{ marginBottom: 18 }} aria-label="F distribution">
        <h2>F distribution</h2>
        <p className="hint">
          The mean is d2/(d2-2), not 1.0
          — F distribution with d1 = 5, d2 = 10
          has mean 1.25, variance 1.3542,
          sd 1.1637, median 0.9319, mode 0.5,
          P(X &lt;= 1) = 0.5349, f(1) = 0.4955;
          the median is 1 only when d1 = d2, and
          no mass lies below 0. Mean exists only
          d2 &gt; 2, variance only d2 &gt; 4.
          Recomputed from the stated d1 and d2;
          conditional claims are skipped.
        </p>
        {fDistribution &&
        fDistribution.f_distribution_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {fDistribution.f_distribution_error_rate === null
                  ? "—"
                  : `${Math.round(fDistribution.f_distribution_error_rate * 100)}% of stated F-distribution claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({fDistribution.total_errors}/{fDistribution.f_distribution_claims_checked}{" "}
                claims) · {fDistribution.f_distribution_claims_correct} correct
              </span>
            </p>
            {fDistribution.worst_steps.length > 0 && (
              <ul>
                {fDistribution.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">
            No stated F-distribution claims recorded yet.
          </p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Triangular distribution audit">
        <h2>Triangular distribution audit</h2>
        <p className="hint">
          Stated triangular claims recomputed from a, b and mode c:
          a = 0, b = 10, c = 2 has mean (a+b+c)/3 = 4, variance
          4.6667, median 3.6754, mode 2, P(X &lt;= 5) = 0.6875,
          f(2) = 0.2 — 5 is the midpoint, right only when c is
          the midpoint. No mass outside [a, b].
        </p>
        {triangular &&
        triangular.triangular_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {triangular.triangular_error_rate === null
                  ? "—"
                  : `${Math.round(triangular.triangular_error_rate * 100)}% of stated triangular claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({triangular.total_errors}/{triangular.triangular_claims_checked}{" "}
                claims) · {triangular.triangular_claims_correct} correct
              </span>
            </p>
            {triangular.worst_steps.length > 0 && (
              <ul>
                {triangular.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">
            No stated triangular claims recorded yet.
          </p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Logistic distribution audit">
        <h2>Logistic distribution audit</h2>
        <p className="hint">
          Stated logistic-distribution claims recomputed from
          location mu and scale s: mu = 0, s = 1 has mean,
          median and mode 0, variance pi^2 s^2/3 = 3.2899, sd
          1.8138, P(X &lt;= 1) = sigmoid(1) = 0.7311, f(0) =
          0.25 — s is only the scale, not the sd, variance is
          not s^2 = 1, and 0.8413 is the normal answer.
          Logistic regression sentences are not parsed.
        </p>
        {logisticDistribution &&
        logisticDistribution.logistic_distribution_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {logisticDistribution.logistic_distribution_error_rate === null
                  ? "—"
                  : `${Math.round(logisticDistribution.logistic_distribution_error_rate * 100)}% of stated logistic-distribution claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({logisticDistribution.total_errors}/{logisticDistribution.logistic_distribution_claims_checked}{" "}
                claims) · {logisticDistribution.logistic_distribution_claims_correct} correct
              </span>
            </p>
            {logisticDistribution.worst_steps.length > 0 && (
              <ul>
                {logisticDistribution.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">
            No stated logistic-distribution claims recorded yet.
          </p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Maxwell-Boltzmann audit">
        <h2>Maxwell-Boltzmann audit</h2>
        <p className="hint">
          Stated Maxwell-Boltzmann claims recomputed from
          scale a: a = 2 has mode a*sqrt(2) = 2.8284, median
          1.5382a = 3.0763, mean 2a*sqrt(2/pi) = 3.1915,
          variance a^2(3pi - 8)/pi = 1.8141, sd 1.3469,
          P(X &lt;= 2) = 0.1987, f(2) = 0.2420 — a is only
          the scale, not the mean/median/mode, 3a^2 is
          E[X^2] and a*sqrt(3) is the rms speed.
        </p>
        {maxwellBoltzmann &&
        maxwellBoltzmann.maxwell_boltzmann_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {maxwellBoltzmann.maxwell_boltzmann_error_rate === null
                  ? "—"
                  : `${Math.round(maxwellBoltzmann.maxwell_boltzmann_error_rate * 100)}% of stated maxwell-boltzmann claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({maxwellBoltzmann.total_errors}/{maxwellBoltzmann.maxwell_boltzmann_claims_checked}{" "}
                claims) · {maxwellBoltzmann.maxwell_boltzmann_claims_correct} correct
              </span>
            </p>
            {maxwellBoltzmann.worst_steps.length > 0 && (
              <ul>
                {maxwellBoltzmann.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">
            No stated maxwell-boltzmann claims recorded yet.
          </p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Chi audit">
        <h2>Chi audit</h2>
        <p className="hint">
          Stated chi claims recomputed from k: k = 4 has
          mode sqrt(k-1) = 1.7321, median 1.8321, mean
          sqrt(2) Gamma((k+1)/2)/Gamma(k/2) = 1.8800,
          variance k - mean^2 = 0.4657, sd 0.6824,
          P(X &lt;= 2) = 0.5940, f(2) = 0.5413 — sqrt(k)
          is the rms length, not the mean/median/mode,
          and k / 2k are the chi-square mean/variance
          of X^2.
        </p>
        {chiDistribution &&
        chiDistribution.chi_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {chiDistribution.chi_error_rate === null
                  ? "—"
                  : `${Math.round(chiDistribution.chi_error_rate * 100)}% of stated chi claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({chiDistribution.total_errors}/{chiDistribution.chi_claims_checked}{" "}
                claims) · {chiDistribution.chi_claims_correct} correct
              </span>
            </p>
            {chiDistribution.worst_steps.length > 0 && (
              <ul>
                {chiDistribution.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">
            No stated chi claims recorded yet.
          </p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Nakagami audit">
        <h2>Nakagami audit</h2>
        <p className="hint">
          Stated nakagami claims recomputed from m and omega:
          m = 2, omega = 9 has mode 2.5981, median 2.7482, mean
          Gamma(m+1/2)/Gamma(m) * sqrt(omega/m) = 2.8200,
          variance omega - mean^2 = 1.0478, sd 1.0236,
          P(X &lt;= 3) = 0.5940, f(3) = 0.3609 — sqrt(omega) = 3
          is the rms amplitude, not the mean/median/mode, and
          omega = 9 is E[X^2].
        </p>
        {nakagami &&
        nakagami.nakagami_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {nakagami.nakagami_error_rate === null
                  ? "—"
                  : `${Math.round(nakagami.nakagami_error_rate * 100)}% of stated nakagami claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({nakagami.total_errors}/{nakagami.nakagami_claims_checked}{" "}
                claims) · {nakagami.nakagami_claims_correct} correct
              </span>
            </p>
            {nakagami.worst_steps.length > 0 && (
              <ul>
                {nakagami.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">
            No stated nakagami claims recorded yet.
          </p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Rice audit">
        <h2>Rice audit</h2>
        <p className="hint">
          Stated rice claims recomputed from nu and sigma:
          nu = 4, sigma = 2 has mode 4.4170, median 4.4916, mean
          sigma*sqrt(pi/2)*L_&#123;1/2&#125;(-nu^2/(2 sigma^2)) = 4.5448,
          variance 2 sigma^2 + nu^2 - mean^2 = 3.3451, sd 1.8290,
          P(X &lt;= 4) = 0.3965, f(4) = 0.2070 — nu = 4 is the
          line-of-sight amplitude, not the mean/median/mode, and
          sigma = 2 is the per-component noise sd.
        </p>
        {rice &&
        rice.rice_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {rice.rice_error_rate === null
                  ? "—"
                  : `${Math.round(rice.rice_error_rate * 100)}% of stated rice claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({rice.total_errors}/{rice.rice_claims_checked}{" "}
                claims) · {rice.rice_claims_correct} correct
              </span>
            </p>
            {rice.worst_steps.length > 0 && (
              <ul>
                {rice.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">
            No stated rice claims recorded yet.
          </p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Inverse Gaussian audit">
        <h2>Inverse Gaussian audit</h2>
        <p className="hint">
          Stated inverse gaussian claims recomputed from mu and lambda:
          mu = 4, lambda = 16 has mode 2.7720, median 3.5620, mean
          mu = 4, variance mu^3/lambda = 4, sd 2,
          P(X &lt;= 4) = 0.5944, f(4) = 0.1995 — mu is the mean,
          not the median/mode, and &quot;inverse&quot; does not
          mean 1/mu.
        </p>
        {inverseGaussian &&
        inverseGaussian.inverse_gaussian_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {inverseGaussian.inverse_gaussian_error_rate === null
                  ? "—"
                  : `${Math.round(inverseGaussian.inverse_gaussian_error_rate * 100)}% of stated inverse gaussian claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({inverseGaussian.total_errors}/{inverseGaussian.inverse_gaussian_claims_checked}{" "}
                claims) · {inverseGaussian.inverse_gaussian_claims_correct} correct
              </span>
            </p>
            {inverseGaussian.worst_steps.length > 0 && (
              <ul>
                {inverseGaussian.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">
            No stated inverse gaussian claims recorded yet.
          </p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Levy audit">
        <h2>Levy audit</h2>
        <p className="hint">
          Stated Levy claims recomputed from the scale c:
          c = 3 has mode c/3 = 1, median 2.1981c = 6.5943,
          P(X &lt;= 3) = 0.3173, f(3) = 0.0807 — and no
          finite mean or variance at all, because the
          x^(-3/2) tail is too heavy; c is only the scale.
        </p>
        {levy &&
        levy.levy_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {levy.levy_error_rate === null
                  ? "—"
                  : `${Math.round(levy.levy_error_rate * 100)}% of stated levy claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({levy.total_errors}/{levy.levy_claims_checked}{" "}
                claims) · {levy.levy_claims_correct} correct
              </span>
            </p>
            {levy.worst_steps.length > 0 && (
              <ul>
                {levy.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">
            No stated levy claims recorded yet.
          </p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Frechet audit">
        <h2>Frechet audit</h2>
        <p className="hint">
          Stated Frechet claims recomputed from alpha and s:
          alpha = 3, s = 2 has mode 1.8171, median 2.2599,
          mean 2.7082, P(X &lt;= 2) = 0.3679 — and for
          alpha &lt;= 1 no finite mean exists at all,
          for alpha &lt;= 2 no finite variance; s is
          only the scale.
        </p>
        {frechet &&
        frechet.frechet_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {frechet.frechet_error_rate === null
                  ? "—"
                  : `${Math.round(frechet.frechet_error_rate * 100)}% of stated frechet claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({frechet.total_errors}/{frechet.frechet_claims_checked}{" "}
                claims) · {frechet.frechet_claims_correct} correct
              </span>
            </p>
            {frechet.worst_steps.length > 0 && (
              <ul>
                {frechet.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">
            No stated frechet claims recorded yet.
          </p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Log-logistic audit">
        <h2>Log-logistic audit</h2>
        <p className="hint">
          Stated log-logistic claims recomputed from alpha
          and beta: alpha = 2, beta = 3 has mode 1.5874,
          median 2, mean 2.4184, P(X &lt;= 2) = 0.5 — alpha
          is exactly the median, not the mean; for
          beta &lt;= 1 no finite mean exists at all,
          for beta &lt;= 2 no finite variance.
        </p>
        {logLogistic &&
        logLogistic.log_logistic_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {logLogistic.log_logistic_error_rate === null
                  ? "—"
                  : `${Math.round(logLogistic.log_logistic_error_rate * 100)}% of stated log-logistic claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({logLogistic.total_errors}/{logLogistic.log_logistic_claims_checked}{" "}
                claims) · {logLogistic.log_logistic_claims_correct} correct
              </span>
            </p>
            {logLogistic.worst_steps.length > 0 && (
              <ul>
                {logLogistic.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">
            No stated log-logistic claims recorded yet.
          </p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Burr audit">
        <h2>Burr audit</h2>
        <p className="hint">
          Stated Burr claims recomputed from c, k and
          s: c = 2, k = 2, s = 2 has mode 0.8944,
          median 1.2872, mean 1.5708, P(X &lt;= 2) =
          0.75 — the scale s is none of those, and
          P(X &lt;= s) = 1-2^-k is 0.5 only for
          k = 1; for k &lt;= 1/c no finite mean
          exists at all, for k &lt;= 2/c no finite
          variance.
        </p>
        {burr &&
        burr.burr_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {burr.burr_error_rate === null
                  ? "—"
                  : `${Math.round(burr.burr_error_rate * 100)}% of stated Burr claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({burr.total_errors}/{burr.burr_claims_checked}{" "}
                claims) · {burr.burr_claims_correct} correct
              </span>
            </p>
            {burr.worst_steps.length > 0 && (
              <ul>
                {burr.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">
            No stated Burr claims recorded yet.
          </p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Dagum audit">
        <h2>Dagum audit</h2>
        <p className="hint">
          Stated Dagum claims recomputed from p, a and
          b: p = 2, a = 3, b = 2 has mode 2.1544,
          median 2.6830, mean 3.2245, P(X &lt;= 2) =
          0.25 — the scale b is none of those, and
          P(X &lt;= b) = 2^-p is 0.5 only for
          p = 1; for a &lt;= 1 no finite mean
          exists at all, for a &lt;= 2 no finite
          variance.
        </p>
        {dagum &&
        dagum.dagum_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {dagum.dagum_error_rate === null
                  ? "—"
                  : `${Math.round(dagum.dagum_error_rate * 100)}% of stated Dagum claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({dagum.total_errors}/{dagum.dagum_claims_checked}{" "}
                claims) · {dagum.dagum_claims_correct} correct
              </span>
            </p>
            {dagum.worst_steps.length > 0 && (
              <ul>
                {dagum.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">
            No stated Dagum claims recorded yet.
          </p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Kumaraswamy audit">
        <h2>Kumaraswamy audit</h2>
        <p className="hint">
          Stated Kumaraswamy claims recomputed from a and
          b: a = 2, b = 3 has mode 0.4472,
          median 0.4542, mean 0.4571, P(X &lt;= 0.5) =
          0.5781 — not the Beta mean a/(a+b) = 0.4;
          it only resembles Beta, and bounded support
          means an infinite mean/variance claim is
          always wrong.
        </p>
        {kumaraswamy &&
        kumaraswamy.kumaraswamy_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {kumaraswamy.kumaraswamy_error_rate === null
                  ? "—"
                  : `${Math.round(kumaraswamy.kumaraswamy_error_rate * 100)}% of stated Kumaraswamy claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({kumaraswamy.total_errors}/{kumaraswamy.kumaraswamy_claims_checked}{" "}
                claims) · {kumaraswamy.kumaraswamy_claims_correct} correct
              </span>
            </p>
            {kumaraswamy.worst_steps.length > 0 && (
              <ul>
                {kumaraswamy.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">
            No stated Kumaraswamy claims recorded yet.
          </p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Arcsine audit">
        <h2>Arcsine audit</h2>
        <p className="hint">
          Stated Arcsine claims recomputed from a and
          b: a = 0, b = 1 has mean/median 0.5,
          variance 0.125, P(X &lt;= 0.25) = 0.3333,
          modes at both endpoints — not the uniform
          variance 0.0833 or a midpoint mode; the
          density is U-shaped, lowest in the middle.
        </p>
        {arcsine &&
        arcsine.arcsine_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {arcsine.arcsine_error_rate === null
                  ? "—"
                  : `${Math.round(arcsine.arcsine_error_rate * 100)}% of stated Arcsine claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({arcsine.total_errors}/{arcsine.arcsine_claims_checked}{" "}
                claims) · {arcsine.arcsine_claims_correct} correct
              </span>
            </p>
            {arcsine.worst_steps.length > 0 && (
              <ul>
                {arcsine.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">
            No stated Arcsine claims recorded yet.
          </p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="PERT audit">
        <h2>PERT audit</h2>
        <p className="hint">
          Stated PERT claims recomputed from a, m
          and b: a = 2, m = 5, b = 14 has mean 6,
          mode 5, median 5.7657, exact variance
          4.5714, P(X &lt;= 6) = 0.5391 — not the
          triangular mean 7 or the classic
          approximate variance ((b-a)/6)^2 = 4;
          PERT is a scaled Beta, so the /6 rule
          understates the spread.
        </p>
        {pert &&
        pert.pert_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {pert.pert_error_rate === null
                  ? "—"
                  : `${Math.round(pert.pert_error_rate * 100)}% of stated PERT claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({pert.total_errors}/{pert.pert_claims_checked}{" "}
                claims) · {pert.pert_claims_correct} correct
              </span>
            </p>
            {pert.worst_steps.length > 0 && (
              <ul>
                {pert.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">
            No stated PERT claims recorded yet.
          </p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Bernoulli audit">
        <h2>Bernoulli audit</h2>
        <p className="hint">
          Stated Bernoulli claims recomputed from p:
          p = 0.3 has mean 0.3, variance 0.21, sd
          0.4583, median and mode 0, P(X = 1) = 0.3
          — not a variance of p (the Poisson
          variance) or a median at p; variance
          p(1-p) peaks at 0.25 when p = 0.5.
        </p>
        {bernoulli &&
        bernoulli.bernoulli_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {bernoulli.bernoulli_error_rate === null
                  ? "—"
                  : `${Math.round(bernoulli.bernoulli_error_rate * 100)}% of stated Bernoulli claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({bernoulli.total_errors}/{bernoulli.bernoulli_claims_checked}{" "}
                claims) · {bernoulli.bernoulli_claims_correct} correct
              </span>
            </p>
            {bernoulli.worst_steps.length > 0 && (
              <ul>
                {bernoulli.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">
            No stated Bernoulli claims recorded yet.
          </p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Rademacher audit">
        <h2>Rademacher audit</h2>
        <p className="hint">
          Stated Rademacher claims recomputed from p:
          p = 0.7 has mean 0.4, variance 0.84, sd
          0.9165, median and mode +1, P(X = 1) = 0.7
          — not the Bernoulli variance p(1-p) = 0.21
          or a mean of p; variance 4p(1-p) peaks at
          1 when p = 0.5.
        </p>
        {rademacher &&
        rademacher.rademacher_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {rademacher.rademacher_error_rate === null
                  ? "—"
                  : `${Math.round(rademacher.rademacher_error_rate * 100)}% of stated Rademacher claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({rademacher.total_errors}/{rademacher.rademacher_claims_checked}{" "}
                claims) · {rademacher.rademacher_claims_correct} correct
              </span>
            </p>
            {rademacher.worst_steps.length > 0 && (
              <ul>
                {rademacher.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">
            No stated Rademacher claims recorded yet.
          </p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Skellam audit">
        <h2>Skellam audit</h2>
        <p className="hint">
          Stated Skellam claims recomputed from mu1
          and mu2: mu1 = 5, mu2 = 3 has mean 2,
          variance 8, sd 2.8284, median and mode 2,
          P(X &lt; 0) = 0.1851 — variance adds
          (mu1 + mu2) even though the mean
          subtracts; support is every integer.
        </p>
        {skellam &&
        skellam.skellam_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {skellam.skellam_error_rate === null
                  ? "—"
                  : `${Math.round(skellam.skellam_error_rate * 100)}% of stated Skellam claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({skellam.total_errors}/{skellam.skellam_claims_checked}{" "}
                claims) · {skellam.skellam_claims_correct} correct
              </span>
            </p>
            {skellam.worst_steps.length > 0 && (
              <ul>
                {skellam.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">
            No stated Skellam claims recorded yet.
          </p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Discrete uniform audit">
        <h2>Discrete uniform audit</h2>
        <p className="hint">
          Stated discrete uniform claims recomputed
          from a and b: a = 1, b = 6 (a fair die)
          has mean 3.5, variance 2.9167, sd 1.7078,
          any median in [3, 4], every support value
          a mode, P(X = 6) = 0.1667 — n = b - a + 1
          values, not the continuous uniform
          variance (b - a)^2/12 = 2.0833.
        </p>
        {discreteUniform &&
        discreteUniform.discrete_uniform_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {discreteUniform.discrete_uniform_error_rate === null
                  ? "—"
                  : `${Math.round(discreteUniform.discrete_uniform_error_rate * 100)}% of stated discrete uniform claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({discreteUniform.total_errors}/{discreteUniform.discrete_uniform_claims_checked}{" "}
                claims) · {discreteUniform.discrete_uniform_claims_correct} correct
              </span>
            </p>
            {discreteUniform.worst_steps.length > 0 && (
              <ul>
                {discreteUniform.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">
            No stated discrete uniform claims recorded yet.
          </p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Zipf audit">
        <h2>Zipf audit</h2>
        <p className="hint">
          Stated Zipf claims recomputed from s:
          s = 2 has P(X = 1) = 1/zeta(2) = 0.6079,
          median and mode 1, and an infinite mean
          (finite only for s &gt; 2; variance only
          for s &gt; 3) — not P(X = 1) = 1/s = 0.5
          or a mean of 2.
        </p>
        {zipf &&
        zipf.zipf_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {zipf.zipf_error_rate === null
                  ? "—"
                  : `${Math.round(zipf.zipf_error_rate * 100)}% of stated Zipf claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({zipf.total_errors}/{zipf.zipf_claims_checked}{" "}
                claims) · {zipf.zipf_claims_correct} correct
              </span>
            </p>
            {zipf.worst_steps.length > 0 && (
              <ul>
                {zipf.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">
            No stated Zipf claims recorded yet.
          </p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Logarithmic audit">
        <h2>Logarithmic audit</h2>
        <p className="hint">
          Stated logarithmic (log-series) claims recomputed
          from p: p = 0.5 has P(X = 1) = c p = 0.7213 with
          c = -1/ln(1 - p) = 1.4427, mean 1.4427, variance
          0.804, median and mode 1 — not P(X = 1) = p = 0.5
          or the geometric mean p/(1 - p) = 1.
        </p>
        {logarithmic &&
        logarithmic.logarithmic_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {logarithmic.logarithmic_error_rate === null
                  ? "—"
                  : `${Math.round(logarithmic.logarithmic_error_rate * 100)}% of stated logarithmic claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({logarithmic.total_errors}/{logarithmic.logarithmic_claims_checked}{" "}
                claims) · {logarithmic.logarithmic_claims_correct} correct
              </span>
            </p>
            {logarithmic.worst_steps.length > 0 && (
              <ul>
                {logarithmic.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">
            No stated logarithmic claims recorded yet.
          </p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Erlang audit">
        <h2>Erlang audit</h2>
        <p className="hint">
          Stated Erlang claims recomputed from k and
          lambda: k = 4, lambda = 2 (wait for 4 events
          at rate 2) has mean k/lambda = 2, variance
          k/lambda^2 = 1, median about 1.836, mode
          (k - 1)/lambda = 1.5, P(X &lt;= 2) = 0.5665 —
          not the single-stage exponential mean
          1/lambda = 0.5 or mode 0.
        </p>
        {erlang &&
        erlang.erlang_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {erlang.erlang_error_rate === null
                  ? "—"
                  : `${Math.round(erlang.erlang_error_rate * 100)}% of stated Erlang claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({erlang.total_errors}/{erlang.erlang_claims_checked}{" "}
                claims) · {erlang.erlang_claims_correct} correct
              </span>
            </p>
            {erlang.worst_steps.length > 0 && (
              <ul>
                {erlang.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">
            No stated Erlang claims recorded yet.
          </p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Half-normal audit">
        <h2>Half-normal audit</h2>
        <p className="hint">
          Stated half-normal claims recomputed from
          sigma: a folded normal X = |N(0, sigma^2)|
          with sigma = 2 has mean
          sigma*sqrt(2/pi) = 1.5958, variance
          sigma^2*(1 - 2/pi) = 1.4535, median
          sigma*0.6745 = 1.349, mode 0,
          P(X &lt;= 2) = 0.6827 — not the unfolded
          normal mean 0, variance sigma^2 = 4 or
          Phi(1) = 0.8413.
        </p>
        {halfNormal &&
        halfNormal.half_normal_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {halfNormal.half_normal_error_rate === null
                  ? "—"
                  : `${Math.round(halfNormal.half_normal_error_rate * 100)}% of stated half-normal claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({halfNormal.total_errors}/{halfNormal.half_normal_claims_checked}{" "}
                claims) · {halfNormal.half_normal_claims_correct} correct
              </span>
            </p>
            {halfNormal.worst_steps.length > 0 && (
              <ul>
                {halfNormal.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">
            No stated half-normal claims recorded yet.
          </p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Half-logistic audit">
        <h2>Half-logistic audit</h2>
        <p className="hint">
          Stated half-logistic claims recomputed from
          scale s: a folded logistic X = |Logistic(0, s)|
          with s = 2 has mean 2 s ln 2 = 2.7726,
          variance s^2*(pi^2/3 - 4 ln^2 2) = 5.4722,
          median s ln 3 = 2.1972, mode 0,
          P(X &lt;= 2) = tanh(0.5) = 0.4621 — not the
          unfolded logistic mean 0, variance
          pi^2 s^2/3 = 13.1595 or sigmoid(1) = 0.7311.
        </p>
        {halfLogistic &&
        halfLogistic.half_logistic_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {halfLogistic.half_logistic_error_rate === null
                  ? "—"
                  : `${Math.round(halfLogistic.half_logistic_error_rate * 100)}% of stated half-logistic claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({halfLogistic.total_errors}/{halfLogistic.half_logistic_claims_checked}{" "}
                claims) · {halfLogistic.half_logistic_claims_correct} correct
              </span>
            </p>
            {halfLogistic.worst_steps.length > 0 && (
              <ul>
                {halfLogistic.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">
            No stated half-logistic claims recorded yet.
          </p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Half-Cauchy audit">
        <h2>Half-Cauchy audit</h2>
        <p className="hint">
          Stated half-Cauchy claims recomputed from
          gamma: a folded Cauchy X = |Cauchy(0, gamma)|
          with gamma = 2 has median gamma = 2, mode 0,
          P(X &lt;= 2) = (2/pi) arctan(1) = 0.5 — and no
          mean or variance at all, not the unfolded
          Cauchy centre 0 or CDF 0.75.
        </p>
        {halfCauchy &&
        halfCauchy.half_cauchy_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {halfCauchy.half_cauchy_error_rate === null
                  ? "—"
                  : `${Math.round(halfCauchy.half_cauchy_error_rate * 100)}% of stated half-Cauchy claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({halfCauchy.total_errors}/{halfCauchy.half_cauchy_claims_checked}{" "}
                claims) · {halfCauchy.half_cauchy_claims_correct} correct
              </span>
            </p>
            {halfCauchy.worst_steps.length > 0 && (
              <ul>
                {halfCauchy.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">
            No stated half-Cauchy claims recorded yet.
          </p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Folded normal audit">
        <h2>Folded normal audit</h2>
        <p className="hint">
          Stated folded normal claims recomputed from
          mu and sigma: X = |N(mu, sigma^2)| with
          mu = 1, sigma = 2 has mean 1.7912, variance
          1.7917, median 1.5245, mode 0 and
          P(X &lt;= 2) = 0.6247 — not the unfolded
          mu = 1, sigma^2 = 4 or Phi(0.5) = 0.6915.
        </p>
        {foldedNormal &&
        foldedNormal.folded_normal_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {foldedNormal.folded_normal_error_rate === null
                  ? "—"
                  : `${Math.round(foldedNormal.folded_normal_error_rate * 100)}% of stated folded normal claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({foldedNormal.total_errors}/{foldedNormal.folded_normal_claims_checked}{" "}
                claims) · {foldedNormal.folded_normal_claims_correct} correct
              </span>
            </p>
            {foldedNormal.worst_steps.length > 0 && (
              <ul>
                {foldedNormal.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">
            No stated folded normal claims recorded yet.
          </p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Truncated normal audit">
        <h2>Truncated normal audit</h2>
        <p className="hint">
          Stated truncated normal claims recomputed from
          mu, sigma and the bounds [a, b]: N(mu, sigma^2)
          kept on [0, 4] with mu = 1, sigma = 2 has mean
          1.7125, variance 1.1210, median 1.6155, mode 1
          and P(X &lt;= 2) = 0.6130 — not the untruncated
          mu = 1, sigma^2 = 4 or Phi(0.5) = 0.6915.
        </p>
        {truncatedNormal &&
        truncatedNormal.truncated_normal_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {truncatedNormal.truncated_normal_error_rate === null
                  ? "—"
                  : `${Math.round(truncatedNormal.truncated_normal_error_rate * 100)}% of stated truncated normal claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({truncatedNormal.total_errors}/{truncatedNormal.truncated_normal_claims_checked}{" "}
                claims) · {truncatedNormal.truncated_normal_claims_correct} correct
              </span>
            </p>
            {truncatedNormal.worst_steps.length > 0 && (
              <ul>
                {truncatedNormal.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">
            No stated truncated normal claims recorded yet.
          </p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Censored normal audit">
        <h2>Censored normal audit</h2>
        <p className="hint">
          Stated censored normal claims recomputed from
          mu, sigma and the bounds [a, b]: clamping
          N(mu, sigma^2) to [0, 4] with mu = 1, sigma = 2
          piles P(X = 0) = 0.3085 onto the lower bound,
          mean 1.3370, variance 1.8136, median 1 and
          P(X &lt;= 2) = 0.6915 — not the uncensored
          mu = 1 or the truncated mean 1.7125.
        </p>
        {censoredNormal &&
        censoredNormal.censored_normal_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {censoredNormal.censored_normal_error_rate === null
                  ? "—"
                  : `${Math.round(censoredNormal.censored_normal_error_rate * 100)}% of stated censored normal claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({censoredNormal.total_errors}/{censoredNormal.censored_normal_claims_checked}{" "}
                claims) · {censoredNormal.censored_normal_claims_correct} correct
              </span>
            </p>
            {censoredNormal.worst_steps.length > 0 && (
              <ul>
                {censoredNormal.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">
            No stated censored normal claims recorded yet.
          </p>
        )}
      </section>


      <section className="panel" style={{ marginBottom: 18 }} aria-label="Rectified normal audit">
        <h2>Rectified normal audit</h2>
        <p className="hint">
          Stated rectified normal claims recomputed from
          mu and sigma: Y = max(0, X) with mu = 1,
          sigma = 2 piles P(X = 0) = 0.3085 onto exactly
          0, mean 1.3956, variance 2.2138, median 1 and
          P(X &lt;= 2) = 0.6915 — not the unrectified
          mu = 1 or the folded mean 1.7912.
        </p>
        {rectifiedNormal &&
        rectifiedNormal.rectified_normal_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {rectifiedNormal.rectified_normal_error_rate === null
                  ? "—"
                  : `${Math.round(rectifiedNormal.rectified_normal_error_rate * 100)}% of stated rectified normal claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({rectifiedNormal.total_errors}/{rectifiedNormal.rectified_normal_claims_checked}{" "}
                claims) · {rectifiedNormal.rectified_normal_claims_correct} correct
              </span>
            </p>
            {rectifiedNormal.worst_steps.length > 0 && (
              <ul>
                {rectifiedNormal.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">
            No stated rectified normal claims recorded yet.
          </p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Skew normal audit">
        <h2>Skew normal audit</h2>
        <p className="hint">
          Stated skew-normal claims recomputed from
          xi, omega and alpha: xi = 1, omega = 2,
          alpha = 4 has mean 2.5481, variance 1.6033,
          sd 1.2662, skewness 0.7844 and
          P(X &lt;= 1) = 0.0780 — not the location
          xi = 1, omega squared = 4, alpha = 4 or
          the plain normal 0.5. Median/mode claims
          are not checked (no closed form).
        </p>
        {skewNormal &&
        skewNormal.skew_normal_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {skewNormal.skew_normal_error_rate === null
                  ? "—"
                  : `${Math.round(skewNormal.skew_normal_error_rate * 100)}% of stated skew normal claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({skewNormal.total_errors}/{skewNormal.skew_normal_claims_checked}{" "}
                claims) · {skewNormal.skew_normal_claims_correct} correct
              </span>
            </p>
            {skewNormal.worst_steps.length > 0 && (
              <ul>
                {skewNormal.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">
            No stated skew normal claims recorded yet.
          </p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Two-piece normal audit">
        <h2>Two-piece normal audit</h2>
        <p className="hint">
          Stated two-piece (split) normal claims
          recomputed from mu, sigma_left and
          sigma_right: mu = 1, sigma_left = 1,
          sigma_right = 3 has mean 2.5958, variance
          4.4535, sd 2.1103, median 2.2922, mode 1
          and P(X &lt;= 1) = 0.25 — mu is only the
          join (the mode), mass splits 1:3, not the
          averaged-scale variance 4 or 0.5.
        </p>
        {twoPieceNormal &&
        twoPieceNormal.two_piece_normal_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {twoPieceNormal.two_piece_normal_error_rate === null
                  ? "—"
                  : `${Math.round(twoPieceNormal.two_piece_normal_error_rate * 100)}% of stated two-piece normal claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({twoPieceNormal.total_errors}/{twoPieceNormal.two_piece_normal_claims_checked}{" "}
                claims) · {twoPieceNormal.two_piece_normal_claims_correct} correct
              </span>
            </p>
            {twoPieceNormal.worst_steps.length > 0 && (
              <ul>
                {twoPieceNormal.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">
            No stated two-piece normal claims recorded yet.
          </p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Generalized normal audit">
        <h2>Generalized normal audit</h2>
        <p className="hint">
          Stated generalized normal (exponential
          power) claims recomputed from mu, alpha
          and beta: mu = 1, alpha = 2, beta = 4
          has mean/median/mode 1, variance 1.3520,
          sd 1.1627 and P(X &lt;= 3) = 0.9660 —
          alpha is only a scale, not alpha^2 = 4
          as the variance or alpha = 2 as the sd
          (beta = 1 is Laplace, beta = 2 is normal
          with sigma = alpha/sqrt(2)).
        </p>
        {generalizedNormal &&
        generalizedNormal.generalized_normal_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {generalizedNormal.generalized_normal_error_rate === null
                  ? "—"
                  : `${Math.round(generalizedNormal.generalized_normal_error_rate * 100)}% of stated generalized normal claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({generalizedNormal.total_errors}/{generalizedNormal.generalized_normal_claims_checked}{" "}
                claims) · {generalizedNormal.generalized_normal_claims_correct} correct
              </span>
            </p>
            {generalizedNormal.worst_steps.length > 0 && (
              <ul>
                {generalizedNormal.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">
            No stated generalized normal claims recorded yet.
          </p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Asymmetric Laplace audit">
        <h2>Asymmetric Laplace audit</h2>
        <p className="hint">
          Stated asymmetric Laplace claims
          recomputed from mu, sigma and kappa:
          mu = 1, sigma = 2, kappa = 2 has mean
          -1.1213, median -0.3294, mode 1,
          variance 8.5, sd 2.9155, P(X &lt;= 1) =
          0.8 and P(X &lt;= 3) = 0.9882 — mu is
          the mode, not the mean or median, not
          sigma^2 = 4 as the variance, sigma = 2
          as the sd or the symmetric 0.5 split
          (kappa = 1 is the symmetric Laplace
          with b = sigma/sqrt(2)).
        </p>
        {asymmetricLaplace &&
        asymmetricLaplace.asymmetric_laplace_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {asymmetricLaplace.asymmetric_laplace_error_rate === null
                  ? "—"
                  : `${Math.round(asymmetricLaplace.asymmetric_laplace_error_rate * 100)}% of stated asymmetric Laplace claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({asymmetricLaplace.total_errors}/{asymmetricLaplace.asymmetric_laplace_claims_checked}{" "}
                claims) · {asymmetricLaplace.asymmetric_laplace_claims_correct} correct
              </span>
            </p>
            {asymmetricLaplace.worst_steps.length > 0 && (
              <ul>
                {asymmetricLaplace.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">
            No stated asymmetric Laplace claims recorded yet.
          </p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Birnbaum-Saunders audit">
        <h2>Birnbaum-Saunders audit</h2>
        <p className="hint">
          Stated Birnbaum-Saunders claims
          recomputed from alpha and beta:
          alpha = 0.5, beta = 2 has mean 2.25,
          median 2, mode 1.5370, variance
          1.3125, sd 1.1456, skewness 1.4548,
          P(X &lt;= 2) = 0.5 and P(X &lt;= 4) =
          0.9214 — beta is the median, not the
          mean or mode, not (alpha*beta)^2 = 1
          as the variance, alpha*beta = 1 as
          the sd or alpha as the skewness.
        </p>
        {birnbaumSaunders &&
        birnbaumSaunders.birnbaum_saunders_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {birnbaumSaunders.birnbaum_saunders_error_rate === null
                  ? "—"
                  : `${Math.round(birnbaumSaunders.birnbaum_saunders_error_rate * 100)}% of stated Birnbaum-Saunders claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({birnbaumSaunders.total_errors}/{birnbaumSaunders.birnbaum_saunders_claims_checked}{" "}
                claims) · {birnbaumSaunders.birnbaum_saunders_claims_correct} correct
              </span>
            </p>
            {birnbaumSaunders.worst_steps.length > 0 && (
              <ul>
                {birnbaumSaunders.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">
            No stated Birnbaum-Saunders claims recorded yet.
          </p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Inverse-gamma audit">
        <h2>Inverse-gamma audit</h2>
        <p className="hint">
          Stated inverse-gamma claims
          recomputed from alpha and beta:
          alpha = 5, beta = 4 has mean 1,
          median 0.8564, mode 0.6667, variance
          0.3333, sd 0.5774, skewness 3.4641,
          P(X &lt;= 1) = 0.6288 and P(X &lt;= 4) =
          0.9963 — moments exist only for large
          enough alpha, not beta/alpha = 0.8 as
          the mean or sd, (beta/alpha)^2 = 0.64
          as the variance or alpha as the
          skewness.
        </p>
        {inverseGamma &&
        inverseGamma.inverse_gamma_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {inverseGamma.inverse_gamma_error_rate === null
                  ? "—"
                  : `${Math.round(inverseGamma.inverse_gamma_error_rate * 100)}% of stated Inverse-gamma claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({inverseGamma.total_errors}/{inverseGamma.inverse_gamma_claims_checked}{" "}
                claims) · {inverseGamma.inverse_gamma_claims_correct} correct
              </span>
            </p>
            {inverseGamma.worst_steps.length > 0 && (
              <ul>
                {inverseGamma.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">
            No stated Inverse-gamma claims recorded yet.
          </p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Generalized Pareto audit">
        <h2>Generalized Pareto audit</h2>
        <p className="hint">
          Stated generalized Pareto claims
          recomputed from xi and sigma:
          xi = 0.25, sigma = 2 has mean 2.6667,
          median 1.5137, mode 0, variance
          14.2222, sd 3.7712, skewness 7.0711,
          P(X &lt;= 2) = 0.5904 and P(X &gt; 2) =
          0.4096 — moments exist only for small
          enough xi, not sigma = 2 as the mean
          or sd, sigma^2 = 4 as the variance,
          sigma*ln2 = 1.3863 as the median or 2
          as the skewness.
        </p>
        {generalizedPareto &&
        generalizedPareto.generalized_pareto_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {generalizedPareto.generalized_pareto_error_rate === null
                  ? "—"
                  : `${Math.round(generalizedPareto.generalized_pareto_error_rate * 100)}% of stated Generalized Pareto claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({generalizedPareto.total_errors}/{generalizedPareto.generalized_pareto_claims_checked}{" "}
                claims) · {generalizedPareto.generalized_pareto_claims_correct} correct
              </span>
            </p>
            {generalizedPareto.worst_steps.length > 0 && (
              <ul>
                {generalizedPareto.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">
            No stated Generalized Pareto claims recorded yet.
          </p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Lindley audit">
        <h2>Lindley audit</h2>
        <p className="hint">
          Stated Lindley claims recomputed from
          theta: theta = 2 has mean 0.6667,
          median 0.4872, mode 0, variance
          0.3889, sd 0.6236, skewness 1.7563,
          P(X &lt;= 1) = 0.7744 and P(X &gt; 1) =
          0.2256 — a mixture of exponential and
          Gamma(2, theta), not 1/theta = 0.5 as
          the mean or sd, 1/theta^2 = 0.25 as
          the variance, ln2/theta = 0.3466 as
          the median or 2 as the skewness.
        </p>
        {lindley && lindley.lindley_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {lindley.lindley_error_rate === null
                  ? "—"
                  : `${Math.round(lindley.lindley_error_rate * 100)}% of stated Lindley claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({lindley.total_errors}/{lindley.lindley_claims_checked}{" "}
                claims) · {lindley.lindley_claims_correct} correct
              </span>
            </p>
            {lindley.worst_steps.length > 0 && (
              <ul>
                {lindley.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">
            No stated Lindley claims recorded yet.
          </p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Gompertz audit">
        <h2>Gompertz audit</h2>
        <p className="hint">
          Stated Gompertz claims recomputed from
          shape a and rate b (density
          b*exp(a*x)*exp(-(b/a)*(exp(a*x)-1))):
          shape a = 1, rate b = 0.5 has mean
          0.9229, median 0.8697, mode 0.6931,
          variance 0.3296, sd 0.5741, skewness
          0.4342, P(X &lt;= 1) = 0.5765 and
          P(X &gt; 1) = 0.4235 — the hazard
          b*exp(a*x) grows with x, not 1/b = 2
          as the mean or sd, 1/b^2 = 4 as the
          variance, ln2/b = 1.3863 as the
          median, 0 as the mode or 2 as the
          skewness.
        </p>
        {gompertz && gompertz.gompertz_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {gompertz.gompertz_error_rate === null
                  ? "—"
                  : `${Math.round(gompertz.gompertz_error_rate * 100)}% of stated Gompertz claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({gompertz.total_errors}/{gompertz.gompertz_claims_checked}{" "}
                claims) · {gompertz.gompertz_claims_correct} correct
              </span>
            </p>
            {gompertz.worst_steps.length > 0 && (
              <ul>
                {gompertz.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">
            No stated Gompertz claims recorded yet.
          </p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Inverse Weibull audit">
        <h2>Inverse Weibull audit</h2>
        <p className="hint">
          Stated inverse Weibull claims recomputed
          from shape c and scale lambda (CDF
          1 - exp(-(lambda/x)^c)): shape c = 2,
          scale lambda = 1 has mean 1.7725,
          median 1.2011, mode 0.8165,
          P(X &lt;= 2) = 0.2212 and
          P(X &gt; 2) = 0.7788 — not the plain
          Weibull mean 0.8862, median 0.8326,
          mode 0.7071 or CDF 0.9817, and no
          finite variance at c = 2, mean at
          c &lt;= 1 or skewness at c &lt;= 3.
        </p>
        {inverseWeibull && inverseWeibull.inverse_weibull_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {inverseWeibull.inverse_weibull_error_rate === null
                  ? "—"
                  : `${Math.round(inverseWeibull.inverse_weibull_error_rate * 100)}% of stated inverse Weibull claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({inverseWeibull.total_errors}/{inverseWeibull.inverse_weibull_claims_checked}{" "}
                claims) · {inverseWeibull.inverse_weibull_claims_correct} correct
              </span>
            </p>
            {inverseWeibull.worst_steps.length > 0 && (
              <ul>
                {inverseWeibull.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">
            No stated inverse Weibull claims recorded yet.
          </p>
        )}
      </section>


      <section className="panel" style={{ marginBottom: 18 }} aria-label="Lomax audit">
        <h2>Lomax audit</h2>
        <p className="hint">
          Stated Lomax claims recomputed from
          shape alpha and scale lambda (CDF
          1 - (lambda/(lambda+x))^alpha): shape
          alpha = 4, scale lambda = 2 has mean
          0.6667, median 0.3784, mode 0,
          P(X &lt;= 2) = 0.9375 and
          P(X &gt; 2) = 0.0625 — not the plain
          Pareto mean 2.6667, median 2.3784 or
          mode 2, and no finite variance at
          alpha &lt;= 2, mean at alpha &lt;= 1
          or skewness at alpha &lt;= 3.
        </p>
        {lomax && lomax.lomax_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {lomax.lomax_error_rate === null
                  ? "—"
                  : `${Math.round(lomax.lomax_error_rate * 100)}% of stated Lomax claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({lomax.total_errors}/{lomax.lomax_claims_checked}{" "}
                claims) · {lomax.lomax_claims_correct} correct
              </span>
            </p>
            {lomax.worst_steps.length > 0 && (
              <ul>
                {lomax.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">
            No stated Lomax claims recorded yet.
          </p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Inverse Rayleigh audit">
        <h2>Inverse Rayleigh audit</h2>
        <p className="hint">
          Stated inverse Rayleigh claims
          recomputed from scale sigma (CDF
          exp(-sigma^2/x^2)): scale sigma = 1
          has mean 1.7725, median 1.2011, mode
          0.8165, P(X &lt;= 2) = 0.7788 and
          P(X &gt; 2) = 0.2212 — not the plain
          Rayleigh mean 1.2533, median 1.1774,
          mode 1 or CDF 0.8647, and no finite
          variance, sd or skewness at any
          sigma (E[X^2] diverges).
        </p>
        {inverseRayleigh && inverseRayleigh.inverse_rayleigh_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {inverseRayleigh.inverse_rayleigh_error_rate === null
                  ? "—"
                  : `${Math.round(inverseRayleigh.inverse_rayleigh_error_rate * 100)}% of stated Inverse Rayleigh claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({inverseRayleigh.total_errors}/{inverseRayleigh.inverse_rayleigh_claims_checked}{" "}
                claims) · {inverseRayleigh.inverse_rayleigh_claims_correct} correct
              </span>
            </p>
            {inverseRayleigh.worst_steps.length > 0 && (
              <ul>
                {inverseRayleigh.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">
            No stated Inverse Rayleigh claims recorded yet.
          </p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Half-t audit">
        <h2>Half-t audit</h2>
        <p className="hint">
          Stated half-t claims recomputed from
          degrees of freedom nu and scale sigma
          (CDF 2*T_nu(x/sigma) - 1): nu = 3,
          sigma = 1 has mean 1.1027, variance
          1.7841, sd 1.3357, median 0.7649,
          mode 0, P(X &lt;= 1) = 0.6090 and
          P(X &gt; 1) = 0.3910 — not the plain
          Student&apos;s t mean/median 0 or CDF
          0.8045, not the half-normal mean
          0.7979, median 0.6745, variance
          0.3634, sd 0.6028 or CDF 0.6827, and
          no finite mean at nu &lt;= 1,
          variance/sd at nu &lt;= 2 or skewness
          at nu &lt;= 3.
        </p>
        {halfT && halfT.half_t_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {halfT.half_t_error_rate === null
                  ? "—"
                  : `${Math.round(halfT.half_t_error_rate * 100)}% of stated Half-t claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({halfT.total_errors}/{halfT.half_t_claims_checked}{" "}
                claims) · {halfT.half_t_claims_correct} correct
              </span>
            </p>
            {halfT.worst_steps.length > 0 && (
              <ul>
                {halfT.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">
            No stated Half-t claims recorded yet.
          </p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Moyal audit">
        <h2>Moyal audit</h2>
        <p className="hint">
          Stated Moyal claims recomputed from
          location mu and scale sigma
          (CDF erfc(exp(-z/2)/sqrt(2))): mu = 0,
          sigma = 1 has mean 1.2704, variance
          4.9348, sd 2.2214, median 0.7876,
          mode 0, skewness 1.5351,
          P(X &lt;= 1) = 0.5442 and
          P(X &gt; 1) = 0.4558 — not the normal
          mean/median 0, skewness 0 or CDF
          0.8413, and not the Gumbel mean
          0.5772, variance 1.6449, median
          0.3665, skewness 1.1395 or CDF
          0.6922.
        </p>
        {moyal && moyal.moyal_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {moyal.moyal_error_rate === null
                  ? "—"
                  : `${Math.round(moyal.moyal_error_rate * 100)}% of stated Moyal claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({moyal.total_errors}/{moyal.moyal_claims_checked}{" "}
                claims) · {moyal.moyal_claims_correct} correct
              </span>
            </p>
            {moyal.worst_steps.length > 0 && (
              <ul>
                {moyal.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">
            No stated Moyal claims recorded yet.
          </p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Wigner semicircle audit">
        <h2>Wigner semicircle audit</h2>
        <p className="hint">
          Stated Wigner semicircle claims
          recomputed from centre mu and
          radius R (support [mu - R, mu + R],
          CDF 1/2 + [t sqrt(1 - t^2) +
          asin(t)]/pi): mu = 0, R = 2 has
          mean, median and mode 0, variance
          1, sd 1, skewness 0,
          P(X &lt;= 1) = 0.8045 and
          P(X &gt; 1) = 0.1955 — not the
          uniform variance 1.3333, sd 1.1547
          or CDF 0.75, and not the arcsine
          variance 2, sd 1.4142 or CDF
          0.6667 on the same support.
        </p>
        {semicircle && semicircle.semicircle_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {semicircle.semicircle_error_rate === null
                  ? "—"
                  : `${Math.round(semicircle.semicircle_error_rate * 100)}% of stated Wigner semicircle claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({semicircle.total_errors}/{semicircle.semicircle_claims_checked}{" "}
                claims) · {semicircle.semicircle_claims_correct} correct
              </span>
            </p>
            {semicircle.worst_steps.length > 0 && (
              <ul>
                {semicircle.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">
            No stated Wigner semicircle claims recorded yet.
          </p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Raised cosine audit">
        <h2>Raised cosine audit</h2>
        <p className="hint">
          Stated raised cosine claims
          recomputed from centre mu and
          scale s (support [mu - s, mu + s],
          CDF 1/2 [1 + t + sin(pi t)/pi]):
          mu = 0, s = 2 has mean, median
          and mode 0, variance 0.5228, sd
          0.7230, skewness 0,
          P(X &lt;= 1) = 0.9092 and
          P(X &gt; 1) = 0.0908 — not the
          triangular variance 0.6667, sd
          0.8165 or CDF 0.875, not the
          semicircle variance 1 or CDF
          0.8045, and not the uniform
          variance 1.3333 or CDF 0.75 on
          the same support.
        </p>
        {raisedCosine && raisedCosine.raised_cosine_claims_checked > 0 ? (
          <>
            <p>
              <strong>
                {raisedCosine.raised_cosine_error_rate === null
                  ? "—"
                  : `${Math.round(raisedCosine.raised_cosine_error_rate * 100)}% of stated raised cosine claims are wrong`}
              </strong>{" "}
              <span className="trend-meta">
                ({raisedCosine.total_errors}/{raisedCosine.raised_cosine_claims_checked}{" "}
                claims) · {raisedCosine.raised_cosine_claims_correct} correct
              </span>
            </p>
            {raisedCosine.worst_steps.length > 0 && (
              <ul>
                {raisedCosine.worst_steps.map((w) => (
                  <li key={`${w.trace_id}-${w.step_id}`}>
                    <strong>{w.agent_name}</strong>{" "}
                    <span className="trend-meta">
                      · {w.examples
                        .map((e) => `${e.claim} — ${e.detail}`)
                        .join("; ")}
                      {w.judge_passed
                        ? " · still passed judging"
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <p className="empty">
            No stated raised cosine claims recorded yet.
          </p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Repeat-run flakiness">
        <h2>Repeat-run flakiness</h2>
        <p className="hint">
          Same agent, same question, run more than once — groups where
          judging sometimes passes and sometimes flags are unstable; one
          green run proves nothing there.
        </p>
        {flakiness && flakiness.repeated_groups > 0 ? (
          <>
            <p>
              <strong>
                {flakiness.inconsistent_group_rate === null
                  ? "—"
                  : `${Math.round(flakiness.inconsistent_group_rate * 100)}%`}
              </strong>{" "}
              <span className="trend-meta">
                of comparable repeated inputs are inconsistent (
                {flakiness.inconsistent_groups}/{flakiness.comparable_groups}
                ) · {flakiness.repeated_groups} repeated group(s)
              </span>
            </p>
            <ul>
              {flakiness.groups.map((g) => (
                <li key={`${g.agent_name}-${g.input_preview}`}>
                  <strong>{g.agent_name}</strong>{" "}
                  <span className="trend-meta">
                    · “{g.input_preview}” · {g.runs} runs, {g.passed_runs}{" "}
                    passed / {g.flagged_runs} flagged
                    {g.inconsistent ? " · FLAKY" : ""}
                    {g.groundedness.spread !== null
                      ? ` · groundedness spread ${g.groundedness.spread}`
                      : ""}
                  </span>
                </li>
              ))}
            </ul>
          </>
        ) : (
          <p className="empty">
            No input has been run more than once yet — repeat a question
            (or replay a regression input) to measure stability.
          </p>
        )}
      </section>



      <section className="panel" style={{ marginBottom: 18 }} aria-label="Quality drift">
        <h2>Quality drift (last 7 days vs previous 7)</h2>
        <p className="hint">
          Did a prompt or model change actually make answers worse, or
          is the pass-rate move just noise? A verdict needs a 5-point
          move that is statistically significant; too little judged
          data says so instead of claiming stability.
        </p>
        {drift ? (
          <>
            <p>
              <strong>{drift.verdict.replace(/_/g, " ").toUpperCase()}</strong>{" "}
              <span className="trend-meta">
                · pass rate{" "}
                {drift.previous_window.pass_rate === null
                  ? "—"
                  : `${Math.round(drift.previous_window.pass_rate * 100)}%`}{" "}
                →{" "}
                {drift.current_window.pass_rate === null
                  ? "—"
                  : `${Math.round(drift.current_window.pass_rate * 100)}%`}
                {drift.pass_rate_p_value !== null
                  ? ` · p=${drift.pass_rate_p_value}`
                  : ""}
                {" "}· judged steps {drift.previous_window.judged_output_steps}
                {" "}→ {drift.current_window.judged_output_steps}
                {drift.deltas.avg_latency_pct_change !== null
                  ? ` · latency ${drift.deltas.avg_latency_pct_change > 0 ? "+" : ""}${drift.deltas.avg_latency_pct_change}%`
                  : ""}
                {drift.deltas.avg_cost_pct_change !== null
                  ? ` · cost ${drift.deltas.avg_cost_pct_change > 0 ? "+" : ""}${drift.deltas.avg_cost_pct_change}%`
                  : ""}
              </span>
            </p>
            {drift.failure_kind_shifts.length > 0 && (
              <ul>
                {drift.failure_kind_shifts.map((k) => (
                  <li key={k.kind}>
                    <strong>{k.kind.replace(/_/g, " ")}</strong>{" "}
                    <span className="trend-meta">
                      · {k.previous} → {k.current} flagged claim(s)
                    </span>
                  </li>
                ))}
              </ul>
            )}
            {drift.verdict === "insufficient_data" && (
              <p className="empty">
                Not enough judged traces in both windows yet — judge
                more runs before calling quality stable or regressed.
              </p>
            )}
          </>
        ) : (
          <p className="empty">Loading drift…</p>
        )}
      </section>


      <section className="panel" style={{ marginBottom: 18 }} aria-label="Instrumentation coverage">
        <h2>Instrumentation coverage</h2>
        <p className="hint">
          Can the recorded traces be trusted? Outputs without evidence
          or judging make every quality number describe a subset.
          Zero cost can be legitimate locally, so it never drives the
          verdict.
        </p>
        {coverage ? (
          <>
            <p>
              <strong>{coverage.verdict.replace(/_/g, " ").toUpperCase()}</strong>{" "}
              <span className="trend-meta">
                · {coverage.traces} trace(s), {coverage.output_steps} output step(s)
              </span>
            </p>
            <ul>
              {coverage.checks.map((c) => (
                <li key={c.key}>
                  <strong>{c.label}</strong>{" "}
                  <span className="trend-meta">
                    · {c.rate === null ? "—" : `${Math.round(c.rate * 100)}%`}
                    {" "}({c.covered}/{c.total}){c.core ? "" : " · informational"}
                  </span>
                </li>
              ))}
            </ul>
          </>
        ) : (
          <p className="empty">Loading coverage…</p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Judge disagreement queue">
        <h2>Judge disagreement queue</h2>
        <p className="hint">
          Verdicts a human overruled — the cases to read before changing
          the judge. Overruling a pass (suspected false negative) is
          usually the expensive one.
        </p>
        {disagreements && disagreements.disagreements > 0 ? (
          <>
            <p>
              <strong>{disagreements.disagreements}</strong>{" "}
              <span className="trend-meta">
                disagreement(s) · {disagreements.suspected_false_negatives}{" "}
                suspected false negative(s) ·{" "}
                {disagreements.suspected_false_positives} suspected false
                positive(s)
                {disagreements.agreement_rate !== null
                  ? ` · agreement ${Math.round(disagreements.agreement_rate * 100)}% over ${disagreements.labelled_steps} labelled step(s)`
                  : ""}
              </span>
            </p>
            <ul>
              {disagreements.items.map((d) => (
                <li key={d.step_id}>
                  <button
                    type="button"
                    className="link-button"
                    onClick={() => setSelectedId(d.trace_id)}
                  >
                    {d.agent_name}
                  </button>{" "}
                  <span className="trend-meta">
                    · {d.direction === "suspected_false_negative"
                      ? "judge passed, human disagreed"
                      : "judge flagged, human disagreed"}
                    {d.flagged_claims.length > 0
                      ? ` (${d.flagged_claims.map((c) => c.kind).join(", ")})`
                      : ""}
                    {d.human_note ? ` · “${d.human_note}”` : ""}
                  </span>
                </li>
              ))}
            </ul>
          </>
        ) : (
          <p className="empty">
            No human has overruled the judge yet — label judged steps
            Agree/Disagree and disagreements queue up here.
          </p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Metrics trend">
        <h2>Metrics trend (daily, UTC)</h2>
        <p className="hint">
          Pass rate, groundedness, latency and cost per day traces were
          recorded — watch these after a prompt or model change. Empty
          days are shown; quality is — until output steps are judged.
        </p>
        {trend && trend.buckets.length > 0 ? (
          <div className="bars">
            {trend.buckets.map((b) => (
              <div className="bar-row trend-row" key={b.bucket_start}>
                <span className="name">{b.bucket_start.slice(0, 10)}</span>
                <span className="bar-track">
                  <span
                    className="bar-fill trend-fill"
                    style={{
                      display: "block",
                      width: `${Math.round((b.pass_rate ?? 0) * 100)}%`,
                    }}
                  />
                </span>
                <span className="count">
                  {b.pass_rate === null ? "—" : `${Math.round(b.pass_rate * 100)}%`}
                </span>
                <span className="trend-meta">
                  {b.traces} traces · {b.flagged_claims} flagged claims ·
                  groundedness {b.avg_groundedness ?? "—"} ·{" "}
                  {b.avg_latency_ms_per_step ?? "—"} ms/step · $
                  {b.total_cost_usd.toFixed(4)}
                </span>
              </div>
            ))}
          </div>
        ) : (
          <p className="empty">No traces recorded yet.</p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Quality gate">
        <h2>Quality gate (CI)</h2>
        <p className="hint">
          One pass/fail decision over judged traces — default thresholds:
          pass rate at least 80%, average groundedness at least 0.7.
          A gate never passes on missing data: with nothing judged it
          reports insufficient data. In CI, run{" "}
          <code>python examples/quality_gate.py --min-pass-rate 0.9</code>{" "}
          and let its exit code fail the build.
        </p>
        {gate ? (
          <>
            <p>
              <strong>
                {gate.status === "passed"
                  ? "✓ Passed"
                  : gate.status === "failed"
                    ? "✗ Failed"
                    : "— Insufficient data"}
              </strong>{" "}
              · {gate.scope.traces} traces ·{" "}
              {gate.scope.judged_output_steps} judged output steps · pass
              rate {gate.scope.pass_rate ?? "—"} · groundedness{" "}
              {gate.scope.avg_groundedness ?? "—"} ·{" "}
              {gate.scope.flagged_claims} flagged claims
            </p>
            <ul>
              {gate.checks.map((c) => (
                <li key={c.name}>
                  {c.passed === true ? "✓" : c.passed === false ? "✗" : "—"}{" "}
                  {c.name}: actual {c.actual ?? "no data"}, threshold{" "}
                  {c.threshold}
                </li>
              ))}
            </ul>
          </>
        ) : (
          <p className="empty">Quality gate unavailable.</p>
        )}
      </section>

      <section className="panel" style={{ marginBottom: 18 }} aria-label="Judge evaluation">
        <h2>Judge evaluation</h2>
        <p className="hint">
          How good is the judge itself? The deterministic rule-based judge
          scored on {judgeEval?.cases ?? "—"} hand-labelled synthetic cases
          (grounded answers, invented numbers/entities, missing evidence,
          instruction violations, plus hard cases a lexical judge is
          expected to miss). A regression guard, not a real-world accuracy
          claim.
        </p>
        {judgeEval ? (
          <p>
            <strong>{judgeEval.judge}</strong>: accuracy{" "}
            {judgeEval.accuracy === null ? "—" : `${Math.round(judgeEval.accuracy * 100)}%`},
            precision {judgeEval.precision ?? "—"}, recall{" "}
            {judgeEval.recall ?? "—"}, F1 {judgeEval.f1 ?? "—"} (TP{" "}
            {judgeEval.confusion.tp}, FP {judgeEval.confusion.fp}, FN{" "}
            {judgeEval.confusion.fn}, TN {judgeEval.confusion.tn}).
            {judgeEval.mismatches.length > 0 &&
              ` Known misses: ${judgeEval.mismatches.join(", ")}.`}
          </p>
        ) : (
          <p className="empty">Evaluation unavailable.</p>
        )}
      </section>

      <div className="grid">
        <div className="stack">
          <section className="panel">
            <h2>Traces</h2>
            <p className="hint">
              Every recorded agent run, newest first. Search covers agent
              name, input, step content, evidence, and flagged claims.
            </p>
            <div className="filters">
              <div className="row">
                <input
                  type="search"
                  placeholder="Search traces, evidence, claims…"
                  value={query}
                  onChange={(e) => setQuery(e.target.value)}
                  aria-label="Search traces"
                />
                <select
                  value={status}
                  onChange={(e) => setStatus(e.target.value)}
                  aria-label="Filter by status"
                >
                  <option value="">All statuses</option>
                  <option value="completed">Completed</option>
                  <option value="passed">Passed</option>
                  <option value="flagged">Flagged</option>
                </select>
              </div>
              <input
                type="search"
                placeholder="Filter by exact tag (e.g. prod, prompt-v2)…"
                value={tag}
                onChange={(e) => setTag(e.target.value)}
                aria-label="Filter by tag"
              />
              <select
                value={flagKind}
                onChange={(e) => setFlagKind(e.target.value)}
                aria-label="Filter by flagged-claim kind"
              >
                <option value="">All flag kinds</option>
                <option value="invented_entity">Invented entity</option>
                <option value="unsupported_number">Unsupported number</option>
                <option value="missing_evidence">Missing evidence</option>
                <option value="low_overlap">Low overlap</option>
                <option value="negation_mismatch">Negation mismatch</option>
                <option value="low_relevance">Low relevance</option>
                <option value="instruction_violation">Instruction violation</option>
                <option value="llm_flagged">LLM flagged</option>
              </select>
              <label className="check">
                <input
                  type="checkbox"
                  checked={flaggedOnly}
                  onChange={(e) => setFlaggedOnly(e.target.checked)}
                />
                Flagged only (judge found unsupported claims)
              </label>
            </div>
            <div className="actions">
              <button
                className="btn"
                disabled={busy === "judge-all"}
                onClick={() =>
                  void act("judge-all", async () => {
                    const out = await api.judgeAll();
                    return out.judged === 0
                      ? `Nothing to judge: ${out.skipped_already_judged} trace(s) already judged, ${out.skipped_no_output_steps} with no output steps.`
                      : `Judged ${out.judged} trace(s) with ${out.judge}: ${out.passed} passed, ${out.flagged} flagged (${out.flagged_claims} flagged claims). ${out.remaining_unjudged} unjudged remaining.`;
                  })
                }
              >
                {busy === "judge-all" ? "Judging…" : "Judge all unjudged"}
              </button>

              <button
                className="btn"
                disabled={busy === "dataset"}
                onClick={() =>
                  void act("dataset", async () => {
                    const jsonl = await api.exportDataset();
                    const rows = jsonl.split("\n").filter(Boolean).length;
                    const blob = new Blob([jsonl], {
                      type: "application/x-ndjson",
                    });
                    const url = URL.createObjectURL(blob);
                    const a = document.createElement("a");
                    a.href = url;
                    a.download = "replaylens-dataset.jsonl";
                    a.click();
                    URL.revokeObjectURL(url);
                    return rows === 0
                      ? "Dataset exported, but it has 0 rows: judge some traces first (only judged output steps are labelled rows)."
                      : `Exported eval dataset: ${rows} judged row(s) as JSONL (input, output, evidence, verdict, flagged claims).`;
                  })
                }
              >
                {busy === "dataset" ? "Exporting…" : "Export eval dataset (JSONL)"}
              </button>
              <label className="btn" style={{ cursor: "pointer" }}>
                Import trace JSON
                <input
                  type="file"
                  accept="application/json,.json"
                  style={{ display: "none" }}
                  onChange={(e) => {
                    const file = e.target.files?.[0];
                    e.target.value = "";
                    if (!file) return;
                    void act("import", async () => {
                      const envelope = JSON.parse(await file.text());
                      const imported = await api.importTrace(envelope);
                      setSelectedId(imported.id);
                      return `Imported trace from ${imported.agent_name} (${imported.steps.length} steps, status ${imported.status}). It is a copy with fresh IDs; the original is untouched.`;
                    });
                  }}
                />
              </label>
              <label className="btn" style={{ cursor: "pointer" }}>
                Import OTLP JSON
                <input
                  type="file"
                  accept="application/json,.json"
                  style={{ display: "none" }}
                  onChange={(e) => {
                    const file = e.target.files?.[0];
                    e.target.value = "";
                    if (!file) return;
                    void act("otel-import", async () => {
                      const payload = JSON.parse(await file.text());
                      const out = await api.importOtel(payload);
                      if (out.traces[0]) setSelectedId(out.traces[0].trace_id);
                      return out.imported === 0
                        ? `Nothing imported: ${out.skipped_duplicates} trace(s) already imported (same OTel traceId).`
                        : `Imported ${out.imported} trace(s) from OpenTelemetry spans${out.skipped_duplicates ? `, skipped ${out.skipped_duplicates} duplicate(s)` : ""}. Judge them like any recorded run.`;
                    });
                  }}
                />
              </label>
            </div>
            {loading ? (
              <p className="empty">Loading traces…</p>
            ) : traces.length === 0 ? (
              <p className="empty">
                No traces match. Clear the filters, or record a run with{" "}
                <code>python examples/demo_agent.py</code> while the backend
                is running.
              </p>
            ) : (
              <div className="trace-list">
                {traces.map((trace) => (
                  <button
                    key={trace.id}
                    className={`trace-card${selected?.id === trace.id ? " active" : ""}`}
                    onClick={() => setSelectedId(trace.id)}
                  >
                    <span className="top">
                      <span className="agent">{trace.agent_name}</span>
                      <span className={`badge ${trace.status}`}>{trace.status}</span>
                    </span>
                    <span className="input">{trace.input}</span>
                    <span className="meta">
                      {trace.tags.map((t) => (
                        <span key={t} className="badge">{t}</span>
                      ))}
                      <span>{trace.steps.length} steps</span>
                      <span>{flaggedCount(trace)} flagged claims</span>
                      <span>{fmtDate(trace.created_at)}</span>
                    </span>
                  </button>
                ))}
              </div>
            )}
          </section>

          <section className="panel">
            <h2>Failure kinds</h2>
            <p className="hint">
              Flagged claims by kind, across all judged traces. Invented
              entities and unsupported numbers are the classic hallucination
              signatures. Click a kind to filter the trace list to just
              that failure.
            </p>
            {failureKinds.every(([, n]) => n === 0) ? (
              <p className="empty">
                No flagged claims yet — judge a trace to populate this
                breakdown.
              </p>
            ) : (
              <div className="bars">
                {failureKinds.map(([kind, n]) => (
                  <button
                    type="button"
                    className="bar-row bar-button"
                    key={kind}
                    onClick={() => setFlagKind(flagKind === kind ? "" : kind)}
                    title={`Filter traces to ${kind.replace(/_/g, " ")} flags`}
                  >
                    <span className="name">{kind.replace(/_/g, " ")}</span>
                    <span className="bar-track">
                      <span
                        className="bar-fill"
                        style={{ display: "block", width: `${(n / maxFailure) * 100}%` }}
                      />
                    </span>
                    <span className="count">{n}</span>
                  </button>
                ))}
              </div>
            )}
          </section>
        </div>

        <div className="stack">
          <section className="panel">
            <h2>Trace replay</h2>
            {!selected ? (
              <p className="empty">
                Select a trace to replay its steps — prompt, tool calls,
                retrieval, and output with the evidence each claim was judged
                against.
              </p>
            ) : (
              <>
                <p className="hint" style={{ marginBottom: 0 }}>
                  <strong style={{ color: "var(--text)" }}>{selected.agent_name}</strong>{" "}
                  · {fmtDate(selected.created_at)} ·{" "}
                  <span className={`badge ${selected.status}`}>{selected.status}</span>
                </p>
                <p className="content" style={{ lineHeight: 1.6, margin: "10px 0 0" }}>
                  {selected.input}
                </p>
                {selectedSummary && (
                  <div className="summary-strip">
                    <span>
                      latency <b>{selectedSummary.latency.toFixed(0)} ms</b>
                    </span>
                    <span>
                      cost <b>${selectedSummary.cost.toFixed(4)}</b>
                    </span>
                    <span>
                      flagged claims <b>{selectedSummary.flagged}</b>
                    </span>
                    <span>
                      groundedness{" "}
                      <b>
                        {selectedSummary.groundedness === null
                          ? "not judged"
                          : selectedSummary.groundedness.toFixed(2)}
                      </b>
                    </span>
                    <span>
                      judge <b>{selectedSummary.judge}</b>
                    </span>
                  </div>
                )}
                <div className="actions">
                  <button
                    className="btn primary"
                    disabled={busy !== null}
                    onClick={() =>
                      act("judge", async () => {
                        const judged = await api.judgeTrace(selected.id);
                        setSelectedId(judged.id);
                        return judged.status === "flagged"
                          ? `Judge flagged ${flaggedCount(judged)} unsupported claim(s) in this trace.`
                          : "Judge passed every output step in this trace.";
                      })
                    }
                  >
                    {busy === "judge" ? "Judging…" : "Judge trace"}
                  </button>
                  <button
                    className="btn"
                    disabled={busy !== null}
                    onClick={() =>
                      act("regression", async () => {
                        const test = await api.createRegressionTest(selected.id);
                        return `Regression test created from this trace (${test.flagged_claims.length} flagged claim(s) captured). Verify a fixed answer below.`;
                      })
                    }
                  >
                    {busy === "regression"
                      ? "Creating…"
                      : "Create regression test"}
                  </button>
                  <button
                    className="btn"
                    disabled={busy !== null}
                    onClick={() =>
                      act("export", async () => {
                        const envelope = await api.exportTrace(selected.id);
                        const blob = new Blob(
                          [JSON.stringify(envelope, null, 2)],
                          { type: "application/json" }
                        );
                        const url = URL.createObjectURL(blob);
                        const a = document.createElement("a");
                        a.href = url;
                        a.download = `replaylens-trace-${selected.id}.json`;
                        a.click();
                        URL.revokeObjectURL(url);
                        return "Trace exported as JSON — attach it to a bug report or import it into another ReplayLens.";
                      })
                    }
                  >
                    {busy === "export" ? "Exporting…" : "Export JSON"}
                  </button>
                  <button
                    className="btn"
                    disabled={busy !== null}
                    onClick={() =>
                      act("otel", async () => {
                        const payload = await api.exportTraceOtel(selected.id);
                        const blob = new Blob(
                          [JSON.stringify(payload, null, 2)],
                          { type: "application/json" }
                        );
                        const url = URL.createObjectURL(blob);
                        const a = document.createElement("a");
                        a.href = url;
                        a.download = `replaylens-trace-${selected.id}-otlp.json`;
                        a.click();
                        URL.revokeObjectURL(url);
                        return "Trace exported as OpenTelemetry OTLP/JSON spans — send it to an OTel Collector, Tempo, or Jaeger.";
                      })
                    }
                  >
                    {busy === "otel" ? "Exporting…" : "Export OTLP"}
                  </button>
                  <button
                    className="btn"
                    disabled={busy !== null}
                    onClick={() =>
                      act("report", async () => {
                        const markdown = await api.traceReport(selected.id);
                        const blob = new Blob([markdown], {
                          type: "text/markdown",
                        });
                        const url = URL.createObjectURL(blob);
                        const a = document.createElement("a");
                        a.href = url;
                        a.download = `replaylens-trace-${selected.id}-report.md`;
                        a.click();
                        URL.revokeObjectURL(url);
                        return "Incident report downloaded as Markdown — paste it into a bug report or issue.";
                      })
                    }
                  >
                    {busy === "report" ? "Exporting…" : "Report (.md)"}
                  </button>
                  <button
                    className="btn"
                    disabled={busy !== null}
                    onClick={() => {
                      if (
                        !window.confirm(
                          "Delete this trace permanently? Its steps and any regression tests made from it are deleted too."
                        )
                      )
                        return;
                      void act("delete", async () => {
                        const r = await api.deleteTrace(selected.id);
                        setSelectedId(null);
                        return `Trace deleted (${r.steps} step(s), ${r.regression_tests} regression test(s) removed with it).`;
                      });
                    }}
                  >
                    {busy === "delete" ? "Deleting…" : "Delete trace"}
                  </button>
                </div>

                <div className="timeline">
                  {selected.steps.map((step, i) => (
                    <div className={`step ${step.type}`} key={step.id}>
                      <div className="node">{i + 1}</div>
                      <div className="body">
                        <div className="head">
                          <span className="type">{step.type}</span>
                          <span className="nums">
                            {step.latency_ms.toFixed(0)} ms · $
                            {step.cost.toFixed(4)}
                          </span>
                        </div>
                        <p className="content">{step.content}</p>
                        {step.evidence_chunks.length > 0 && (
                          <div className="evidence">
                            <span className="label">Retrieved evidence</span>
                            {step.evidence_chunks.map((chunk, j) => (
                              <div className="chunk" key={j}>
                                {chunk}
                              </div>
                            ))}
                          </div>
                        )}
                        {step.judge_result && (
                          <div className="judge">
                            <div className="line">
                              {step.judge_result.passed === null ? (
                                <span className="badge">not judged</span>
                              ) : step.judge_result.passed ? (
                                <span className="badge ok">grounded</span>
                              ) : (
                                <span className="badge fail">flagged</span>
                              )}
                              {step.judge_result.groundedness_score !== null && (
                                <span>
                                  groundedness{" "}
                                  <b style={{ color: "var(--text)" }}>
                                    {step.judge_result.groundedness_score.toFixed(2)}
                                  </b>
                                </span>
                              )}
                              {step.judge_result.relevance_score !== null && (
                                <span>
                                  relevance{" "}
                                  <b style={{ color: "var(--text)" }}>
                                    {step.judge_result.relevance_score.toFixed(2)}
                                  </b>
                                </span>
                              )}
                              {step.judge_result.instruction_following_score !== null && (
                                <span>
                                  instructions{" "}
                                  <b style={{ color: "var(--text)" }}>
                                    {step.judge_result.instruction_following_score.toFixed(2)}
                                  </b>
                                </span>
                              )}
                              <span>by {step.judge_result.judge}</span>
                            </div>
                            {step.judge_result.groundedness_score !== null && (
                              <div className="score-bar">
                                <div
                                  style={{
                                    width: `${Math.round(step.judge_result.groundedness_score * 100)}%`,
                                  }}
                                />
                              </div>
                            )}
                            {step.judge_result.flagged_claims.length > 0 && (
                              <div className="flags">
                                {step.judge_result.flagged_claims.map((flag, j) => (
                                  <div className="flag" key={j}>
                                    <div className="row">
                                      <span className="badge kind">
                                        {flag.kind.replace(/_/g, " ")}
                                      </span>
                                      <span style={{ color: "var(--muted)", fontSize: 12 }}>
                                        evidence overlap {flag.overlap.toFixed(2)}
                                      </span>
                                    </div>
                                    <div className="claim">“{flag.claim}”</div>
                                    <div className="reason">{flag.reason}</div>
                                  </div>
                                ))}
                              </div>
                            )}
                            {step.judge_result.passed !== null && (
                              <div className="line" style={{ marginTop: 8 }}>
                                <span>Do you agree with this verdict?</span>
                                <button
                                  className="btn small"
                                  disabled={busy !== null}
                                  onClick={() =>
                                    act(`fb-${step.id}`, async () => {
                                      await api.labelFeedback(selected.id, step.id, "agree");
                                      return "Labelled: you agree with the judge on this step.";
                                    })
                                  }
                                >
                                  Agree
                                </button>
                                <button
                                  className="btn small"
                                  disabled={busy !== null}
                                  onClick={() =>
                                    act(`fb-${step.id}`, async () => {
                                      await api.labelFeedback(selected.id, step.id, "disagree");
                                      return "Labelled: you disagree with the judge on this step.";
                                    })
                                  }
                                >
                                  Disagree
                                </button>
                                {step.judge_result.human_feedback && (
                                  <>
                                    <span className="badge">
                                      human: {step.judge_result.human_feedback.verdict}
                                      {step.judge_result.human_feedback.note
                                        ? ` — ${step.judge_result.human_feedback.note}`
                                        : ""}
                                    </span>
                                    <button
                                      className="btn small"
                                      disabled={busy !== null}
                                      onClick={() =>
                                        act(`fb-${step.id}`, async () => {
                                          await api.clearFeedback(selected.id, step.id);
                                          return "Human label removed from this step.";
                                        })
                                      }
                                    >
                                      Clear label
                                    </button>
                                  </>
                                )}
                              </div>
                            )}
                          </div>
                        )}
                      </div>
                    </div>
                  ))}
                </div>
              </>
            )}
          </section>

          <section className="panel">
            <h2>Regression tests</h2>
            <p className="hint">
              Failures converted into tests. Paste a candidate answer from a
              fixed agent or prompt: it passes only if the judge passes it
              against the original evidence and it repeats none of the
              originally flagged claims. ReplayLens does not call the agent
              itself.
            </p>
            {tests.length > 0 && (
              <div className="run-box">
                <div>
                  <button
                    className="btn primary small"
                    disabled={busy !== null}
                    onClick={() =>
                      act("run-suite", async () => {
                        const typed = Object.fromEntries(
                          Object.entries(candidates)
                            .map(([id, c]) => [id, c.trim()] as const)
                            .filter(([, c]) => c)
                        );
                        const result = await api.runRegressionSuite(typed);
                        setSuite(result);
                        return `Regression suite ${result.status}: ${result.passed}/${result.run_count} run passed${result.skipped_missing_candidate ? `, ${result.skipped_missing_candidate} skipped (no candidate typed)` : ""}.`;
                      })
                    }
                  >
                    {busy === "run-suite"
                      ? "Running suite…"
                      : "Run suite with typed candidates"}
                  </button>
                  {suite && (
                    <p className="hint">
                      Suite {suite.status} — {suite.passed} passed,{" "}
                      {suite.failed} failed,{" "}
                      {suite.skipped_missing_candidate} skipped of{" "}
                      {suite.total_selected} selected. A skipped test makes
                      the suite incomplete, never passed.
                    </p>
                  )}
                </div>
              </div>
            )}
            {tests.length === 0 ? (
              <p className="empty">
                No regression tests yet. Judge a flagged trace, then choose
                “Create regression test”.
              </p>
            ) : (
              tests.map((test) => (
                <article className="test-card" key={test.id}>
                  <h3>{test.agent_name}</h3>
                  <p className="q">{test.input}</p>
                  <p className="expect">{test.expected_behavior}</p>
                  {test.flagged_claims.length > 0 && (
                    <div className="claim-chips">
                      {test.flagged_claims.map((claim, i) => (
                        <span className="chip" key={i}>
                          must not repeat: “{claim}”
                        </span>
                      ))}
                    </div>
                  )}
                  <div className="run-box">
                    <textarea
                      placeholder="Paste the candidate answer from the fixed agent…"
                      value={candidates[test.id] ?? ""}
                      onChange={(e) =>
                        setCandidates((c) => ({ ...c, [test.id]: e.target.value }))
                      }
                      aria-label={`Candidate answer for ${test.agent_name} regression test`}
                    />
                    <div>
                      <button
                        className="btn primary small"
                        disabled={busy !== null || !(candidates[test.id] ?? "").trim()}
                        onClick={() =>
                          act(`run-${test.id}`, async () => {
                            const run = await api.runRegressionTest(
                              test.id,
                              (candidates[test.id] ?? "").trim()
                            );
                            return run.passed
                              ? "Regression run passed — candidate is grounded and repeats no flagged claim."
                              : `Regression run failed — ${run.judge_result.flagged_claims.length} flagged claim(s)${run.repeated_flagged_claims.length ? ", including a repeat of the original failure" : ""}.`;
                          })
                        }
                      >
                        {busy === `run-${test.id}` ? "Running…" : "Run regression test"}
                      </button>
                    </div>
                  </div>
                  {(runs[test.id] ?? []).length > 0 && (
                    <div className="run-history">
                      {(runs[test.id] ?? []).map((run) => (
                        <div className="run-row" key={run.id}>
                          <div>
                            <div className="cand">{run.content}</div>
                            <div className="when">
                              {fmtDate(run.created_at)} · groundedness{" "}
                              {run.judge_result.groundedness_score?.toFixed(2) ?? "—"}
                              {run.repeated_flagged_claims.length > 0 &&
                                ` · repeated ${run.repeated_flagged_claims.length} flagged claim(s)`}
                            </div>
                          </div>
                          <span className={`badge ${run.passed ? "ok" : "fail"}`}>
                            {run.passed ? "passed" : "failed"}
                          </span>
                        </div>
                      ))}
                    </div>
                  )}
                </article>
              ))
            )}
          </section>
        </div>
      </div>

      <p className="footer">
        ReplayLens AI v1.2.0 · Next.js frontend talking to the FastAPI backend
        at {API_URL} (set <code>NEXT_PUBLIC_API_URL</code> to change it). Local
        MVP — no production deployment, users, or judge-accuracy claims. The
        rule-based judge is deterministic; the optional LLM judge is
        configured server-side via <code>.env</code>.
      </p>
    </main>
  );
}
