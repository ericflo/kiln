//! Evaluation framework for Kiln.
//!
//! This crate is the data + scoring layer of the eval system. It is
//! intentionally pure (no GPU, no network, no model runner) so it can be
//! built and tested on any host. The kiln-server crate provides the HTTP
//! surface and runs eval suites against the live `ModelRunner`.
//!
//! The mental model:
//!
//! - An `EvalSuite` is a named collection of `EvalExample`s plus suite-wide
//!   defaults (generation params, scorer).
//! - An `EvalExample` is a chat-style prompt (the same `messages` shape that
//!   `/v1/chat/completions` accepts) with a target answer and an optional
//!   per-example scorer override.
//! - A `Scorer` turns the model's actual completion text into a score in
//!   `[0.0, 1.0]` and an outcome label. Scorers are pluggable; the built-in
//!   variants cover the verifiable-reward space that matters for LoRA
//!   evaluation (exact match, regex, JSON validity, multiple choice,
//!   numeric tolerance, substring contains).
//! - An `EvalResult` is the per-example record plus aggregate metrics.
//!
//! The server layer plumbs `EvalSuite` → batched generation → `Scorer` →
//! `EvalResult` so callers see the same shape whether they kick off an eval
//! over HTTP, the CLI, or the post-training auto-eval hook.

pub mod builtin;
pub mod data_identity;
pub mod production_trace;
pub mod qwen3;
pub mod replay;
pub mod result;
pub mod scorers;
pub mod suite;
pub mod synthesis;
pub mod timestamp;
pub mod trajectory;

pub use builtin::{
    AGENT_BENCH_SUITE_NAMES, PI_MINI_MCPATLAS, QWEN3_AGENTIC_CORE, REPO_GROUNDED_TASKS,
    SWE_BENCH_MINI, TERMINAL_BENCH_MINI, qwen3_agentic_core,
};
pub use data_identity::{
    ContaminationMatch, DATASET_IDENTITY_SCHEMA_V1, DATASET_PROVENANCE_METADATA_KEY,
    DATASET_SPLIT_SCHEMA_V1, DatasetExampleIdentity, DatasetExampleProvenance,
    DatasetIdentityIndex, DatasetRowIdentity, DatasetSplit, DatasetSplitConfig, DatasetSplitCounts,
    DatasetSplitManifest, DatasetSplitRow, EvalContaminationIndex, build_identity_index,
    build_identity_index_from_rows, build_split_manifest, example_identity, normalized_sha256_json,
    row_identity, sha256_json,
};
pub use production_trace::{
    ProductionTraceError, ProductionTraceFormat, ProductionTraceInputLine,
    ProductionTraceSampleRecord, ProductionTraceSampling, ProductionTraceSuiteConfig,
    ProductionTraceSuiteStats, synthesize_production_trace_suite,
    synthesize_production_trace_suite_from_lines,
};
pub use replay::{
    EVAL_REPLAY_EXPECTATION_TYPE, EVAL_REPLAY_RECORD_SCHEMA_VERSION, EVAL_REPLAY_RECORD_TYPE,
    EvalModelTargetIdentity, EvalRawCompletionReference, EvalReplayError, EvalReplayExpectationV1,
    EvalReplayRecordV1, EvalReplayStatus, EvalReplayVerdict, EvalScorerIdentity,
    eval_effective_generation_sha256, eval_suite_sha256,
};
pub use result::{
    AggregateMetrics, AggregatedExampleOutcome, EVAL_RESULT_SCHEMA_VERSION,
    EVAL_SEED_DERIVATION_V1, EvalAggregationError, EvalJobState, EvalOutcomeKind, EvalProgress,
    EvalResult, EvalThinkingBudget, EvalThinkingBudgetOutcome, ExampleOutcome, FlipDiff,
    LatencyStats, PassRateConfidenceInterval, ReasoningLengthStats, ScorerBreakdown, SuiteResult,
    TagBreakdown, ToolBreakdown, aggregate_example_outcomes, derive_eval_completion_seed,
};
pub use scorers::{
    ArgsScoring, CodeStyle, NameMatch, NumericTolerance, Scorer, ScorerError, score_completion,
};
pub use suite::{
    EvalAggregation, EvalBudgetOverride, EvalChatMessage, EvalCompareSpec, EvalExample,
    EvalGenerationParams, EvalSuite, EvalSuiteSummary, PostEvalConfig, PostEvalDataScope,
    default_max_tokens, default_temperature,
};
pub use synthesis::{
    Sampling, ScorerChoice, SftConversation, SftMessage, SynthesisConfig, SynthesisError,
    SynthesisStats, SynthesisStrategy, assistant_target_text, auto_detect_scorer, synthesize_suite,
};
pub use trajectory::{
    AnthropicBlock, AnthropicContent, AnthropicMessage, anthropic_turn_to_sft_conversation,
};

/// Schema version of suite JSON files. Bumped when an incompatible field is
/// added. Suite files without `schema_version` are assumed to be v1 so existing
/// JSONL on disk keeps loading.
pub const SUITE_SCHEMA_VERSION: u32 = 2;
