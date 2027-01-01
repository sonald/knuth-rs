//! Owned, business-read-only inspection of a persisted session. No execution handles.
use super::{
    EventLog,
    step_tools::{CallEvidence, ToolRecoveryBlock},
};
pub use super::{
    execution::{Barrier as StepBarrier, EndAssessment, Issue as ExecutionIssue, TurnProgress},
    step_tools::{Diagnostic as ToolDiagnostic, EffectEvidence, Issue as ToolIssue},
};
use knuth_core::{
    AgentEvent, EventStoreError, SqliteEventStore, ToolOutcome,
    ids::{MessageId, SessionId, StepId, ToolInvocationId, TurnId},
};
use std::collections::{HashMap, HashSet};
use std::path::Path;

/// Snapshot metadata only. Event positions are zero-based within this session.
/// All steps are included, even when their turn closed or attribution failed.
#[derive(Debug, PartialEq)]
pub struct RecoveryReport {
    pub session_id: SessionId,
    pub last_seq: Option<u64>,
    pub tool_admission: ToolAdmission,
    pub turns: Vec<TurnProgress>,
    /// Start sequences of unresolved turn instances, not a retry queue.
    pub unresolved_turn_starts: Vec<u64>,
    /// Ordered by the first start or end event for each StepId.
    pub steps: Vec<StepSummary>,
    /// All recorded results, including orphaned and protocol-invalid ones.
    pub receipts: Vec<ReceiptSummary>,
    /// Accepted message IDs in queue order. Input bodies are omitted.
    pub pending_inputs: Vec<MessageId>,
    pub tool_diagnostics: Vec<ToolDiagnostic>,
    pub execution_diagnostics: Vec<(u64, ExecutionIssue)>,
    pub unassigned_steps: Vec<(u64, StepId)>,
    pub unmatched_ends: Vec<(u64, TurnId)>,
    pub unassigned_failures: Vec<(u64, TurnId, Vec<MessageId>)>,
}

/// The existing tool gate only. Passing it does not authorize resumption.
#[derive(Debug, PartialEq)]
pub enum ToolAdmission {
    Allowed,
    MissingResult {
        step_id: StepId,
        ordinal: usize,
        invocation_id: Option<ToolInvocationId>,
    },
    Inconsistent(ToolDiagnostic),
}

#[derive(Debug, PartialEq)]
pub struct StepSummary {
    pub step_id: StepId,
    pub started: Option<u64>,
    pub ended: Option<u64>,
    /// None until a model end establishes the obligation set.
    pub expected: Option<usize>,
    /// In model tool-call order, including suppressed calls.
    pub calls: Vec<CallSummary>,
}

#[derive(Debug, PartialEq)]
pub struct CallSummary {
    pub ordinal: usize,
    pub provider_id: String,
    pub name: String,
    pub proposal: Option<(u64, ToolInvocationId)>,
    /// A request precedes policy enforcement. It does not prove execution.
    pub requested: Option<u64>,
    /// A return was observed, possibly a policy denial.
    pub observed: Option<u64>,
    pub receipt: ReceiptStatus,
    pub effect: EffectEvidence,
}

#[derive(Debug, PartialEq)]
pub enum ReceiptStatus {
    NotExpected,
    /// No receipt linked to this obligation. See the report for unrelated orphan records.
    Missing,
    Valid {
        seq: u64,
    },
    /// See tool_diagnostics and receipts. No result is selected as authoritative.
    Inconsistent,
}

#[derive(Debug, PartialEq)]
pub struct ReceiptSummary {
    pub seq: u64,
    pub invocation_id: ToolInvocationId,
    pub outcome: ToolOutcome,
}

/// Inspect an existing, inactive session under its normal exclusive SQLite lock.
/// Releases the store before returning. No event is appended or actor created.
/// SQLite may touch lock/WAL files. Invalid storage or workspace identity is an
/// error; a protocol rejection is evidence in the report.
pub async fn inspect_recovery(
    session_id: SessionId,
    session_dir: &Path,
    workspace: &Path,
) -> Result<RecoveryReport, EventStoreError> {
    let db = SqliteEventStore::open(session_id, session_dir, workspace, true).await?;
    let log = EventLog::new(Box::new(db));
    let mut last_seq = None;
    let mut receipts = Vec::new();
    let mut seen = HashSet::new();
    let mut step_ids = Vec::new();
    let state = log
        .replay_with(|stored, _| {
            last_seq = Some(stored.stream_seq);
            match &stored.event {
                AgentEvent::ModelStepStarted { step_id, .. }
                | AgentEvent::ModelStepEnded { step_id, .. }
                    if seen.insert(*step_id) =>
                {
                    step_ids.push(*step_id)
                }
                AgentEvent::ToolResultReceived {
                    invocation_id,
                    outcome,
                    ..
                } => {
                    receipts.push(ReceiptSummary {
                        seq: stored.stream_seq,
                        invocation_id: *invocation_id,
                        outcome: outcome.clone(),
                    });
                }
                _ => {}
            }
        })
        .await?;
    drop(log);

    let tools = state.step_tools;
    let tool_admission = match tools.check_recovery() {
        Ok(()) => ToolAdmission::Allowed,
        Err(ToolRecoveryBlock::Inconsistent(d)) => ToolAdmission::Inconsistent(d.clone()),
        Err(ToolRecoveryBlock::MissingResult {
            step_id,
            ordinal,
            invocation_id,
        }) => ToolAdmission::MissingResult {
            step_id,
            ordinal,
            invocation_id,
        },
    };

    // Keep diagnostics independent of the receipt list. MissingObserved, for
    // example, rejects the event before it enters CallEvidence::results.
    let last_issue: HashMap<_, _> = tools
        .diagnostics
        .iter()
        .filter_map(|d| Some((d.invocation?, d.seq)))
        .collect();
    let mut steps = Vec::new();
    for step_id in step_ids {
        let step = tools
            .step(step_id)
            .expect("each step event is indexed by the tool projection");
        let mut calls = Vec::new();
        if let Some(end) = &step.end {
            for (ordinal, c) in end.calls.iter().enumerate() {
                calls.push(summarize_call(ordinal, c, &last_issue));
            }
        }
        steps.push(StepSummary {
            step_id,
            started: step.started,
            ended: step.end.as_ref().map(|e| e.seq),
            expected: step.expected_count(),
            calls,
        });
    }
    let exec = state.execution;
    Ok(RecoveryReport {
        session_id,
        last_seq,
        tool_admission,
        unresolved_turn_starts: exec.unresolved_turns().map(|t| t.started).collect(),
        turns: exec.turns,
        steps,
        receipts,
        pending_inputs: state
            .pending
            .queue
            .into_iter()
            .map(|p| p.message_id)
            .collect(),
        tool_diagnostics: tools.diagnostics,
        execution_diagnostics: exec.diagnostics,
        unassigned_steps: exec.unassigned_steps,
        unmatched_ends: exec.unmatched_ends,
        unassigned_failures: exec.unassigned_failures,
    })
}

fn summarize_call(
    ordinal: usize,
    c: &CallEvidence,
    last_issue: &HashMap<ToolInvocationId, u64>,
) -> CallSummary {
    // An orphan event before binding cannot be assigned retroactively.
    let conflict = c
        .proposal
        .is_some_and(|(seq, id)| last_issue.get(&id).is_some_and(|&issue| issue >= seq));
    let receipt = match c.results.as_slice() {
        _ if !c.expected => ReceiptStatus::NotExpected,
        _ if conflict => ReceiptStatus::Inconsistent,
        [] => ReceiptStatus::Missing,
        [only] => ReceiptStatus::Valid { seq: only.seq },
        _ => ReceiptStatus::Inconsistent,
    };
    CallSummary {
        ordinal,
        provider_id: c.provider_id.clone(),
        name: c.name.clone(),
        proposal: c.proposal,
        requested: c.request.as_ref().map(|r| r.0),
        observed: c.observed,
        receipt,
        effect: c.effect_evidence(),
    }
}

#[cfg(test)]
mod tests;
