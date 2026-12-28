//! Durable tool evidence and recovery admission. Never schedules or retries tools.
use ai::{ContentBlock, Message, UserContentBlock};
use knuth_core::{
    AgentEvent, ModelStepEndReason, StoredEvent, ToolOutcome,
    ids::{StepId, ToolInvocationId},
};
use std::collections::{HashMap, HashSet};
use std::fmt;

type Arguments = serde_json::Map<String, serde_json::Value>;

#[derive(Debug, Default, PartialEq)]
pub(crate) struct StepToolProgressIndex {
    steps: HashMap<StepId, StepTools>,
    bindings: HashMap<ToolInvocationId, (StepId, usize)>,
    ambiguous: HashSet<ToolInvocationId>,
    pub(crate) diagnostics: Vec<Diagnostic>,
}

#[derive(Debug, Default, PartialEq)]
pub(crate) struct StepTools {
    pub(crate) started: Option<u64>,
    // None means the set of calls is not known yet, even if the log ends here.
    pub(crate) end: Option<StepEnd>,
    inconsistent: bool,
}

#[derive(Debug, PartialEq)]
pub(crate) struct StepEnd {
    pub(crate) seq: u64,
    pub(crate) reason: ModelStepEndReason,
    pub(crate) message_present: bool,
    // Index by ToolCall ordinal, not content block index or provider ID.
    pub(crate) calls: Vec<CallEvidence>,
    proposed: usize,
}

#[derive(Debug, PartialEq)]
pub(crate) struct CallEvidence {
    pub(crate) provider_id: String,
    pub(crate) name: String,
    pub(crate) original: Arguments,
    pub(crate) expected: bool,
    pub(crate) proposal: Option<(u64, ToolInvocationId)>,
    pub(crate) request: Option<(u64, Arguments)>,
    pub(crate) observed: Option<u64>,
    pub(crate) results: Vec<Receipt>,
}

#[derive(Debug, PartialEq)]
pub(crate) struct Receipt {
    pub(crate) seq: u64,
    pub(crate) outcome: ToolOutcome,
    // Conversation is append-only. Reuse its text rather than copying large outputs.
    pub(crate) message_index: usize,
}

#[derive(Debug, PartialEq)]
pub(crate) struct Diagnostic {
    pub(crate) seq: u64,
    pub(crate) step: Option<StepId>,
    pub(crate) invocation: Option<ToolInvocationId>,
    pub(crate) kind: Issue,
}

#[derive(Debug, PartialEq)]
pub(crate) enum Issue {
    RepeatedStart,
    MissingStart,
    RepeatedEnd,
    MissingMessage,
    UnexpectedProposal,
    ExcessProposal,
    RepeatedBinding,
    ProposalMismatch,
    OrphanRequest,
    OrphanObservation,
    OrphanResult,
    AmbiguousBinding,
    BatchNotProposed,
    StepMismatch,
    RequestMismatch,
    RequestOrder,
    IdentityMismatch,
    ObservationOrder,
    MissingObserved,
    InvalidDirect,
    DuplicateResult,
    ContentConflict,
    OutcomeConflict,
}

#[derive(Debug, PartialEq)]
pub(crate) enum EffectEvidence {
    NoExecutionRequest,
    Unknown,
}

// Progress queries are separate from the session-wide recovery check.
#[cfg_attr(not(test), allow(dead_code))]
impl StepTools {
    pub(crate) fn expected_count(&self) -> Option<usize> {
        self.end
            .as_ref()
            .map(|end| end.calls.iter().filter(|c| c.expected).count())
    }

    pub(crate) fn outstanding(&self) -> Option<impl Iterator<Item = usize> + '_> {
        let end = self.end.as_ref()?;
        Some(
            end.calls
                .iter()
                .enumerate()
                .filter_map(|(i, c)| (c.expected && c.results.len() != 1).then_some(i)),
        )
    }

    /// Only the tool-result obligation. This says nothing about turn completion.
    pub(crate) fn results_complete(&self) -> Option<bool> {
        Some(self.outstanding()?.next().is_none() && !self.inconsistent)
    }
}

impl CallEvidence {
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn effect_evidence(&self) -> EffectEvidence {
        if self.request.is_some() {
            EffectEvidence::Unknown
        } else {
            EffectEvidence::NoExecutionRequest
        }
    }

    fn record_phase(
        &mut self,
        seq: u64,
        event: &AgentEvent,
        messages: &[Message],
    ) -> Result<(), Issue> {
        use AgentEvent::*;
        use Issue::*;
        match event {
            ToolExecutionRequested {
                tool_call_id,
                tool_name,
                arguments,
                ..
            } => {
                if self.provider_id != *tool_call_id || self.name != *tool_name {
                    Err(RequestMismatch)
                } else if self.request.is_some() || !self.results.is_empty() {
                    Err(RequestOrder)
                } else {
                    self.request = Some((seq, arguments.clone()));
                    Ok(())
                }
            }
            ToolExecutionObserved { tool_call_id, .. } => {
                if self.provider_id != *tool_call_id {
                    Err(IdentityMismatch)
                } else if self.request.is_none()
                    || self.observed.is_some()
                    || !self.results.is_empty()
                {
                    Err(ObservationOrder)
                } else {
                    self.observed = Some(seq);
                    Ok(())
                }
            }
            ToolResultReceived {
                tool_call_id,
                tool_name,
                outcome,
                ..
            } => {
                if self.provider_id != *tool_call_id || self.name != *tool_name {
                    Err(IdentityMismatch)
                } else {
                    self.record_result(
                        Receipt {
                            seq,
                            outcome: outcome.clone(),
                            message_index: messages.len() - 1,
                        },
                        messages,
                    )
                }
            }
            _ => unreachable!(),
        }
    }

    fn record_result(&mut self, receipt: Receipt, messages: &[Message]) -> Result<(), Issue> {
        use Issue::*;
        let verdict = if let Some(first) = self.results.first() {
            // For equal outcomes the conversation applies the same lossless error
            // prefix to both strings. Compare their entire text, including whitespace.
            let text = |i| match &messages[i] {
                Message::ToolResult(msg) => match &msg.content[..] {
                    [UserContentBlock::Text(t)] => &t.text,
                    _ => unreachable!("tool results are stored as one text block"),
                },
                _ => unreachable!("receipt must reference a tool result"),
            };
            Err(if first.outcome != receipt.outcome {
                OutcomeConflict
            } else if text(first.message_index) != text(receipt.message_index) {
                ContentConflict
            } else {
                DuplicateResult
            })
        } else if self.request.is_some() && self.observed.is_none() {
            return Err(MissingObserved);
        } else if self.request.is_none()
            && !matches!(
                receipt.outcome,
                ToolOutcome::PolicyDenied | ToolOutcome::Cancelled | ToolOutcome::Error
            )
        {
            return Err(InvalidDirect);
        } else {
            Ok(())
        };
        self.results.push(receipt);
        verdict
    }
}

#[derive(Debug, PartialEq)]
pub(super) enum ToolRecoveryBlock<'a> {
    Inconsistent(&'a Diagnostic),
    MissingResult {
        step_id: StepId,
        ordinal: usize,
        invocation_id: Option<ToolInvocationId>,
    },
}

impl fmt::Display for ToolRecoveryBlock<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Inconsistent(d) => {
                write!(
                    f,
                    "inconsistent tool history at seq={} issue={:?}",
                    d.seq, d.kind
                )?;
                if let Some(step) = d.step {
                    write!(f, " step={step}")?;
                }
                if let Some(id) = d.invocation {
                    write!(f, " invocation={id}")?;
                }
            }
            Self::MissingResult {
                step_id,
                ordinal,
                invocation_id,
            } => {
                write!(
                    f,
                    "incomplete tool results for step={step_id} ordinal={ordinal}"
                )?;
                match invocation_id {
                    Some(id) => write!(f, " invocation={id}")?,
                    None => write!(f, " (not yet proposed)")?,
                }
            }
        }
        Ok(())
    }
}

impl StepToolProgressIndex {
    /// Checks only committed tool obligations. An unfinished model step has
    /// no known obligations yet. Passing this check says nothing about its turn.
    pub(super) fn check_recovery(&self) -> Result<(), ToolRecoveryBlock<'_>> {
        // Diagnostics are appended in stream order, including orphan events
        // without a step and conflicting receipts that must never imply a retry.
        if let Some(d) = self.diagnostics.first() {
            return Err(ToolRecoveryBlock::Inconsistent(d));
        }
        let missing = self.steps.iter().filter_map(|(&step_id, step)| {
            let end = step.end.as_ref()?;
            let ordinal = end.calls.iter().position(|call| {
                call.expected && (call.proposal.is_none() || call.results.len() != 1)
            })?;
            let invocation_id = end.calls[ordinal].proposal.map(|(_, id)| id);
            Some((
                end.seq,
                ToolRecoveryBlock::MissingResult {
                    step_id,
                    ordinal,
                    invocation_id,
                },
            ))
        });
        // A step end has a unique stream sequence. Keep the earliest missing
        // position regardless of HashMap iteration order.
        match missing.min_by_key(|(seq, _)| *seq) {
            Some((_, block)) => Err(block),
            None => Ok(()),
        }
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn step(&self, id: StepId) -> Option<&StepTools> {
        self.steps.get(&id)
    }

    fn report(
        &mut self,
        seq: u64,
        step: Option<StepId>,
        invocation: Option<ToolInvocationId>,
        kind: Issue,
    ) {
        if let Some(id) = step {
            self.steps.entry(id).or_default().inconsistent = true;
        }
        self.diagnostics.push(Diagnostic {
            seq,
            step,
            invocation,
            kind,
        });
    }

    pub(super) fn apply_event(&mut self, stored: &StoredEvent, messages: &[Message]) {
        use AgentEvent::*;
        use Issue::*;
        let seq = stored.stream_seq;
        let (id, claimed, orphan) = match &stored.event {
            ModelStepStarted { step_id } => {
                let s = self.steps.entry(*step_id).or_default();
                if s.started.is_some() || s.end.is_some() {
                    self.report(seq, Some(*step_id), None, RepeatedStart);
                } else {
                    s.started = Some(seq);
                }
                return;
            }
            ModelStepEnded {
                step_id,
                reason,
                assistant_message,
            } => {
                self.finish_step(seq, *step_id, reason, assistant_message.as_ref());
                return;
            }
            ToolCallProposed {
                step_id,
                invocation_id,
                tool_call_id,
                tool_name,
                arguments,
            } => {
                self.bind(
                    seq,
                    *step_id,
                    *invocation_id,
                    tool_call_id,
                    tool_name,
                    arguments,
                );
                return;
            }
            ToolExecutionRequested {
                invocation_id,
                step_id,
                ..
            } => (*invocation_id, Some(*step_id), OrphanRequest),
            ToolExecutionObserved { invocation_id, .. } => {
                (*invocation_id, None, OrphanObservation)
            }
            ToolResultReceived { invocation_id, .. } => (*invocation_id, None, OrphanResult),
            _ => return,
        };
        let Some(&(step, ordinal)) = self.bindings.get(&id) else {
            self.report(seq, claimed, Some(id), orphan);
            return;
        };
        if self.ambiguous.contains(&id) {
            self.report(seq, None, Some(id), AmbiguousBinding);
            return;
        }
        if let Some(other) = claimed
            && other != step
        {
            self.steps.entry(other).or_default().inconsistent = true;
            self.report(seq, Some(step), Some(id), StepMismatch);
            return;
        }
        // Only bind() adds routes, and it never replaces a step or its calls.
        let end = self
            .steps
            .get_mut(&step)
            .and_then(|s| s.end.as_mut())
            .expect("bound step");
        if end.proposed != end.calls.len() {
            self.report(seq, Some(step), Some(id), BatchNotProposed);
            return;
        }
        let call = &mut end.calls[ordinal];
        let outcome = call.record_phase(seq, &stored.event, messages);
        if let Err(issue) = outcome {
            self.report(seq, Some(step), Some(id), issue);
        }
    }

    fn finish_step(
        &mut self,
        seq: u64,
        step: StepId,
        reason: &ModelStepEndReason,
        assistant_message: Option<&ai::AssistantMessage>,
    ) {
        use Issue::*;
        if self.steps.get(&step).is_some_and(|s| s.end.is_some()) {
            self.report(seq, Some(step), None, RepeatedEnd);
            return;
        }
        if self.steps.get(&step).is_none_or(|s| s.started.is_none()) {
            self.report(seq, Some(step), None, MissingStart);
        }
        let expected = matches!(
            reason,
            ModelStepEndReason::Success | ModelStepEndReason::Length | ModelStepEndReason::ToolUse
        );
        if expected && assistant_message.is_none() {
            self.report(seq, Some(step), None, MissingMessage);
        }
        let calls = assistant_message
            .iter()
            .flat_map(|m| &m.content)
            .filter_map(|block| {
                let ContentBlock::ToolCall(c) = block else {
                    return None;
                };
                Some(CallEvidence {
                    provider_id: c.id.clone(),
                    name: c.name.clone(),
                    original: c.arguments.clone(),
                    expected,
                    proposal: None,
                    request: None,
                    observed: None,
                    results: Vec::new(),
                })
            })
            .collect();
        self.steps.entry(step).or_default().end = Some(StepEnd {
            seq,
            reason: reason.clone(),
            message_present: assistant_message.is_some(),
            calls,
            proposed: 0,
        });
    }

    fn bind(
        &mut self,
        seq: u64,
        step: StepId,
        id: ToolInvocationId,
        provider_id: &str,
        name: &str,
        args: &Arguments,
    ) {
        use Issue::*;
        if let Some(&(other, _)) = self.bindings.get(&id) {
            self.ambiguous.insert(id);
            self.steps.entry(other).or_default().inconsistent = true;
            self.report(seq, Some(step), Some(id), RepeatedBinding);
            return;
        }
        // Harness proposes in message order before launching any hook.
        let issue = match self.steps.get_mut(&step).and_then(|s| s.end.as_mut()) {
            Some(end) if end.calls.first().is_some_and(|c| c.expected) => {
                let ordinal = end.proposed;
                match end.calls.get_mut(ordinal) {
                    None => ExcessProposal,
                    Some(c)
                        if c.provider_id == provider_id
                            && c.name == name
                            && &c.original == args =>
                    {
                        c.proposal = Some((seq, id));
                        self.bindings.insert(id, (step, ordinal));
                        end.proposed += 1;
                        return;
                    }
                    _ => ProposalMismatch,
                }
            }
            _ => UnexpectedProposal,
        };
        self.report(seq, Some(step), Some(id), issue);
    }
}

#[cfg(test)]
mod tests;
