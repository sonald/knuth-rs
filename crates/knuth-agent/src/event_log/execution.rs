//! Single-loop ordering evidence only. This projection neither admits nor resumes a session.
use super::{DispatchFailure, step_tools::StepToolProgressIndex};
use knuth_core::{
    AgentEvent, StoredEvent,
    ids::{MessageId, StepId, TurnId},
};
use serde::Deserialize;
use std::collections::HashSet;

#[derive(Debug, Default, PartialEq)]
pub(crate) struct ExecutionProgress {
    interval: Option<Interval>,
    seen: HashSet<TurnId>,
    pub(crate) turns: Vec<TurnProgress>,
    pub(crate) diagnostics: Vec<(u64, Issue)>,
    // Explicit facts without a reliable owner, including failures before a turn started.
    pub(crate) unassigned_steps: Vec<(u64, StepId)>,
    pub(crate) unmatched_ends: Vec<(u64, TurnId)>,
    pub(crate) unassigned_failures: Vec<(u64, TurnId, Vec<MessageId>)>,
}

#[derive(Debug, PartialEq)]
struct Interval {
    start: u64,
    state: State,
}

#[derive(Debug, PartialEq)]
enum State {
    Idle,
    Active(usize), // index of this occurrence, never looked up by a possibly reused ID
    Invalid,
}

#[derive(Debug, PartialEq)]
pub(crate) struct TurnProgress {
    pub(crate) id: TurnId,
    pub(crate) interval: Option<u64>,
    pub(crate) started: u64,
    pub(crate) inputs: Vec<MessageId>,
    pub(crate) steps: Vec<StepId>,
    pub(crate) dispatch_failure: Option<u64>,
    pub(crate) end: Option<(u64, EndAssessment)>,
}

#[derive(Debug, PartialEq)]
pub(crate) enum EndAssessment {
    Satisfied,
    Premature,
    Indeterminate,
}

#[derive(Debug, PartialEq)]
pub(crate) enum Issue {
    OutsideInterval(TurnId),
    RepeatedTurn(TurnId),
    Overlap(TurnId, TurnId),
    UnmatchedEnd(TurnId),
    NoOwner(StepId),
    RepeatedStep(StepId),
    AfterDispatchFailure(TurnId, StepId),
    InvalidSuccessor(TurnId, StepId, StepId, Barrier),
    InvalidEnd(TurnId, Vec<(StepId, Barrier)>),
}

/// Snapshot at a transition. Current obligations always come from step_tools.
#[derive(Debug, PartialEq)]
pub(crate) enum Barrier {
    Unfinished,
    NoCalls,
    Outstanding(Vec<usize>),
    Inconsistent,
}

fn barrier(tools: &StepToolProgressIndex, id: StepId) -> Option<Barrier> {
    let Some(step) = tools.step(id) else {
        return Some(Barrier::Inconsistent);
    };
    match step.results_complete() {
        None => Some(Barrier::Unfinished),
        Some(true) => None,
        Some(false) => {
            // A duplicate receipt is contradictory evidence, not a missing receipt.
            let (Some(end), Some(owing)) = (&step.end, step.outstanding()) else {
                return Some(Barrier::Inconsistent);
            };
            let positions: Vec<_> = owing.collect();
            if positions.is_empty() || end.calls.iter().any(|c| c.results.len() > 1) {
                Some(Barrier::Inconsistent)
            } else {
                Some(Barrier::Outstanding(positions))
            }
        }
    }
}

impl ExecutionProgress {
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn unresolved_turns(&self) -> impl Iterator<Item = &TurnProgress> {
        self.turns
            .iter()
            .filter(|t| !matches!(t.end, Some((_, EndAssessment::Satisfied))))
    }

    fn active(&self) -> Option<usize> {
        match self.interval.as_ref()?.state {
            State::Active(index) => Some(index),
            _ => None,
        }
    }

    fn invalid_interval(&self) -> bool {
        matches!(
            self.interval.as_ref().map(|i| &i.state),
            Some(State::Invalid)
        )
    }

    pub(super) fn apply_event(&mut self, stored: &StoredEvent, tools: &StepToolProgressIndex) {
        use AgentEvent::*;
        let seq = stored.stream_seq;
        match &stored.event {
            SessionStarted { .. } => {
                self.interval = Some(Interval {
                    start: seq,
                    state: State::Idle,
                })
            }
            SessionEnded { .. } => self.interval = None,
            AgentTurnStarted {
                turn_id,
                trigger_message_ids,
                ..
            } => {
                let id = *turn_id;
                let index = self.turns.len();
                self.turns.push(TurnProgress {
                    id,
                    started: seq,
                    interval: self.interval.as_ref().map(|i| i.start),
                    inputs: trigger_message_ids.clone(),
                    steps: vec![],
                    dispatch_failure: None,
                    end: None,
                });
                let fresh = self.seen.insert(id);
                if !fresh {
                    self.diagnostics.push((seq, Issue::RepeatedTurn(id)));
                }
                let Some(interval) = &mut self.interval else {
                    self.diagnostics.push((seq, Issue::OutsideInterval(id)));
                    return;
                };
                interval.state = match interval.state {
                    State::Idle if fresh => State::Active(index),
                    State::Active(previous) => {
                        self.diagnostics
                            .push((seq, Issue::Overlap(self.turns[previous].id, id)));
                        State::Invalid
                    }
                    _ => State::Invalid,
                };
            }
            ErrorOccurred {
                details: Some(details),
                ..
            } => {
                let Ok(f) = DispatchFailure::deserialize(details) else {
                    return;
                };
                if let Some(i) = self.active() {
                    let turn = &mut self.turns[i];
                    if turn.id == f.turn_id
                        && turn.inputs == f.message_ids
                        && turn.dispatch_failure.is_none()
                    {
                        turn.dispatch_failure = Some(seq);
                        return;
                    }
                }
                self.unassigned_failures
                    .push((seq, f.turn_id, f.message_ids));
            }
            ModelStepStarted { step_id } => self.start_step(seq, *step_id, tools),
            AgentTurnEnded { turn_id } => self.end_turn(seq, *turn_id, tools),
            _ => {}
        }
    }

    fn start_step(&mut self, seq: u64, id: StepId, tools: &StepToolProgressIndex) {
        // 12A keeps the original start. Reusing it would attribute old evidence to a new step.
        if tools.step(id).and_then(|s| s.started) != Some(seq) {
            self.unassigned_steps.push((seq, id));
            self.diagnostics.push((seq, Issue::RepeatedStep(id)));
            if let Some(interval) = &mut self.interval {
                interval.state = State::Invalid;
            }
            return;
        }
        let Some(index) = self.active() else {
            self.unassigned_steps.push((seq, id));
            if !self.invalid_interval() {
                self.diagnostics.push((seq, Issue::NoOwner(id)));
            }
            return;
        };
        let turn = &mut self.turns[index];
        if let Some(&prev) = turn.steps.last() {
            // Only a completed, nonempty tool batch can lead to a successor in this loop.
            let gap = barrier(tools, prev).or_else(|| {
                (tools.step(prev)?.expected_count() == Some(0)).then_some(Barrier::NoCalls)
            });
            if let Some(gap) = gap {
                self.diagnostics
                    .push((seq, Issue::InvalidSuccessor(turn.id, prev, id, gap)));
            }
        } else if turn.dispatch_failure.is_some() {
            self.diagnostics
                .push((seq, Issue::AfterDispatchFailure(turn.id, id)));
        }
        turn.steps.push(id);
    }

    fn end_turn(&mut self, seq: u64, id: TurnId, tools: &StepToolProgressIndex) {
        let Some(index) = self.active().filter(|&i| self.turns[i].id == id) else {
            self.unmatched_ends.push((seq, id));
            if !self.invalid_interval() {
                self.diagnostics.push((seq, Issue::UnmatchedEnd(id)));
            }
            return;
        };
        let turn = &mut self.turns[index];
        // An earlier step may still owe a result even when the latest one has no calls.
        let gaps: Vec<_> = turn
            .steps
            .iter()
            .filter_map(|&s| barrier(tools, s).map(|b| (s, b)))
            .collect();
        let assessment = if gaps.is_empty() {
            EndAssessment::Satisfied
        } else {
            let uncertain = gaps.iter().any(|(_, b)| *b == Barrier::Inconsistent);
            self.diagnostics.push((seq, Issue::InvalidEnd(id, gaps)));
            if uncertain {
                EndAssessment::Indeterminate
            } else {
                EndAssessment::Premature
            }
        };
        turn.end = Some((seq, assessment));
        if let Some(interval) = &mut self.interval {
            interval.state = State::Idle;
        }
    }
}

#[cfg(test)]
mod tests;
