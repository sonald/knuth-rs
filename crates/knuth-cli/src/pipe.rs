//! Attribute one stdin line to the turn that actually consumed it.
use anyhow::{Result, bail, ensure};
use knuth_agent::DispatchFailure;
use knuth_core::{
    AgentEvent, SessionEvent,
    ids::{MessageId, StepId, TurnId},
};
use serde::Deserialize;

pub(super) struct PipeTurn {
    target: MessageId,
    running: Option<Running>,
}

struct Running {
    id: TurnId,
    step: Option<StepId>,
    dispatch_failed: bool,
}

impl PipeTurn {
    pub(super) fn new(target: MessageId) -> Self {
        Self {
            target,
            running: None,
        }
    }

    /// Filter before both status tracking and rendering. Only the matching
    /// TurnEnded can reach the caller's normal completion branch.
    pub(super) fn includes(&mut self, event: &SessionEvent) -> Result<bool> {
        let event = match event {
            SessionEvent::Live(live) => {
                return Ok(self.running.as_ref().and_then(|r| r.step) == Some(live.step_id()));
            }
            SessionEvent::Durable(stored) => &stored.event,
        };
        match event {
            AgentEvent::AgentTurnStarted {
                turn_id,
                trigger_message_ids,
                ..
            } => {
                ensure!(
                    self.running.is_none(),
                    "overlapping turns in pipe subscription"
                );
                if trigger_message_ids.contains(&self.target) {
                    self.running = Some(Running {
                        id: *turn_id,
                        step: None,
                        dispatch_failed: false,
                    });
                }
            }
            AgentEvent::PendingInputWithdrawn { message_id } if *message_id == self.target => {
                bail!("submitted input was withdrawn");
            }
            AgentEvent::ErrorOccurred {
                details: Some(details),
                ..
            } => {
                if let Ok(failure) = DispatchFailure::deserialize(details) {
                    if !failure.message_ids.contains(&self.target) {
                        return Ok(false);
                    }
                    // Only a committed start is followed by a compensating end.
                    let Some(turn) = &mut self.running else {
                        bail!("failed to dispatch submitted input");
                    };
                    ensure!(turn.id == failure.turn_id, "conflicting dispatch failure");
                    turn.dispatch_failed = true;
                    return Ok(false);
                }
            }
            AgentEvent::ModelStepStarted { step_id, .. } => {
                // Single-loop turns are serial. Tool events keep this step ID
                // after ModelStepEnded, until the next step starts.
                if let Some(turn) = &mut self.running {
                    turn.step = Some(*step_id);
                }
            }
            AgentEvent::AgentTurnEnded { turn_id } => {
                let Some(turn) = &self.running else {
                    return Ok(false);
                };
                if turn.id != *turn_id {
                    return Ok(false);
                }
                ensure!(!turn.dispatch_failed, "failed to dispatch submitted input");
            }
            AgentEvent::SessionEnded { .. } => {
                bail!("session ended before submitted input finished")
            }
            _ => {}
        }
        Ok(self.running.is_some())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use knuth_core::{LiveEvent, StoredEvent};
    use serde_json::json;

    fn event(event: AgentEvent) -> SessionEvent {
        SessionEvent::Durable(StoredEvent::new(event, 0, None).unwrap())
    }

    fn start(turn_id: TurnId, trigger_message_ids: Vec<MessageId>) -> SessionEvent {
        event(AgentEvent::AgentTurnStarted {
            submission: None,
            turn_id,
            trigger_message_ids,
            content: serde_json::from_value(json!("merged")).unwrap(),
        })
    }

    fn failure(turn_id: TurnId, id: MessageId) -> SessionEvent {
        event(AgentEvent::ErrorOccurred {
            message: "dispatch failed".into(),
            details: Some(json!(DispatchFailure {
                turn_id,
                message_ids: vec![id]
            })),
        })
    }

    #[test]
    fn only_the_consuming_turn_and_its_current_step_reach_the_renderer() {
        let (a, b, c) = (MessageId::new(), MessageId::new(), MessageId::new());
        let (old, target) = (TurnId::new(), TurnId::new());
        let (x, y) = (StepId::new(), StepId::new());
        let end = |turn_id| event(AgentEvent::AgentTurnEnded { turn_id });
        let step = |step_id| {
            event(AgentEvent::ModelStepStarted {
                step_id,
                context: None,
            })
        };
        let text = |step_id| {
            SessionEvent::Live(LiveEvent::AssistantMessageTextDelta {
                step_id,
                content_index: 0,
                delta: "text".into(),
            })
        };
        let mut wait = PipeTurn::new(c);
        for e in [start(old, vec![a]), step(x), text(x), end(old)] {
            assert!(!wait.includes(&e).unwrap());
        }
        assert!(wait.includes(&start(target, vec![b, c])).unwrap());
        assert!(wait.includes(&step(y)).unwrap());
        assert!(!wait.includes(&text(x)).unwrap());
        assert!(wait.includes(&text(y)).unwrap());
        assert!(!wait.includes(&end(old)).unwrap());
        assert!(wait.includes(&end(target)).unwrap());
    }

    #[test]
    fn withdrawal_and_dispatch_failure_before_start_need_no_turn_end() {
        let (old, b) = (MessageId::new(), MessageId::new());
        let withdrawn = |message_id| event(AgentEvent::PendingInputWithdrawn { message_id });
        let mut wait = PipeTurn::new(b);
        assert!(!wait.includes(&withdrawn(old)).unwrap());
        assert!(!wait.includes(&failure(TurnId::new(), old)).unwrap());
        assert!(wait.includes(&failure(TurnId::new(), b)).is_err());
        assert!(PipeTurn::new(b).includes(&withdrawn(b)).is_err());
    }

    #[test]
    fn dispatch_failure_after_start_waits_for_compensating_end() {
        let (id, turn_id) = (MessageId::new(), TurnId::new());
        let mut wait = PipeTurn::new(id);
        assert!(wait.includes(&start(turn_id, vec![id])).unwrap());
        assert!(!wait.includes(&failure(turn_id, id)).unwrap());
        assert!(
            wait.includes(&event(AgentEvent::AgentTurnEnded { turn_id }))
                .is_err()
        );
    }
}
