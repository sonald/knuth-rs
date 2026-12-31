use std::io::{self, IsTerminal, Write};

use knuth_core::{AgentEvent, ModelStepEndReason, SessionEvent};

pub fn report(state: &'static str) {
    let mut out = io::stdout().lock();
    if out.is_terminal() {
        let _ = write!(out, "\x1b]7501;state={state}:app=knuth\x1b\\");
        let _ = out.flush();
    }
}

// AgentTurnEnded has no outcome. Tool failures may be followed by another
// model step, so only carry errors forward until the agent resumes work.
pub fn observe(event: &SessionEvent, outcome: &mut &'static str) {
    match event.as_durable().map(|stored| &stored.event) {
        Some(AgentEvent::ModelStepStarted { .. }) => *outcome = "done",
        Some(
            AgentEvent::ErrorOccurred { .. }
            | AgentEvent::ModelStepEnded {
                reason: ModelStepEndReason::Length,
                ..
            },
        ) => *outcome = "error",
        Some(AgentEvent::ModelStepEnded {
            reason: ModelStepEndReason::Cancelled,
            ..
        }) => *outcome = "idle",
        _ => {}
    }
}
