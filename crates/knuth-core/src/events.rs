use crate::ids::*;
use ai::{AssistantMessage, UserContent};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ToolOutcome {
    ExecSuccess,
    PolicyDenied,
    Cancelled,
    Interrupted,
    Error,
}

impl ToolOutcome {
    pub fn is_success(&self) -> bool {
        matches!(self, ToolOutcome::ExecSuccess)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ModelStepEndReason {
    Success,
    Length,
    ToolUse,
    Error(String),
    Cancelled,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum SessionEndReason {
    Success,
    Error,
    Cancelled,
}

#[derive(Debug, Copy, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum UserMessageIntent {
    Normal,
    Steer,
    Followup,
}

/// Original client representation for an input inserted directly at a turn
/// boundary. Only the effective UserContent goes to the model. A client can
/// reconstruct its retry index from the same commit as the message.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClientSubmission {
    pub source: String,
    pub idempotency_key: Option<String>,
    pub original: serde_json::Value,
}

/// What invalidated an already sent logical prefix. No provider wire semantics.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum RebuildReason {
    SystemPrompt,
    ToolSchemas,
    ProjectionVersion,
    Cancelled,
    Failed,
    Truncated,
    InvalidHistory,
    ProjectInstructions,
}

#[derive(Debug, Copy, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContextRebuild {
    pub reason: RebuildReason,
    /// Zero-based first changed message. A changed header invalidates all messages.
    pub from: usize,
}

#[derive(Debug, Copy, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContextPrefix {
    pub previous_messages: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rebuild: Option<ContextRebuild>,
}

/// Workspace-relative directory (empty for the root) -> AGENTS.md body.
/// None explicitly revokes a source. Missing keys leave other scopes alone.
/// Sorted keys place parents before children and serialize deterministically.
pub type ProjectInstructions = std::collections::BTreeMap<String, Option<String>>;

/// Committed immediately before dispatch. The header is compared across opens
/// without persisting a second copy of the system prompt, tools or history.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StepContext {
    pub version: u32,
    pub tools_sha256: String,
    /// Absent on the first request and immediately after legacy history.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefix: Option<ContextPrefix>,
    /// A new, explicitly durable ContextHook contribution, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reminder: Option<String>,
    /// Only new, changed or revoked instructions. Preserve legacy event hashes.
    #[serde(default, skip_serializing_if = "ProjectInstructions::is_empty")]
    pub instructions: ProjectInstructions,
}

/// The durable session history.
///
/// Every variant is appended to the event store, joins the hash chain, and is
/// replayable: the conversation sent to the model on the next step is derived
/// from these events alone. Streaming progress that only matters to a live
/// observer belongs in [`crate::LiveEvent`] instead.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", content = "data")]
pub enum AgentEvent {
    SessionStarted {
        session_id: SessionId,
    },
    SessionEnded {
        reason: SessionEndReason,
    },

    SystemPromptSet {
        prompt: String,
    },

    // only one agent turn can be active at a time
    AgentTurnStarted {
        turn_id: TurnId,
        /// Accepted inputs consumed by this turn, in queue order.
        trigger_message_ids: Vec<MessageId>,
        /// The single user message produced by the input policy or direct insertion.
        content: UserContent,
        /// Absence must serialize exactly as before for existing event hashes.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        submission: Option<ClientSubmission>,
    },

    AgentTurnEnded {
        turn_id: TurnId,
    },

    ModelStepStarted {
        step_id: StepId,
        /// Omitted on legacy events to preserve their original hashes.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        context: Option<StepContext>,
    },

    ModelStepEnded {
        step_id: StepId,
        reason: ModelStepEndReason,
        assistant_message: Option<AssistantMessage>,
    },

    /// Accepted by the actor, but not yet part of the conversation.
    MessageAccepted {
        message_id: MessageId,
        content: UserContent,
        intent: UserMessageIntent,
    },

    UserMessageCommitted {
        message_id: MessageId, // for idempotency
        content: UserContent,
        intent: UserMessageIntent,
    },

    PendingInputWithdrawn {
        message_id: MessageId,
    },

    ErrorOccurred {
        message: String,
        details: Option<serde_json::Value>,
    },

    /// originally proposed by the tool use policy, then finalized after before_tool_use hook has run
    ToolCallProposed {
        invocation_id: ToolInvocationId,
        step_id: StepId,
        tool_call_id: String,
        tool_name: String,
        arguments: serde_json::Map<String, serde_json::Value>,
    },

    /// finalized after before_tool_use hook has run
    ToolExecutionRequested {
        invocation_id: ToolInvocationId,
        step_id: StepId,
        tool_call_id: String,
        tool_name: String,
        arguments: serde_json::Map<String, serde_json::Value>,
    },

    /// Terminal record of the invocation opened by `ToolExecutionRequested`;
    /// carries the payload that becomes the tool-result message in the
    /// conversation.
    ToolResultReceived {
        invocation_id: ToolInvocationId,
        tool_call_id: String,
        tool_name: String,
        outcome: ToolOutcome,
        content: String,
    },

    /// observed after the tool execution has completed, before the tool result is post-processed
    ToolExecutionObserved {
        invocation_id: ToolInvocationId,
        tool_call_id: String,
    },
}

impl AgentEvent {
    /// Returns the variant name of the event, e.g. `"SessionStarted"`.
    pub fn name(&self) -> &'static str {
        match self {
            AgentEvent::SessionStarted { .. } => "SessionStarted",
            AgentEvent::SessionEnded { .. } => "SessionEnded",
            AgentEvent::SystemPromptSet { .. } => "SystemPromptSet",
            AgentEvent::AgentTurnStarted { .. } => "AgentTurnStarted",
            AgentEvent::AgentTurnEnded { .. } => "AgentTurnEnded",
            AgentEvent::ModelStepStarted { .. } => "ModelStepStarted",
            AgentEvent::ModelStepEnded { .. } => "ModelStepEnded",
            AgentEvent::MessageAccepted { .. } => "MessageAccepted",
            AgentEvent::UserMessageCommitted { .. } => "UserMessageCommitted",
            AgentEvent::PendingInputWithdrawn { .. } => "PendingInputWithdrawn",
            AgentEvent::ToolExecutionRequested { .. } => "ToolExecutionRequested",
            AgentEvent::ToolResultReceived { .. } => "ToolResultReceived",
            AgentEvent::ErrorOccurred { .. } => "ErrorOccurred",
            AgentEvent::ToolCallProposed { .. } => "ToolCallProposed",
            AgentEvent::ToolExecutionObserved { .. } => "ToolExecutionObserved",
        }
    }

    pub fn event_type(&self) -> &'static str {
        match self {
            AgentEvent::SessionStarted { .. } => "session.started",
            AgentEvent::SessionEnded { .. } => "session.ended",
            AgentEvent::AgentTurnStarted { .. } => "turn.started",
            AgentEvent::AgentTurnEnded { .. } => "turn.ended",
            AgentEvent::ModelStepStarted { .. } => "model_step.started",
            AgentEvent::ModelStepEnded { .. } => "model_step.ended",
            AgentEvent::MessageAccepted { .. } => "message.accepted",
            AgentEvent::UserMessageCommitted { .. } => "user_message.committed",
            AgentEvent::PendingInputWithdrawn { .. } => "pending_input.withdrawn",
            AgentEvent::ErrorOccurred { .. } => "error.occurred",
            AgentEvent::SystemPromptSet { .. } => "system_prompt.set",
            AgentEvent::ToolExecutionRequested { .. } => "tool.execution_requested",
            AgentEvent::ToolResultReceived { .. } => "tool.result_received",
            AgentEvent::ToolCallProposed { .. } => "tool.call_proposed",
            AgentEvent::ToolExecutionObserved { .. } => "tool.execution_observed",
        }
    }
}

pub(crate) fn short_string(s: &str) -> impl std::fmt::Display {
    if s.len() <= 32 {
        return s.to_owned();
    }
    format!(
        "…{}",
        s.chars()
            .rev()
            .take(32)
            .collect::<String>()
            .chars()
            .rev()
            .collect::<String>()
    )
}

impl std::fmt::Display for AgentEvent {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            AgentEvent::SystemPromptSet { prompt } => {
                write!(f, "SystemPromptSet(prompt={})", short_string(prompt))
            }
            AgentEvent::SessionStarted { session_id } => {
                write!(f, "SessionStarted(session_id={})", session_id.short())
            }
            AgentEvent::SessionEnded { reason } => {
                write!(f, "SessionEnded(reason={reason:?})")
            }
            AgentEvent::AgentTurnStarted { turn_id, .. } => {
                write!(f, "AgentTurnStarted(turn_id={})", turn_id.short())
            }
            AgentEvent::AgentTurnEnded { turn_id } => {
                write!(f, "AgentTurnEnded(turn_id={})", turn_id.short())
            }
            AgentEvent::ModelStepStarted { step_id, .. } => {
                write!(f, "ModelStepStarted(step_id={})", step_id.short())
            }
            AgentEvent::ModelStepEnded {
                step_id, reason, ..
            } => {
                write!(
                    f,
                    "ModelStepEnded(step_id={}, reason={reason:?})",
                    step_id.short()
                )
            }
            AgentEvent::MessageAccepted { message_id, .. } => {
                write!(f, "MessageAccepted(message_id={})", message_id.short())
            }
            AgentEvent::UserMessageCommitted { intent, .. } => {
                write!(f, "UserMessageCommitted(intent={intent:?})",)
            }
            AgentEvent::PendingInputWithdrawn { message_id } => {
                write!(
                    f,
                    "PendingInputWithdrawn(message_id={})",
                    message_id.short()
                )
            }
            AgentEvent::ToolExecutionRequested {
                invocation_id,
                step_id,
                tool_call_id,
                tool_name,
                ..
            } => {
                write!(
                    f,
                    "ToolExecutionRequested(invocation_id={}, step_id={}, tool_call_id={tool_call_id}, tool_name={tool_name})",
                    invocation_id.short(),
                    step_id.short()
                )
            }
            AgentEvent::ToolResultReceived {
                invocation_id,
                tool_call_id,
                tool_name,
                outcome,
                content,
            } => {
                write!(
                    f,
                    "ToolResultReceived(invocation_id={}, tool_call_id={tool_call_id}, tool_name={tool_name}, outcome={outcome:?}, content={})",
                    invocation_id.short(),
                    short_string(content)
                )
            }
            AgentEvent::ErrorOccurred { message, details } => {
                write!(f, "ErrorOccurred(message={message:?}, details={details:?})")
            }
            AgentEvent::ToolCallProposed {
                invocation_id,
                step_id,
                tool_call_id,
                tool_name,
                ..
            } => {
                write!(
                    f,
                    "ToolCallProposed(invocation_id={}, step_id={}, tool_call_id={tool_call_id}, tool_name={tool_name})",
                    invocation_id.short(),
                    step_id.short()
                )
            }
            AgentEvent::ToolExecutionObserved {
                invocation_id,
                tool_call_id,
            } => {
                write!(
                    f,
                    "ToolExecutionObserved(invocation_id={}, tool_call_id={tool_call_id})",
                    invocation_id.short()
                )
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_tool_events() -> Vec<AgentEvent> {
        let invocation_id = ToolInvocationId::new();
        let step_id = StepId::new();
        vec![
            AgentEvent::ToolCallProposed {
                invocation_id,
                step_id,
                tool_call_id: "call-1".to_string(),
                tool_name: "bash".to_string(),
                arguments: serde_json::Map::new(),
            },
            AgentEvent::ToolExecutionRequested {
                invocation_id,
                step_id,
                tool_call_id: "call-1".to_string(),
                tool_name: "bash".to_string(),
                arguments: serde_json::Map::new(),
            },
            AgentEvent::ToolExecutionObserved {
                invocation_id,
                tool_call_id: "call-1".to_string(),
            },
            AgentEvent::ToolResultReceived {
                invocation_id,
                tool_call_id: "call-1".to_string(),
                tool_name: "bash".to_string(),
                outcome: ToolOutcome::ExecSuccess,
                content: "ok".to_string(),
            },
        ]
    }

    #[test]
    fn durable_tool_events_carry_stable_event_types() {
        let events = sample_tool_events();
        let types: Vec<_> = events.iter().map(AgentEvent::event_type).collect();
        assert_eq!(
            types,
            [
                "tool.call_proposed",
                "tool.execution_requested",
                "tool.execution_observed",
                "tool.result_received",
            ]
        );
    }

    #[test]
    fn pending_input_withdrawn_records_only_the_message_id() {
        let message_id = MessageId::new();
        let event = AgentEvent::PendingInputWithdrawn { message_id };
        assert_eq!(event.event_type(), "pending_input.withdrawn");
        assert_eq!(
            serde_json::to_value(&event).unwrap(),
            serde_json::json!({"type": "PendingInputWithdrawn", "data": {"message_id": message_id}})
        );
    }

    #[test]
    fn agent_event_round_trips_through_serde() {
        for event in sample_tool_events() {
            let expected_name = event.name();
            let json = serde_json::to_string(&event).unwrap();
            let decoded: AgentEvent = serde_json::from_str(&json).unwrap();
            assert_eq!(decoded.name(), expected_name);
            assert_eq!(decoded.event_type(), event.event_type());
        }
    }
}
