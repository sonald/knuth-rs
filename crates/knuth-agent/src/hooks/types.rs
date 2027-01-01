use std::path::PathBuf;

use ai::Context as AiContext;
use ai::{ToolCall, UserContent, UserContentBlock};
use async_trait::async_trait;
use knuth_core::ids::{HookId, SessionId, ToolInvocationId};
use tokio_util::sync::CancellationToken;

use crate::{PendingInput, ToolInput, ToolResult};
use knuth_core::UserMessageIntent;

#[derive(Debug, Clone)]
pub struct HookContext {
    pub session_id: SessionId,
    /// available only for tool use hooks
    pub invocation_id: Option<ToolInvocationId>,
    pub workspace: PathBuf,
    pub cancel: CancellationToken,
    pub session_dir: PathBuf,
}

#[derive(thiserror::Error, Debug)]
pub enum HookError {
    #[error("The hook was cancelled")]
    Cancelled,
    #[error("The hook timed out")]
    Timeout,
}

/// Selects a FIFO prefix and builds the single user message for a turn.
/// Runs synchronously in the actor. Replay uses the recorded outcome.
pub trait InputPolicy: Send + Sync {
    /// The first pending input is always selected. Returning false ends this batch.
    fn include_next(&self, selected: &[&PendingInput], next: &PendingInput) -> bool;

    /// Receives a nonempty batch in acceptance order.
    fn merge(&self, inputs: &[&PendingInput]) -> UserContent {
        if let [only] = inputs {
            return only.content.clone();
        }
        let mut blocks = Vec::new();
        for input in inputs {
            match &input.content {
                UserContent::Text(text) => blocks.push(UserContentBlock::text(text.clone())),
                UserContent::Blocks(parts) => blocks.extend_from_slice(parts),
            }
        }
        UserContent::Blocks(blocks)
    }
}

/// Merge only already queued normal inputs within a fixed window of the first.
pub struct MergeNearbyInputs {
    pub window: std::time::Duration,
}

impl Default for MergeNearbyInputs {
    fn default() -> Self {
        Self {
            window: std::time::Duration::from_secs(5),
        }
    }
}

impl InputPolicy for MergeNearbyInputs {
    fn include_next(&self, selected: &[&PendingInput], next: &PendingInput) -> bool {
        let first = selected[0];
        first.intent == UserMessageIntent::Normal
            && next.intent == UserMessageIntent::Normal
            && (next.accepted_at - first.accepted_at)
                .to_std()
                .is_ok_and(|elapsed| elapsed <= self.window)
    }
}

/// Preserve one turn per input even when several inputs are waiting.
pub struct SingleInput;

impl InputPolicy for SingleInput {
    fn include_next(&self, _: &[&PendingInput], _: &PendingInput) -> bool {
        false
    }
}

pub enum InputHookResult {
    Modify(UserContent),
    Reject(String),
    PassThrough,
}

#[async_trait]
pub trait InputHook: Send + Sync {
    fn id(&self) -> HookId;

    /// Called before a user message is submitted.
    async fn input(
        &self,
        ctx: &mut HookContext,
        input: UserContent,
    ) -> Result<InputHookResult, HookError>;
}

/// Required, scoped context. Called on a blocking worker, never during replay.
/// Include absent files as None so deletion differs from an unvisited scope.
pub trait ProjectInstructionHook: Send + Sync {
    fn scan(
        &self,
        workspace: &std::path::Path,
        directories: &[PathBuf],
    ) -> Result<knuth_core::ProjectInstructions, String>;
}

pub struct ContextView<'a> {
    pub snapshot: &'a AiContext,
}

/// Append-only contribution to the committed model conversation. The harness
/// groups the nonblank strings into a single reminder and suppresses identical
/// repeats. Return only text safe to persist and replay for the whole session.
#[derive(Default, Debug)]
pub struct ContextPatch {
    pub append: Vec<String>,
}

/// Read-only snapshot before dispatch. Hooks cannot rewrite prior messages.
/// May run again if the system prompt changes before the step is committed.
#[async_trait]
pub trait ContextHook: Send + Sync {
    fn id(&self) -> HookId;

    async fn transform(
        &self,
        ctx: &HookContext,
        view: &ContextView<'_>,
    ) -> Result<ContextPatch, HookError>;
}

pub enum ToolCallDecision {
    Allow,
    Deny { reason: String },
}

pub struct BeforeToolUseResult {
    pub modified_arguments: Option<ToolInput>,
    pub permission: ToolCallDecision,
    pub additional_content: Option<UserContent>, // append as user message
}

#[async_trait]
pub trait BeforeToolUseHook: Send + Sync {
    fn id(&self) -> HookId;

    /// Called before a tool call is made.
    async fn transform(
        &self,
        ctx: &HookContext,
        tool_call: &ToolCall,
    ) -> Result<BeforeToolUseResult, HookError>;
}

pub struct ToolResultView {
    /// The call that was executed, after before-tool-use rewrites.
    pub tool_call: ToolCall,
    pub result: ToolResult,
}

pub struct AfterToolUseResult {
    pub modified: Option<ToolResult>,
    pub additional_content: Option<UserContent>, // append as user message
}

impl AfterToolUseResult {
    pub fn pass_through() -> Self {
        Self {
            modified: None,
            additional_content: None,
        }
    }
}

#[async_trait]
pub trait AfterToolUseHook: Send + Sync {
    fn id(&self) -> HookId;

    /// Called after a tool call is made.
    async fn transform(
        &self,
        ctx: &HookContext,
        current: &ToolResultView,
    ) -> Result<AfterToolUseResult, HookError>;
}

#[async_trait]
pub trait SessionStartHook: Send + Sync {
    fn id(&self) -> HookId;

    /// Called when a session starts.
    async fn observe(&self, ctx: &HookContext) -> Result<(), HookError>;
}

#[async_trait]
pub trait SessionEndHook: Send + Sync {
    fn id(&self) -> HookId;

    /// Called when a session ends.
    async fn observe(&self, ctx: &HookContext) -> Result<(), HookError>;
}
