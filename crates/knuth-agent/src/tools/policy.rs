use ai::{Tool, ToolCall};
use async_trait::async_trait;
use tokio_util::sync::CancellationToken;

use crate::{ToolProgress, ToolResult};

#[derive(Clone, Debug, Default)]
pub struct PolicyContext {
    /// The harness supplies the session's working directory. This is a base
    /// for relative paths, not a restriction on absolute paths.
    pub workspace: Option<std::path::PathBuf>,
    /// Set by the harness for the effective call, independent of live progress.
    pub invocation: Option<crate::ToolInvocationKey>,
}

#[async_trait]
pub trait PolicyEngineTrait: Send + Sync {
    /// Model declarations are snapshotted once per open. Reopen the session
    /// to refresh them. All authorizations must be checked during execution.
    fn schemas(&self) -> Vec<Tool>;
    async fn execute(
        &self,
        tool_call: &ToolCall,
        cancel: CancellationToken,
        ctx: &PolicyContext,
    ) -> ToolResult;

    /// Existing engines opt out of ephemeral display updates by default.
    async fn execute_with_progress(
        &self,
        tool_call: &ToolCall,
        cancel: CancellationToken,
        ctx: &PolicyContext,
        _progress: Option<&ToolProgress>,
    ) -> ToolResult {
        self.execute(tool_call, cancel, ctx).await
    }
}
