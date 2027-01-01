use ai::{Tool, ToolCall};
use async_trait::async_trait;
use tokio_util::sync::CancellationToken;

use crate::{
    ToolError, ToolProgress, ToolResult, event_log::ActiveInstructions,
    hooks::ProjectInstructionHook,
};
use std::{
    path::{Path, PathBuf},
    sync::Arc,
};

#[derive(Clone, Debug, Default)]
pub struct PolicyContext {
    /// The harness supplies the session's working directory. This is a base
    /// for relative paths, not a restriction on absolute paths.
    pub workspace: Option<std::path::PathBuf>,
    /// Set by the harness for the effective call, independent of live progress.
    pub invocation: Option<crate::ToolInvocationKey>,
    /// Carry the originating model step's precondition through any approval.
    pub write_check: Option<WriteCheck>,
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

/// Resolve existing symlinks, including parent directories of a new file.
/// An unresolved parent traversal or dangling symlink is never considered
/// proof that a target is inside the workspace.
pub fn resolve_target(cwd: &Path, path: impl AsRef<Path>) -> Option<PathBuf> {
    let mut path = cwd.join(path);
    let mut missing = Vec::new();
    loop {
        match path.canonicalize() {
            Ok(mut resolved) => {
                for name in missing.into_iter().rev() {
                    resolved.push(name);
                }
                return Some(resolved);
            }
            Err(e)
                if e.kind() == std::io::ErrorKind::NotFound
                    && path
                        .symlink_metadata()
                        .is_err_and(|e| e.kind() == std::io::ErrorKind::NotFound) =>
            {
                missing.push(path.file_name()?.to_owned());
                path.pop();
            }
            Err(_) => return None,
        }
    }
}

/// A file mutation must still have the same target and applicable instruction
/// versions after waiting for policy approval and the shared mutation lock.
#[derive(Clone)]
pub struct WriteCheck {
    workspace: PathBuf,
    target: PathBuf,
    project: Arc<dyn ProjectInstructionHook>,
    seen: ActiveInstructions,
}

impl std::fmt::Debug for WriteCheck {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WriteCheck").finish_non_exhaustive()
    }
}

impl WriteCheck {
    fn check_rules(&self) -> Result<(), String> {
        // External paths remain subject to live policy, never auto-load their files.
        if !self.target.starts_with(&self.workspace) {
            return Ok(());
        }
        let dir = self
            .target
            .parent()
            .ok_or("Cannot determine target directory")?;
        let observed = self.project.scan(&self.workspace, &[dir.to_owned()])?;
        if observed
            .iter()
            .any(|(scope, body)| self.seen.changed(scope, body.as_deref()))
        {
            return Err("Applicable AGENTS.md instructions changed or have not yet been provided. Review the next context and decide again. Check sibling results before proposing any further calls.".into());
        }
        Ok(())
    }

    pub(crate) fn verify(&self, path: &Path) -> Result<(), ToolError> {
        if resolve_target(Path::new("."), path).as_ref() != Some(&self.target) {
            return Err(ToolError::Message(
                "Write not executed: file target changed. Recheck the path.".into(),
            ));
        }
        self.check_rules()
            .map_err(|reason| ToolError::Message(format!("Write not executed: {reason}")))
    }
}

/// The directory is needed on the next model step even for a withheld write.
#[derive(Default)]
pub struct PreparedTarget {
    pub(crate) directory: Option<PathBuf>,
    pub(crate) write: Option<Result<WriteCheck, String>>,
}

impl PreparedTarget {
    pub(crate) async fn prepare(
        project: Arc<dyn ProjectInstructionHook>,
        seen: ActiveInstructions,
        workspace: PathBuf,
        call: &ToolCall,
    ) -> Self {
        let write = matches!(call.name.as_str(), "edit_file" | "write_file");
        let explore = matches!(call.name.as_str(), "list_dir" | "glob" | "grep");
        if !write && !explore && call.name != "read_file" {
            return Self::default();
        }
        let Some(path) = call
            .arguments
            .get("path")
            .and_then(|v| v.as_str())
            .filter(|p| !p.is_empty())
        else {
            // Missing file arguments fail in the tool. Exploration defaults to the root.
            return Self::default();
        };
        let path = path.to_owned();
        let unresolved = || Self {
            directory: None,
            write: write.then(|| Err("Cannot verify the target path for AGENTS.md.".into())),
        };
        tokio::task::spawn_blocking(move || {
            let workspace = workspace.canonicalize().ok()?;
            let target = resolve_target(&workspace, &path)?;
            let dir = if explore && target.is_dir() {
                target.as_path()
            } else {
                target.parent()?
            };
            let directory = dir.starts_with(&workspace).then(|| dir.to_owned());
            let write = write.then(|| {
                let check = WriteCheck {
                    workspace,
                    target,
                    project,
                    seen,
                };
                check.check_rules()?;
                Ok(check)
            });
            Some(Self { directory, write })
        })
        .await
        .ok()
        .flatten()
        .unwrap_or_else(unresolved)
    }
}
