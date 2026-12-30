use ai::{Tool, ToolCall};
use async_trait::async_trait;
use knuth_agent::ToolInvocationKey;
use knuth_agent::{
    AgentTool, AgentToolRegistry, ToolCapabilities, ToolError, ToolResult,
    policy::{PolicyContext, PolicyEngineTrait},
};
use knuth_core::ToolOutcome;
use std::path::{Path, PathBuf};
use std::{str::FromStr, sync::Arc};
use tokio::sync::{mpsc, oneshot, watch};
use tokio_util::sync::CancellationToken;

/// Only the owner of this request can answer its invocation. A dropped
/// request denies the call. No lookup by model ID or reusable grant.
pub struct ToolApproval {
    key: ToolInvocationKey,
    call: ToolCall,
    cwd: PathBuf,
    target: Option<PathBuf>,
    cancel: CancellationToken,
    reply: oneshot::Sender<bool>,
}

/// Existing terminal clients only receive commands.
pub type CommandApproval = ToolApproval;

impl ToolApproval {
    pub fn key(&self) -> ToolInvocationKey {
        self.key
    }
    pub fn call(&self) -> &ToolCall {
        &self.call
    }
    pub fn cwd(&self) -> &Path {
        &self.cwd
    }
    /// The resolved file target, when available. This can differ from the
    /// displayed argument if it traverses a symbolic link.
    pub fn target(&self) -> Option<&Path> {
        self.target.as_deref()
    }
    pub fn pending(&self) -> bool {
        !self.cancel.is_cancelled() && !self.reply.is_closed()
    }
    /// Reports delivery, not execution. Only the receipt describes the result.
    pub fn respond(self, allow_once: bool) -> bool {
        self.pending() && self.reply.send(allow_once).is_ok()
    }
}

#[derive(Clone, Debug, Default, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum PolicyMode {
    #[serde(alias = "read_only", alias = "readonly")]
    ReadOnly,
    #[serde(alias = "accept_edits", alias = "acceptedits")]
    AcceptEdits,
    Ask,
    #[default]
    #[serde(alias = "default")]
    Auto,
    #[serde(alias = "bypass_permissions", alias = "bypass")]
    BypassPermissions,
}

impl PolicyMode {
    /// Canonical string form, used when rendering the effective config.
    pub fn as_str(&self) -> &'static str {
        match self {
            PolicyMode::ReadOnly => "read-only",
            PolicyMode::AcceptEdits => "accept-edits",
            PolicyMode::Ask => "ask",
            PolicyMode::Auto => "auto",
            PolicyMode::BypassPermissions => "bypass-permissions",
        }
    }
}

impl FromStr for PolicyMode {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "read-only" | "read_only" | "readonly" => Ok(PolicyMode::ReadOnly),
            "accept-edits" | "accept_edits" | "acceptedits" => Ok(PolicyMode::AcceptEdits),
            "ask" => Ok(PolicyMode::Ask),
            "auto" | "default" => Ok(PolicyMode::Auto),
            "bypass-permissions" | "bypass_permissions" | "bypass" => {
                Ok(PolicyMode::BypassPermissions)
            }
            other => Err(format!("unknown policy mode '{other}'")),
        }
    }
}

#[derive(Debug)]
enum Decision {
    Allow,
    Cancelled,
    Deny { reason: String },
}

/// Extra constraints for clients that can change the scope of an open
/// workspace. These never relax the engine's startup policy.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WorkspaceAccess {
    pub read_only: bool,
    /// Canonical roots in addition to the session working directory.
    pub additional_directories: Vec<PathBuf>,
}

// Resolve existing symlinks, including parent directories of a new file.
// An unresolved parent traversal or dangling symlink is never considered
// proof that a target is inside the workspace.
fn resolve_target(cwd: &Path, path: &str) -> Option<PathBuf> {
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

pub struct DefaultPolicyEngine {
    tool_registry: AgentToolRegistry,
    policy_mode: PolicyMode,
    approvals: Option<mpsc::Sender<ToolApproval>>,
    confirm_changes: bool,
    access: Option<watch::Receiver<WorkspaceAccess>>,
}

#[async_trait]
impl PolicyEngineTrait for DefaultPolicyEngine {
    fn schemas(&self) -> Vec<Tool> {
        self.tool_registry.schemas()
    }

    async fn execute(
        &self,
        tool_call: &ToolCall,
        cancel: CancellationToken,
        ctx: &PolicyContext,
    ) -> ToolResult {
        self.execute_with_progress(tool_call, cancel, ctx, None)
            .await
    }

    async fn execute_with_progress(
        &self,
        tool_call: &ToolCall,
        cancel: CancellationToken,
        ctx: &PolicyContext,
        progress: Option<&knuth_agent::ToolProgress>,
    ) -> ToolResult {
        let Some(tool) = self.tool_registry.get(tool_call.name.as_str()) else {
            return ToolResult {
                outcome: ToolOutcome::Error,
                content: ToolError::InvalidTool(tool_call.name.clone()).to_string(),
            };
        };

        let capabilities = tool.description().capabilities;
        let changes = capabilities.intersects(
            ToolCapabilities::WRITE_FILE
                | ToolCapabilities::EXECUTE_COMMAND
                | ToolCapabilities::NETWORK_ACCESS,
        );
        match self
            .decide(capabilities, changes, tool_call, ctx, &cancel)
            .await
        {
            Decision::Deny { reason } => {
                return ToolResult {
                    outcome: ToolOutcome::PolicyDenied,
                    content: reason,
                };
            }
            // The user may have switched to read-only while a request
            // awaited approval. An old grant cannot override that change.
            Decision::Allow if changes && self.read_only() => {
                return ToolResult {
                    outcome: ToolOutcome::PolicyDenied,
                    content: "read-only mode".into(),
                };
            }
            Decision::Allow if !cancel.is_cancelled() => {}
            Decision::Cancelled | Decision::Allow => {
                return ToolResult {
                    outcome: ToolOutcome::Cancelled,
                    content: "Cancelled before tool execution".into(),
                };
            }
        }

        let workspace = ctx.workspace.as_deref().unwrap_or(Path::new("."));
        let result = tool
            .execute_in(workspace, tool_call.arguments.clone(), cancel, progress)
            .await;

        match result {
            Ok(result) => result,
            Err(error) => ToolResult {
                outcome: ToolOutcome::Error,
                content: error.to_string(),
            },
        }
    }
}

impl DefaultPolicyEngine {
    pub fn new(tool_registry: AgentToolRegistry, policy_mode: PolicyMode) -> Self {
        Self {
            tool_registry,
            policy_mode,
            approvals: None,
            confirm_changes: false,
            access: None,
        }
    }

    pub fn with_default_tools(policy_mode: PolicyMode) -> Self {
        let mut registry = AgentToolRegistry::new();
        registry.load_default();
        Self::new(registry, policy_mode)
    }

    pub fn with_skills(policy_mode: PolicyMode, skills: crate::skill::SkillSet) -> Self {
        let mut policy = Self::with_default_tools(policy_mode);
        if let Some(skill) = crate::skill::SkillTool::new(skills) {
            policy.register(Arc::new(skill));
        }
        policy
    }

    /// Interactive editors confirm both writes and commands in auto/ask.
    /// Explicit read-only, accept-edits and bypass policies retain their
    /// meaning. Installing a responder cannot override a policy denial.
    pub fn tool_approvals(&mut self) -> mpsc::Receiver<ToolApproval> {
        let rx = self.command_approvals();
        self.confirm_changes = true;
        rx
    }

    /// Opt in to session-scoped file access. Reads and pre-approved edits
    /// outside the roots need a one-time approval too. No OS sandbox is implied.
    pub fn workspace_access(&mut self, initial: WorkspaceAccess) -> watch::Sender<WorkspaceAccess> {
        let (tx, rx) = watch::channel(initial);
        self.access = Some(rx);
        tx
    }

    fn read_only(&self) -> bool {
        matches!(self.policy_mode, PolicyMode::ReadOnly)
            || self
                .access
                .as_ref()
                .is_some_and(|access| access.borrow().read_only)
    }

    /// Install a single interactive responder for this engine before sharing it.
    pub fn command_approvals(&mut self) -> mpsc::Receiver<CommandApproval> {
        let (tx, rx) = mpsc::channel(1);
        self.approvals = Some(tx);
        self.confirm_changes = false;
        rx
    }

    async fn ask(
        &self,
        call: &ToolCall,
        ctx: &PolicyContext,
        cancel: &CancellationToken,
    ) -> Decision {
        let deny = |reason: &str| Decision::Deny {
            reason: reason.into(),
        };
        let (Some(tx), Some(key)) = (&self.approvals, ctx.invocation) else {
            return deny("This call requires interactive approval");
        };
        let working_dir = || {
            ctx.workspace
                .as_deref()
                .unwrap_or(Path::new("."))
                .canonicalize()
        };
        let Ok(cwd) = working_dir() else {
            return deny("Cannot verify the working directory");
        };
        let resolve = || {
            call.arguments
                .get("path")
                .and_then(|p| p.as_str())
                .and_then(|p| resolve_target(&cwd, p))
        };
        let target = resolve();
        if self.access.is_some() && call.arguments.contains_key("path") && target.is_none() {
            return deny("Cannot verify the file target");
        }
        let (reply, response) = oneshot::channel();
        let request = ToolApproval {
            key,
            call: call.clone(),
            cwd: cwd.clone(),
            target: target.clone(),
            cancel: cancel.clone(),
            reply,
        };
        // The worker can wait for capacity or a human. Neither the actor nor
        // other workers wait on this queue to cancel or commit a result.
        tokio::select! {
            biased;
            _ = cancel.cancelled() => Decision::Cancelled,
            _ = tx.closed() => deny("Approval channel closed"),
            result = async {
                tx.send(request).await.ok()?;
                response.await.ok()
            } => match result {
                Some(true) if working_dir().ok().as_ref() != Some(&cwd) =>
                    deny("Working directory changed, request approval again"),
                Some(true) if resolve() == target => Decision::Allow,
                Some(true) => deny("File target changed, request approval again"),
                Some(false) => deny("User denied this tool call"),
                None => deny("Approval unavailable"),
            }
        }
    }

    pub fn register(&mut self, tool: Arc<dyn AgentTool>) {
        self.tool_registry.register(tool);
    }

    async fn decide(
        &self,
        capabilities: ToolCapabilities,
        changes: bool,
        call: &ToolCall,
        ctx: &PolicyContext,
        cancel: &CancellationToken,
    ) -> Decision {
        if changes && self.read_only() {
            return Decision::Deny {
                reason: "read-only mode".into(),
            };
        }
        if matches!(self.policy_mode, PolicyMode::Ask)
            && matches!(call.name.as_str(), "bash" | "python_exec")
        {
            return self.ask(call, ctx, cancel).await;
        }
        if matches!(self.policy_mode, PolicyMode::AcceptEdits | PolicyMode::Ask)
            && capabilities
                .intersects(ToolCapabilities::EXECUTE_COMMAND | ToolCapabilities::NETWORK_ACCESS)
        {
            return Decision::Deny {
                reason: format!(
                    "{} mode denies command execution and network access",
                    self.policy_mode.as_str()
                ),
            };
        }
        let confirm_change = self.confirm_changes
            && changes
            && matches!(self.policy_mode, PolicyMode::Auto | PolicyMode::Ask);
        if confirm_change || self.outside_workspace(call, ctx, capabilities) {
            return self.ask(call, ctx, cancel).await;
        }
        Decision::Allow
    }

    fn outside_workspace(
        &self,
        call: &ToolCall,
        ctx: &PolicyContext,
        capabilities: ToolCapabilities,
    ) -> bool {
        let Some(access) = &self.access else {
            return false;
        };
        if (matches!(self.policy_mode, PolicyMode::BypassPermissions) && !self.read_only())
            || !capabilities.intersects(ToolCapabilities::READ_FILE | ToolCapabilities::WRITE_FILE)
        {
            return false;
        }
        let path = call
            .arguments
            .get("path")
            .and_then(|p| p.as_str())
            .unwrap_or(".");
        let Some(cwd) = &ctx.workspace else {
            return true;
        };
        let Some(target) = resolve_target(cwd, path) else {
            return true;
        };
        !target.starts_with(cwd)
            && !access
                .borrow()
                .additional_directories
                .iter()
                .any(|root| target.starts_with(root))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use knuth_agent::ToolInput;
    use std::path::PathBuf;
    use std::str::FromStr;

    #[test]
    fn policy_mode_parses_canonical_names() {
        assert_eq!(
            "read-only".parse::<PolicyMode>().unwrap().as_str(),
            "read-only"
        );
        assert_eq!(
            "accept-edits".parse::<PolicyMode>().unwrap().as_str(),
            "accept-edits"
        );
        assert_eq!("auto".parse::<PolicyMode>().unwrap().as_str(), "auto");
        assert_eq!(
            "bypass-permissions".parse::<PolicyMode>().unwrap().as_str(),
            "bypass-permissions"
        );
    }

    #[test]
    fn policy_mode_parses_aliases() {
        assert_eq!(
            "ReadOnly".parse::<PolicyMode>().unwrap().as_str(),
            "read-only"
        );
        assert_eq!("default".parse::<PolicyMode>().unwrap().as_str(), "auto");
        assert_eq!(
            "bypass".parse::<PolicyMode>().unwrap().as_str(),
            "bypass-permissions"
        );
    }

    #[test]
    fn policy_mode_rejects_unknown() {
        assert!("sideways".parse::<PolicyMode>().is_err());
    }

    #[test]
    fn policy_mode_deserializes_from_scalar() {
        let mode: PolicyMode = serde_json::from_str("\"read-only\"").unwrap();
        assert_eq!(mode.as_str(), "read-only");

        let mode: PolicyMode = serde_json::from_str("\"accept_edits\"").unwrap();
        assert_eq!(mode.as_str(), "accept-edits");
    }

    #[test]
    fn policy_mode_defaults_to_auto() {
        assert_eq!(PolicyMode::default().as_str(), "auto");
        let mode = PolicyMode::from_str("auto").unwrap();
        assert!(matches!(mode, PolicyMode::Auto));
    }

    fn ctx() -> PolicyContext {
        PolicyContext::default()
    }

    fn write_call(path: &str, content: &str) -> ToolCall {
        let mut arguments = serde_json::Map::new();
        arguments.insert("path".into(), serde_json::Value::String(path.into()));
        arguments.insert("content".into(), serde_json::Value::String(content.into()));
        ToolCall {
            id: "call-1".into(),
            name: "write_file".into(),
            arguments,
            thought_signature: None,
        }
    }

    fn read_call(path: &str) -> ToolCall {
        let mut arguments = serde_json::Map::new();
        arguments.insert("path".into(), serde_json::Value::String(path.into()));
        ToolCall {
            id: "call-1".into(),
            name: "read_file".into(),
            arguments,
            thought_signature: None,
        }
    }

    fn bash_call(command: &str) -> ToolCall {
        let mut arguments = serde_json::Map::new();
        arguments.insert("command".into(), serde_json::Value::String(command.into()));
        ToolCall {
            id: "call-1".into(),
            name: "bash".into(),
            arguments,
            thought_signature: None,
        }
    }

    fn temp_path(label: &str) -> PathBuf {
        std::env::temp_dir().join(format!(
            "knuth-cli-policy-{label}-{}.txt",
            uuid::Uuid::new_v4()
        ))
    }

    fn workspace_context(root: &Path) -> PolicyContext {
        use knuth_core::ids::{Generation, StepId, ToolInvocationId, TurnId};
        PolicyContext {
            workspace: Some(root.canonicalize().unwrap()),
            invocation: Some(ToolInvocationKey {
                turn_id: TurnId::new(),
                step_id: StepId::new(),
                invocation_id: ToolInvocationId::new(),
                generation: Generation::new(),
            }),
        }
    }

    #[tokio::test]
    async fn workspace_access_checks_resolved_roots_and_rechecks_stale_grants() {
        let tmp = tempfile::tempdir().unwrap();
        let project = tmp.path().join("project");
        let other = tmp.path().join("project-two");
        std::fs::create_dir(&project).unwrap();
        std::fs::create_dir(&other).unwrap();
        std::fs::write(other.join("doc"), "external").unwrap();
        let ctx = workspace_context(&project);
        let mut engine = DefaultPolicyEngine::with_default_tools(PolicyMode::Auto);
        let mut requests = engine.tool_approvals();
        let access = engine.workspace_access(WorkspaceAccess::default());
        let read = read_call("../project-two/doc");
        let outside = engine.execute(&read, CancellationToken::new(), &ctx);
        tokio::pin!(outside);
        let approval = tokio::select! {
            request = requests.recv() => request.unwrap(),
            _ = &mut outside => panic!("read outside roots completed without approval"),
        };
        assert_eq!(
            approval.target(),
            Some(other.canonicalize().unwrap().join("doc").as_path())
        );
        assert!(approval.respond(false));
        assert_eq!(outside.await.outcome, ToolOutcome::PolicyDenied);
        access.send_modify(|scope| {
            scope
                .additional_directories
                .push(other.canonicalize().unwrap())
        });
        let result = tokio::select! {
            _ = requests.recv() => panic!("extra root should be readable"),
            result = engine.execute(&read, CancellationToken::new(), &ctx) => result,
        };
        assert!(result.content.contains("external"));

        let write = write_call("new/file", "never");
        let future = engine.execute(&write, CancellationToken::new(), &ctx);
        tokio::pin!(future);
        let request = tokio::select! {
            r = requests.recv() => r.unwrap(),
            _ = &mut future => panic!("write completed without approval"),
        };
        access.send_modify(|scope| scope.read_only = true);
        assert!(request.respond(true));
        assert_eq!(future.await.outcome, ToolOutcome::PolicyDenied);
        assert!(!project.join("new").exists());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn workspace_access_rejects_a_symlink_retargeted_while_waiting() {
        use std::os::unix::fs::symlink;
        let tmp = tempfile::tempdir().unwrap();
        let project = tmp.path().join("project");
        std::fs::create_dir(&project).unwrap();
        let link = project.join("link");
        symlink(tmp.path(), &link).unwrap();
        let ctx = workspace_context(&project);
        let mut engine = DefaultPolicyEngine::with_default_tools(PolicyMode::AcceptEdits);
        let mut requests = engine.tool_approvals();
        let _access = engine.workspace_access(WorkspaceAccess::default());
        let write = write_call("link/new/file", "never");
        let future = engine.execute(&write, CancellationToken::new(), &ctx);
        tokio::pin!(future);
        let request = tokio::select! {
            r = requests.recv() => r.unwrap(),
            _ = &mut future => panic!("external write completed without approval"),
        };
        assert_eq!(
            request.target(),
            Some(
                tmp.path()
                    .canonicalize()
                    .unwrap()
                    .join("new/file")
                    .as_path()
            )
        );
        std::fs::remove_file(link).unwrap();
        assert!(request.respond(true));
        assert_eq!(future.await.outcome, ToolOutcome::PolicyDenied);
        assert!(!project.join("link").exists());
    }

    #[tokio::test]
    async fn editor_approvals_confirm_writes_once_and_respect_policy_denials() {
        let tmp = tempfile::tempdir().unwrap();
        let ctx = workspace_context(tmp.path());
        let call = write_call("example", "approved");
        let mut engine = DefaultPolicyEngine::with_default_tools(PolicyMode::ReadOnly);
        let mut requests = engine.tool_approvals();
        let denied = engine.execute(&call, CancellationToken::new(), &ctx).await;
        assert_eq!(denied.outcome, ToolOutcome::PolicyDenied);
        assert!(requests.try_recv().is_err());
        for mode in [PolicyMode::Auto, PolicyMode::Ask] {
            let mut engine = DefaultPolicyEngine::with_default_tools(mode);
            let mut requests = engine.tool_approvals();
            for allowed in [false, true] {
                let (result, ()) = tokio::join!(
                    engine.execute(&call, CancellationToken::new(), &ctx),
                    async {
                        let request = requests.recv().await.unwrap();
                        assert_eq!(request.call().arguments, call.arguments);
                        assert_eq!(request.cwd(), tmp.path().canonicalize().unwrap());
                        assert!(request.respond(allowed));
                    }
                );
                assert_eq!(result.outcome.is_success(), allowed);
                assert_eq!(tmp.path().join("example").exists(), allowed);
            }
            let read = engine
                .execute(&read_call("example"), CancellationToken::new(), &ctx)
                .await;
            assert!(read.content.contains("approved"));
            std::fs::remove_file(tmp.path().join("example")).unwrap();
            drop(requests);
            let denied = engine.execute(&call, CancellationToken::new(), &ctx).await;
            assert_eq!(denied.outcome, ToolOutcome::PolicyDenied);
            assert!(!tmp.path().join("example").exists());
        }
    }

    #[tokio::test]
    async fn ask_fails_closed_and_cancel_wins_over_a_ready_reply() {
        use knuth_core::ids::{Generation, StepId, ToolInvocationId, TurnId};

        let mut engine = DefaultPolicyEngine::with_default_tools("ask".parse().unwrap());
        let ctx = PolicyContext {
            workspace: None,
            invocation: Some(ToolInvocationKey {
                turn_id: TurnId::new(),
                step_id: StepId::new(),
                invocation_id: ToolInvocationId::new(),
                generation: Generation::new(),
            }),
        };
        let call = bash_call("printf should-not-run");
        let denied = engine.execute(&call, CancellationToken::new(), &ctx).await;
        assert_eq!(denied.outcome, ToolOutcome::PolicyDenied);
        let mut requests = engine.command_approvals();
        let denied = engine
            .execute(&call, CancellationToken::new(), &PolicyContext::default())
            .await;
        assert_eq!(denied.outcome, ToolOutcome::PolicyDenied);
        for cancel in [false, true] {
            let token = CancellationToken::new();
            let (result, ()) = tokio::join!(engine.execute(&call, token.clone(), &ctx), async {
                let request = requests.recv().await.unwrap();
                if cancel {
                    assert!(request.respond(true));
                    token.cancel();
                } // Otherwise drop the unanswered request.
            });
            assert_eq!(
                result.outcome,
                if cancel {
                    ToolOutcome::Cancelled
                } else {
                    ToolOutcome::PolicyDenied
                }
            );
        }
        drop(requests);
        let denied = engine.execute(&call, CancellationToken::new(), &ctx).await;
        assert_eq!(denied.outcome, ToolOutcome::PolicyDenied);
    }

    #[tokio::test]
    async fn read_only_denies_write_without_creating_file() {
        let path = temp_path("write");
        let engine = DefaultPolicyEngine::with_default_tools(PolicyMode::ReadOnly);
        let result = engine
            .execute(
                &write_call(&path.to_string_lossy(), "must not be written"),
                CancellationToken::new(),
                &ctx(),
            )
            .await;

        let existed = path.exists();
        if existed {
            let _ = std::fs::remove_file(&path);
        }

        assert_eq!(result.outcome, ToolOutcome::PolicyDenied);
        assert!(
            !existed,
            "read-only policy executed write_file against {path:?}"
        );
        assert_eq!(result.content, "read-only mode");
    }

    #[tokio::test]
    async fn read_only_denies_bash() {
        let engine = DefaultPolicyEngine::with_default_tools(PolicyMode::ReadOnly);
        let result = engine
            .execute(
                &bash_call("printf should-not-run"),
                CancellationToken::new(),
                &ctx(),
            )
            .await;

        assert_eq!(result.outcome, ToolOutcome::PolicyDenied);
        assert_eq!(result.content, "read-only mode");
    }

    #[tokio::test]
    async fn read_only_allows_read_file() {
        let path = temp_path("read");
        std::fs::write(&path, "hello from disk").unwrap();

        let engine = DefaultPolicyEngine::with_default_tools(PolicyMode::ReadOnly);
        let result = engine
            .execute(
                &read_call(&path.to_string_lossy()),
                CancellationToken::new(),
                &ctx(),
            )
            .await;
        let _ = std::fs::remove_file(&path);

        assert_eq!(result.outcome, ToolOutcome::ExecSuccess);
        assert!(
            result.content.contains("hello from disk"),
            "got {:?}",
            result.content
        );
    }

    #[tokio::test]
    async fn permissive_modes_allow_write() {
        let modes = [
            PolicyMode::AcceptEdits,
            PolicyMode::Auto,
            PolicyMode::BypassPermissions,
        ];

        for mode in modes {
            let path = temp_path(&format!("allow-{}", mode.as_str()));
            let engine = DefaultPolicyEngine::with_default_tools(mode.clone());
            let result = engine
                .execute(
                    &write_call(&path.to_string_lossy(), "ok"),
                    CancellationToken::new(),
                    &ctx(),
                )
                .await;

            let existed = path.exists();
            if existed {
                let _ = std::fs::remove_file(&path);
            }

            assert_eq!(
                result.outcome,
                ToolOutcome::ExecSuccess,
                "mode {} should allow write",
                mode.as_str()
            );
            assert!(existed, "mode {} did not write {path:?}", mode.as_str());
        }
    }

    #[tokio::test]
    async fn policy_checks_all_capabilities_before_execution() {
        use knuth_agent::{ReadFileTool, ToolDescription};
        use std::sync::atomic::{AtomicBool, Ordering};

        // Use a familiar file tool name even for mixed command/network capabilities.
        struct Probe {
            capabilities: ToolCapabilities,
            called: AtomicBool,
        }

        #[async_trait]
        impl AgentTool for Probe {
            fn schema(&self) -> &Tool {
                ReadFileTool {}.schema()
            }

            fn description(&self) -> ToolDescription {
                ToolDescription {
                    capabilities: self.capabilities,
                    ..ReadFileTool {}.description()
                }
            }

            async fn execute(
                &self,
                _: ToolInput,
                _: CancellationToken,
            ) -> Result<ToolResult, ToolError> {
                self.called.store(true, Ordering::Relaxed);
                Ok(ToolResult {
                    outcome: ToolOutcome::ExecSuccess,
                    content: String::new(),
                })
            }
        }

        use ToolCapabilities as Caps;
        for bits in 0..=Caps::ALL.bits() {
            let capabilities = Caps::from_bits(bits).unwrap();
            let read_only = Caps::READ_FILE.contains(capabilities);
            let files_only = (Caps::READ_FILE | Caps::WRITE_FILE).contains(capabilities);
            for (mode, allowed) in [
                (PolicyMode::ReadOnly, read_only),
                (PolicyMode::AcceptEdits, files_only),
                (PolicyMode::Ask, files_only),
                (PolicyMode::Auto, true),
                (PolicyMode::BypassPermissions, true),
            ] {
                let label = format!("{mode:?} {capabilities:?}");
                let mut engine = DefaultPolicyEngine::new(AgentToolRegistry::new(), mode);
                let probe = Arc::new(Probe {
                    capabilities,
                    called: AtomicBool::new(false),
                });
                engine.register(probe.clone());
                let result = engine
                    .execute(&read_call("unused"), CancellationToken::new(), &ctx())
                    .await;
                assert_eq!(probe.called.load(Ordering::Relaxed), allowed, "{label}");
                let expected = if allowed {
                    ToolOutcome::ExecSuccess
                } else {
                    ToolOutcome::PolicyDenied
                };
                assert_eq!(result.outcome, expected, "{label}");
            }
        }
    }

    #[tokio::test]
    async fn unknown_tool_is_an_error() {
        let engine = DefaultPolicyEngine::with_default_tools(PolicyMode::Auto);
        let result = engine
            .execute(
                &ToolCall {
                    id: "call-1".into(),
                    name: "not_a_tool".into(),
                    arguments: serde_json::Map::new(),
                    thought_signature: None,
                },
                CancellationToken::new(),
                &ctx(),
            )
            .await;

        assert_eq!(result.outcome, ToolOutcome::Error);
        assert!(
            result.content.contains("not_a_tool"),
            "got {:?}",
            result.content
        );
    }
}
