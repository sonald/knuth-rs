//! Real Bash, default policy and SQLite. Faux runs without network credentials.
use ai::{
    Message, UserContentBlock,
    providers::faux::{faux_assistant_message, faux_text, faux_tool_call, set_faux_responses},
};
use futures::StreamExt;
use knuth_agent::{
    AgentConfig, AgentSession, TranscriptEntry,
    hooks::{ContextHook, ContextPatch, ContextView, Hook, HookContext, HookError, HookRegistry},
    inspect_recovery,
};
use knuth_core::{
    AgentEvent, LiveEvent, ToolOutcome,
    ids::{HookId, SessionId},
};
use knuth_kit::hooks::OutputOffloadHook;
use knuth_kit::policy::{DefaultPolicyEngine, PolicyMode};
use serde_json::json;
use std::collections::{HashMap, HashSet};
use std::{fs, path::Path, sync::Arc, time::Duration};

fn config(root: &Path, mode: PolicyMode) -> AgentConfig {
    let mut hooks = HookRegistry::new();
    hooks.register(Hook::Context(Arc::new(FollowUp(HookId::new()))));
    hooks.register(Hook::AfterToolUse(Arc::new(OutputOffloadHook::new(
        Default::default(),
    ))));
    AgentConfig {
        model: ai::Model {
            id: "faux".into(),
            name: "Faux".into(),
            provider: "faux".into(),
            api: "faux".into(),
            base_url: String::new(),
            reasoning: false,
            thinking_level_map: None,
            input: vec![],
            cost: Default::default(),
            context_window: 128_000,
            max_tokens: 4096,
            headers: None,
            compat: None,
        },
        options: Default::default(),
        policy_engine: Arc::new(DefaultPolicyEngine::with_default_tools(mode)),
        policy_context: Default::default(),
        hooks: Arc::new(hooks),
        workspace: root.to_owned(),
        session_dir: root.parent().unwrap().join("session"),
    }
}

fn bash(command: String) -> ai::ContentBlock {
    faux_tool_call(
        "bash",
        json!({"command":command}).as_object().unwrap().clone(),
    )
}
struct FollowUp(HookId);
#[async_trait::async_trait]
impl ContextHook for FollowUp {
    fn id(&self) -> HookId {
        self.0
    }
    async fn transform(
        &self,
        ctx: &HookContext,
        view: &ContextView<'_>,
    ) -> Result<ContextPatch, HookError> {
        let results: Vec<_> = view
            .snapshot
            .messages
            .iter()
            .filter_map(|msg| {
                let Message::ToolResult(r) = msg else {
                    return None;
                };
                let [UserContentBlock::Text(text)] = r.content.as_slice() else {
                    panic!("expected text")
                };
                Some((r.is_error, &text.text))
            })
            .collect();
        if !results.is_empty() {
            let response = if results.len() == 2 {
                assert!(results.iter().any(|(err, t)| *err
                    && t.contains("exit status: 7")
                    && t.contains("missing fixture")));
                assert!(results.iter().any(|(err, t)| !err && t.contains("passed")));
                bash(format!(
                    "touch '{}/fixture' && printf fixed",
                    ctx.workspace.display()
                ))
            } else {
                faux_text("done")
            };
            set_faux_responses(vec![faux_assistant_message(vec![response])]);
        }
        Ok(ContextPatch::default())
    }
}

#[tokio::test]
async fn bash_progress_and_receipts() -> anyhow::Result<()> {
    tokio::time::timeout(Duration::from_secs(15), async {
        parallel().await?;
        for mode in [
            PolicyMode::ReadOnly,
            PolicyMode::AcceptEdits,
            PolicyMode::Auto,
        ] {
            deny_or_cancel(mode).await?;
        }
        Ok::<_, anyhow::Error>(())
    })
    .await?
}

async fn parallel() -> anyhow::Result<()> {
    let tmp = tempfile::tempdir()?;
    let root = &tmp.path().join("workspace");
    let sessions = &tmp.path().join("session");
    fs::create_dir_all(root)?;
    fs::create_dir_all(sessions)?;
    let id = SessionId::new();
    let make_config = || config(root, PolicyMode::Auto);
    let mut session =
        AgentSession::open(id, "test".into(), String::new(), make_config(), false).await?;
    session.set_system_prompt("local".into()).await?;
    let mut sub = session.subscribe(None).await?;
    let mut slow = session.subscribe(None).await?;
    // Both provider IDs are deliberately identical. Gate completion on observed progress.
    let call = |script: &str| {
        let mut block = bash(format!("cd '{}' && {script}", root.display()));
        let ai::ContentBlock::ToolCall(tool) = &mut block else {
            unreachable!()
        };
        tool.id = "same".into();
        block
    };
    set_faux_responses(vec![faux_assistant_message(vec![
        call(
            "while ! test -f first; do printf alpha; sleep .03; done; until test -f second; do sleep .02; done; printf 'missing fixture' >&2; exit 7",
        ),
        call(
            "until test -f first; do sleep .02; done; while ! test -f second; do printf beta >&2; sleep .03; done; printf passed",
        ),
    ])]);
    session.submit_input("run tests".into(), vec![]).await?;
    let mut active = HashMap::new();
    let mut seen = HashSet::new();
    let mut receipts = Vec::new();
    while let Some(event) = sub.next().await {
        if let Some(LiveEvent::ToolExecutionUpdated {
            invocation_id,
            step_id,
            snapshot,
            ..
        }) = event.as_live()
        {
            let (step, alpha) = active[invocation_id];
            assert_eq!(*step_id, step);
            if snapshot == "stdout: \nstderr: " {
                continue;
            } // Waiting on the other command.
            assert_eq!(snapshot.contains("alpha"), alpha);
            assert_eq!(snapshot.contains("beta"), !alpha);
            assert!(snapshot.len() <= 1024);
            seen.insert(*invocation_id);
            fs::write(root.join(if alpha { "first" } else { "second" }), "")?;
        }
        match event.as_durable().map(|s| &s.event) {
            Some(AgentEvent::ToolExecutionRequested {
                step_id,
                invocation_id,
                arguments,
                ..
            }) => {
                active.insert(
                    *invocation_id,
                    (
                        *step_id,
                        arguments["command"].as_str().unwrap().contains("alpha"),
                    ),
                );
            }
            Some(AgentEvent::ToolResultReceived {
                invocation_id,
                outcome,
                content,
                ..
            }) => {
                assert!(active.remove(invocation_id).is_some());
                receipts.push((outcome.clone(), content.clone()));
            }
            Some(AgentEvent::AgentTurnEnded { .. }) => break,
            _ => {}
        }
    }
    assert_eq!(seen.len(), 2);
    assert_eq!(receipts.len(), 3);
    assert_eq!(receipts[2].0, ToolOutcome::ExecSuccess);
    assert!(receipts[2].1.contains("fixed") && root.join("fixture").exists());
    let mut replayed = vec![];
    while let Some(event) = slow.next().await {
        match event.as_durable().map(|s| &s.event) {
            Some(AgentEvent::ToolResultReceived {
                outcome, content, ..
            }) => replayed.push((outcome.clone(), content.clone())),
            Some(AgentEvent::AgentTurnEnded { .. }) => break,
            _ => {}
        }
    }
    assert_eq!(receipts, replayed);
    session.close().await?;
    let before = inspect_recovery(id, sessions, root).await?;
    fs::remove_file(root.join("fixture"))?;
    let (session, _, history) =
        AgentSession::resume_with_transcript(id, "test".into(), String::new(), make_config())
            .await?;
    let restored: Vec<_> = history
        .entries
        .iter()
        .filter_map(|entry| match entry {
            TranscriptEntry::Tool {
                name,
                outcome,
                summary,
            } if name == "bash" => Some((outcome, summary)),
            _ => None,
        })
        .collect();
    assert_eq!(restored.len(), receipts.len());
    for ((outcome, summary), (expected, text)) in restored.into_iter().zip(&receipts) {
        assert_eq!(outcome, expected);
        assert!(summary.ends_with(text));
    }
    session.close().await?;
    assert!(!root.join("fixture").exists());
    let after = inspect_recovery(id, sessions, root).await?;
    assert_eq!(before.receipts, after.receipts);
    assert_eq!(before.last_seq.unwrap() + 2, after.last_seq.unwrap());
    Ok(())
}

async fn deny_or_cancel(mode: PolicyMode) -> anyhow::Result<()> {
    let tmp = tempfile::tempdir()?;
    let root = &tmp.path().join("workspace");
    fs::create_dir_all(root)?;
    fs::create_dir_all(tmp.path().join("session"))?;
    let denied = !matches!(mode, PolicyMode::Auto);
    let mut session = AgentSession::open(
        SessionId::new(),
        "test".into(),
        String::new(),
        config(root, mode),
        false,
    )
    .await?;
    session.set_system_prompt("local".into()).await?;
    let mut sub = session.subscribe(None).await?;
    let command = format!(
        "cd '{}' && touch ran && for i in {{1..150}}; do printf running; sleep .02; done",
        root.display()
    );
    set_faux_responses(vec![faux_assistant_message(vec![bash(command)])]);
    session.submit_input("run".into(), vec![]).await?;
    let mut cancelled = false;
    let mut outcomes = vec![];
    while let Some(event) = sub.next().await {
        if let Some(LiveEvent::ToolExecutionUpdated { snapshot, .. }) = event.as_live() {
            assert!(!denied);
            // The first tick can report a spawned but still silent shell.
            // Only stdout after "touch ran" establishes the side effect.
            if !cancelled && snapshot.contains("running") {
                session.cancel_current_turn().await?;
                cancelled = true;
            }
        }
        match event.as_durable().map(|s| &s.event) {
            Some(AgentEvent::ToolResultReceived { outcome, .. }) => outcomes.push(outcome.clone()),
            Some(AgentEvent::AgentTurnEnded { .. }) => break,
            _ => {}
        }
    }
    session.close().await?;
    assert_eq!(cancelled, !denied);
    assert_eq!(root.join("ran").exists(), !denied);
    assert_eq!(
        outcomes,
        [if denied {
            ToolOutcome::PolicyDenied
        } else {
            ToolOutcome::Cancelled
        }]
    );
    Ok(())
}
