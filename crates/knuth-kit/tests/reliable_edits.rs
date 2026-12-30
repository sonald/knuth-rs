//! Drive Faux from the actual model context, including the last committed receipt.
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
    AgentEvent, ToolOutcome,
    ids::{HookId, SessionId},
};
use knuth_kit::hooks::OutputOffloadHook;
use knuth_kit::policy::{DefaultPolicyEngine, PolicyMode};
use serde_json::{Value, json};
use std::{fs, path::Path, sync::Arc, time::Duration};

struct Edit(HookId);

fn version(text: &str) -> &str {
    text.lines()
        .nth(1)
        .unwrap()
        .strip_prefix("Version: ")
        .unwrap()
}

#[async_trait::async_trait]
impl ContextHook for Edit {
    fn id(&self) -> HookId {
        self.0
    }

    async fn transform(
        &self,
        ctx: &HookContext,
        view: &ContextView<'_>,
    ) -> Result<ContextPatch, HookError> {
        let path = ctx.workspace.join("settings");
        let results: Vec<_> = view
            .snapshot
            .messages
            .iter()
            .filter_map(|msg| {
                let Message::ToolResult(r) = msg else {
                    return None;
                };
                let [UserContentBlock::Text(t)] = r.content.as_slice() else {
                    panic!("expected text")
                };
                Some((r.is_error, t.text.as_str()))
            })
            .collect();
        let call = |name, args: Value| faux_tool_call(name, args.as_object().unwrap().clone());
        let edit = |v: &str, old: &str, new: &str| {
            call(
                "edit_file",
                json!({
                    "path":path,"expected_version":v,"edits":[{"old_string":old,"new_string":new}]
                }),
            )
        };
        let next = match results.len() {
            0 => vec![call("read_file", json!({"path":path}))],
            1 => {
                let v = version(results[0].1);
                vec![edit(v, "30", "60"), edit(v, "2", "5")]
            }
            3 => {
                assert_ne!(results[1].0, results[2].0);
                assert!(
                    results
                        .iter()
                        .any(|(error, text)| *error && text.contains("read_file"))
                );
                vec![call("read_file", json!({"path":path}))]
            }
            4 => {
                let current = results[3].1;
                let v = version(current);
                assert_ne!(v, version(results[0].1));
                assert!(results[1..3].iter().any(|(err, t)| !err && version(t) == v));
                if current.contains("timeout=60 retries=2") {
                    vec![edit(v, "2", "5")]
                } else {
                    assert!(current.contains("timeout=30 retries=5"));
                    vec![edit(v, "30", "60")]
                }
            }
            5 if view
                .snapshot
                .messages
                .last()
                .is_some_and(|m| matches!(m, Message::ToolResult(_))) =>
            {
                assert!(!results[4].0);
                vec![faux_text("done")]
            }
            // Deliberately reuse a historical version after the user changed the file.
            5 => vec![edit(version(results[4].1), "60", "90")],
            6 => {
                assert!(results[5].0 && results[5].1.contains("version conflict"));
                vec![faux_text("conflict")]
            }
            _ => panic!("unexpected call"),
        };
        set_faux_responses(vec![faux_assistant_message(next)]);
        Ok(ContextPatch::default())
    }
}

fn config(root: &Path, mode: PolicyMode) -> AgentConfig {
    let mut hooks = HookRegistry::new();
    hooks.register(Hook::Context(Arc::new(Edit(HookId::new()))));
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

async fn turn(session: &mut AgentSession) -> anyhow::Result<Vec<(ToolOutcome, String)>> {
    let mut sub = session.subscribe(None).await?;
    session.submit_input("update".into(), vec![]).await?;
    let mut calls = vec![];
    tokio::time::timeout(Duration::from_secs(10), async {
        while let Some(event) = sub.next().await {
            match event.as_durable().map(|e| &e.event) {
                Some(AgentEvent::ToolResultReceived {
                    outcome, content, ..
                }) => calls.push((outcome.clone(), content.clone())),
                Some(AgentEvent::AgentTurnEnded { .. }) => return,
                _ => {}
            }
        }
        panic!("subscription closed");
    })
    .await?;
    Ok(calls)
}

#[tokio::test]
async fn reread_after_same_step_conflict_and_reject_stale_history() -> anyhow::Result<()> {
    let tmp = tempfile::tempdir()?;
    let root = &tmp.path().join("workspace");
    let sessions = &tmp.path().join("session");
    fs::create_dir_all(root)?;
    fs::create_dir_all(sessions)?;
    let file = root.join("settings");
    fs::write(&file, "timeout=30 retries=2")?;
    let id = SessionId::new();
    let config = || config(root, PolicyMode::AcceptEdits);
    let mut session = AgentSession::open(id, "test".into(), String::new(), config(), false).await?;
    session.set_system_prompt("local".into()).await?;
    let calls = turn(&mut session).await?;
    session.close().await?;
    assert_eq!(calls.len(), 5);
    assert_eq!(
        calls
            .iter()
            .filter(|(o, _)| *o == ToolOutcome::Error)
            .count(),
        1
    );
    assert_eq!(fs::read_to_string(&file)?, "timeout=60 retries=5");
    let before = inspect_recovery(id, sessions, root).await?;
    assert_eq!(before.receipts.len(), 5);
    let external = "timeout=60 retries=5 # user";
    fs::write(&file, external)?;
    let (mut session, _, transcript) =
        AgentSession::resume_with_transcript(id, "test".into(), String::new(), config()).await?;
    let edits: Vec<_> = transcript
        .entries
        .iter()
        .filter_map(|e| match e {
            TranscriptEntry::Tool {
                name,
                outcome: ToolOutcome::ExecSuccess,
                summary,
            } if name == "edit_file" => Some(summary),
            _ => None,
        })
        .collect();
    assert_eq!(edits.len(), 2);
    let successful: Vec<_> = calls
        .iter()
        .filter(|(o, t)| o.is_success() && t.starts_with("Edited "))
        .map(|(_, t)| t)
        .collect();
    assert_eq!(edits, successful);
    assert!(edits[1].contains("+timeout=60 retries=5"));
    assert!(edits[1].contains(version(&calls[4].1)));
    assert_eq!(fs::read_to_string(&file)?, external);
    let resumed = turn(&mut session).await?;
    session.close().await?;
    assert_eq!(resumed.len(), 1);
    assert_eq!(resumed[0].0, ToolOutcome::Error);
    assert_eq!(fs::read_to_string(&file)?, external);
    assert_eq!(
        inspect_recovery(id, sessions, root).await?.receipts.len(),
        6
    );
    Ok(())
}
