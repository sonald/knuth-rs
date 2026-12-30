//! Exercise the real policy, tool registry and SQLite loop in an isolated Faux process.
use ai::providers::faux::{faux_assistant_message, faux_text, faux_tool_call, set_faux_responses};
use futures::StreamExt;
use knuth_agent::{
    AgentConfig, AgentSession, ReceiptStatus, TranscriptEntry, hooks::HookRegistry,
    inspect_recovery,
};
use knuth_core::{AgentEvent, ToolOutcome, ids::SessionId};
use knuth_kit::{
    policy::{DefaultPolicyEngine, PolicyMode},
    skill::{SkillSet, SkillTool},
};
use serde_json::json;
use std::{collections::HashMap, fs, path::Path, sync::Arc, time::Duration};

fn config(dir: &Path, mode: PolicyMode) -> AgentConfig {
    let mut engine = DefaultPolicyEngine::with_default_tools(mode);
    engine.register(Arc::new(
        SkillTool::new(SkillSet::discover_in(dir, None)).unwrap(),
    ));
    AgentConfig {
        model: ai::Model {
            id: "faux".into(),
            name: "Faux".into(),
            provider: ai::Provider::from("faux"),
            api: ai::Api::from("faux"),
            base_url: String::new(),
            reasoning: false,
            thinking_level_map: None,
            input: vec![],
            cost: ai::ModelCost::default(),
            context_window: 128_000,
            max_tokens: 4096,
            headers: None,
            compat: None,
        },
        options: Default::default(),
        policy_engine: Arc::new(engine),
        policy_context: Default::default(),
        hooks: Arc::new(HookRegistry::new()),
        workspace: dir.to_owned(),
        session_dir: dir.to_owned(),
    }
}

#[tokio::test]
async fn accept_edits_denials_are_durable_and_the_loop_can_continue() -> anyhow::Result<()> {
    let root = tempfile::tempdir()?;
    let dir = root.path();
    let skill = dir.join(".agents/skills/local");
    fs::create_dir_all(&skill)?;
    fs::write(
        skill.join("SKILL.md"),
        "---\nname: local\ndescription: local instructions\n---\nread me",
    )?;
    let bash = dir.join("bash-ran");
    let python = dir.join("python-ran");
    let file = dir.join("settings");
    let call =
        |name, args: serde_json::Value| faux_tool_call(name, args.as_object().unwrap().clone());
    let command = format!(
        "printf ran > '{}'",
        bash.display().to_string().replace('\'', "'\\''")
    );
    let code = format!(
        "from pathlib import Path; Path({}).write_text('ran')",
        json!(python)
    );
    set_faux_responses(vec![
        faux_assistant_message(vec![
            call("bash", json!({"command":command})),
            call("python_exec", json!({"code":code})),
            call("write_file", json!({"path":file,"content":"30"})),
        ]),
        faux_assistant_message(vec![call(
            "edit_file",
            json!({"path":file,"expected_version":"sha256:624b60c58c9d8bfb6ff1886c2fd605d2adeb6ea4da576068201b6c6958ce93f4",
                "edits":[{"old_string":"30","new_string":"60"}]}),
        )]),
        faux_assistant_message(vec![
            call("read_file", json!({"path":file})),
            call("skill", json!({"name":"local"})),
        ]),
        faux_assistant_message(vec![faux_text("done")]),
    ]);
    let id = SessionId::new();
    let mut session = AgentSession::open(
        id,
        "test".into(),
        String::new(),
        config(dir, PolicyMode::AcceptEdits),
        false,
    )
    .await?;
    session.set_system_prompt("local".into()).await?;
    let mut sub = session.subscribe(None).await?;
    session
        .submit_input("update settings".into(), vec![])
        .await?;
    tokio::time::timeout(Duration::from_secs(5), async {
        while !matches!(
            sub.next().await.unwrap().as_durable().map(|e| &e.event),
            Some(AgentEvent::AgentTurnEnded { .. })
        ) {}
    })
    .await?;
    session.close().await?;

    let before = inspect_recovery(id, dir, dir).await?;
    assert!(
        !bash.try_exists()? && !python.try_exists()?,
        "bash={:?}, python={:?}, receipts={:?}",
        fs::read_to_string(&bash),
        fs::read_to_string(&python),
        before.receipts
    );
    assert_eq!(before.turns.len(), 1);
    assert_eq!(before.steps.len(), 4);
    assert!(before.unresolved_turn_starts.is_empty());
    assert_eq!(before.receipts.len(), 6);
    for call in before.steps.iter().flat_map(|step| &step.calls) {
        assert!(call.requested.is_some());
        assert!(matches!(call.receipt, ReceiptStatus::Valid { .. }));
    }
    assert_eq!(fs::read_to_string(&file)?, "60");

    // Even a more permissive policy on reopen must not replay past calls.
    fs::write(&file, "external")?;
    let (session, _, transcript) = AgentSession::resume_with_transcript(
        id,
        "test".into(),
        String::new(),
        config(dir, PolicyMode::BypassPermissions),
    )
    .await?;
    let mut tools = HashMap::new();
    for entry in &transcript.entries {
        if let TranscriptEntry::Tool {
            name,
            outcome,
            summary,
        } = entry
        {
            assert!(tools.insert(name.as_str(), (outcome, summary)).is_none());
        }
    }
    for name in ["bash", "python_exec"] {
        assert_eq!(tools[name].0, &ToolOutcome::PolicyDenied);
        assert!(tools[name].1.contains("accept-edits"));
    }
    for name in ["write_file", "edit_file", "read_file", "skill"] {
        assert_eq!(tools[name].0, &ToolOutcome::ExecSuccess);
    }
    assert!(tools["read_file"].1.contains("   1: 60"));
    assert!(tools["read_file"].1.contains("Version: sha256:"));
    assert_eq!(
        tools["read_file"].1.lines().nth(1),
        tools["edit_file"].1.lines().nth(1)
    );
    assert!(tools["edit_file"].1.contains("+60"));
    assert!(tools["skill"].1.contains("read me"));
    assert!(
        matches!(transcript.entries.last(), Some(TranscriptEntry::Assistant { text, .. }) if text == "done")
    );
    session.close().await?;
    let after = inspect_recovery(id, dir, dir).await?;
    assert_eq!(after.receipts, before.receipts);
    assert_eq!(after.last_seq.unwrap(), before.last_seq.unwrap() + 2);
    assert!(!bash.try_exists()? && !python.try_exists()?);
    assert_eq!(fs::read_to_string(file)?, "external");
    Ok(())
}
