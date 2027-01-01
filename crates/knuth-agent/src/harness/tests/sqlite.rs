//! End-to-end checks of the persistent session path, including process loss.
use super::*;
use knuth_core::EventStore;
use std::path::Path;

fn config(dir: &Path) -> AgentConfig {
    let mut config = test_config(passthrough_engine());
    config.workspace = dir.to_owned();
    config.session_dir = dir.to_owned();
    config
}

async fn store(dir: &Path, id: SessionId, resume: bool) -> SqliteEventStore {
    SqliteEventStore::open(id, dir, dir, resume).await.unwrap()
}

async fn resume(dir: &Path, id: SessionId) -> std::io::Result<AgentSession> {
    AgentSession::open(id, "test".into(), String::new(), config(dir), true).await
}

async fn strict_resume(path: &Path, id: SessionId) -> std::io::Result<AgentSession> {
    AgentSession::resume_with_required_system_prompt(id, "test".into(), String::new(), config(path))
        .await
}

#[tokio::test]
async fn sqlite_tool_admission_does_not_establish_prompt_readiness() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path();
    let id = SessionId::new();
    let mut actor = AgentActor::with_log(
        id,
        config(path),
        EventLog::new(Box::new(store(path, id, false).await)),
    );
    actor.initialize(OpenMode::Create).await.unwrap();
    drop(actor); // Stop at SessionStarted, without a prompt or an on_stop event.
    let report = crate::inspect_recovery(id, path, path).await.unwrap();
    assert_eq!(report.last_seq, Some(0));
    assert_eq!(report.tool_admission, crate::ToolAdmission::Allowed);
    assert!(
        AgentSession::resume_with_transcript(id, "test".into(), String::new(), config(path))
            .await
            .is_err()
    );
    let err = strict_resume(path, id)
        .await
        .err()
        .expect("missing prompt accepted");
    assert!(err.to_string().contains("no committed system prompt"));
    assert_eq!(
        store(path, id, true)
            .await
            .range(0, 10)
            .await
            .unwrap()
            .len(),
        1
    );
    resume(path, id).await.unwrap().close().await.unwrap();
    let events = store(path, id, true).await.range(0, 10).await.unwrap();
    assert_eq!(events.len(), 3);
    assert!(matches!(events[0].event, AgentEvent::SessionStarted { .. }));
    assert!(matches!(events[1].event, AgentEvent::SessionStarted { .. }));
    assert!(matches!(events[2].event, AgentEvent::SessionEnded { .. }));
}

#[tokio::test]
async fn sqlite_strict_resume_rejects_incomplete_history_before_start() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path();
    let id = SessionId::new();
    drop(store(path, id, false).await);
    for expected in [0, 1, 2] {
        let error = strict_resume(path, id)
            .await
            .err()
            .expect("missing prompt accepted");
        assert!(error.to_string().contains("no committed system prompt"));
        let db = store(path, id, true).await;
        assert_eq!(db.range(0, 10).await.unwrap().len(), expected);
        match expected {
            0 => db
                .append(AgentEvent::SessionStarted { session_id: id })
                .await
                .unwrap(),
            1 => db
                .append(AgentEvent::SessionEnded {
                    reason: SessionEndReason::Success,
                })
                .await
                .unwrap(),
            _ => break,
        };
    }
    // Generic callers may still open the same log without a system prompt.
    resume(path, id).await.unwrap().close().await.unwrap();
}

#[tokio::test]
async fn sqlite_strict_resume_keeps_last_prompt_and_does_not_dispatch() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path();
    let id = SessionId::new();
    let mut session = AgentSession::open(id, "test".into(), String::new(), config(path), false)
        .await
        .unwrap();
    for prompt in ["P0", "P1", ""] {
        session.set_system_prompt(prompt.into()).await.unwrap();
    }
    session.close().await.unwrap();
    let pending = MessageId::new();
    let db = store(path, id, true).await;
    db.append(AgentEvent::MessageAccepted {
        message_id: pending,
        content: UserContent::Text("queued".into()),
        intent: UserMessageIntent::Normal,
    })
    .await
    .unwrap();
    drop(db);
    for _ in 0..2 {
        strict_resume(path, id)
            .await
            .unwrap()
            .close()
            .await
            .unwrap();
    }
    let db = store(path, id, true).await;
    let events = db.range(0, 20).await.unwrap();
    let prompts: Vec<_> = events
        .iter()
        .filter_map(|e| match &e.event {
            AgentEvent::SystemPromptSet { prompt } => Some(prompt.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(prompts, ["P0", "P1", ""]);
    assert_eq!(events.len(), 10);
    for [start, end] in events[6..].as_chunks::<2>().0 {
        assert!(matches!(start.event, AgentEvent::SessionStarted { .. }));
        assert!(matches!(end.event, AgentEvent::SessionEnded { .. }));
    }
    let mut log = EventLog::new(Box::new(db));
    log.recover().await.unwrap();
    assert_eq!(log.committed_system_prompt(), Some(""));
    assert_eq!(log.pending_inputs()[0].message_id, pending);
}

#[tokio::test]
async fn sqlite_prompt_write_failure_is_reported_and_never_ends_in_success() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path();
    let id = SessionId::new();
    let mut session = AgentSession::open(id, "test".into(), String::new(), config(path), false)
        .await
        .unwrap();
    let mut events = session.subscribe(None).await.unwrap();
    let db = rusqlite::Connection::open(path.join("events.sqlite3")).unwrap();
    db.execute_batch(
        "CREATE TRIGGER deny_prompt BEFORE INSERT ON events WHEN NEW.event_type='system_prompt.set'
         BEGIN SELECT RAISE(ABORT, 'prompt refused'); END;",
    )
    .unwrap();
    drop(db);
    assert!(matches!(
        session.set_system_prompt("P0".into()).await,
        Err(AgentSessionError::StoreError(EventStoreError::AppendFailed(message)))
            if message.contains("prompt refused")
    ));
    assert!(matches!(
        next_durable_event(&mut events).await,
        AgentEvent::SessionEnded {
            reason: SessionEndReason::Error
        }
    ));
    session.close().await.unwrap();
    assert!(strict_resume(path, id).await.is_err());
    let rows = store(path, id, true).await.range(0, 10).await.unwrap();
    assert_eq!(rows.len(), 2);
    assert!(matches!(
        rows[1].event,
        AgentEvent::SessionEnded {
            reason: SessionEndReason::Error
        }
    ));
}

#[tokio::test]
async fn sqlite_replay_restores_only_pending_inputs_and_one_effective_message() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path();
    let id = SessionId::new();
    let mut actor = AgentActor::with_log(
        id,
        config(path),
        EventLog::new(Box::new(store(path, id, false).await)),
    );
    actor.initialize(OpenMode::Create).await.unwrap();
    let mut ids = Vec::new();
    for text in ["M1", "M2", "M3"] {
        ids.push(
            actor
                .accept_input(text.into(), vec![], UserMessageIntent::Normal)
                .await
                .unwrap(),
        );
    }
    actor.withdraw_pending_input(ids[1]).await.unwrap();
    let turn_id = TurnId::new();
    actor
        .log
        .commit(AgentEvent::AgentTurnStarted {
            submission: None,
            turn_id,
            trigger_message_ids: vec![ids[0], ids[2]],
            content: UserContent::Text("merged".into()),
        })
        .await
        .unwrap();
    actor
        .log
        .commit(AgentEvent::AgentTurnEnded { turn_id })
        .await
        .unwrap();
    for text in ["M4", "M5", "failed"] {
        ids.push(
            actor
                .accept_input(text.into(), vec![], UserMessageIntent::Normal)
                .await
                .unwrap(),
        );
    }
    actor
        .log
        .commit(AgentEvent::ErrorOccurred {
            message: "dispatch".into(),
            details: Some(serde_json::json!(DispatchFailure {
                message_ids: vec![ids[5]],
                turn_id: TurnId::new()
            })),
        })
        .await
        .unwrap();
    let accepted_at = actor.log.pending_inputs()[0].accepted_at;
    drop(actor);

    let mut log = EventLog::new(Box::new(store(path, id, true).await));
    log.recover().await.unwrap();
    assert_eq!(log.messages().len(), 1);
    assert_eq!(user_text(&log.messages()[0]), "merged");
    assert_eq!(
        log.pending_inputs()
            .iter()
            .map(|p| p.message_id)
            .collect::<Vec<_>>(),
        ids[3..5]
    );
    assert_eq!(log.pending_inputs()[0].accepted_at, accepted_at);
    assert!(!path.join("messages.jsonl").exists());
}

#[tokio::test]
async fn sqlite_recovery_checks_page_boundary_and_never_appends_on_failure() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path();
    let id = SessionId::new();
    let db = store(path, id, false).await;
    for i in 0..130 {
        db.append(AgentEvent::SystemPromptSet {
            prompt: format!("prompt {i}"),
        })
        .await
        .unwrap();
    }
    drop(db);
    resume(path, id).await.unwrap().close().await.unwrap();
    let db = rusqlite::Connection::open(path.join("events.sqlite3")).unwrap();
    let count = || {
        db.query_row("SELECT COUNT(*) FROM events", [], |r| r.get::<_, i64>(0))
            .unwrap()
    };
    assert_eq!(count(), 132);
    for (column, replacement, expected) in [
        ("parent_hash", "'wrong'", "Broken hash chain"),
        ("hash", "'wrong'", "Invalid event hash"),
        ("event_type", "'wrong'", "event type mismatch"),
        ("payload", "x'00'", "Failed to range"),
        ("seq", "999", "Expected event at seq 128"),
    ] {
        let value: rusqlite::types::Value = db
            .query_row(
                &format!("SELECT {column} FROM events WHERE seq=128"),
                [],
                |r| r.get(0),
            )
            .unwrap();
        db.execute(
            &format!("UPDATE events SET {column}={replacement} WHERE seq=128"),
            [],
        )
        .unwrap();
        let error = resume(path, id).await.err().expect("corrupt log accepted");
        assert!(error.to_string().contains(expected), "{error}");
        assert_eq!(count(), 132);
        db.execute(
            &format!("UPDATE events SET {column}=?1 WHERE seq=?2"),
            rusqlite::params![value, if column == "seq" { 999 } else { 128 }],
        )
        .unwrap();
    }
    resume(path, id).await.unwrap().close().await.unwrap();
    assert_eq!(count(), 134);
}

#[tokio::test]
async fn sqlite_refused_start_and_acceptance_have_no_visible_side_effects() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path();
    let id = SessionId::new();
    drop(store(path, id, false).await);
    let db = rusqlite::Connection::open(path.join("events.sqlite3")).unwrap();
    db.execute_batch(
        "CREATE TRIGGER deny_start BEFORE INSERT ON events WHEN NEW.event_type='session.started'
         BEGIN SELECT RAISE(ABORT, 'start refused'); END;",
    )
    .unwrap();
    assert!(resume(path, id).await.is_err());
    assert!(
        store(path, id, true)
            .await
            .range(0, 1)
            .await
            .unwrap()
            .is_empty()
    );
    db.execute_batch(
        "DROP TRIGGER deny_start;
         CREATE TRIGGER deny_input BEFORE INSERT ON events WHEN NEW.event_type='message.accepted'
         BEGIN SELECT RAISE(ABORT, 'input refused'); END;",
    )
    .unwrap();
    let mut session = resume(path, id).await.unwrap();
    let mut events = session.subscribe(None).await.unwrap();
    assert!(matches!(
        session.submit_input("rejected".into(), vec![]).await,
        Err(AgentSessionError::StoreError(
            EventStoreError::AppendFailed(_)
        ))
    ));
    session.close().await.unwrap();
    assert!(matches!(
        next_durable_event(&mut events).await,
        AgentEvent::SessionEnded { .. }
    ));
    let log = store(path, id, true).await.range(0, 10).await.unwrap();
    assert_eq!(log.len(), 2);
    assert!(matches!(log[0].event, AgentEvent::SessionStarted { .. }));
    assert!(matches!(log[1].event, AgentEvent::SessionEnded { .. }));
}

#[tokio::test]
async fn sqlite_unanswered_tool_call_blocks_resume_until_its_result_exists() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path();
    let id = SessionId::new();
    let db = store(path, id, false).await;
    let call = dummy_tool_call();
    let mut message = faux_assistant_message(vec![ContentBlock::ToolCall(call.clone())]);
    message.usage.cost.total = 0.00003510297500000001;
    let step_id = StepId::new();
    let invocation_id = ToolInvocationId::new();
    db.append(AgentEvent::ModelStepStarted {
        step_id,
        context: None,
    })
    .await
    .unwrap();
    db.append(AgentEvent::ModelStepEnded {
        step_id,
        reason: ModelStepEndReason::ToolUse,
        assistant_message: Some(message),
    })
    .await
    .unwrap();
    db.append(AgentEvent::ToolCallProposed {
        step_id,
        invocation_id,
        tool_call_id: call.id.clone(),
        tool_name: call.name.clone(),
        arguments: call.arguments.clone(),
    })
    .await
    .unwrap();
    db.append(AgentEvent::ToolExecutionRequested {
        step_id,
        invocation_id,
        tool_call_id: call.id.clone(),
        tool_name: call.name.clone(),
        arguments: call.arguments,
    })
    .await
    .unwrap();
    db.append(AgentEvent::ToolExecutionObserved {
        invocation_id,
        tool_call_id: call.id.clone(),
    })
    .await
    .unwrap();
    drop(db);
    let error = resume(path, id)
        .await
        .err()
        .expect("unpaired call accepted");
    assert!(
        error.to_string().contains("incomplete tool results"),
        "{error}"
    );
    let db = store(path, id, true).await;
    assert_eq!(db.range(0, 10).await.unwrap().len(), 5);
    db.append(AgentEvent::ToolResultReceived {
        invocation_id,
        tool_call_id: call.id,
        tool_name: call.name,
        outcome: ToolOutcome::ExecSuccess,
        content: "result".into(),
    })
    .await
    .unwrap();
    drop(db);
    resume(path, id).await.unwrap().close().await.unwrap();
    let db = store(path, id, true).await;
    assert_eq!(db.range(0, 10).await.unwrap().len(), 8);
}

#[tokio::test]
async fn sqlite_matching_provider_id_cannot_repair_malformed_history() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path();
    let id = SessionId::new();
    let db = store(path, id, false).await;
    let call = dummy_tool_call();
    db.append(AgentEvent::ModelStepEnded {
        step_id: StepId::new(),
        reason: ModelStepEndReason::ToolUse,
        assistant_message: Some(faux_assistant_message(vec![ContentBlock::ToolCall(
            call.clone(),
        )])),
    })
    .await
    .unwrap();
    db.append(AgentEvent::ToolResultReceived {
        invocation_id: ToolInvocationId::new(),
        tool_call_id: call.id,
        tool_name: call.name,
        outcome: ToolOutcome::ExecSuccess,
        content: "result".into(),
    })
    .await
    .unwrap();
    let log = EventLog::new(Box::new(db));
    let candidate = log.replay_candidate().await.unwrap();
    assert_eq!(candidate.step_tools.diagnostics.len(), 2);
    drop(log);
    let error = resume(path, id)
        .await
        .err()
        .expect("malformed log accepted");
    assert!(error.to_string().contains("issue=MissingStart"), "{error}");
    assert_eq!(
        store(path, id, true)
            .await
            .range(0, 10)
            .await
            .unwrap()
            .len(),
        2
    );
}

// Run this same test binary as a child. The context hook keeps the first
// turn active without invoking a model. The parent kills us without Drop.
#[derive(Default)]
struct BlockContext(HookId);
#[async_trait]
impl crate::hooks::ContextHook for BlockContext {
    fn id(&self) -> HookId {
        self.0
    }
    async fn transform(
        &self,
        _: &HookContext,
        _: &crate::hooks::ContextView<'_>,
    ) -> Result<ContextPatch, HookError> {
        std::future::pending().await
    }
}

async fn crash_child(path: &Path, stage: &str) {
    let id = SessionId::new();
    let mut config = config(path);
    let mut hooks = HookRegistry::new();
    hooks.register(Hook::Context(Arc::new(BlockContext::default())));
    config.hooks = Arc::new(hooks);
    let mut session = AgentSession::open(id, "test".into(), String::new(), config, false)
        .await
        .unwrap();
    let mut sub = session.subscribe(None).await.unwrap();
    let active = session.submit_input("active".into(), vec![]).await.unwrap();
    while !matches!(
        next_durable_event(&mut sub).await,
        AgentEvent::AgentTurnStarted { .. }
    ) {}
    let mut pending = None;
    if stage != "started" {
        let input = session.submit_input("queued".into(), vec![]).await.unwrap();
        pending = Some(input);
        if stage == "withdrawn" {
            assert!(session.withdraw_pending_input(input).await.unwrap());
        }
    }
    let db = rusqlite::Connection::open(path.join("events.sqlite3")).unwrap();
    if stage == "transaction" {
        db.execute_batch("BEGIN IMMEDIATE; UPDATE events SET hash='uncommitted';")
            .unwrap();
    }
    std::fs::write(
        path.join("snapshot"),
        serde_json::to_vec(&(id, active, pending)).unwrap(),
    )
    .unwrap();
    std::fs::rename(path.join("snapshot"), path.join("ready")).unwrap();
    tokio::time::sleep(Duration::from_secs(30)).await;
    panic!("parent did not terminate child");
}

#[tokio::test]
async fn sqlite_crash_recovery() {
    const STAGE: &str = "KNUTH_SQLITE_CRASH_TEST_STAGE";
    if let Ok(stage) = std::env::var(STAGE) {
        crash_child(&std::env::current_dir().unwrap(), &stage).await;
        return;
    }
    for stage in ["started", "accepted", "withdrawn", "transaction"] {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path();
        let mut child = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "harness::tests::sqlite::sqlite_crash_recovery",
                "--nocapture",
            ])
            .env(STAGE, stage)
            .current_dir(path)
            .spawn()
            .unwrap();
        let ready = path.join("ready");
        let result = timeout(Duration::from_secs(10), async {
            while !ready.exists() {
                assert!(
                    child.try_wait().unwrap().is_none(),
                    "child exited at {stage}"
                );
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await;
        let locked = SqliteEventStore::open(SessionId::new(), path, path, true).await;
        child.kill().unwrap();
        child.wait().unwrap();
        result.unwrap();
        assert!(
            locked
                .unwrap_err()
                .to_string()
                .contains("cannot lock session")
        );
        let (id, active, pending): (SessionId, MessageId, Option<MessageId>) =
            serde_json::from_slice(&std::fs::read(ready).unwrap()).unwrap();
        let mut session = resume(path, id).await.unwrap();
        assert!(!session.withdraw_pending_input(active).await.unwrap());
        if let Some(input) = pending {
            assert_eq!(
                session.withdraw_pending_input(input).await.unwrap(),
                stage != "withdrawn"
            );
        }
        session.close().await.unwrap();
        let events = store(path, id, true).await.range(0, 20).await.unwrap();
        assert_eq!(
            events
                .iter()
                .filter(|e| matches!(e.event, AgentEvent::AgentTurnStarted { .. }))
                .count(),
            1
        );
        assert!(
            !events
                .iter()
                .any(|e| matches!(e.event, AgentEvent::ModelStepStarted { .. }))
        );
        assert_eq!(
            events
                .iter()
                .filter(|e| matches!(e.event, AgentEvent::SessionEnded { .. }))
                .count(),
            1
        );
        assert_eq!(
            events
                .iter()
                .filter(|e| matches!(e.event, AgentEvent::PendingInputWithdrawn { .. }))
                .count(),
            usize::from(pending.is_some())
        );
    }
}

mod prefix;
mod step_tools;

// Record the current scheduling behavior. A failed turn doesn't establish that
// the next input's business prerequisites were satisfied.
#[tokio::test]
async fn sqlite_anthropic_bad_batch_ends_turn_before_queued_input() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path();
    let id = SessionId::new();
    let server = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let mut cfg = config(path);
    cfg.model.api = Api::known(ai::KnownApi::AnthropicMessages);
    cfg.model.provider = Provider::from("anthropic");
    cfg.model.base_url = format!("http://{}", server.local_addr().unwrap());
    cfg.options.api_key = Some("local-test".into());
    let mut session = AgentSession::open(id, "test".into(), String::new(), cfg, false)
        .await
        .unwrap();
    session.set_system_prompt("local".into()).await.unwrap();
    let mut sub = session.subscribe(None).await.unwrap();
    let m0 = session.submit_input("M0".into(), vec![]).await.unwrap();
    // Hold back the first HTTP response until M1 is durably queued.
    let mut socket = timeout(Duration::from_secs(5), server.accept())
        .await
        .unwrap()
        .unwrap()
        .0;
    let m1 = session.submit_input("M1".into(), vec![]).await.unwrap();
    let batch = r#"data: {"type":"content_block_start","index":0,"content_block":{"type":"tool_use","name":"counter","id":"a","input":{}}}

data: {"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{}"}}

data: {"type":"content_block_stop","index":0}

data: {"type":"content_block_start","index":1,"content_block":{"type":"tool_use","name":"counter","id":"b","input":{}}}

data: {"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{\"x\":1"}}

data: {"type":"content_block_stop","index":1}

data: {"type":"message_delta","delta":{"stop_reason":"tool_use"}}

data: {"type":"message_stop"}

"#;
    let finish = "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"}}\n\ndata: {\"type\":\"message_stop\"}\n\n";
    for (body, trigger) in [(batch, m0), (finish, m1)] {
        if trigger == m1 {
            socket = timeout(Duration::from_secs(5), server.accept())
                .await
                .unwrap()
                .unwrap()
                .0;
        }
        let mut buf = [0; 8192];
        assert!(socket.read(&mut buf).await.unwrap() > 0);
        let response = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        socket.write_all(response.as_bytes()).await.unwrap();
        let mut events = vec![];
        loop {
            let event = next_durable_event(&mut sub).await;
            if let AgentEvent::AgentTurnStarted {
                trigger_message_ids,
                ..
            } = &event
            {
                assert_eq!(trigger_message_ids, &[trigger]);
            }
            if trigger == m0
                && let AgentEvent::ModelStepEnded {
                    reason,
                    assistant_message,
                    ..
                } = &event
            {
                assert!(
                    matches!(reason,ModelStepEndReason::Error(e) if e.contains("complete JSON object"))
                );
                assert!(assistant_message.is_none());
            }
            if !matches!(event, AgentEvent::MessageAccepted { .. }) {
                events.push(event.name());
            }
            if matches!(event, AgentEvent::AgentTurnEnded { .. }) {
                break;
            }
        }
        let mut expected = vec!["AgentTurnStarted", "ModelStepStarted", "ModelStepEnded"];
        if trigger == m0 {
            expected.push("ErrorOccurred");
        }
        expected.push("AgentTurnEnded");
        assert_eq!(events, expected);
    }
    session.close().await.unwrap();
    EventLog::new(Box::new(store(path, id, true).await))
        .recover()
        .await
        .unwrap();
}

#[tokio::test]
async fn sqlite_same_step_edits_acknowledge_only_the_winning_version() {
    let _guard = faux_lock().await;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path();
    let file = path.join("settings.txt");
    std::fs::write(&file, "timeout=30 retries=2").unwrap();
    let edit = |old: &str, new: &str| {
        faux_tool_call(
            "edit_file",
            Map::from_iter([
                ("path".into(), serde_json::json!(file)),
                (
                    "expected_version".into(),
                    crate::file_version(b"timeout=30 retries=2").into(),
                ),
                (
                    "edits".into(),
                    serde_json::json!([{"old_string":old,"new_string":new}]),
                ),
            ]),
        )
    };
    set_faux_responses(vec![
        faux_assistant_message(vec![edit("30", "60"), edit("2", "5")]),
        faux_assistant_message(vec![faux_text("done")]),
    ]);
    let id = SessionId::new();
    let mut session = AgentSession::open(id, "test".into(), String::new(), config(path), false)
        .await
        .unwrap();
    session.set_system_prompt("local".into()).await.unwrap();
    let mut sub = session.subscribe(None).await.unwrap();
    session
        .submit_input("change both settings".into(), vec![])
        .await
        .unwrap();
    while !matches!(
        next_durable_event(&mut sub).await,
        AgentEvent::AgentTurnEnded { .. }
    ) {}
    session.close().await.unwrap();
    clear_faux_responses();

    let events = store(path, id, true).await.range(0, 100).await.unwrap();
    let mut steps = HashSet::new();
    let mut proposed = HashSet::new();
    let mut receipts = HashSet::new();
    let disk = std::fs::read(&file).unwrap();
    let mut successes = 0;
    for event in events {
        match event.event {
            AgentEvent::ToolCallProposed {
                step_id,
                invocation_id,
                ..
            } => {
                steps.insert(step_id);
                proposed.insert(invocation_id);
            }
            AgentEvent::ToolResultReceived {
                invocation_id,
                outcome,
                tool_name,
                content,
                ..
            } => {
                assert_eq!(tool_name, "edit_file");
                match outcome {
                    ToolOutcome::ExecSuccess => {
                        successes += 1;
                        assert!(content.contains(&crate::file_version(&disk)));
                    }
                    ToolOutcome::Error => assert!(content.contains("version conflict")),
                    _ => panic!("unexpected outcome: {outcome:?}"),
                }
                assert!(receipts.insert(invocation_id));
            }
            _ => {}
        }
    }
    assert_eq!(steps.len(), 1);
    assert_eq!(proposed.len(), 2);
    assert_eq!(proposed, receipts);
    assert_eq!(successes, 1);
    assert!(disk == b"timeout=60 retries=2" || disk == b"timeout=30 retries=5");
}

#[tokio::test]
async fn graceful_close_settles_active_tools_before_shutdown_without_starting_queued_work() {
    struct BlockResults(HookId);
    #[async_trait]
    impl AfterToolUseHook for BlockResults {
        fn id(&self) -> HookId {
            self.0
        }
        async fn transform(
            &self,
            _: &HookContext,
            _: &ToolResultView,
        ) -> Result<AfterToolUseResult, HookError> {
            std::future::pending().await
        }
    }
    let _guard = faux_lock().await;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path();
    let id = SessionId::new();
    let mut cfg = config(path);
    let mut hooks = HookRegistry::new();
    hooks.register(Hook::AfterToolUse(Arc::new(BlockResults(HookId::new()))));
    cfg.hooks = Arc::new(hooks);
    let writes = ["first", "second"].map(|file| {
        let args = serde_json::json!({"path":path.join(file),"content":"once"});
        faux_tool_call("write_file", args.as_object().unwrap().clone())
    });
    set_faux_responses(vec![faux_assistant_message(writes.to_vec())]);
    let mut session = AgentSession::open(id, "test".into(), String::new(), cfg, false)
        .await
        .unwrap();
    session.set_system_prompt("local".into()).await.unwrap();
    let mut sub = session.subscribe(None).await.unwrap();
    session.submit_input("run".into(), vec![]).await.unwrap();
    let mut observed = 0;
    while observed < 2 {
        if matches!(
            next_durable_event(&mut sub).await,
            AgentEvent::ToolExecutionObserved { .. }
        ) {
            observed += 1;
        }
    }
    let queued = session.submit_input("later".into(), vec![]).await.unwrap();
    tokio::time::timeout(
        std::time::Duration::from_secs(5),
        session.close_gracefully(),
    )
    .await
    .unwrap()
    .unwrap();
    let events = store(path, id, true).await.range(0, 100).await.unwrap();
    assert_eq!(
        events
            .iter()
            .filter(|e| matches!(
                e.event,
                AgentEvent::ToolResultReceived {
                    outcome: ToolOutcome::Cancelled,
                    ..
                }
            ))
            .count(),
        2
    );
    assert!(matches!(
        events[events.len() - 2].event,
        AgentEvent::AgentTurnEnded { .. }
    ));
    assert!(matches!(
        events.last().unwrap().event,
        AgentEvent::SessionEnded { .. }
    ));
    assert_eq!(
        events
            .iter()
            .filter(|e| matches!(e.event, AgentEvent::AgentTurnStarted { .. }))
            .count(),
        1
    );
    let (session, _, history) =
        AgentSession::resume_with_transcript(id, "test".into(), String::new(), config(path))
            .await
            .unwrap();
    assert_eq!(history.pending.len(), 1);
    assert_eq!(history.pending[0].id, queued);
    assert!(history.unconfirmed_turn_starts.is_empty());
    session.close_gracefully().await.unwrap();
}

#[tokio::test]
async fn sqlite_after_write_cancellation_or_failed_hook_never_commits_a_success_diff() {
    struct WaitForCancel(HookId);
    #[async_trait]
    impl AfterToolUseHook for WaitForCancel {
        fn id(&self) -> HookId {
            self.0
        }
        async fn transform(
            &self,
            ctx: &HookContext,
            _: &ToolResultView,
        ) -> Result<AfterToolUseResult, HookError> {
            ctx.cancel.cancelled().await;
            Err(HookError::Cancelled)
        }
    }

    let _guard = faux_lock().await;
    for cancel in [true, false] {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path();
        let file = path.join("changed.txt");
        let args = serde_json::json!({"path":file,"content":"written"});
        set_faux_responses(vec![
            faux_assistant_message(vec![faux_tool_call(
                "write_file",
                args.as_object().unwrap().clone(),
            )]),
            faux_assistant_message(vec![faux_text("done")]),
        ]);
        let mut cfg = config(path);
        let mut hooks = HookRegistry::new();
        let hook: Arc<dyn AfterToolUseHook> = if cancel {
            Arc::new(WaitForCancel(HookId::new()))
        } else {
            Arc::new(TimeoutAfterHook { id: HookId::new() })
        };
        hooks.register(Hook::AfterToolUse(hook));
        cfg.hooks = Arc::new(hooks);
        let id = SessionId::new();
        let mut session = AgentSession::open(id, "test".into(), String::new(), cfg, false)
            .await
            .unwrap();
        session.set_system_prompt("local".into()).await.unwrap();
        let mut sub = session.subscribe(None).await.unwrap();
        session.submit_input("run".into(), vec![]).await.unwrap();
        let mut receipts = 0;
        loop {
            match next_durable_event(&mut sub).await {
                AgentEvent::ToolExecutionObserved { .. } if cancel => {
                    assert_eq!(std::fs::read_to_string(&file).unwrap(), "written");
                    session.cancel_current_turn().await.unwrap();
                }
                AgentEvent::ToolResultReceived {
                    outcome, content, ..
                } => {
                    receipts += 1;
                    assert_eq!(
                        outcome,
                        if cancel {
                            ToolOutcome::Cancelled
                        } else {
                            ToolOutcome::Error
                        }
                    );
                    assert!(!content.contains("+written"));
                }
                AgentEvent::AgentTurnEnded { .. } => break,
                _ => {}
            }
        }
        session.close().await.unwrap();
        clear_faux_responses();
        assert_eq!(receipts, 1);
        assert_eq!(std::fs::read_to_string(&file).unwrap(), "written");
        std::fs::write(&file, "external").unwrap();
        let (session, _, history) =
            AgentSession::resume_with_transcript(id, "test".into(), String::new(), config(path))
                .await
                .unwrap();
        assert!(history.entries.iter().any(|e|matches!(e,crate::TranscriptEntry::Tool{outcome,summary,..} if !outcome.is_success() && !summary.contains("+written"))));
        session.close().await.unwrap();
        assert_eq!(std::fs::read_to_string(&file).unwrap(), "external");
    }
}

fn submission() -> ClientSubmission {
    ClientSubmission {
        source: "test".into(),
        idempotency_key: Some("PrivateKey".into()),
        original: serde_json::json!([{"type":"text","text":"first"}]),
    }
}

#[tokio::test]
async fn direct_insertion_is_one_commit_visible_on_reopen_and_in_chat() {
    let _guard = faux_lock().await;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path();
    let id = SessionId::new();
    let mut session = AgentSession::open(id, String::new(), String::new(), config(path), false)
        .await
        .unwrap();
    session.set_system_prompt("system".into()).await.unwrap();
    let mut sub = session.subscribe(None).await.unwrap();
    set_faux_responses(vec![faux_assistant_message(vec![faux_text("done")])]);
    let (message, turn) = session
        .insert_input(UserContent::Text("first".into()), submission())
        .await
        .unwrap();
    let start = next_session_event(&mut sub).await;
    let stored = start.as_durable().unwrap();
    assert_eq!(stored.stream_seq, 2);
    assert!(matches!(&stored.event, AgentEvent::AgentTurnStarted {
        turn_id, trigger_message_ids, submission: Some(data), ..
    } if *turn_id == turn && trigger_message_ids == &[message] && data.original == submission().original));
    while !matches!(
        next_durable_event(&mut sub).await,
        AgentEvent::AgentTurnEnded { .. }
    ) {}
    session.close().await.unwrap();

    let summary = SqliteEventStore::read_summary(id, path, path, true)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(summary.first_input.unwrap().as_deref(), Some("first"));
    let mut keys = Vec::new();
    let (session, _) = AgentSession::resume_for_insertion(id, config(path), |stored| {
        if let AgentEvent::AgentTurnStarted {
            trigger_message_ids,
            submission: Some(data),
            ..
        } = &stored.event
        {
            keys.push((trigger_message_ids[0], data.idempotency_key.clone()));
        }
    })
    .await
    .unwrap();
    assert_eq!(keys, [(message, Some("PrivateKey".into()))]);
    session.close().await.unwrap();
    let (session, _, transcript) =
        AgentSession::resume_with_transcript(id, String::new(), String::new(), config(path))
            .await
            .unwrap();
    assert!(transcript.pending.is_empty());
    assert!(
        matches!(&transcript.entries[0], crate::TranscriptEntry::TurnInputs { originals, .. } if originals == &["first"])
    );
    session.close().await.unwrap();
}

#[tokio::test]
async fn direct_insertion_never_releases_old_queued_work() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path();
    let id = SessionId::new();
    let mut actor = AgentSession::sqlite_actor(id, config(path), false)
        .await
        .unwrap();
    actor.initialize(OpenMode::Create).await.unwrap();
    actor
        .log
        .commit(AgentEvent::SystemPromptSet {
            prompt: "ready".into(),
        })
        .await
        .unwrap();
    actor
        .accept_input("old".into(), vec![], UserMessageIntent::Normal)
        .await
        .unwrap();
    drop(actor);
    assert!(
        AgentSession::resume_for_insertion(id, config(path), |_| {})
            .await
            .is_err()
    );
    assert_eq!(
        store(path, id, true)
            .await
            .range(0, 10)
            .await
            .unwrap()
            .len(),
        3
    );
}

#[tokio::test]
async fn direct_insertion_append_failure_leaves_no_pending_or_accepted_message() {
    let log = failing_event_log(|event| matches!(event, AgentEvent::AgentTurnStarted { .. }));
    let mut actor = AgentActor::with_log(SessionId::new(), test_config(passthrough_engine()), log);
    let (reply, result) = oneshot::channel();
    actor
        .handle_command(
            AgentCommand::InsertInput {
                content: UserContent::Text("failed".into()),
                submission: submission(),
                reply,
            },
            &mut crate::actor::test_actor_context(),
        )
        .await
        .unwrap();
    assert!(matches!(
        result.await.unwrap(),
        Err(AgentSessionError::StoreError(_))
    ));
    assert!(actor.log.pending_inputs().is_empty());
    assert!(actor.log.messages().is_empty());
    assert!(matches!(actor.turn, TurnState::Idle));
}

#[tokio::test]
async fn subscribe_from_recovers_a_gap_larger_than_the_live_channel() {
    let mut session = mk_session().await;
    let mut slow = session.subscribe(None).await.unwrap();
    for i in 1..=315 {
        session.set_system_prompt(i.to_string()).await.unwrap();
    }
    let mut last = 0;
    while let Some(event) = slow.next().await {
        let stored = event.as_durable().unwrap();
        assert_eq!(stored.stream_seq, last + 1);
        last += 1;
    }
    assert!(last < 315);
    let mut sub = session.subscribe(Some(last + 1)).await.unwrap();
    session.set_system_prompt("316".into()).await.unwrap();
    for i in last + 1..=316 {
        let event = next_session_event(&mut sub).await;
        let stored = event.as_durable().unwrap();
        assert_eq!(stored.stream_seq, i);
        assert!(
            matches!(&stored.event, AgentEvent::SystemPromptSet {prompt} if prompt==&i.to_string())
        );
    }
    session.close().await.unwrap();
}
