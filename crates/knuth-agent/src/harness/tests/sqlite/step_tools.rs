//! Compare live and replayed tool evidence, including a crash after the first receipt.
use super::*;
use crate::{EffectEvidence, ReceiptStatus, ToolAdmission, inspect_recovery};
use knuth_core::AgentEvent::*;
use tokio::sync::mpsc::{UnboundedSender, unbounded_channel};

#[tokio::test]
async fn sqlite_create_matches_fresh_replay_at_every_applied_prefix() {
    let _guard = faux_lock().await;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path();
    let id = SessionId::new();
    let engine = Arc::new(EchoArgsEngine::new());
    let mut cfg = config(path);
    cfg.policy_engine = engine.clone();
    let mut log = EventLog::new(Box::new(store(path, id, false).await));
    let (tx, mut checked) = unbounded_channel();
    log.checked_prefixes = Some(tx);
    let actor = AgentActor::with_log(id, cfg, log);
    let mut session = AgentSession::start(actor, "test".into(), String::new(), OpenMode::Create)
        .await
        .unwrap();
    session.set_system_prompt("P0".into()).await.unwrap();
    let mut sub = session.subscribe(None).await.unwrap();
    set_faux_responses(vec![
        faux_assistant_message(vec![
            faux_tool_call("a", Map::new()),
            faux_tool_call("b", Map::new()),
        ]),
        faux_assistant_message(vec![faux_text("done")]),
    ]);
    let input = session.submit_input("M0".into(), vec![]).await.unwrap();
    while !matches!(next_durable_event(&mut sub).await, AgentTurnEnded { .. }) {}
    session.close().await.unwrap();
    clear_faux_responses();

    let history = store(path, id, true).await.range(0, 100).await.unwrap();
    let mut results = 0;
    for e in &history {
        let (seq, pending, admissible) = checked.try_recv().unwrap();
        assert_eq!(seq, e.stream_seq);
        assert_eq!(
            pending,
            usize::from(matches!(e.event, MessageAccepted { .. }))
        );
        if matches!(e.event, ToolResultReceived { .. }) {
            results += 1;
            assert_eq!(admissible, results == 2);
        }
        eprintln!(
            "matched prefix {seq} {} pending={pending} tool_gate={admissible}",
            e.event.name()
        );
    }
    assert!(checked.is_closed() && checked.is_empty());
    assert!(matches!(history[0].event, SessionStarted { .. }));
    assert!(matches!(&history[1].event, SystemPromptSet { prompt } if prompt == "P0"));
    assert!(matches!(history[2].event, MessageAccepted { message_id, .. } if message_id == input));
    assert!(
        matches!(&history[3].event, AgentTurnStarted { trigger_message_ids, .. } if trigger_message_ids == &[input])
    );
    assert!(matches!(history.last().unwrap().event, SessionEnded { .. }));
    assert_eq!(results, 2);
    assert_eq!(engine.executed.lock().unwrap().len(), 2);
    let report = inspect_recovery(id, path, path).await.unwrap();
    assert_eq!(report.tool_admission, ToolAdmission::Allowed);
    assert!(report.pending_inputs.is_empty());
    assert!(report.unresolved_turn_starts.is_empty());
    assert_eq!(report.steps.len(), 2);
    assert_eq!(report.steps[0].expected, Some(2));
    assert_eq!(report.steps[1].expected, Some(0));
}

type Release = oneshot::Sender<()>;
type Prepare = oneshot::Sender<Result<ToolCallDecision, HookError>>;
struct Gates {
    before: UnboundedSender<(ToolInvocationId, Prepare)>,
    execute: UnboundedSender<Release>,
    after: UnboundedSender<(ToolInvocationId, Release)>,
}

#[async_trait]
impl BeforeToolUseHook for Gates {
    fn id(&self) -> HookId {
        HookId::new()
    }
    async fn transform(
        &self,
        ctx: &HookContext,
        _: &ToolCall,
    ) -> Result<BeforeToolUseResult, HookError> {
        let (tx, rx) = oneshot::channel();
        self.before.send((ctx.invocation_id.unwrap(), tx)).unwrap();
        Ok(BeforeToolUseResult {
            permission: rx.await.unwrap()?,
            modified_arguments: None,
            additional_content: None,
        })
    }
}

#[async_trait]
impl PolicyEngineTrait for Gates {
    fn schemas(&self) -> Vec<ai::Tool> {
        vec![]
    }
    async fn execute(&self, _: &ToolCall, _: CancellationToken, _: &PolicyContext) -> ToolResult {
        let (tx, rx) = oneshot::channel();
        self.execute.send(tx).unwrap();
        rx.await.unwrap();
        ToolResult {
            outcome: ToolOutcome::ExecSuccess,
            content: "ticket-123".into(),
        }
    }
}

#[async_trait]
impl AfterToolUseHook for Gates {
    fn id(&self) -> HookId {
        HookId::new()
    }
    async fn transform(
        &self,
        ctx: &HookContext,
        _: &ToolResultView,
    ) -> Result<AfterToolUseResult, HookError> {
        let (tx, rx) = oneshot::channel();
        self.after.send((ctx.invocation_id.unwrap(), tx)).unwrap();
        rx.await.unwrap();
        Ok(AfterToolUseResult::pass_through())
    }
}

async fn wait_for_kill(id: SessionId, ids: &[ToolInvocationId]) -> ! {
    std::fs::write("snapshot", serde_json::to_vec(&(id, ids)).unwrap()).unwrap();
    std::fs::rename("snapshot", "ready").unwrap();
    tokio::time::sleep(Duration::from_secs(30)).await;
    panic!("parent did not terminate child");
}

async fn child(path: &Path, same: bool, order: &str) {
    let (before, mut prepare) = unbounded_channel();
    let (execute, mut running) = unbounded_channel();
    let (after, mut finish) = unbounded_channel();
    let gates = Arc::new(Gates {
        before,
        execute,
        after,
    });
    let mut hooks = HookRegistry::new();
    hooks.register(Hook::BeforeToolUse(gates.clone()));
    hooks.register(Hook::AfterToolUse(gates.clone()));
    let mut cfg = test_config_with_hooks(gates, hooks);
    cfg.workspace = path.to_owned();
    cfg.session_dir = path.to_owned();
    let id = SessionId::new();
    let mut session = AgentSession::open(id, "test".into(), String::new(), cfg, false)
        .await
        .unwrap();
    // Make the tool obligation the only blocker even on strict resume.
    session.set_system_prompt("test".into()).await.unwrap();
    let mut sub = session.subscribe(None).await.unwrap();
    let call = |id: &str| {
        ContentBlock::ToolCall(ToolCall {
            id: id.into(),
            name: "ticket".into(),
            arguments: Map::from_iter([("subject".into(), "a".into())]),
            thought_signature: None,
        })
    };
    set_faux_responses(vec![
        faux_assistant_message(vec![call("X")]),
        faux_assistant_message(vec![
            faux_text("txt"),
            call("X"),
            faux_text("txt"),
            call(if same { "X" } else { "Y" }),
            faux_text("txt"),
        ]),
        faux_assistant_message(vec![faux_text("done")]),
    ]);
    session.submit_input("test".into(), vec![]).await.unwrap();
    // A completed step using the very same provider ID must survive the next step.
    for (count, plan) in [(1, "Aa"), (2, order)] {
        let mut ids = Vec::new();
        while ids.len() < count {
            match next_durable_event(&mut sub).await {
                ToolCallProposed { invocation_id, .. } => ids.push(invocation_id),
                AgentTurnEnded { .. } => panic!("step ended without the expected calls"),
                _ => {}
            }
        }
        let mut waiting = HashMap::new();
        for _ in 0..count {
            let (inv, tx) = prepare.recv().await.unwrap();
            waiting.insert(inv, tx);
        }
        if count == 2 {
            // Both hooks are blocked, so the next input must remain in the inbox.
            let pending = session.submit_input("M1".into(), vec![]).await.unwrap();
            assert!(matches!(next_durable_event(&mut sub).await,
                MessageAccepted { message_id, .. } if message_id == pending));
        }
        // Short-circuit one Before Hook while the other is still blocked.
        if let Some((kind, letter)) = plan.split_once('-') {
            let inv = ids[usize::from(letter == "b")];
            let (decision, expected) = match kind {
                "deny" => (
                    Ok(ToolCallDecision::Deny {
                        reason: "denied".into(),
                    }),
                    ToolOutcome::PolicyDenied,
                ),
                "cancel" => (Err(HookError::Cancelled), ToolOutcome::Cancelled),
                "timeout" => (Err(HookError::Timeout), ToolOutcome::Error),
                _ => panic!("unknown Before Hook outcome"),
            };
            assert!(waiting.remove(&inv).unwrap().send(decision).is_ok());
            assert!(matches!(next_durable_event(&mut sub).await,
                ToolResultReceived { invocation_id, outcome, .. } if invocation_id == inv && outcome == expected));
            wait_for_kill(id, &ids).await;
        }
        // Admit the identical requests in source order so each execution gate
        // has an independent owner. Neither request needs a test-only argument.
        let mut release = HashMap::new();
        for (letter, inv) in (b'A'..).zip(&ids) {
            assert!(
                waiting
                    .remove(inv)
                    .unwrap()
                    .send(Ok(ToolCallDecision::Allow))
                    .is_ok()
            );
            release.insert(letter, running.recv().await.unwrap());
            assert!(matches!(next_durable_event(&mut sub).await,
                    ToolExecutionRequested { invocation_id, .. } if invocation_id == *inv));
        }
        // Capital letters release executions (Observed), lowercase release receipts.
        for letter in plan.bytes() {
            let inv = ids[(letter.to_ascii_uppercase() - b'A') as usize];
            release.remove(&letter).unwrap().send(()).unwrap();
            if letter.is_ascii_uppercase() {
                assert!(matches!(next_durable_event(&mut sub).await,
                        ToolExecutionObserved { invocation_id, .. } if invocation_id == inv));
                let (actual, tx) = finish.recv().await.unwrap();
                assert_eq!(actual, inv);
                release.insert(letter.to_ascii_lowercase(), tx);
            } else {
                assert!(matches!(next_durable_event(&mut sub).await,
                        ToolResultReceived { invocation_id, .. } if invocation_id == inv));
                if count == 2 {
                    wait_for_kill(id, &ids).await;
                }
            }
        }
    }
}

#[tokio::test]
async fn sqlite_crash_between_identical_calls() {
    const STAGE: &str = "KNUTH_TEST_TOOL_ORDER";
    if let Ok(order) = std::env::var(STAGE) {
        let (mode, plan) = order.split_once('-').unwrap();
        child(&std::env::current_dir().unwrap(), mode == "same", plan).await;
        panic!("missing first receipt");
    }
    for mode in ["same", "different"] {
        for order in [
            "AaBb",
            "ABab",
            "ABba",
            "BbAa",
            "BAba",
            "BAab",
            "deny-a",
            "deny-b",
            "cancel-a",
            "cancel-b",
            "timeout-a",
            "timeout-b",
        ] {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path();
            let mut proc = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "harness::tests::sqlite::step_tools::sqlite_crash_between_identical_calls",
                ])
                .current_dir(path)
                .env(STAGE, format!("{mode}-{order}"))
                .spawn()
                .unwrap();
            let ready = path.join("ready");
            let wait = timeout(Duration::from_secs(10), async {
                while !ready.exists() {
                    assert!(
                        proc.try_wait().unwrap().is_none(),
                        "child exited: {mode} {order}"
                    );
                    tokio::time::sleep(Duration::from_millis(5)).await;
                }
            })
            .await;
            proc.kill().unwrap();
            proc.wait().unwrap();
            wait.unwrap();
            let (id, ids): (SessionId, Vec<ToolInvocationId>) =
                serde_json::from_slice(&std::fs::read(ready).unwrap()).unwrap();
            let db = store(path, id, true).await;
            let history = db.range(0, 100).await.unwrap();
            let steps: Vec<_> = history
                .iter()
                .filter_map(|e| match e.event {
                    ModelStepStarted { step_id } => Some(step_id),
                    _ => None,
                })
                .collect();
            assert_eq!(steps.len(), 2);
            let (observed, receipt) = match order.split_once('-') {
                Some((_, letter)) => ("", letter),
                None => order.split_at(order.find(['a', 'b']).unwrap()),
            };
            let done = usize::from(receipt.starts_with('b'));
            assert!(matches!(history.last().unwrap().event,
                    ToolResultReceived { invocation_id, .. } if invocation_id == ids[done]));
            let log = EventLog::new(Box::new(db));
            let state = log.replay_candidate().await.unwrap();
            let index = &state.step_tools;
            assert!(index.diagnostics.is_empty());
            assert_eq!(index.step(steps[0]).unwrap().results_complete(), Some(true));
            let s = index.step(steps[1]).unwrap();
            assert!(s.outstanding().unwrap().eq([1 - done]));
            let calls = &s.end.as_ref().unwrap().calls;
            for (j, c) in calls.iter().enumerate() {
                assert_eq!(c.proposal.unwrap().1, ids[j]);
                assert_eq!(c.request.is_none(), observed.is_empty());
                assert_eq!(c.observed.is_some(), observed.contains(['A', 'B'][j]));
                assert_eq!(c.results.len(), usize::from(j == done));
            }
            assert_eq!(log.replay_candidate().await.unwrap().step_tools, *index);
            drop(log);
            // Both public recovery paths must reject before starting the session.
            let missing = 1 - done;
            let report = inspect_recovery(id, path, path).await.unwrap();
            let pending = history
                .iter()
                .rev()
                .find_map(|e| match &e.event {
                    MessageAccepted { message_id, .. } => Some(*message_id),
                    _ => None,
                })
                .unwrap();
            assert_eq!(report.pending_inputs, [pending]);
            assert_eq!(report, inspect_recovery(id, path, path).await.unwrap());
            assert_eq!(report.last_seq, Some(history.last().unwrap().stream_seq));
            assert_eq!(
                report.tool_admission,
                ToolAdmission::MissingResult {
                    step_id: steps[1],
                    ordinal: missing,
                    invocation_id: Some(ids[missing]),
                }
            );
            assert_eq!(report.steps.len(), 2);
            assert_eq!(report.steps[1].step_id, steps[1]);
            assert_eq!(report.unresolved_turn_starts, [report.turns[0].started]);
            assert!(report.tool_diagnostics.is_empty());
            assert_eq!(report.steps[1].calls.len(), 2);
            for (j, c) in report.steps[1].calls.iter().enumerate() {
                assert_eq!(c.ordinal, j);
                assert_eq!(
                    c.provider_id,
                    if mode == "same" || j == 0 { "X" } else { "Y" }
                );
                assert_eq!(c.proposal, calls[j].proposal);
                assert_eq!(c.requested, calls[j].request.as_ref().map(|r| r.0));
                assert_eq!(c.observed, calls[j].observed);
                assert_eq!(
                    c.effect,
                    if observed.is_empty() {
                        EffectEvidence::NoExecutionRequest
                    } else {
                        EffectEvidence::Unknown
                    }
                );
                if j == done {
                    let last = report.receipts.last().unwrap();
                    assert_eq!(c.receipt, ReceiptStatus::Valid { seq: last.seq });
                    assert_eq!(last.invocation_id, ids[j]);
                    assert_eq!(last.outcome, calls[j].results[0].outcome);
                } else {
                    assert_eq!(c.receipt, ReceiptStatus::Missing);
                }
            }
            let expected = format!(
                "incomplete tool results for step={} ordinal={missing} invocation={}",
                steps[1], ids[missing]
            );
            for strict in [false, true] {
                let opened = if strict {
                    strict_resume(path, id).await
                } else {
                    resume(path, id).await
                };
                let error = opened.err().expect("missing result accepted");
                assert!(
                    error.to_string().contains(&expected),
                    "{mode} {order}: {error}"
                );
            }
            let after = store(path, id, true).await.range(0, 100).await.unwrap();
            assert_eq!(after.len(), history.len());
            assert_eq!(after.last().unwrap().hash, history.last().unwrap().hash);
            let owing = &report.steps[1].calls[missing];
            eprintln!(
                "{mode} {order}: missing={missing} requested={:?} observed={:?} pending={} unchanged",
                owing.requested,
                owing.observed,
                report.pending_inputs.len()
            );
        }
    }
}
