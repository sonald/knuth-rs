use super::*;
use futures::FutureExt;
use knuth_core::{AgentEvent::*, EventStore, StoredEvent};
use std::sync::atomic::{AtomicBool, Ordering};
use tokio::sync::Notify;

#[tokio::test]
async fn cancel_one_invocation_keeps_sibling_and_following_model_step() {
    #[derive(Default)]
    struct Parallel(Notify);

    #[async_trait]
    impl PolicyEngineTrait for Parallel {
        fn schemas(&self) -> Vec<ai::Tool> {
            Vec::new()
        }

        async fn execute(
            &self,
            call: &ToolCall,
            cancel: CancellationToken,
            _: &PolicyContext,
        ) -> ToolResult {
            tokio::select! {
                _ = cancel.cancelled() => {},
                _ = self.0.notified(), if call.name == "keep" => {},
            }
            // Even a late success cannot override a cancellation the actor accepted.
            ToolResult {
                outcome: ToolOutcome::ExecSuccess,
                content: "done".into(),
            }
        }
    }

    let _lock = faux_lock().await;
    clear_faux_responses();
    set_faux_responses(vec![
        faux_assistant_message(vec![
            faux_tool_call("stop", Map::new()),
            faux_tool_call("keep", Map::new()),
        ]),
        faux_assistant_message(vec![faux_text("finished")]),
    ]);
    let engine = Arc::new(Parallel::default());
    let mut session =
        AgentSession::build("test".into(), "".into(), test_config(engine.clone())).await;
    let mut events = session.subscribe(None).await.unwrap();
    session
        .submit_input("run both".into(), vec![])
        .await
        .unwrap();
    let mut active = HashMap::new();
    while active.len() < 2 {
        if let ToolExecutionRequested {
            invocation_id,
            tool_name,
            ..
        } = next_durable_event(&mut events).await
        {
            active.insert(tool_name, invocation_id);
        }
    }
    assert!(!session.cancel_tool(ToolInvocationId::new()).await.unwrap());
    assert!(session.cancel_tool(active["stop"]).await.unwrap());
    assert!(!session.cancel_tool(active["stop"]).await.unwrap());
    let mut results = Vec::new();
    let mut resumed = false;
    loop {
        match next_durable_event(&mut events).await {
            ToolResultReceived {
                invocation_id,
                outcome,
                ..
            } => {
                results.push((invocation_id, outcome));
                engine.0.notify_one();
            }
            ModelStepStarted { .. } => {
                assert_eq!(results.len(), 2);
                resumed = true;
            }
            AgentTurnEnded { .. } => break,
            _ => {}
        }
    }
    assert_eq!(
        results,
        vec![
            (active["stop"], ToolOutcome::Cancelled),
            (active["keep"], ToolOutcome::ExecSuccess),
        ]
    );
    assert!(resumed);
    assert!(!session.cancel_tool(active["keep"]).await.unwrap());
    session.close().await.unwrap();
    clear_faux_responses();
}

#[derive(Clone, Copy, Debug)]
enum Pause {
    Before,
    After,
    Fail,
}

#[derive(Debug)]
struct Gate {
    db: Arc<SqliteEventStore>,
    step: bool,
    pause: Pause,
    armed: AtomicBool,
    entered: Arc<Notify>,
    release: Arc<Notify>,
}

#[async_trait]
impl EventStore for Gate {
    async fn append(&self, e: AgentEvent) -> Result<StoredEvent, EventStoreError> {
        let target = if self.step {
            matches!(e, ModelStepEnded { .. })
        } else {
            matches!(e, AgentTurnEnded { .. })
        };
        if !target || !self.armed.swap(false, Ordering::Relaxed) {
            return self.db.append(e).await;
        }
        // Block the return to EventLog::commit separately from the SQLite transaction.
        if matches!(self.pause, Pause::After) {
            let stored = self.db.append(e).await?;
            self.entered.notify_one();
            self.release.notified().await;
            return Ok(stored);
        }
        self.entered.notify_one();
        self.release.notified().await;
        if matches!(self.pause, Pause::Fail) {
            return Err(EventStoreError::AppendFailed("injected failure".into()));
        }
        self.db.append(e).await
    }

    async fn range(&self, from: u64, limit: usize) -> Result<Vec<StoredEvent>, EventStoreError> {
        self.db.range(from, limit).await
    }
}

#[tokio::test]
async fn blocked_end_serializes_input_and_append_failure_stops_actor() {
    let _lock = faux_lock().await;
    for step in [true, false] {
        for pause in [Pause::Before, Pause::After, Pause::Fail] {
            timeout(Duration::from_secs(10), run_case(step, pause))
                .await
                .unwrap_or_else(|_| panic!("timeout step={step} pause={pause:?}"));
        }
    }
}

async fn run_case(step: bool, pause: Pause) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path();
    let id = SessionId::new();
    let db = Arc::new(SqliteEventStore::open(id, path, path, false).await.unwrap());
    let gate = Gate {
        db: db.clone(),
        step,
        pause,
        armed: AtomicBool::new(true),
        entered: Arc::default(),
        release: Arc::default(),
    };
    let (entered, release) = (gate.entered.clone(), gate.release.clone());
    let engine = Arc::new(EchoArgsEngine::new());
    set_faux_responses(vec![
        faux_assistant_message(vec![faux_text("first")]),
        faux_assistant_message(vec![faux_tool_call("counter", Map::new())]),
        faux_assistant_message(vec![faux_text("second")]),
    ]);
    let actor = AgentActor::with_log(
        id,
        test_config(engine.clone()),
        EventLog::new(Box::new(gate)),
    );
    let mut session = AgentSession::start(actor, "gate".into(), String::new(), OpenMode::Create)
        .await
        .unwrap();
    let mut sub = session.subscribe(None).await.unwrap();
    session.submit_input("M0".into(), vec![]).await.unwrap();
    entered.notified().await;

    // Await mailbox delivery, deliberately retaining the separate acceptance receiver.
    let (reply, mut rx) = oneshot::channel();
    session
        .runtime
        .handle()
        .send(AgentActorMessage::Command(AgentCommand::SubmitInput {
            input: "M1".into(),
            images: vec![],
            intent: UserMessageIntent::Normal,
            reply,
        }))
        .await
        .unwrap();
    let snapshot = db.range(0, 100).await.unwrap();
    // SessionStarted predates the subscription. All other applied events are visible.
    let mut published = vec![];
    while let Some(Some(event)) = sub.next().now_or_never() {
        if let SessionEvent::Durable(event) = event {
            published.push(event.id);
        }
    }
    let mut committed: Vec<_> = snapshot.iter().skip(1).map(|e| e.id).collect();
    if matches!(pause, Pause::After) {
        committed.pop();
    }
    assert_eq!(published, committed);
    assert_eq!(
        snapshot
            .iter()
            .filter(|x| matches!(x.event, MessageAccepted { .. }))
            .count(),
        1
    );
    let tail = &snapshot.last().unwrap().event;
    match (step, pause) {
        (true, Pause::After) | (false, Pause::Before | Pause::Fail) => {
            assert!(matches!(tail, ModelStepEnded { .. }))
        }
        (false, Pause::After) => assert!(matches!(tail, AgentTurnEnded { .. })),
        (true, _) => assert!(matches!(tail, ModelStepStarted { .. })),
    }
    assert!(matches!(
        rx.try_recv(),
        Err(oneshot::error::TryRecvError::Empty)
    ));
    assert!(engine.executed.lock().unwrap().is_empty());
    release.notify_one();

    let failed = matches!(pause, Pause::Fail);
    if failed {
        assert!(rx.await.is_err());
        assert!(
            session
                .runtime
                .handle()
                .send(AgentActorMessage::Command(AgentCommand::Cancel {}))
                .await
                .is_err()
        );
    } else {
        let m1 = rx.await.unwrap().unwrap();
        if step {
            assert!(matches!(
                next_durable_event(&mut sub).await,
                ModelStepEnded { .. }
            ));
        }
        assert!(matches!(
            next_durable_event(&mut sub).await,
            AgentTurnEnded { .. }
        ));
        assert!(
            matches!(next_durable_event(&mut sub).await, MessageAccepted {message_id,..} if message_id == m1)
        );
        assert!(
            matches!(next_durable_event(&mut sub).await, AgentTurnStarted {trigger_message_ids,..} if trigger_message_ids == [m1])
        );
        while !matches!(next_durable_event(&mut sub).await, AgentTurnEnded { .. }) {}
    }
    session.close().await.unwrap();
    let events = db.range(0, 100).await.unwrap();
    let count = if failed { 1 } else { 2 };
    assert_eq!(
        events
            .iter()
            .filter(|x| matches!(x.event, MessageAccepted { .. }))
            .count(),
        count
    );
    assert_eq!(
        events
            .iter()
            .filter(|x| matches!(x.event, AgentTurnStarted { .. }))
            .count(),
        count
    );
    assert!(matches!(events.last().unwrap().event, SessionEnded { .. }));
    if failed {
        assert_eq!(events.len(), snapshot.len() + 1);
    }
    drop(db);
    let reopened = SqliteEventStore::open(id, path, path, true).await.unwrap();
    let mut log = EventLog::new(Box::new(reopened));
    let state = log.replay_candidate().await.unwrap();
    assert_eq!(
        state.execution.unresolved_turns().count(),
        usize::from(failed)
    );
    assert!(state.execution.diagnostics.is_empty());
    log.recover().await.unwrap();
    assert_eq!(engine.executed.lock().unwrap().len(), usize::from(!failed));
    clear_faux_responses();
}
