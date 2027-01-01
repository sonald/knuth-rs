use super::*;
use crate::EventLog;
use ai::{ContentBlock, UserContent, providers::faux::faux_assistant_message};
use knuth_core::{
    AgentEvent::*,
    InMemoryEventStore, ModelStepEndReason, SqliteEventStore, ToolOutcome,
    ids::{SessionId, ToolInvocationId},
};

fn turn(turn_id: TurnId, input: MessageId) -> AgentEvent {
    AgentTurnStarted {
        submission: None,
        turn_id,
        trigger_message_ids: vec![input],
        content: UserContent::Text("M0".into()),
    }
}

fn start(step_id: StepId) -> AgentEvent {
    ModelStepStarted {
        step_id,
        context: None,
    }
}

fn end(step_id: StepId, tool: bool) -> AgentEvent {
    let calls = tool.then(|| {
        ContentBlock::ToolCall(ai::ToolCall {
            id: "X".into(),
            name: "ticket".into(),
            arguments: Default::default(),
            thought_signature: None,
        })
    });
    ModelStepEnded {
        step_id,
        reason: if tool {
            ModelStepEndReason::ToolUse
        } else {
            ModelStepEndReason::Success
        },
        assistant_message: Some(faux_assistant_message(calls.into_iter().collect())),
    }
}

fn phases(step_id: StepId, direct: bool) -> Vec<AgentEvent> {
    let invocation_id = ToolInvocationId::new();
    let mut batch = vec![ToolCallProposed {
        step_id,
        invocation_id,
        tool_call_id: "X".into(),
        tool_name: "ticket".into(),
        arguments: Default::default(),
    }];
    if !direct {
        batch.push(ToolExecutionRequested {
            step_id,
            invocation_id,
            tool_call_id: "X".into(),
            tool_name: "ticket".into(),
            arguments: Default::default(),
        });
        batch.push(ToolExecutionObserved {
            invocation_id,
            tool_call_id: "X".into(),
        });
    }
    batch.push(ToolResultReceived {
        invocation_id,
        tool_call_id: "X".into(),
        tool_name: "ticket".into(),
        outcome: if direct {
            ToolOutcome::PolicyDenied
        } else {
            ToolOutcome::ExecSuccess
        },
        content: "result".into(),
    });
    batch
}

#[tokio::test]
async fn successor_checked_at_start_for_every_cut_of_both_batches() {
    for direct in [true, false] {
        let (turn_id, a, b) = (TurnId::new(), StepId::new(), StepId::new());
        let batch = phases(a, direct);
        for cut in 0..=batch.len() {
            let mut log = EventLog::new(Box::new(InMemoryEventStore::new()));
            let mut history = vec![
                SessionStarted {
                    session_id: SessionId::new(),
                },
                turn(turn_id, MessageId::new()),
                start(a),
                end(a, true),
            ];
            history.extend(batch.clone());
            history.splice(4 + cut..4 + cut, [start(b), end(b, false)]);
            history.push(AgentTurnEnded { turn_id });
            for event in history {
                log.commit(event).await.unwrap();
                assert_eq!(
                    log.state.execution,
                    log.replay_candidate().await.unwrap().execution
                );
            }
            log.recover().await.unwrap();
            let p = &log.state.execution;
            assert_eq!(p.unresolved_turns().count(), 0);
            if cut < batch.len() {
                assert_eq!(
                    p.diagnostics,
                    [(
                        4 + cut as u64,
                        Issue::InvalidSuccessor(turn_id, a, b, Barrier::Outstanding(vec![0]))
                    )]
                );
            } else {
                assert!(p.diagnostics.is_empty());
            }
        }
    }
}

#[tokio::test]
async fn sqlite_cross_page_end_evidence_survives_late_result() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path();
    let session_id = SessionId::new();
    let (turn_id, a, b) = (TurnId::new(), StepId::new(), StepId::new());
    let db = SqliteEventStore::open(session_id, path, path, false)
        .await
        .unwrap();
    let mut log = EventLog::new(Box::new(db));
    log.commit(SessionStarted { session_id }).await.unwrap();
    for _ in 0..123 {
        log.commit(SystemPromptSet {
            prompt: String::new(),
        })
        .await
        .unwrap();
    }
    let mut batch = phases(a, true);
    for e in [
        turn(turn_id, MessageId::new()),
        start(a),
        end(a, true),
        batch.remove(0),
        start(b),
        end(b, false),
        AgentTurnEnded { turn_id },
    ] {
        log.commit(e).await.unwrap();
    }
    assert!(log.recover().await.is_err());
    let candidate = log.replay_candidate().await.unwrap();
    assert_eq!(candidate.execution, log.state.execution);
    assert_eq!(
        candidate.execution.diagnostics,
        [
            (
                128,
                Issue::InvalidSuccessor(turn_id, a, b, Barrier::Outstanding(vec![0]))
            ),
            (
                130,
                Issue::InvalidEnd(turn_id, vec![(a, Barrier::Outstanding(vec![0]))])
            ),
        ]
    );
    drop(log);
    let db = SqliteEventStore::open(session_id, path, path, true)
        .await
        .unwrap();
    let mut log = EventLog::new(Box::new(db));
    assert_eq!(
        log.replay_candidate().await.unwrap().execution,
        candidate.execution
    );
    // Inject a late receipt through the store. The blocked candidate is never installed.
    log.store.append(batch.pop().unwrap()).await.unwrap();
    let history = log.recover_with_transcript().await.unwrap();
    assert_eq!(history.unconfirmed_turn_starts, HashSet::from([124]));
    assert!(
        matches!(history.entries.last(), Some(crate::TranscriptEntry::Tool { summary, .. }) if summary == "result")
    );
    assert_eq!(
        log.state.step_tools.step(a).unwrap().results_complete(),
        Some(true)
    );
    assert_eq!(log.state.execution, candidate.execution);
    assert_eq!(
        log.state.execution.unresolved_turns().next().unwrap().end,
        Some((130, EndAssessment::Premature))
    );
    assert_eq!(log.store.range(0, 200).await.unwrap().len(), 132);
}

#[tokio::test]
async fn overlap_stops_inference_and_reopen_preserves_unresolved_turns() {
    let (a, b, c) = (TurnId::new(), TurnId::new(), TurnId::new());
    let (x, y, z) = (StepId::new(), StepId::new(), StepId::new());
    let session_id = SessionId::new();
    let mut log = EventLog::new(Box::new(InMemoryEventStore::new()));
    for event in [
        SessionStarted { session_id },
        turn(a, MessageId::new()),
        turn(b, MessageId::new()),
        start(x),
        AgentTurnEnded { turn_id: b },
        start(y),
        SessionStarted { session_id },
        turn(c, MessageId::new()),
        start(z),
        end(z, false),
        AgentTurnEnded { turn_id: c },
    ] {
        log.commit(event).await.unwrap();
    }
    let p = log.replay_candidate().await.unwrap().execution;
    assert_eq!(p.unassigned_steps, [(3, x), (5, y)]);
    assert_eq!(p.unmatched_ends, [(4, b)]);
    assert_eq!(p.diagnostics, [(2, Issue::Overlap(a, b))]);
    assert_eq!(p.turns[2].steps, [z]);
    assert_eq!(
        p.unresolved_turns().map(|t| t.id).collect::<Vec<_>>(),
        [a, b]
    );
}

#[tokio::test]
async fn dispatch_failure_never_creates_a_turn_or_proves_closure() {
    let id = TurnId::new();
    let input = MessageId::new();
    let fail = ErrorOccurred {
        message: "failed".into(),
        details: Some(serde_json::json!(DispatchFailure {
            turn_id: id,
            message_ids: vec![input]
        })),
    };
    let mut log = EventLog::new(Box::new(InMemoryEventStore::new()));
    log.commit(SessionStarted {
        session_id: SessionId::new(),
    })
    .await
    .unwrap();
    log.commit(fail.clone()).await.unwrap();
    assert!(log.state.execution.turns.is_empty());
    log.commit(turn(id, input)).await.unwrap();
    log.commit(fail).await.unwrap();
    assert_eq!(
        log.state
            .execution
            .unresolved_turns()
            .next()
            .unwrap()
            .dispatch_failure,
        Some(3)
    );
    let step = StepId::new();
    log.commit(start(step)).await.unwrap();
    assert_eq!(
        log.state.execution.diagnostics,
        [(4, Issue::AfterDispatchFailure(id, step))]
    );
}
