use super::*;
use ai::{ContentBlock, ToolCall, UserContent, providers::faux::faux_assistant_message};
use knuth_core::{AgentEvent::*, EventStore, ModelStepEndReason, UserMessageIntent};

fn start(turn_id: TurnId) -> AgentEvent {
    AgentTurnStarted {
        submission: None,
        turn_id,
        trigger_message_ids: vec![MessageId::new()],
        content: UserContent::Text("private input".into()),
    }
}

fn call() -> ToolCall {
    ToolCall {
        id: "X".into(),
        name: "ticket".into(),
        arguments: serde_json::Map::from_iter([("key".into(), "private argument".into())]),
        thought_signature: None,
    }
}

fn step_end(step_id: StepId, count: usize) -> AgentEvent {
    ModelStepEnded {
        step_id,
        reason: ModelStepEndReason::ToolUse,
        assistant_message: Some(faux_assistant_message(vec![
            ContentBlock::ToolCall(call());
            count
        ])),
    }
}

fn result(invocation_id: ToolInvocationId, outcome: ToolOutcome) -> AgentEvent {
    ToolResultReceived {
        invocation_id,
        tool_call_id: "X".into(),
        tool_name: "ticket".into(),
        content: "private result".into(),
        outcome,
    }
}

async fn requested(db: &SqliteEventStore, step_id: StepId, invocation_id: ToolInvocationId) {
    for e in [
        ModelStepStarted {
            step_id,
            context: None,
        },
        step_end(step_id, 1),
        ToolCallProposed {
            step_id,
            invocation_id,
            tool_call_id: "X".into(),
            tool_name: "ticket".into(),
            arguments: call().arguments,
        },
        ToolExecutionRequested {
            step_id,
            invocation_id,
            tool_call_id: "X".into(),
            tool_name: "ticket".into(),
            arguments: call().arguments,
        },
    ] {
        db.append(e).await.unwrap();
    }
}

#[tokio::test]
async fn closed_turn_still_exposes_both_conflicting_receipts() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path();
    let (session_id, turn_id, step_id, invocation_id) = (
        SessionId::new(),
        TurnId::new(),
        StepId::new(),
        ToolInvocationId::new(),
    );
    let db = SqliteEventStore::open(session_id, path, path, false)
        .await
        .unwrap();
    db.append(SessionStarted { session_id }).await.unwrap();
    db.append(start(turn_id)).await.unwrap();
    requested(&db, step_id, invocation_id).await;
    db.append(ToolExecutionObserved {
        invocation_id,
        tool_call_id: "X".into(),
    })
    .await
    .unwrap();
    let ok = db
        .append(result(invocation_id, ToolOutcome::ExecSuccess))
        .await
        .unwrap()
        .stream_seq;
    let end = db
        .append(AgentTurnEnded { turn_id })
        .await
        .unwrap()
        .stream_seq;
    let bad = db
        .append(result(invocation_id, ToolOutcome::Error))
        .await
        .unwrap()
        .stream_seq;
    drop(db);
    let report = inspect_recovery(session_id, path, path).await.unwrap();
    // The returned report must not hold the lock or borrow the database.
    let reopened = SqliteEventStore::open(session_id, path, path, true)
        .await
        .unwrap();
    assert_eq!(reopened.range(0, 100).await.unwrap().len() as u64, bad + 1);
    drop(reopened);
    dir.close().unwrap();

    assert_eq!(report.turns[0].end, Some((end, EndAssessment::Satisfied)));
    assert!(report.unresolved_turn_starts.is_empty());
    assert_eq!(
        report.tool_admission,
        ToolAdmission::Inconsistent(ToolDiagnostic {
            seq: bad,
            step: Some(step_id),
            invocation: Some(invocation_id),
            kind: ToolIssue::OutcomeConflict,
        })
    );
    assert_eq!(
        report.steps[0].calls[0].receipt,
        ReceiptStatus::Inconsistent
    );
    assert_eq!(
        report.receipts,
        [
            ReceiptSummary {
                seq: ok,
                invocation_id,
                outcome: ToolOutcome::ExecSuccess
            },
            ReceiptSummary {
                seq: bad,
                invocation_id,
                outcome: ToolOutcome::Error
            },
        ]
    );
    assert!(!format!("{report:?}").contains("private"));
}

#[tokio::test]
async fn invalid_receipt_survives_even_without_a_turn_or_observation() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path();
    let (session_id, step_id, invocation_id) =
        (SessionId::new(), StepId::new(), ToolInvocationId::new());
    let db = SqliteEventStore::open(session_id, path, path, false)
        .await
        .unwrap();
    db.append(SessionStarted { session_id }).await.unwrap();
    requested(&db, step_id, invocation_id).await;
    db.append(result(invocation_id, ToolOutcome::ExecSuccess))
        .await
        .unwrap();
    drop(db);
    let report = inspect_recovery(session_id, path, path).await.unwrap();
    assert!(report.turns.is_empty());
    assert_eq!(report.unassigned_steps, [(1, step_id)]);
    assert_eq!(
        report.tool_admission,
        ToolAdmission::Inconsistent(ToolDiagnostic {
            seq: 5,
            step: Some(step_id),
            invocation: Some(invocation_id),
            kind: ToolIssue::MissingObserved,
        })
    );
    let c = &report.steps[0].calls[0];
    assert_eq!(c.requested, Some(4));
    assert_eq!(c.observed, None);
    assert_eq!(c.receipt, ReceiptStatus::Inconsistent);
    assert_eq!(c.effect, EffectEvidence::Unknown);
    assert_eq!(
        report.receipts,
        [ReceiptSummary {
            seq: 5,
            invocation_id,
            outcome: ToolOutcome::ExecSuccess
        }]
    );
}

#[tokio::test]
async fn cancelled_step_can_mention_a_call_without_owing_a_result() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path();
    let (session_id, turn_id, step_id) = (SessionId::new(), TurnId::new(), StepId::new());
    let db = SqliteEventStore::open(session_id, path, path, false)
        .await
        .unwrap();
    for event in [
        SessionStarted { session_id },
        start(turn_id),
        ModelStepStarted {
            step_id,
            context: None,
        },
        ModelStepEnded {
            step_id,
            reason: ModelStepEndReason::Cancelled,
            assistant_message: Some(faux_assistant_message(vec![ContentBlock::ToolCall(call())])),
        },
        AgentTurnEnded { turn_id },
    ] {
        db.append(event).await.unwrap();
    }
    drop(db);
    let report = inspect_recovery(session_id, path, path).await.unwrap();
    assert_eq!(report.tool_admission, ToolAdmission::Allowed);
    assert_eq!(report.steps[0].expected, Some(0));
    assert_eq!(report.steps[0].calls[0].receipt, ReceiptStatus::NotExpected);
    assert!(report.receipts.is_empty());
}

#[tokio::test]
async fn unbound_positions_pending_and_diagnostics_keep_stream_order() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path();
    let session_id = SessionId::new();
    let db = SqliteEventStore::open(session_id, path, path, false)
        .await
        .unwrap();
    db.append(SessionStarted { session_id }).await.unwrap();
    db.append(start(TurnId::new())).await.unwrap();
    let (first, next) = (StepId::new(), StepId::new());
    db.append(ModelStepStarted {
        step_id: first,
        context: None,
    })
    .await
    .unwrap();
    db.append(step_end(first, 2)).await.unwrap();
    db.append(ModelStepStarted {
        step_id: next,
        context: None,
    })
    .await
    .unwrap();
    let pending = [MessageId::new(), MessageId::new()];
    for message_id in pending {
        db.append(MessageAccepted {
            message_id,
            content: UserContent::Text("queued".into()),
            intent: UserMessageIntent::Normal,
        })
        .await
        .unwrap();
    }
    drop(db);
    let report = inspect_recovery(session_id, path, path).await.unwrap();
    assert_eq!(
        report,
        inspect_recovery(session_id, path, path).await.unwrap()
    );
    assert_eq!(report.last_seq, Some(6));
    assert_eq!(report.pending_inputs, pending);
    assert_eq!(report.unresolved_turn_starts, [1]);
    assert_eq!(
        report.tool_admission,
        ToolAdmission::MissingResult {
            step_id: first,
            ordinal: 0,
            invocation_id: None
        }
    );
    assert_eq!(report.execution_diagnostics.len(), 1);
    assert_eq!(report.steps[0].step_id, first);
    assert_eq!(report.steps[0].expected, Some(2));
    assert_eq!(report.steps[0].calls.len(), 2);
    for (ordinal, c) in report.steps[0].calls.iter().enumerate() {
        assert_eq!(c.ordinal, ordinal);
        assert_eq!(c.proposal, None);
        assert_eq!(c.receipt, ReceiptStatus::Missing);
    }
    assert_eq!(report.steps[1].step_id, next);
    assert_eq!(report.steps[1].expected, None);
}

#[tokio::test]
async fn inspection_requires_owner_workspace_and_verified_history() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path();
    let session_id = SessionId::new();
    assert!(inspect_recovery(session_id, path, path).await.is_err());
    assert!(!path.join("events.sqlite3").exists());
    let db = SqliteEventStore::open(session_id, path, path, false)
        .await
        .unwrap();
    assert!(inspect_recovery(session_id, path, path).await.is_err());
    db.append(SessionStarted { session_id }).await.unwrap();
    drop(db);
    assert!(
        inspect_recovery(session_id, path, &path.join("other"))
            .await
            .is_err()
    );
    assert!(
        inspect_recovery(SessionId::new(), path, path)
            .await
            .is_err()
    );
    assert_eq!(
        inspect_recovery(session_id, path, path)
            .await
            .unwrap()
            .tool_admission,
        ToolAdmission::Allowed
    );
    rusqlite::Connection::open(path.join("events.sqlite3"))
        .unwrap()
        .execute("UPDATE events SET hash = 'corrupt' WHERE seq = 0", [])
        .unwrap();
    assert!(matches!(
        inspect_recovery(session_id, path, path).await,
        Err(EventStoreError::RangeFailed(_))
    ));
}

#[tokio::test]
async fn orphan_before_binding_is_not_assigned_to_the_later_call() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path();
    let (session_id, step_id, inv) = (SessionId::new(), StepId::new(), ToolInvocationId::new());
    let db = SqliteEventStore::open(session_id, path, path, false)
        .await
        .unwrap();
    db.append(SessionStarted { session_id }).await.unwrap();
    db.append(result(inv, ToolOutcome::ExecSuccess))
        .await
        .unwrap();
    db.append(start(TurnId::new())).await.unwrap();
    requested(&db, step_id, inv).await;
    drop(db);
    let report = inspect_recovery(session_id, path, path).await.unwrap();
    assert_eq!(
        report.tool_admission,
        ToolAdmission::Inconsistent(ToolDiagnostic {
            seq: 1,
            step: None,
            invocation: Some(inv),
            kind: ToolIssue::OrphanResult,
        })
    );
    assert_eq!(report.receipts[0].seq, 1);
    assert_eq!(report.steps[0].calls[0].receipt, ReceiptStatus::Missing);
}

#[tokio::test]
async fn cancelled_receipt_across_pages_does_not_resolve_external_effects() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path();
    let (session_id, step_id, inv) = (SessionId::new(), StepId::new(), ToolInvocationId::new());
    let db = SqliteEventStore::open(session_id, path, path, false)
        .await
        .unwrap();
    db.append(SessionStarted { session_id }).await.unwrap();
    for _ in 0..121 {
        db.append(SystemPromptSet {
            prompt: "private prompt".into(),
        })
        .await
        .unwrap();
    }
    db.append(start(TurnId::new())).await.unwrap();
    requested(&db, step_id, inv).await;
    db.append(ToolExecutionObserved {
        invocation_id: inv,
        tool_call_id: "X".into(),
    })
    .await
    .unwrap();
    db.append(result(inv, ToolOutcome::Cancelled))
        .await
        .unwrap();
    drop(db);
    let report = inspect_recovery(session_id, path, path).await.unwrap();
    assert_eq!(report.tool_admission, ToolAdmission::Allowed);
    assert_eq!(report.unresolved_turn_starts, [122]);
    let c = &report.steps[0].calls[0];
    assert_eq!(c.observed, Some(127));
    assert_eq!(c.receipt, ReceiptStatus::Valid { seq: 128 });
    assert_eq!(report.receipts[0].outcome, ToolOutcome::Cancelled);
    assert_eq!(c.effect, EffectEvidence::Unknown);
    assert!(!format!("{report:?}").contains("private"));
}
