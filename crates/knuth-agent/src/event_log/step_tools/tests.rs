use super::*;
use crate::EventLog;
use ai::providers::faux::{faux_assistant_message, faux_text};
use knuth_core::{AgentEvent::*, InMemoryEventStore, ToolOutcome::*};

fn end(step_id: StepId, reason: ModelStepEndReason, count: usize) -> AgentEvent {
    let mut blocks = vec![];
    for _ in 0..count {
        blocks.push(faux_text("text"));
        blocks.push(ContentBlock::ToolCall(ai::ToolCall {
            id: "X".into(),
            name: "ticket".into(),
            arguments: Arguments::new(),
            thought_signature: None,
        }));
    }
    ModelStepEnded {
        step_id,
        reason,
        assistant_message: Some(faux_assistant_message(blocks)),
    }
}

fn propose(step_id: StepId, invocation_id: ToolInvocationId) -> AgentEvent {
    ToolCallProposed {
        step_id,
        invocation_id,
        tool_call_id: "X".into(),
        tool_name: "ticket".into(),
        arguments: Arguments::new(),
    }
}

fn request(step_id: StepId, invocation_id: ToolInvocationId) -> AgentEvent {
    ToolExecutionRequested {
        step_id,
        invocation_id,
        tool_call_id: "X".into(),
        tool_name: "ticket".into(),
        arguments: Arguments::from_iter([("modified".into(), true.into())]),
    }
}

fn observe(invocation_id: ToolInvocationId) -> AgentEvent {
    ToolExecutionObserved {
        invocation_id,
        tool_call_id: "X".into(),
    }
}

fn result(invocation_id: ToolInvocationId, outcome: ToolOutcome, content: &str) -> AgentEvent {
    ToolResultReceived {
        invocation_id,
        tool_call_id: "X".into(),
        tool_name: "ticket".into(),
        outcome,
        content: content.into(),
    }
}

async fn append(log: &mut EventLog, events: impl IntoIterator<Item = AgentEvent>) {
    for e in events {
        log.commit(e).await.unwrap();
        let candidate = log.replay_candidate().await.unwrap();
        assert_eq!(&candidate.step_tools, log.step_tools());
    }
}

fn new_log() -> EventLog {
    EventLog::new(Box::new(InMemoryEventStore::new()))
}

#[tokio::test]
async fn unknown_empty_suppressed_and_expected_are_distinct() {
    use ModelStepEndReason as Reason;
    for (reason, count, expected) in [
        (Reason::Success, 0, 0),
        (Reason::ToolUse, 0, 0),
        (Reason::Cancelled, 2, 0),
        (Reason::Error("failed".into()), 2, 0),
        (Reason::Success, 2, 2),
        (Reason::Length, 2, 2),
        (Reason::ToolUse, 2, 2),
    ] {
        let mut log = new_log();
        let step_id = StepId::new();
        append(
            &mut log,
            [ModelStepStarted {
                step_id,
                context: None,
            }],
        )
        .await;
        log.recover().await.unwrap();
        let s = log.step_tools().step(step_id).unwrap();
        assert_eq!(s.expected_count(), None);
        assert!(s.outstanding().is_none());
        assert_eq!(s.results_complete(), None);
        append(&mut log, [end(step_id, reason, count)]).await;
        let s = log.step_tools().step(step_id).unwrap();
        assert_eq!(s.expected_count(), Some(expected));
        assert_eq!(s.end.as_ref().unwrap().calls.len(), count);
        assert!(s.outstanding().unwrap().eq(0..expected));
        assert_eq!(s.results_complete(), Some(expected == 0));
        assert!(log.step_tools().diagnostics.is_empty());
        assert_eq!(log.step_tools().check_recovery().is_ok(), expected == 0);
    }
}

#[tokio::test]
async fn batch_barrier_includes_direct_before_hook_receipts() {
    let (step_id, a, b) = (
        StepId::new(),
        ToolInvocationId::new(),
        ToolInvocationId::new(),
    );
    for event in [
        request(step_id, a),
        observe(a),
        result(a, PolicyDenied, "deny"),
        result(a, Cancelled, "cancel"),
        result(a, Error, "timeout"),
    ] {
        let mut log = new_log();
        append(
            &mut log,
            [
                ModelStepStarted {
                    step_id,
                    context: None,
                },
                end(step_id, ModelStepEndReason::Length, 2),
                propose(step_id, a),
                event.clone(),
            ],
        )
        .await;
        assert_eq!(
            log.step_tools().diagnostics[0].kind,
            Issue::BatchNotProposed
        );
        let s = log.step_tools().step(step_id).unwrap();
        assert!(s.outstanding().unwrap().eq([0, 1]));
        assert!(s.end.as_ref().unwrap().calls[1].proposal.is_none());
        if matches!(event, ToolResultReceived { .. }) {
            let mut ok = new_log();
            append(
                &mut ok,
                [
                    ModelStepStarted {
                        step_id,
                        context: None,
                    },
                    end(step_id, ModelStepEndReason::Length, 2),
                    propose(step_id, a),
                    propose(step_id, b),
                    event,
                ],
            )
            .await;
            assert!(ok.step_tools().diagnostics.is_empty());
            assert!(
                ok.step_tools()
                    .step(step_id)
                    .unwrap()
                    .outstanding()
                    .unwrap()
                    .eq([1])
            );
        }
    }
}

#[tokio::test]
async fn receipt_conflicts_keep_both_records_and_leave_the_next_step_alone() {
    let (s0, s1) = (StepId::new(), StepId::new());
    let (a, b) = (ToolInvocationId::new(), ToolInvocationId::new());
    for (outcome, content, issue) in [
        (ExecSuccess, "ticket-123", Issue::DuplicateResult),
        (ExecSuccess, "ticket-456", Issue::ContentConflict),
        (Error, "ticket-123", Issue::OutcomeConflict),
    ] {
        let mut log = new_log();
        for (step_id, i) in [(s0, a), (s1, b)] {
            append(
                &mut log,
                [
                    ModelStepStarted {
                        step_id,
                        context: None,
                    },
                    end(step_id, ModelStepEndReason::ToolUse, 1),
                    propose(step_id, i),
                    request(step_id, i),
                    observe(i),
                ],
            )
            .await;
            let s = log.step_tools().step(step_id).unwrap();
            let call = &s.end.as_ref().unwrap().calls[0];
            assert!(call.original.is_empty());
            assert_eq!(call.request.as_ref().unwrap().1["modified"], true);
            assert_eq!(call.effect_evidence(), EffectEvidence::Unknown);
            assert!(s.outstanding().unwrap().eq([0]));
            append(&mut log, [result(i, ExecSuccess, "ticket-123")]).await;
        }
        append(&mut log, [result(a, outcome, content)]).await;
        let live = std::mem::take(&mut log.state);
        let candidate = log.replay_candidate().await.unwrap();
        assert_eq!(candidate.step_tools, live.step_tools);
        let error = log.recover().await.unwrap_err().to_string();
        assert!(error.contains(&format!("issue={issue:?}")));
        assert!(!error.contains("ticket-"));
        assert!(log.step_tools().step(s0).is_none());
        assert!(log.messages().is_empty());
        let index = &candidate.step_tools;
        assert_eq!(index.diagnostics.len(), 1);
        assert_eq!(index.diagnostics[0].kind, issue);
        let old = index.step(s0).unwrap();
        assert_eq!(old.results_complete(), Some(false));
        assert!(
            old.end.as_ref().unwrap().calls[0]
                .results
                .iter()
                .map(|r| r.seq)
                .eq([5, 12])
        );
        assert_eq!(index.step(s1).unwrap().results_complete(), Some(true));
    }
}

#[tokio::test]
async fn ambiguous_or_unbound_ids_never_complete_another_call() {
    let mut log = new_log();
    let (a, b, i) = (StepId::new(), StepId::new(), ToolInvocationId::new());
    for step_id in [a, b] {
        append(
            &mut log,
            [
                ModelStepStarted {
                    step_id,
                    context: None,
                },
                end(step_id, ModelStepEndReason::ToolUse, 1),
            ],
        )
        .await;
    }
    append(
        &mut log,
        [
            propose(a, i),
            request(b, i),
            propose(b, i),
            result(i, PolicyDenied, "deny"),
            observe(ToolInvocationId::new()),
            result(ToolInvocationId::new(), ExecSuccess, "orphan"),
            end(b, ModelStepEndReason::Success, 0),
        ],
    )
    .await;
    assert!(log.step_tools().diagnostics.iter().map(|d| &d.kind).eq([
        &Issue::StepMismatch,
        &Issue::RepeatedBinding,
        &Issue::AmbiguousBinding,
        &Issue::OrphanObservation,
        &Issue::OrphanResult,
        &Issue::RepeatedEnd
    ]));
    for id in [a, b] {
        assert!(
            log.step_tools()
                .step(id)
                .unwrap()
                .outstanding()
                .unwrap()
                .eq([0])
        );
    }
}

#[tokio::test]
async fn recovery_reports_first_missing_position_then_prioritizes_global_diagnostics() {
    use ToolRecoveryBlock::*;
    let mut log = new_log();
    let (a, b) = (ToolInvocationId::new(), ToolInvocationId::new());
    let (s0, s1) = (StepId::new(), StepId::new());
    let missing = |ordinal, invocation_id| {
        Err(MissingResult {
            step_id: s0,
            ordinal,
            invocation_id,
        })
    };
    append(
        &mut log,
        [
            ModelStepStarted {
                step_id: s0,
                context: None,
            },
            end(s0, ModelStepEndReason::Success, 2),
        ],
    )
    .await;
    assert_eq!(log.step_tools().check_recovery(), missing(0, None));
    append(&mut log, [propose(s0, a)]).await;
    assert_eq!(log.step_tools().check_recovery(), missing(0, Some(a)));
    append(
        &mut log,
        [
            propose(s0, b),
            result(a, PolicyDenied, "denied"),
            ModelStepStarted {
                step_id: s1,
                context: None,
            },
            end(s1, ModelStepEndReason::Length, 1),
        ],
    )
    .await;
    for _ in 0..3 {
        let candidate = log.replay_candidate().await.unwrap();
        assert_eq!(candidate.step_tools.check_recovery(), missing(1, Some(b)));
    }
    let orphan = ToolInvocationId::new();
    append(&mut log, [observe(orphan), result(orphan, Error, "orphan")]).await;
    assert!(matches!(log.step_tools().check_recovery(),
        Err(Inconsistent(Diagnostic { seq: 7, step: None, invocation: Some(id), kind: Issue::OrphanObservation })) if *id == orphan));
}

#[tokio::test]
async fn conflicting_receipts_do_not_change_the_other_position() {
    let mut log = new_log();
    let step_id = StepId::new();
    let (a, b) = (ToolInvocationId::new(), ToolInvocationId::new());
    append(
        &mut log,
        [
            ModelStepStarted {
                step_id,
                context: None,
            },
            end(step_id, ModelStepEndReason::ToolUse, 2),
            propose(step_id, a),
            propose(step_id, b),
            result(a, PolicyDenied, "denied"),
            result(b, Cancelled, "cancelled"),
        ],
    )
    .await;
    log.recover().await.unwrap();
    let before = log.replay_candidate().await.unwrap();
    append(&mut log, [result(b, Cancelled, "different")]).await;
    let after = log.replay_candidate().await.unwrap();
    let old = before
        .step_tools
        .step(step_id)
        .unwrap()
        .end
        .as_ref()
        .unwrap();
    let new = after
        .step_tools
        .step(step_id)
        .unwrap()
        .end
        .as_ref()
        .unwrap();
    assert_eq!(old.calls[0], new.calls[0]);
    assert_eq!(new.calls[1].results.len(), 2);
    assert!(matches!(
        after.step_tools.check_recovery(),
        Err(ToolRecoveryBlock::Inconsistent(Diagnostic {
            kind: Issue::ContentConflict,
            ..
        }))
    ));
}

#[tokio::test]
async fn orphan_result_blocks_recovery_even_without_a_step() {
    let mut log = new_log();
    let id = ToolInvocationId::new();
    append(&mut log, [result(id, ExecSuccess, "private output")]).await;
    let error = log.recover().await.unwrap_err().to_string();
    assert!(error.contains("issue=OrphanResult"));
    assert!(error.contains(&id.to_string()));
    assert!(!error.contains("private output"));
}
