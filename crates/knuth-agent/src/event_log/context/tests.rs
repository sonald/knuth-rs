use super::*;
use crate::EventLog;
use ai::providers::faux::{faux_assistant_message, faux_text, faux_thinking};
use knuth_core::{AgentEvent::*, InMemoryEventStore, ModelStepEndReason as End, ids::*};
use serde_json::json;

async fn input(log: &mut EventLog, content: UserContent) -> TurnId {
    let turn_id = TurnId::new();
    log.commit(AgentTurnStarted {
        turn_id,
        trigger_message_ids: vec![MessageId::new()],
        content,
        submission: None,
    })
    .await
    .unwrap();
    turn_id
}

async fn step(log: &mut EventLog, reason: End, reminder: &str) -> StepContext {
    let context = log
        .conversation()
        .step_context("tools", vec![reminder.into()]);
    let step_id = StepId::new();
    log.commit(ModelStepStarted {
        step_id,
        context: Some(context.clone()),
    })
    .await
    .unwrap();
    let assistant_message = match reason {
        End::Length => Some(faux_assistant_message(vec![faux_thinking("hidden plan")])),
        End::Success => Some(faux_assistant_message(vec![faux_text("ok")])),
        _ => None,
    };
    log.commit(ModelStepEnded {
        step_id,
        reason,
        assistant_message,
    })
    .await
    .unwrap();
    context
}

#[tokio::test]
async fn invalid_historical_inputs_only_change_the_outgoing_context() {
    let mut log = EventLog::new(Box::new(InMemoryEventStore::new()));
    let image = |data: &str| {
        Block::Image(ai::ImageContent {
            mime_type: "image/png".into(),
            data: data.into(),
        })
    };
    let valid = image(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC",
    );
    for (i, parts) in [
        vec![Block::text("old instruction"), image("AAAA")],
        vec![Block::text(" \n")],
        vec![Block::text(""), valid.clone()],
        vec![valid],
        vec![Block::text("current")],
    ]
    .into_iter()
    .enumerate()
    {
        let turn_id = input(&mut log, UserContent::Blocks(parts)).await;
        let before = log.conversation().model_messages();
        assert_eq!(json!(before.last()), json!(log.messages().last()));
        let stamp = step(&mut log, End::Success, "").await;
        let expected = match i {
            0 | 4 => None,
            _ => Some(ContextRebuild {
                reason: RebuildReason::InvalidHistory,
                from: (i - 1) * 2,
            }),
        };
        assert_eq!(stamp.prefix.and_then(|p| p.rebuild), expected);
        log.commit(AgentTurnEnded { turn_id }).await.unwrap();
    }
    let original = json!(log.messages());
    for _ in 0..2 {
        let sent = log.conversation().model_messages();
        for i in [0, 2] {
            assert!(
                matches!(&sent[i], Message::User(user) if matches!(&user.content, UserContent::Text(t) if t.contains("omitted") && !t.contains("old instruction")))
            );
        }
        assert!(
            matches!(&sent[4], Message::User(user) if matches!(&user.content, UserContent::Blocks(parts) if matches!(parts.as_slice(), [Block::Image(_)])))
        );
        assert_eq!(json!(&sent[6..]), json!(&log.messages()[6..]));
        assert_eq!(json!(log.messages()), original);
        log.recover().await.unwrap();
    }
}

#[tokio::test]
async fn only_sent_slots_invalidate_the_prefix_once_and_replay_preserves_the_boundary() {
    for (end, reason) in [
        (End::Cancelled, RebuildReason::Cancelled),
        (End::Error("failed".into()), RebuildReason::Failed),
        (End::Length, RebuildReason::Truncated),
    ] {
        let mut log = EventLog::new(Box::new(InMemoryEventStore::new()));
        let turn_id = input(&mut log, UserContent::Text("keep".into())).await;
        assert!(step(&mut log, End::Success, "").await.prefix.is_none());
        log.commit(AgentTurnEnded { turn_id }).await.unwrap();
        let turn_id = input(&mut log, UserContent::Text("withdraw".into())).await;
        let previous = step(&mut log, end, "withdraw this too").await;
        assert_eq!(previous.prefix.unwrap().rebuild, None);
        log.commit(AgentTurnEnded { turn_id }).await.unwrap();
        let expected = ContextPrefix {
            previous_messages: 4,
            rebuild: Some(ContextRebuild { reason, from: 2 }),
        };
        for _ in 0..2 {
            assert_eq!(
                log.conversation().step_context("tools", vec![]).prefix,
                Some(expected)
            );
            let sent = log.conversation().model_messages();
            assert_eq!(json!(&sent[..2]), json!(&log.messages()[..2]));
            let text = json!(sent).to_string();
            assert!(!text.contains("withdraw") && !text.contains("hidden plan"));
            assert!(
                json!(log.messages())
                    .to_string()
                    .contains("withdraw this too")
            );
            log.recover().await.unwrap();
        }
        let turn_id = input(&mut log, UserContent::Text("next".into())).await;
        assert_eq!(
            step(&mut log, End::Success, "").await.prefix,
            Some(expected)
        );
        log.commit(AgentTurnEnded { turn_id }).await.unwrap();
        // Cancel during preparation, before this instruction was sent.
        let turn_id = input(&mut log, UserContent::Text("unsent".into())).await;
        log.commit(AgentTurnEnded { turn_id }).await.unwrap();
        assert_eq!(
            log.conversation()
                .step_context("tools", vec![])
                .prefix
                .unwrap()
                .rebuild,
            None
        );
    }
}

#[test]
fn legacy_step_hash_payload_roundtrips_without_synthetic_context() {
    let step_id = StepId::new();
    let legacy = format!(r#"{{"type":"ModelStepStarted","data":{{"step_id":"{step_id}"}}}}"#);
    let event: knuth_core::AgentEvent = serde_json::from_str(&legacy).unwrap();
    assert_eq!(serde_json::to_string(&event).unwrap(), legacy);
}
