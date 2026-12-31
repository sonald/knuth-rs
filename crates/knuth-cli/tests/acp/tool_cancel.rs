use super::{Editor, Model, update};
use crate::fixture;
use serde_json::json;

#[tokio::test]
async fn acp_v2_cancel_one_permission_ignores_late_allow_and_keeps_sibling() {
    let (home, listener) = fixture().await;
    let dir = home.path();
    let mut editor = Editor::start(dir, &listener, "ask").await;
    let sid = editor.create(2, dir).await;
    editor.prompt(3, &sid, "run both", "parallel").await;
    editor.result(3).await;
    Model::next(&listener)
        .await
        .tools(&[
            ("bash", json!({"command":"printf A >> count"})),
            ("bash", json!({"command":"printf B >> count"})),
        ])
        .await;
    let first = editor.permission().await;
    let second = editor.permission().await;
    editor.state(&sid, "requires_action").await;
    let first_id = &first["params"]["subject"]["toolCall"]["toolCallId"];
    let sibling = &second["params"]["subject"]["toolCall"];
    assert!(first_id.is_string());
    assert_ne!(first_id, &sibling["toolCallId"]);
    for id in [first_id, &sibling["toolCallId"]] {
        assert!(
            editor
                .seen
                .iter()
                .map(update)
                .any(|u| u["toolCallId"] == *id && u["capabilities"]["cancel"] == json!({}))
        );
    }
    let target = json!({"sessionId":sid,"toolCallId":first_id});
    editor
        .request(
            4,
            "tool_call/cancel",
            json!({"sessionId":sid,"toolCallId":"tool-0"}),
        )
        .await;
    assert_eq!(editor.response(4).await["error"]["code"], -32602);
    editor.request(5, "tool_call/cancel", target.clone()).await;
    assert_eq!(editor.result(5).await, json!({}));
    let stopped = editor.until(|m| update(m)["status"] == "cancelled").await;
    assert_eq!(update(&stopped)["toolCallId"], *first_id);
    let receipt = update(&stopped)["rawOutput"].as_str().unwrap();
    assert!(receipt.contains("cancelled before execution"), "{receipt}");
    assert_eq!(update(&stopped)["capabilities"], json!({}));
    let withdrawn: Vec<_> = editor
        .seen
        .iter()
        .filter(|m| m["method"] == "$/cancel_request")
        .map(|m| &m["params"]["requestId"])
        .collect();
    assert_eq!(withdrawn, vec![&first["id"]]);
    editor.allow(&first).await;
    editor.request(6, "tool_call/cancel", target).await;
    assert_eq!(editor.response(6).await["error"]["code"], -32602);
    editor.allow(&second).await;
    let complete = editor.until(|m| update(m)["status"] == "completed").await;
    assert_eq!(update(&complete)["toolCallId"], sibling["toolCallId"]);
    let mut model = Model::next(&listener).await;
    assert!(model.body["messages"].to_string().contains(receipt));
    assert!(model.body["messages"].to_string().contains("run both"));
    model.text("Only one command ran.").await;
    model.finish().await;
    assert_eq!(editor.state(&sid, "idle").await["stopReason"], "end_turn");
    let actual = std::fs::read_to_string(dir.join("count")).unwrap();
    assert_eq!(actual.len(), 1);
    assert_eq!(
        sibling["rawInput"]["command"],
        format!("printf {actual} >> count")
    );
    let start = editor.seen.len();
    editor
        .request(
            7,
            "session/resume",
            json!({"cwd":dir,"sessionId":sid,"replayFrom":{"type":"start"}}),
        )
        .await;
    editor.result(7).await;
    let tools: Vec<_> = editor.seen[start..]
        .iter()
        .map(update)
        .filter(|u| u["sessionUpdate"] == "tool_call_update")
        .collect();
    assert_eq!(tools.len(), 2);
    assert!(tools.iter().all(|u| u["capabilities"] == json!({})));
    assert!(tools.iter().any(|u| u["status"] == "cancelled"
        && u["toolCallId"] == *first_id
        && u["rawOutput"] == receipt));
    editor.close(8, &sid).await;
    editor.eof().await;
}

#[tokio::test]
async fn acp_v2_cancel_running_bash_after_live_output_then_continue() {
    let (home, listener) = fixture().await;
    let dir = home.path();
    let mut editor = Editor::start(dir, &listener, "ask").await;
    let sid = editor.create(2, dir).await;
    editor.prompt(3, &sid, "run", "interrupt").await;
    editor.result(3).await;
    Model::next(&listener)
        .await
        .tools(&[(
            "bash",
            // Wait for output *after* the anonymous spool is in use.
            json!({"command":"printf '%080000d' 0; echo already-running; sleep 30; touch should-not-finish"}),
        )])
        .await;
    let permission = editor.permission().await;
    editor.allow(&permission).await;
    let progress = editor
        .until(|m| {
            update(m)["status"] == "in_progress"
                && update(m)["content"].to_string().contains("already-running")
        })
        .await;
    let id = &update(&progress)["toolCallId"];
    editor
        .request(
            4,
            "tool_call/cancel",
            json!({"sessionId":sid,"toolCallId":id}),
        )
        .await;
    assert_eq!(editor.result(4).await, json!({}));
    let stopped = editor.until(|m| update(m)["status"] == "cancelled").await;
    assert_eq!(update(&stopped)["toolCallId"], *id);
    let receipt = update(&stopped)["rawOutput"].as_str().unwrap();
    assert!(receipt.len() <= 4000 && !receipt.contains("output_id"));
    assert!(
        receipt.contains("Side effects may have occurred"),
        "{receipt}"
    );
    let mut model = Model::next(&listener).await;
    model.text("Stopped the command.").await;
    model.finish().await;
    assert_eq!(editor.state(&sid, "idle").await["stopReason"], "end_turn");
    assert!(!dir.join("should-not-finish").exists());
    editor.close(5, &sid).await;
    editor.eof().await;
}
