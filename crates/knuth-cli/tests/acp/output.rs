use super::{Editor, Model, update};
use crate::fixture;
use serde_json::json;

#[tokio::test]
async fn acp_v2_failed_command_is_bounded_replayed_and_readable_without_rerunning() {
    let (home, listener) = fixture().await;
    let dir = home.path().canonicalize().unwrap();
    let mut editor = Editor::start(&dir, &listener, "ask").await;
    let sid = editor.create(2, &dir).await;
    let middle = "中间的诊断 🧪";
    let log = format!("{}{}{}", "a".repeat(75000), middle, "z".repeat(75000));
    std::fs::write(dir.join("log"), log).unwrap();
    editor.prompt(3, &sid, "run", "first").await;
    editor.result(3).await;
    Model::next(&listener)
        .await
        .tools(&[(
            "bash",
            json!({
                "command":"printf x >> ran; cat log; printf details >&2; exit 17"
            }),
        )])
        .await;
    let permission = editor.permission().await;
    editor.allow(&permission).await;
    let failed = editor.until(|m| update(m)["status"] == "failed").await;
    let receipt = update(&failed)["rawOutput"].as_str().unwrap();
    let id = update(&failed)["toolCallId"].as_str().unwrap();
    assert!(receipt.contains("exit status: 17") && receipt.contains("details"));
    assert!(receipt.contains(&format!("read_output output_id={id}")));
    let mut model = Model::next(&listener).await;
    let block = &model.body["messages"].as_array().unwrap().last().unwrap()["content"][0];
    assert_eq!(block["is_error"], true);
    let text = block["content"][0]["text"].as_str().unwrap();
    assert!(text.len() <= 4000 && text.ends_with(receipt) && !text.contains(middle));
    model.text("Failed.").await;
    model.finish().await;
    editor.state(&sid, "idle").await;
    editor.close(4, &sid).await;
    editor.eof().await;

    std::fs::remove_file(dir.join("log")).unwrap();
    let mut editor = Editor::start(&dir, &listener, "read-only").await;
    editor
        .request(
            2,
            "session/resume",
            json!({"cwd":dir,"sessionId":sid,"replayFrom":{"type":"start"}}),
        )
        .await;
    editor.result(2).await;
    let replayed = editor
        .seen
        .iter()
        .map(update)
        .find(|u| u["status"] == "failed")
        .unwrap();
    assert_eq!(replayed["rawOutput"], receipt);
    editor.prompt(3, &sid, "inspect", "second").await;
    editor.result(3).await;
    Model::next(&listener)
        .await
        .tools(&[(
            "read_output",
            json!({
                "output_id":id, "offset":75000, "limit":128
            }),
        )])
        .await;
    let page = editor.until(|m| update(m)["status"] == "completed").await;
    let text = update(&page)["rawOutput"].as_str().unwrap();
    assert!(text.starts_with("next_offset=75128\n") && text.contains(middle));
    let mut model = Model::next(&listener).await;
    assert!(model.body["messages"].to_string().contains(middle));
    model.text("Found the diagnostic.").await;
    model.finish().await;
    editor.state(&sid, "idle").await;
    editor.close(4, &sid).await;
    editor.eof().await;
    assert_eq!(std::fs::read_to_string(dir.join("ran")).unwrap(), "x");
}
