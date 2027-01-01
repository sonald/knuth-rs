//! Drive the real stdin/stdout boundary and pause the local model at exact
//! protocol boundaries. No API credentials, network provider or sleeps.
mod content;
mod history;
#[cfg(unix)]
mod output;
#[cfg(unix)]
mod tool_cancel;

use serde_json::{Value, json};
use std::{path::Path, process::Stdio, time::Duration};
use tokio::{
    io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader, Lines},
    net::{TcpListener, TcpStream},
    process::{Child, ChildStdout, Command},
    time::timeout,
};

const WAIT: Duration = Duration::from_secs(10);

pub struct Editor {
    child: Child,
    output: Lines<BufReader<ChildStdout>>,
    pub seen: Vec<Value>,
}

pub fn cli(home: &Path, listener: &TcpListener, policy: &str) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_knuth-cli"));
    command
        .current_dir(home)
        .env_clear()
        .env("HOME", home)
        .env("XDG_CONFIG_HOME", home)
        .env("APPDATA", home)
        .env("PATH", std::env::var_os("PATH").unwrap_or_default())
        .env("KNUTH_MODEL", "anthropic/claude-haiku-4-5-20251001")
        .env("KNUTH_API_KEY", "test")
        .envs((!policy.is_empty()).then_some(("KNUTH_POLICY_MODE", policy)))
        .env(
            "KNUTH_BASE_URL",
            format!("http://{}", listener.local_addr().unwrap()),
        )
        .kill_on_drop(true);
    command
}

impl Editor {
    pub async fn start(home: &Path, listener: &TcpListener, policy: &str) -> Self {
        Self::launch(cli(home, listener, policy)).await
    }

    async fn launch(mut command: Command) -> Self {
        let mut child = command
            .arg("acp")
            .env("RUST_LOG", "info")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let output = BufReader::new(child.stdout.take().unwrap()).lines();
        let mut this = Self {
            child,
            output,
            seen: vec![],
        };
        this.request(
            1,
            "initialize",
            json!({"protocolVersion":2,"info":{"name":"test","version":"1.0"}}),
        )
        .await;
        let init = this.result(1).await;
        assert_eq!(init["protocolVersion"], 2);
        assert!(init["capabilities"]["session"].is_object());
        this
    }

    pub async fn send(&mut self, message: Value) {
        let mut bytes = serde_json::to_vec(&message).unwrap();
        bytes.push(b'\n');
        self.child
            .stdin
            .as_mut()
            .unwrap()
            .write_all(&bytes)
            .await
            .unwrap();
    }

    pub async fn request(&mut self, id: u32, method: &str, params: Value) {
        self.send(json!({"jsonrpc":"2.0","id":id,"method":method,"params":params}))
            .await;
    }

    pub async fn until(&mut self, matches: impl Fn(&Value) -> bool) -> Value {
        timeout(WAIT, async {
            loop {
                let line = self
                    .output
                    .next_line()
                    .await
                    .unwrap()
                    .expect("unexpected EOF");
                let message: Value =
                    serde_json::from_str(&line).expect("stdout is reserved for JSON-RPC");
                assert_eq!(message["jsonrpc"], "2.0");
                self.seen.push(message.clone());
                if matches(&message) {
                    return message;
                }
            }
        })
        .await
        .unwrap_or_else(|_| panic!("missing message after {:?}", self.seen))
    }

    pub async fn response(&mut self, id: u32) -> Value {
        self.until(|m| m["id"] == id && m.get("method").is_none())
            .await
    }

    pub async fn result(&mut self, id: u32) -> Value {
        let response = self.response(id).await;
        assert!(response.get("result").is_some(), "{response}");
        response["result"].clone()
    }

    pub async fn create(&mut self, id: u32, cwd: &Path) -> Value {
        self.request(id, "session/new", json!({"cwd":cwd})).await;
        let sid = self.result(id).await["sessionId"].clone();
        assert!(sid.is_string());
        self.state(&sid, "idle").await;
        sid
    }

    pub async fn state(&mut self, sid: &Value, state: &str) -> Value {
        let message = self
            .until(|m| m["params"]["sessionId"] == *sid && update(m)["state"] == state)
            .await;
        update(&message).clone()
    }

    pub async fn prompt(&mut self, id: u32, sid: &Value, text: &str, key: &str) {
        self.request(
            id,
            "session/prompt",
            json!({"sessionId":sid,"prompt":[{"type":"text","text":text}],"idempotencyKey":key}),
        )
        .await;
    }

    pub async fn close(&mut self, id: u32, sid: &Value) {
        self.request(id, "session/close", json!({"sessionId":sid}))
            .await;
        self.result(id).await;
    }

    pub async fn permission(&mut self) -> Value {
        self.until(|m| m["method"] == "session/request_permission")
            .await
    }

    pub async fn allow(&mut self, request: &Value) {
        self.send(json!({
            "jsonrpc":"2.0","id":request["id"],
            "result":{"outcome":{"outcome":"selected","optionId":request["params"]["options"][0]["optionId"]}}
        })).await;
    }

    pub async fn eof(mut self) {
        drop(self.child.stdin.take());
        let status = timeout(WAIT, self.child.wait())
            .await
            .expect("did not stop on EOF")
            .unwrap();
        assert!(status.success(), "{status}");
    }

    pub async fn kill(mut self) {
        self.child.kill().await.unwrap();
    }
}

pub fn update(m: &Value) -> &Value {
    &m["params"]["update"]
}

pub struct Model {
    socket: TcpStream,
    betas: String,
    pub body: Value,
}

impl Model {
    pub async fn next(listener: &TcpListener) -> Self {
        timeout(WAIT, async {
            let mut stream = BufReader::new(listener.accept().await.unwrap().0);
            let mut size = 0;
            let mut betas = String::new();
            let mut line = String::new();
            loop {
                line.clear();
                assert_ne!(stream.read_line(&mut line).await.unwrap(),0);
                if line=="\r\n" { break; }
                if let Some(n)=line.to_ascii_lowercase().strip_prefix("content-length:"){
                    size=n.trim().parse::<usize>().unwrap();
                }
                if let Some(value)=line.to_ascii_lowercase().strip_prefix("anthropic-beta:"){
                    betas.push_str(value.trim());
                }
            }
            let mut buf=vec![0;size];
            stream.read_exact(&mut buf).await.unwrap();
            let body = serde_json::from_slice(&buf).unwrap();
            let mut socket = stream.into_inner();
            socket.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n").await.unwrap();
            let mut model = Self { socket, body, betas };
            model.event("message_start",json!({"message":{"id":"local","usage":{"input_tokens":9,"output_tokens":0}}})).await;
            model
        }).await.expect("no request arrived at local model")
    }

    async fn event(&mut self, name: &str, mut data: Value) {
        data["type"] = name.into();
        self.socket
            .write_all(format!("event: {name}\ndata: {data}\n\n").as_bytes())
            .await
            .unwrap();
    }

    pub async fn text(&mut self, text: &str) {
        self.event(
            "content_block_start",
            json!({"index":0,"content_block":{"type":"text","text":""}}),
        )
        .await;
        self.delta(text).await;
    }

    pub async fn delta(&mut self, text: &str) {
        self.event(
            "content_block_delta",
            json!({"index":0,"delta":{"type":"text_delta","text":text}}),
        )
        .await;
    }

    pub async fn expect_disconnect(mut self) {
        // A cancelled model request must stop even with a silent SSE server.
        let result = timeout(WAIT, self.socket.read(&mut [0; 1]))
            .await
            .expect("provider still reading after cancellation");
        if let Err(error) = result {
            assert_eq!(error.kind(), std::io::ErrorKind::ConnectionReset);
        } else {
            assert_eq!(result.unwrap(), 0);
        }
    }

    pub async fn finish(mut self) {
        self.event("content_block_stop", json!({"index":0})).await;
        self.stop("end_turn").await;
    }

    pub async fn tools(mut self, calls: &[(&str, Value)]) {
        for (i, (name, args)) in calls.iter().enumerate() {
            self.event("content_block_start",json!({"index":i,"content_block":{"type":"tool_use","name":name,"id":format!("tool-{i}")}})).await;
            self.event("content_block_delta",json!({"index":i,"delta":{"type":"input_json_delta","partial_json":args.to_string()}})).await;
            self.event("content_block_stop", json!({"index":i})).await;
        }
        self.stop("tool_use").await;
    }

    async fn stop(mut self, reason: &str) {
        self.event(
            "message_delta",
            json!({"delta":{"stop_reason":reason},"usage":{"output_tokens":6}}),
        )
        .await;
        self.event("message_stop", json!({})).await;
    }
}

#[tokio::test]
async fn truncated_arguments_report_usage_without_dispatching_or_retrying() {
    let (home, listener) = crate::fixture().await;
    let mut editor = Editor::start(home.path(), &listener, "ask").await;
    let sid = editor.create(2, home.path()).await;
    editor.prompt(3, &sid, "create unfinished.txt", "one").await;
    editor.result(3).await;
    let mut model = Model::next(&listener).await;
    model
        .event(
            "content_block_start",
            json!({"index":0,"content_block":{
                "type":"tool_use","name":"write_file","id":"draft","input":{}
            }}),
        )
        .await;
    model.event("content_block_delta", json!({"index":0,"delta":{
        "type":"input_json_delta","partial_json":r#"{"path":"unfinished.txt","content":"abc"#
    }})).await;
    model.event("message_delta", json!({"delta":{"stop_reason":"max_tokens"},
        "usage":{"cache_read_input_tokens":50000,"cache_creation_input_tokens":500,"output_tokens":64}
    })).await;
    model.event("message_stop", json!({})).await;
    assert_eq!(editor.state(&sid, "idle").await["stopReason"], "max_tokens");
    assert!(
        editor
            .seen
            .iter()
            .map(update)
            .any(|u| u["sessionUpdate"] == "usage_update" && u["used"] == 50573)
    );
    assert!(
        !editor
            .seen
            .iter()
            .any(|m| m["method"] == "session/request_permission")
    );
    editor.prompt(4, &sid, "/usage", "truncated-usage").await;
    editor.result(4).await;
    editor.state(&sid, "idle").await;
    let text = json!(editor.seen).to_string();
    assert!(text.contains("Input cache hit rate 98.99% · 50000/50509 tokens · 509 misses"));
    assert!(text.contains("Harness prefix retention N/A"));
    editor.eof().await;

    let mut editor = Editor::start(home.path(), &listener, "ask").await;
    editor
        .request(
            2,
            "session/resume",
            json!({"sessionId":sid, "cwd":home.path()}),
        )
        .await;
    editor.result(2).await;
    editor.prompt(3, &sid, "new question", "two").await;
    editor.result(3).await;
    let mut model = Model::next(&listener).await;
    let input = model.body["messages"].to_string();
    assert!(input.contains("new question") && !input.contains("unfinished.txt"));
    assert!(!input.contains("tool_use"));
    model.text("ok").await;
    model.finish().await;
    assert_eq!(editor.state(&sid, "idle").await["stopReason"], "end_turn");
    assert!(!home.path().join("unfinished.txt").exists());
    editor.eof().await;
}

#[tokio::test]
async fn truncated_reply_is_visible_to_editors_and_fails_chat_even_if_the_next_line_succeeds() {
    let (home, listener) = crate::fixture().await;
    let partial = async || {
        let mut model = Model::next(&listener).await;
        model.text("partial").await;
        model.event("content_block_stop", json!({"index":0})).await;
        model.stop("max_tokens").await;
    };

    let mut editor = Editor::start(home.path(), &listener, "read-only").await;
    let sid = editor.create(2, home.path()).await;
    editor.prompt(3, &sid, "long", "one").await;
    editor.result(3).await;
    partial().await;
    assert_eq!(editor.state(&sid, "idle").await["stopReason"], "max_tokens");
    editor.eof().await;

    for piped in [false, true] {
        let mut command = cli(home.path(), &listener, "read-only");
        command
            .arg("chat")
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        if piped {
            command.stdin(Stdio::piped());
        } else {
            command.args(["-p", "long"]);
        }
        let mut child = command.spawn().unwrap();
        if let Some(mut input) = child.stdin.take() {
            input.write_all(b"long\nshort\n").await.unwrap();
        }
        partial().await;
        if piped {
            let mut model = Model::next(&listener).await;
            model.text("second").await;
            model.finish().await;
        }
        let result = timeout(WAIT, child.wait_with_output())
            .await
            .unwrap()
            .unwrap();
        let stdout = String::from_utf8(result.stdout).unwrap();
        let stderr = String::from_utf8(result.stderr).unwrap();
        assert!(stdout.contains("partial"));
        assert_eq!(stdout.contains("second"), piped);
        assert!(!result.status.success(), "{stdout} {stderr}");
        assert_eq!(stderr.matches("truncated").count(), 1, "{stderr}");
    }
}
