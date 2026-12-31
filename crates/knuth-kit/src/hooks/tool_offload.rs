use super::output_store;
use async_trait::async_trait;
use knuth_agent::{
    ToolResult,
    hooks::{AfterToolUseHook, AfterToolUseResult, HookContext, HookError, ToolResultView},
};
use knuth_core::ids::ToolInvocationId;
use knuth_core::{ToolOutcome, ids::HookId};
use serde::Deserialize;
use tracing::warn;

// ── 算法选择（预留 LLMSummary）───────────────────────────
#[derive(Debug, Clone, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum OffloadAlgorithm {
    #[default]
    Truncation,
    LlmSummary,
}

// ── 截断策略 ──────────────────────────────────────────────
#[derive(Debug, Clone, Copy, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum TruncationStrategy {
    #[default]
    HeadTail,
    Head,
    Tail,
}

// ── 配置（从 FileConfig.hooks["output_offload"] 反序列化）──
#[derive(Debug, Clone, Deserialize, PartialEq, Eq)]
#[serde(default)]
pub struct OffloadConfig {
    pub algorithm: OffloadAlgorithm,
    /// 输出超过此字节数才触发截断。注意：使用字节数而非字符数，
    /// 因为上下文窗口 token 消耗与字节数强相关，且避免遍历整个字符串。
    pub max_bytes: usize,
    pub strategy: TruncationStrategy,
    pub head_lines: usize,
    pub tail_lines: usize,
}

impl Default for OffloadConfig {
    fn default() -> Self {
        Self {
            algorithm: OffloadAlgorithm::default(),
            max_bytes: 4_000,
            strategy: TruncationStrategy::default(),
            head_lines: 100,
            tail_lines: 50,
        }
    }
}

// ── Hook ──────────────────────────────────────────────────
pub struct OutputOffloadHook {
    id: HookId,
    config: OffloadConfig,
}

impl OutputOffloadHook {
    pub fn new(config: OffloadConfig) -> Self {
        if config.algorithm == OffloadAlgorithm::LlmSummary {
            warn!("llm_summary algorithm is not yet implemented, falling back to truncation");
        }
        Self {
            id: HookId::new(),
            config,
        }
    }
}

#[async_trait]
impl AfterToolUseHook for OutputOffloadHook {
    fn id(&self) -> HookId {
        self.id
    }

    async fn transform(
        &self,
        ctx: &HookContext,
        current: &ToolResultView,
    ) -> Result<AfterToolUseResult, HookError> {
        let content = &current.result.content;
        let mut config = self.config.clone();
        if !current.result.outcome.is_success() {
            config.max_bytes = config
                .max_bytes
                .saturating_sub(knuth_agent::TOOL_ERROR_PREFIX.len());
        }
        let budget = config.max_bytes;
        if !current.result.is_preview() && content.len() <= budget {
            return Ok(AfterToolUseResult::pass_through());
        }

        let name = current.tool_call.name.as_str();
        // Never publish an interrupted result or recursively store a lookup error.
        let save = name != "read_output"
            && matches!(
                current.result.outcome,
                ToolOutcome::ExecSuccess | ToolOutcome::Error
            );
        let saved = match ctx.invocation_id.filter(|_| save) {
            Some(id) => match output_store::save(&ctx.session_dir, id, &current.result).await {
                Ok(()) => Some(id),
                Err(e) => {
                    warn!(%id, %e, "could not preserve tool output");
                    None
                }
            },
            None => None,
        };
        let text = if matches!(name, "list_dir" | "glob" | "grep")
            && current.result.outcome.is_success()
        {
            page(content, budget, saved)
        } else {
            None
        }
        .unwrap_or_else(|| excerpt(name, content, &config, saved));
        debug_assert!(text.len() <= budget);
        Ok(AfterToolUseResult {
            modified: Some(ToolResult::new(current.result.outcome.clone(), text)),
            additional_content: None,
        })
    }
}

// A saved page keeps its original cursor. Never split a path or emit partial JSON.
fn page(content: &str, budget: usize, saved: Option<ToolInvocationId>) -> Option<String> {
    let mut page: serde_json::Value = serde_json::from_str(content).ok()?;
    let rows = page.get_mut("results")?.as_array_mut()?;
    rows.clear();
    page["incomplete"] = "page truncated".into();
    if let Some(id) = saved {
        page["read_output"] = serde_json::json!({"output_id":id});
    }
    let result = page.to_string();
    if result.len() <= budget {
        Some(result)
    } else {
        let marker = r#"{"incomplete":"page truncated"}"#;
        (marker.len() <= budget).then(|| marker.into())
    }
}

fn excerpt(name: &str, text: &str, cfg: &OffloadConfig, saved: Option<ToolInvocationId>) -> String {
    let budget = cfg.max_bytes;
    let note = match saved {
        Some(id) => format!("[truncated; read_output output_id={id}]"),
        None => "[truncated; full output unavailable]".to_string(),
    };
    let note = if note.len() <= budget {
        &note
    } else {
        "[truncated]"
    };
    if note.len() >= budget {
        return note[..budget].to_string();
    }
    let lines = if name == "read_file" {
        3
    } else if knuth_agent::is_file_mutation(name) {
        2
    } else {
        0
    };
    let mut header = "";
    if lines > 0
        && text
            .lines()
            .nth(1)
            .is_some_and(|s| s.starts_with("Version: sha256:"))
    {
        if let Some((end, _)) = text.match_indices('\n').nth(lines - 1) {
            header = &text[..=end];
        }
    } else if matches!(name, "bash" | "python_exec")
        && (text.starts_with("Command exited with ") || text.starts_with("Python exited with "))
    {
        header = text.split_inclusive('\n').next().unwrap_or_default();
    }
    let body = &text[header.len()..];
    let available = budget - note.len();
    // Keep the version even when the path alone is too long for the budget.
    if header.len() > available {
        header = header
            .split_inclusive('\n')
            .nth(1)
            .filter(|s| s.starts_with("Version: sha256:") && s.len() <= available)
            .unwrap_or_default();
    }
    let remaining = available - header.len();
    if remaining < 2 {
        return format!("{header}{note}");
    }
    if matches!(name, "bash" | "python_exec")
        && let Some((out, err)) = body
            .strip_prefix("stdout:\n")
            .and_then(|s| s.split_once("\nstderr:\n"))
        && let Some(bytes) = remaining.checked_sub("\nstdout:\n\nstderr:\n".len())
    {
        // Preserve both streams even if one huge line precedes the actual error.
        let err_bytes = err
            .len()
            .min((bytes / 2).max(bytes.saturating_sub(out.len())));
        let out = stream_excerpt(out, cfg, bytes - err_bytes);
        let err = stream_excerpt(err, cfg, err_bytes);
        return format!("{header}{note}\nstdout:\n{out}\nstderr:\n{err}");
    }
    let (head, tail) = ends(body, cfg, remaining - 2);
    format!("{header}{head}\n{note}\n{tail}")
}

fn stream_excerpt(text: &str, cfg: &OffloadConfig, budget: usize) -> String {
    if text.len() <= budget {
        return text.to_owned();
    }
    let gap = "\n…\n";
    if budget < gap.len() {
        return String::new();
    }
    let (head, tail) = ends(text, cfg, budget - gap.len());
    format!("{head}{gap}{tail}")
}

fn ends<'a>(body: &'a str, cfg: &OffloadConfig, bytes: usize) -> (&'a str, &'a str) {
    use TruncationStrategy::*;
    let front = if cfg.strategy == Tail {
        0
    } else {
        cfg.head_lines
    };
    let back = if cfg.strategy == Head {
        0
    } else {
        cfg.tail_lines
    };
    let head_max = body
        .split_inclusive('\n')
        .take(front)
        .map(str::len)
        .sum::<usize>();
    let tail_max = body
        .split_inclusive('\n')
        .rev()
        .take(back)
        .map(str::len)
        .sum::<usize>();
    let mut head = head_max.min(if back > 0 { bytes / 2 } else { bytes });
    let tail = tail_max.min(bytes - head);
    head = head_max.min(bytes - tail);
    let start = body.floor_char_boundary(head);
    let end = body.ceil_char_boundary(body.len().saturating_sub(tail).max(start));
    (&body[..start], &body[end..])
}
#[cfg(test)]
mod tests {
    use super::*;
    use ai::ToolCall;
    use knuth_core::ids::{SessionId, ToolInvocationId};
    use serde_json::Map;
    use std::path::{Path, PathBuf};
    use tokio_util::sync::CancellationToken;

    struct TempDir(PathBuf);
    impl TempDir {
        fn new() -> Self {
            let path = std::env::temp_dir().join(format!("knuth-test-{}", uuid::Uuid::new_v4()));
            std::fs::create_dir_all(&path).unwrap();
            Self(path)
        }
        fn path(&self) -> &Path {
            &self.0
        }
    }
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn test_context(session_dir: PathBuf, invocation_id: Option<ToolInvocationId>) -> HookContext {
        HookContext {
            session_id: SessionId::new(),
            invocation_id,
            workspace: PathBuf::from("."),
            cancel: CancellationToken::new(),
            session_dir,
        }
    }

    fn test_view(outcome: ToolOutcome, content: String) -> ToolResultView {
        ToolResultView {
            tool_call: ToolCall {
                id: "call-1".into(),
                name: "bash".into(),
                arguments: Map::new(),
                thought_signature: None,
            },
            result: ToolResult::new(outcome, content),
        }
    }

    #[tokio::test]
    async fn versioned_reads_keep_metadata_for_every_offload_strategy() {
        let dir = TempDir::new();
        for strategy in [
            TruncationStrategy::Head,
            TruncationStrategy::Tail,
            TruncationStrategy::HeadTail,
        ] {
            let ctx = test_context(dir.path().to_owned(), Some(ToolInvocationId::new()));
            let hook = OutputOffloadHook::new(OffloadConfig {
                strategy,
                ..Default::default()
            });
            let header = format!(
                "File(test) - Lines 1-200 of 300 total:\nVersion: sha256:{}\nEncoding: utf-8\n",
                "a".repeat(64)
            );
            let mut view = test_view(
                ToolOutcome::ExecSuccess,
                format!("{header}{}", "012345678901234567890123456789\n".repeat(200)),
            );
            view.tool_call.name = "read_file".into();
            let output = hook
                .transform(&ctx, &view)
                .await
                .unwrap()
                .modified
                .unwrap()
                .content;
            assert!(output.starts_with(&header) && output.contains("truncated"));
        }
    }

    #[tokio::test]
    async fn bounded_changes_keep_versions_and_changed_lines_for_every_strategy() {
        let dir = TempDir::new();
        let header = format!("Edited test\nVersion: sha256:{}\n", "f".repeat(64));
        for strategy in [
            TruncationStrategy::Head,
            TruncationStrategy::Tail,
            TruncationStrategy::HeadTail,
        ] {
            let ctx = test_context(dir.path().to_owned(), Some(ToolInvocationId::new()));
            let hook = OutputOffloadHook::new(OffloadConfig {
                strategy,
                ..Default::default()
            });
            let mut view = test_view(
                ToolOutcome::ExecSuccess,
                format!(
                    "{header}--- a\n+++ b\n@@ -1 +1 @@\n-old\n+{}",
                    "新".repeat(900)
                ),
            );
            view.tool_call.name = "edit_file".into();
            assert!(
                hook.transform(&ctx, &view)
                    .await
                    .unwrap()
                    .modified
                    .is_none()
            );
            let tiny = OutputOffloadHook::new(OffloadConfig {
                strategy,
                max_bytes: 256,
                ..Default::default()
            });
            let result = tiny.transform(&ctx, &view).await.unwrap().modified.unwrap();
            assert!(result.content.starts_with(&header) && result.content.contains("truncated"));
        }
    }

    #[tokio::test]
    async fn output_budget_includes_the_marker_and_covers_failed_commands() {
        let dir = TempDir::new();
        let hook = OutputOffloadHook::new(OffloadConfig::default());
        for outcome in [ToolOutcome::ExecSuccess, ToolOutcome::Error] {
            let id = ToolInvocationId::new();
            let ctx = test_context(dir.path().to_owned(), Some(id));
            let text = format!("{}MIDDLE{}", "a".repeat(5000), "b".repeat(5000));
            let view = test_view(outcome.clone(), text.clone());
            let output = hook.transform(&ctx, &view).await.unwrap().modified.unwrap();
            assert_eq!(output.outcome, outcome);
            let prefix = if outcome.is_success() {
                0
            } else {
                knuth_agent::TOOL_ERROR_PREFIX.len()
            };
            assert!(output.content.len() + prefix <= 4000);
            assert!(output.content.contains(&id.to_string()));
            assert_eq!(
                std::fs::read_to_string(dir.path().join("offload").join(format!("{id}.txt")))
                    .unwrap(),
                text
            );
        }
    }

    #[tokio::test]
    async fn short_output_not_truncated() {
        let hook = OutputOffloadHook::new(OffloadConfig {
            max_bytes: 100,
            ..Default::default()
        });
        let temp_dir = TempDir::new();
        let ctx = test_context(temp_dir.path().to_path_buf(), None);
        let view = test_view(ToolOutcome::ExecSuccess, "short output".into());

        let res = hook.transform(&ctx, &view).await.unwrap();
        assert!(res.modified.is_none());
    }

    #[tokio::test]
    async fn strategies_bound_utf8_lines_and_tiny_budgets() {
        use TruncationStrategy::*;
        let dir = TempDir::new();
        let ctx = test_context(dir.path().into(), None);
        let long = format!(
            "first\nsecond\nthird\n{}\nlast-but-one\nlast",
            "中文".repeat(2000)
        );
        for strategy in [HeadTail, Head, Tail] {
            for max_bytes in [0, 1, 10, 50, 100, 4000] {
                let config = OffloadConfig {
                    max_bytes,
                    strategy,
                    head_lines: 2,
                    tail_lines: 2,
                    ..Default::default()
                };
                let hook = OutputOffloadHook::new(config.clone());
                let view = test_view(ToolOutcome::Error, long.clone());
                let result = hook.transform(&ctx, &view).await.unwrap().modified.unwrap();
                assert_eq!(result.outcome, ToolOutcome::Error);
                assert!(result.content.len() <= max_bytes);
                if max_bytes >= 100 {
                    assert_eq!(result.content.contains("first\nsecond"), strategy != Tail);
                    assert_eq!(
                        result.content.contains("last-but-one\nlast"),
                        strategy != Head
                    );
                    assert!(!result.content.contains("third"));
                    assert!(result.content.contains("unavailable"));
                }
                for body in [
                    "中文".repeat(8000),
                    "很长的一行".repeat(300).repeat(200) + &"\n".repeat(300),
                ] {
                    let text = excerpt("bash", &body, &config, None);
                    assert!(text.len() <= max_bytes);
                    if max_bytes >= 100 && !body.contains('\n') {
                        assert_eq!(text.starts_with('中'), strategy != Tail);
                        assert_eq!(text.ends_with('文'), strategy != Head);
                    }
                }
            }
        }
    }

    #[tokio::test]
    async fn disk_failure_does_not_change_outcome_or_claim_an_archive() {
        let dir = TempDir::new();
        std::fs::write(dir.path().join("offload"), "blocked").unwrap();
        let ctx = test_context(dir.path().into(), Some(ToolInvocationId::new()));
        let hook = OutputOffloadHook::new(OffloadConfig::default());
        let view = test_view(ToolOutcome::ExecSuccess, "a".repeat(8000));
        let r = hook.transform(&ctx, &view).await.unwrap().modified.unwrap();
        assert!(r.outcome.is_success() && r.content.contains("unavailable"));
        assert!(!r.content.contains("output_id"));
    }

    #[tokio::test]
    async fn saved_page_always_stays_json() {
        let dir = TempDir::new();
        let id = ToolInvocationId::new();
        let ctx = test_context(dir.path().into(), Some(id));
        let content = serde_json::json!({"next_offset":2,"incomplete":null,"skipped":0,"results":[{"path":"长".repeat(400)}]}).to_string();
        let mut view = test_view(ToolOutcome::ExecSuccess, content.clone());
        view.tool_call.name = "grep".into();
        let hook = OutputOffloadHook::new(OffloadConfig {
            max_bytes: 256,
            ..Default::default()
        });
        let r = hook.transform(&ctx, &view).await.unwrap().modified.unwrap();
        let row: serde_json::Value = serde_json::from_str(&r.content).unwrap();
        assert_eq!(row["read_output"]["output_id"], id.to_string());
        assert_eq!(row["next_offset"], 2);
        assert_eq!(
            std::fs::read_to_string(dir.path().join("offload").join(format!("{id}.txt"))).unwrap(),
            content
        );
    }

    #[tokio::test]
    async fn save_original_and_idempotency_via_disk() {
        let config = OffloadConfig {
            max_bytes: 100,
            strategy: TruncationStrategy::HeadTail,
            head_lines: 1,
            tail_lines: 1,
            ..Default::default()
        };
        let hook = OutputOffloadHook::new(config);
        let temp_dir = TempDir::new();
        let invocation_id = ToolInvocationId::new();
        let ctx = test_context(temp_dir.path().to_path_buf(), Some(invocation_id));

        let content = "line 1\nline 2\nline 3\nline 4\nline 5\n".repeat(20);
        let view = test_view(ToolOutcome::ExecSuccess, content.clone());

        // First call: should truncate and save
        let res1 = hook.transform(&ctx, &view).await.unwrap();
        assert!(res1.modified.is_some());

        let offload_file = temp_dir
            .path()
            .join(output_store::OFFLOAD_SUBDIR)
            .join(format!("{invocation_id}.txt"));
        assert!(offload_file.exists());
        let saved_content = tokio::fs::read_to_string(&offload_file).await.unwrap();
        assert_eq!(saved_content, content);

        // Retried processing must not leak the full body or replace a prior archive.
        let res2 = hook.transform(&ctx, &view).await.unwrap();
        assert_eq!(
            res1.modified.unwrap().content,
            res2.modified.unwrap().content
        );
        let changed = test_view(ToolOutcome::ExecSuccess, "different".repeat(100));
        let out = hook
            .transform(&ctx, &changed)
            .await
            .unwrap()
            .modified
            .unwrap();
        assert!(out.content.contains("unavailable"));
        assert_eq!(
            tokio::fs::read_to_string(offload_file).await.unwrap(),
            content
        );
    }

    #[tokio::test]
    async fn spooled_commands_keep_both_streams_and_retrieve_the_middle_on_success_and_error() {
        use knuth_agent::{AgentTool, BashTool, PythonTool};
        let dir = TempDir::new();
        let hook = OutputOffloadHook::new(OffloadConfig::default());
        for (tool, key) in [
            (&BashTool {} as &dyn AgentTool, "command"),
            (&PythonTool {}, "code"),
        ] {
            for code in [0, 17] {
                let id = ToolInvocationId::new();
                let ctx = test_context(dir.path().into(), Some(id));
                let mut view = test_view(ToolOutcome::Error, String::new());
                view.tool_call.name = tool.schema().name.clone();
                let script = if key == "code" {
                    format!(
                        "import sys\nfor f, s in [(sys.stdout,'out'),(sys.stderr,'err')]: print(s+'-head'+'a'*70000+'MIDDLE'+'b'*70000+s+'-tail',file=f,end='')\nsys.exit({code})"
                    )
                } else {
                    format!(
                        r#"body() {{ printf "%s-head" "$1"; head -c 70000 /dev/zero | tr '\0' a; printf MIDDLE; head -c 70000 /dev/zero | tr '\0' b; printf "%s-tail" "$1"; }}; body out; body err >&2; exit {code}"#
                    )
                };
                view.result = tool
                    .execute(
                        Map::from_iter([(key.to_owned(), script.into())]),
                        CancellationToken::new(),
                    )
                    .await
                    .unwrap();
                assert!(view.result.is_preview());
                let result = hook.transform(&ctx, &view).await.unwrap().modified.unwrap();
                assert_eq!(result.outcome.is_success(), code == 0);
                assert!(!result.is_preview() && result.content.len() <= 4000);
                for needle in [
                    "out-head",
                    "out-tail",
                    "err-head",
                    "err-tail",
                    &format!("exit status: {code}"),
                    &id.to_string(),
                ] {
                    assert!(result.content.contains(needle), "{needle}");
                }
                assert!(!result.content.contains("MIDDLE"));
                let full =
                    std::fs::read_to_string(dir.path().join("offload").join(format!("{id}.txt")))
                        .unwrap();
                assert_eq!(full.matches("MIDDLE").count(), 2);
                assert!(!full.contains("truncated"));
                assert_eq!(
                    hook.transform(&ctx, &view)
                        .await
                        .unwrap()
                        .modified
                        .unwrap()
                        .content,
                    result.content
                );
            }
        }
    }

    #[test]
    fn config_deserialization() {
        let yaml = r#"
algorithm: truncation
max_bytes: 12345
strategy: tail
head_lines: 10
tail_lines: 20
"#;
        let config: OffloadConfig = serde_yaml::from_str(yaml).unwrap();
        assert_eq!(config.algorithm, OffloadAlgorithm::Truncation);
        assert_eq!(config.max_bytes, 12345);
        assert_eq!(config.strategy, TruncationStrategy::Tail);
        assert_eq!(config.head_lines, 10);
        assert_eq!(config.tail_lines, 20);
    }
}
