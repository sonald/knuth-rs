use async_trait::async_trait;
use knuth_agent::{
    ToolResult,
    hooks::{AfterToolUseHook, AfterToolUseResult, HookContext, HookError, ToolResultView},
};
use knuth_core::{ToolOutcome, ids::HookId};
use serde::Deserialize;
use tracing::{debug, warn};

const OFFLOAD_SUBDIR: &str = "offload";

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

        // 1) 只截断成功输出
        if current.result.outcome != ToolOutcome::ExecSuccess {
            return Ok(AfterToolUseResult::pass_through());
        }

        // 2) 未超阈值，跳过
        if content.len() <= self.config.max_bytes {
            return Ok(AfterToolUseResult::pass_through());
        }

        // 3) 幂等：磁盘上已有 offload 文件 → 跳过
        if let Some(invocation_id) = ctx.invocation_id {
            let offload_path = ctx
                .session_dir
                .join(OFFLOAD_SUBDIR)
                .join(format!("{invocation_id}.txt"));
            if offload_path.exists() {
                debug!(
                    invocation_id = %invocation_id,
                    "offload file already exists, skipping"
                );
                return Ok(AfterToolUseResult::pass_through());
            }
        }

        // 4) 持久化原始输出
        let saved_path = self.save_original(ctx, content).await;

        // 5) 执行截断
        // Keep the file identity and version outside the truncatable body,
        // even under Tail. The digest covers bytes the model may never see.
        let header_end = match current.tool_call.name.as_str() {
            "read_file" => content.match_indices('\n').nth(2),
            name if knuth_agent::is_file_mutation(name) => content.match_indices('\n').nth(1),
            _ => None,
        };
        let truncated = if let Some((end, _)) = header_end
            && content
                .lines()
                .nth(1)
                .is_some_and(|s| s.starts_with("Version: sha256:"))
        {
            let (header, body) = content.split_at(end + 1);
            let mut config = self.config.clone();
            config.max_bytes = config.max_bytes.saturating_sub(header.len());
            format!("{header}{}", truncate(body, &config, saved_path.as_deref()))
        } else {
            truncate(content, &self.config, saved_path.as_deref())
        };

        debug!(
            tool = current.tool_call.name,
            original_len = content.len(),
            truncated_len = truncated.len(),
            "truncated tool output"
        );

        Ok(AfterToolUseResult {
            modified: Some(ToolResult {
                outcome: current.result.outcome.clone(),
                content: truncated,
            }),
            additional_content: None,
        })
    }
}

impl OutputOffloadHook {
    /// 保存原始输出到 `<session_dir>/offload/<invocation_id>.txt`。
    /// 失败不阻塞截断，仅 warn。
    async fn save_original(&self, ctx: &HookContext, content: &str) -> Option<String> {
        let invocation_id = ctx.invocation_id?;
        let dir = ctx.session_dir.join(OFFLOAD_SUBDIR);

        if let Err(e) = tokio::fs::create_dir_all(&dir).await {
            warn!("failed to create offload dir {}: {e}", dir.display());
            return None;
        }

        let path = dir.join(format!("{invocation_id}.txt"));
        match tokio::fs::write(&path, content).await {
            Ok(()) => {
                debug!("saved original output to {}", path.display());
                Some(path.display().to_string())
            }
            Err(e) => {
                warn!("failed to save original output to {}: {e}", path.display());
                None
            }
        }
    }
}

// ── 核心截断函数（纯函数，易于单测）─────────────────────
fn truncate(content: &str, config: &OffloadConfig, saved_path: Option<&str>) -> String {
    let lines: Vec<&str> = content.lines().collect();
    let total_lines = lines.len();
    let original_chars = content.len();

    let min_keepable = match config.strategy {
        TruncationStrategy::HeadTail => config.head_lines + config.tail_lines,
        TruncationStrategy::Head => config.head_lines,
        TruncationStrategy::Tail => config.tail_lines,
    };

    // 行数不够分（超长单行等），fallback 到字符级截断
    if total_lines <= min_keepable {
        return char_level_truncate(content, config.max_bytes, saved_path);
    }

    let (head_part, tail_part, omitted_lines) = match config.strategy {
        TruncationStrategy::HeadTail => {
            let head = lines[..config.head_lines].join("\n");
            let tail = lines[total_lines - config.tail_lines..].join("\n");
            let omitted = total_lines - config.head_lines - config.tail_lines;
            (Some(head), Some(tail), omitted)
        }
        TruncationStrategy::Head => {
            let head = lines[..config.head_lines].join("\n");
            (Some(head), None, total_lines - config.head_lines)
        }
        TruncationStrategy::Tail => {
            let tail = lines[total_lines - config.tail_lines..].join("\n");
            (None, Some(tail), total_lines - config.tail_lines)
        }
    };

    let saved_note = saved_path
        .map(|p| format!(" Full output saved to: {p}"))
        .unwrap_or_default();
    let marker = format!(
        "\n... [truncated: {omitted_lines} lines omitted, \
         original: {total_lines} lines / {original_chars} chars.{saved_note}] ...\n"
    );

    match (head_part, tail_part) {
        (Some(h), Some(t)) => format!("{h}{marker}{t}"),
        (Some(h), None) => format!("{h}{marker}"),
        (None, Some(t)) => format!("{marker}{t}"),
        (None, None) => unreachable!(),
    }
}

/// 字符级 fallback：行数不多但单行超长
fn char_level_truncate(content: &str, max_bytes: usize, saved_path: Option<&str>) -> String {
    let half = max_bytes / 2;
    let head_end = content.floor_char_boundary(half);
    let tail_start = content.ceil_char_boundary(content.len().saturating_sub(half));

    // 头尾重叠或截掉太少时，直接保留前 max_bytes 个字节
    if head_end >= tail_start {
        let end = content.floor_char_boundary(max_bytes);
        let omitted = content.len() - end;
        let saved_note = saved_path
            .map(|p| format!(" Full output saved to: {p}"))
            .unwrap_or_default();
        return format!(
            "{}\n... [truncated: {omitted} bytes omitted from end.{saved_note}] ...",
            &content[..end]
        );
    }

    let head = &content[..head_end];
    let tail = &content[tail_start..];
    let omitted = content.len() - head.len() - tail.len();

    let saved_note = saved_path
        .map(|p| format!(" Full output saved to: {p}"))
        .unwrap_or_default();
    format!("{head}\n... [truncated: {omitted} bytes removed from middle.{saved_note}] ...\n{tail}")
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
            result: ToolResult { outcome, content },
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
    async fn error_output_not_truncated() {
        let hook = OutputOffloadHook::new(OffloadConfig {
            max_bytes: 10,
            ..Default::default()
        });
        let temp_dir = TempDir::new();
        let ctx = test_context(temp_dir.path().to_path_buf(), None);
        let long_error = "a".repeat(100);
        let view = test_view(ToolOutcome::Error, long_error);

        let res = hook.transform(&ctx, &view).await.unwrap();
        assert!(res.modified.is_none());
    }

    #[tokio::test]
    async fn head_tail_truncation() {
        let config = OffloadConfig {
            max_bytes: 50,
            strategy: TruncationStrategy::HeadTail,
            head_lines: 2,
            tail_lines: 2,
            ..Default::default()
        };
        let hook = OutputOffloadHook::new(config);
        let temp_dir = TempDir::new();
        let ctx = test_context(temp_dir.path().to_path_buf(), None);

        let lines: Vec<String> = (1..=10).map(|i| format!("line {i}")).collect();
        let content = lines.join("\n");
        let view = test_view(ToolOutcome::ExecSuccess, content);

        let res = hook.transform(&ctx, &view).await.unwrap();
        assert!(res.modified.is_some());
        let modified = res.modified.unwrap().content;

        assert!(modified.starts_with("line 1\nline 2"));
        assert!(modified.ends_with("line 9\nline 10"));
        assert!(modified.contains("[truncated: 6 lines omitted"));
    }

    #[tokio::test]
    async fn head_only_strategy() {
        let config = OffloadConfig {
            max_bytes: 50,
            strategy: TruncationStrategy::Head,
            head_lines: 3,
            tail_lines: 0,
            ..Default::default()
        };
        let hook = OutputOffloadHook::new(config);
        let temp_dir = TempDir::new();
        let ctx = test_context(temp_dir.path().to_path_buf(), None);

        let lines: Vec<String> = (1..=10).map(|i| format!("line {i}")).collect();
        let content = lines.join("\n");
        let view = test_view(ToolOutcome::ExecSuccess, content);

        let res = hook.transform(&ctx, &view).await.unwrap();
        let modified = res.modified.unwrap().content;

        assert!(modified.starts_with("line 1\nline 2\nline 3"));
        assert!(!modified.contains("line 10"));
        assert!(modified.contains("[truncated: 7 lines omitted"));
    }

    #[tokio::test]
    async fn tail_only_strategy() {
        let config = OffloadConfig {
            max_bytes: 50,
            strategy: TruncationStrategy::Tail,
            head_lines: 0,
            tail_lines: 3,
            ..Default::default()
        };
        let hook = OutputOffloadHook::new(config);
        let temp_dir = TempDir::new();
        let ctx = test_context(temp_dir.path().to_path_buf(), None);

        let lines: Vec<String> = (1..=10).map(|i| format!("line {i}")).collect();
        let content = lines.join("\n");
        let view = test_view(ToolOutcome::ExecSuccess, content);

        let res = hook.transform(&ctx, &view).await.unwrap();
        let modified = res.modified.unwrap().content;

        assert!(!modified.contains("line 1\n"));
        assert!(modified.ends_with("line 8\nline 9\nline 10"));
        assert!(modified.contains("[truncated: 7 lines omitted"));
    }

    #[tokio::test]
    async fn char_level_fallback() {
        let config = OffloadConfig {
            max_bytes: 20,
            strategy: TruncationStrategy::HeadTail,
            head_lines: 2,
            tail_lines: 2,
            ..Default::default()
        };
        let hook = OutputOffloadHook::new(config);
        let temp_dir = TempDir::new();
        let ctx = test_context(temp_dir.path().to_path_buf(), None);

        // Only 1 line, but 100 chars
        let content = "abcdefghijklmnopqrstuvwxyz".repeat(4);
        let view = test_view(ToolOutcome::ExecSuccess, content);

        let res = hook.transform(&ctx, &view).await.unwrap();
        let modified = res.modified.unwrap().content;

        assert!(modified.contains("bytes removed from middle"));
    }

    #[tokio::test]
    async fn char_level_overlap_protection() {
        // content only slightly over max_bytes — head and tail would overlap
        // max_bytes=98, half=49, head_end=49, tail_start=ceil(100-49)=51
        // 49 < 51 so no overlap yet. Need half > content.len() - half.
        // max_bytes=102 > content.len()=100, so half=51, head_end=51, tail_start=ceil(100-51)=49
        // 51 >= 49 → overlap!
        let _ = OffloadConfig {
            max_bytes: 102,
            strategy: TruncationStrategy::HeadTail,
            head_lines: 5,
            tail_lines: 5,
            ..Default::default()
        };

        // Only use truncate() directly to test the edge case
        // (transform would skip since content.len() <= max_bytes)
        let content = "x".repeat(100);
        let result = char_level_truncate(&content, 102, None);

        // Should hit the overlap guard and truncate from the end
        assert!(result.contains("bytes omitted from end"));
        // Should not be excessively long
        assert!(result.len() <= content.len() + 80);
    }

    #[tokio::test]
    async fn save_original_and_idempotency_via_disk() {
        let config = OffloadConfig {
            max_bytes: 20,
            strategy: TruncationStrategy::HeadTail,
            head_lines: 1,
            tail_lines: 1,
            ..Default::default()
        };
        let hook = OutputOffloadHook::new(config);
        let temp_dir = TempDir::new();
        let invocation_id = ToolInvocationId::new();
        let ctx = test_context(temp_dir.path().to_path_buf(), Some(invocation_id));

        let content = "line 1\nline 2\nline 3\nline 4\nline 5\n";
        let view = test_view(ToolOutcome::ExecSuccess, content.into());

        // First call: should truncate and save
        let res1 = hook.transform(&ctx, &view).await.unwrap();
        assert!(res1.modified.is_some());

        let offload_file = temp_dir
            .path()
            .join(OFFLOAD_SUBDIR)
            .join(format!("{invocation_id}.txt"));
        assert!(offload_file.exists());
        let saved_content = tokio::fs::read_to_string(&offload_file).await.unwrap();
        assert_eq!(saved_content, content);

        // Second call with same invocation_id: should skip (idempotent)
        let res2 = hook.transform(&ctx, &view).await.unwrap();
        assert!(res2.modified.is_none());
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
