use std::fmt::Write as _;
use std::io::{ErrorKind, Write};
use std::path::Path;
use std::sync::Arc;

use ai::Tool;
use async_trait::async_trait;
use encoding_rs::{Encoding, GB18030, UTF_8, UTF_16BE, UTF_16LE};
use knuth_core::ToolOutcome;
use once_cell::sync::Lazy;
use sha2::{Digest, Sha256};
use tokio::fs;
use tokio::io::AsyncReadExt;
use tokio::sync::Mutex;
use tokio_util::sync::CancellationToken;

use crate::{ToolCapabilities, ToolDescription, ToolError};

use super::policy::WriteCheck;
use super::{AgentTool, ToolInput, ToolResult, required_string, required_string_allow_empty};

mod diff;

// The decoder and file version both require a consistent full-file snapshot.
const MAX_FILE_BYTES: u64 = 32 * 1024 * 1024;

async fn read_snapshot(path: &Path) -> Result<Vec<u8>, ToolError> {
    let mut raw = Vec::new();
    let file = fs::File::open(path)
        .await
        .map_err(|e| ToolError::Message(e.to_string()))?;
    file.take(MAX_FILE_BYTES + 1)
        .read_to_end(&mut raw)
        .await
        .map_err(|e| ToolError::Message(e.to_string()))?;
    if raw.len() as u64 > MAX_FILE_BYTES {
        return Err(ToolError::Message(
            "read_file requires a file of at most 32 MiB".into(),
        ));
    }
    Ok(raw)
}

pub(crate) fn file_version(raw: &[u8]) -> String {
    format!("sha256:{:x}", Sha256::digest(raw))
}

pub struct ReadFileTool {}

#[async_trait]
impl AgentTool for ReadFileTool {
    fn schema(&self) -> &Tool {
        &READ_FILE_SCHEMA
    }

    fn description(&self) -> ToolDescription {
        ToolDescription {
            id: (&READ_FILE_SCHEMA.name).into(),
            introduction: None,
            capabilities: ToolCapabilities::READ_FILE,
        }
    }

    async fn execute(
        &self,
        input: ToolInput,
        cancel_token: CancellationToken,
    ) -> Result<ToolResult, ToolError> {
        self.execute_in(Path::new("."), input, cancel_token, None)
            .await
    }

    async fn execute_in(
        &self,
        workspace: &Path,
        input: ToolInput,
        cancel_token: CancellationToken,
        _progress: Option<&crate::ToolProgress>,
    ) -> Result<ToolResult, ToolError> {
        let path = required_string(&input, "path")?;
        let offset = input.get("offset").map_or(Ok(1), |value| {
            value.as_u64().filter(|value| *value >= 1).ok_or_else(|| {
                ToolError::ArgumentError("offset must be an integer >= 1".to_string())
            })
        })? as usize;
        let limit = input.get("limit").map_or(Ok(200), |value| {
            value.as_u64().filter(|value| *value >= 1).ok_or_else(|| {
                ToolError::ArgumentError("limit must be an integer >= 1".to_string())
            })
        })? as usize;

        let file = workspace.join(path);
        let raw = tokio::select! {
            _ = cancel_token.cancelled() => return Ok(ToolResult::new(ToolOutcome::Cancelled, "File read cancelled".to_string())),
            result = read_snapshot(&file) => result?,
        };
        let version = file_version(&raw);
        let (content, encoding) = decode_text(&raw)?;
        drop(raw);
        let endings = match (
            content.contains("\r\n"),
            content
                .split_inclusive('\n')
                .any(|s| s.ends_with('\n') && !s.ends_with("\r\n")),
        ) {
            (true, true) => "mixed CRLF/LF",
            (true, false) => "CRLF",
            (false, true) => "LF",
            _ => "none",
        };
        let lines = content.split_inclusive('\n');
        let total = lines.clone().count();
        if offset > total && !(total == 0 && offset == 1) {
            return Ok(ToolResult::new(
                ToolOutcome::Error,
                format!("No content found in the specified range (file has {total} total lines)"),
            ));
        }

        let end = offset.saturating_add(limit - 1).min(total);
        let start = offset.min(end);
        let header = format!(
            "File({}) - Lines {start}-{end} of {total} total:\nVersion: {version}\nEncoding: {} ({endings}, final newline: {})\n",
            path.escape_debug(),
            encoding.name,
            content.ends_with('\n')
        );
        let mut output = super::output::OutputCollector::default();
        let mut batch = String::new();
        for (index, line) in lines.skip(offset - 1).take(limit).enumerate() {
            if cancel_token.is_cancelled() {
                return Ok(ToolResult::new(
                    ToolOutcome::Cancelled,
                    "File read cancelled".into(),
                ));
            }
            if index != 0 {
                batch.push('\n');
            }
            write!(batch, "{:4}: ", offset + index).unwrap();
            let text = line.trim_end_matches(['\n', '\r']);
            if batch.len() + text.len() >= 8192 {
                output.push(&batch).await;
                batch.clear();
                output.push(text).await;
            } else {
                batch.push_str(text);
            }
        }
        output.push(&batch).await;
        Ok(ToolResult::collected(
            ToolOutcome::ExecSuccess,
            vec![(header, output)],
            true,
        ))
    }
}

// The default registry supplies one lock for both mutations. Keep the standalone
// tool constructors usable without introducing a process-wide lock.
type ApplyMutation =
    fn(&Path, &ToolInput, &CancellationToken, Option<&WriteCheck>) -> Result<ToolResult, ToolError>;

struct FileMutation {
    tool: &'static dyn AgentTool,
    lock: Arc<Mutex<()>>,
    apply: ApplyMutation,
}

fn cancelled() -> ToolResult {
    ToolResult::new(ToolOutcome::Cancelled, "File modification cancelled".into())
}

#[async_trait]
impl AgentTool for FileMutation {
    fn schema(&self) -> &Tool {
        self.tool.schema()
    }

    fn description(&self) -> ToolDescription {
        self.tool.description()
    }

    async fn execute(
        &self,
        input: ToolInput,
        cancel: CancellationToken,
    ) -> Result<ToolResult, ToolError> {
        self.execute_in(Path::new("."), input, cancel, None).await
    }

    async fn execute_in(
        &self,
        workspace: &Path,
        input: ToolInput,
        cancel: CancellationToken,
        _progress: Option<&crate::ToolProgress>,
    ) -> Result<ToolResult, ToolError> {
        self.mutate(workspace, input, cancel, None).await
    }

    async fn execute_checked_write(
        &self,
        workspace: &Path,
        input: ToolInput,
        cancel: CancellationToken,
        check: WriteCheck,
    ) -> Result<ToolResult, ToolError> {
        self.mutate(workspace, input, cancel, Some(check)).await
    }
}

impl FileMutation {
    async fn mutate(
        &self,
        workspace: &Path,
        input: ToolInput,
        cancel: CancellationToken,
        check: Option<WriteCheck>,
    ) -> Result<ToolResult, ToolError> {
        let workspace = workspace.to_owned();
        let apply = self.apply;
        run_mutation(self.lock.clone(), cancel, move |token| {
            apply(&workspace, &input, token, check.as_ref())
        })
        .await
    }
}

async fn run_mutation(
    lock: Arc<Mutex<()>>,
    cancel: CancellationToken,
    apply: impl FnOnce(&CancellationToken) -> Result<ToolResult, ToolError> + Send + 'static,
) -> Result<ToolResult, ToolError> {
    let guard = tokio::select! {
        biased;
        _ = cancel.cancelled() => return Ok(cancelled()),
        guard = lock.lock_owned() => guard,
    };
    // If the caller goes away before the write, cancel just this operation.
    let cancel = cancel.child_token();
    let _on_drop = cancel.clone().drop_guard();
    // Dropping the waiter cannot stop blocking I/O. The worker owns the
    // guard until the actual read/modify/write finishes.
    tokio::task::spawn_blocking(move || {
        let _guard = guard;
        if cancel.is_cancelled() {
            return Ok(cancelled());
        }
        apply(&cancel)
    })
    .await
    .map_err(|error| ToolError::Message(error.to_string()))?
}

pub struct WriteFileTool {}

#[async_trait]
impl AgentTool for WriteFileTool {
    fn schema(&self) -> &Tool {
        &WRITE_FILE_SCHEMA
    }

    fn description(&self) -> ToolDescription {
        ToolDescription {
            id: (&WRITE_FILE_SCHEMA.name).into(),
            introduction: None,
            // An overwrite reads the original and may return deleted lines.
            capabilities: ToolCapabilities::READ_FILE | ToolCapabilities::WRITE_FILE,
        }
    }

    async fn execute(
        &self,
        input: ToolInput,
        cancel_token: CancellationToken,
    ) -> Result<ToolResult, ToolError> {
        self.execute_in(Path::new("."), input, cancel_token, None)
            .await
    }

    async fn execute_in(
        &self,
        workspace: &Path,
        input: ToolInput,
        cancel_token: CancellationToken,
        _progress: Option<&crate::ToolProgress>,
    ) -> Result<ToolResult, ToolError> {
        Self::with_lock(Arc::default())
            .execute_in(workspace, input, cancel_token, None)
            .await
    }
}

impl WriteFileTool {
    pub(super) fn with_lock(lock: Arc<Mutex<()>>) -> impl AgentTool {
        FileMutation {
            tool: &Self {},
            lock,
            apply: Self::apply,
        }
    }

    fn apply(
        workspace: &Path,
        input: &ToolInput,
        cancel: &CancellationToken,
        check: Option<&WriteCheck>,
    ) -> Result<ToolResult, ToolError> {
        let path = &workspace.join(required_string(input, "path")?);
        let content = required_string_allow_empty(input, "content")?;

        if flag(input, "overwrite")? {
            let (original, encoding) = checked_text(path, input)?;
            let bytes = encode_text(content, encoding)?;
            return save(
                path,
                &bytes,
                Some(&original),
                content,
                "Wrote",
                cancel,
                check,
            );
        }
        if input.contains_key("expected_version") {
            return Err(conflict(
                "expected_version requires explicit overwrite=true",
            ));
        }
        save(
            path,
            content.as_bytes(),
            None,
            content,
            "Created",
            cancel,
            check,
        )
    }
}

fn flag(input: &ToolInput, key: &str) -> Result<bool, ToolError> {
    input.get(key).map_or(Ok(false), |value| {
        value
            .as_bool()
            .ok_or_else(|| ToolError::ArgumentError(format!("{key} must be a boolean")))
    })
}

fn conflict(reason: &str) -> ToolError {
    ToolError::Message(format!(
        "File version conflict: {reason}. Use read_file again and reassess the change before retrying."
    ))
}

// Both mutation paths run under the registry lock. Decode the exact bytes checked.
fn checked_text(path: &Path, input: &ToolInput) -> Result<(String, TextEncoding), ToolError> {
    let version = input
        .get("expected_version")
        .and_then(|v| v.as_str())
        .filter(|v| {
            v.strip_prefix("sha256:").is_some_and(|hex| {
                hex.len() == 64
                    && hex
                        .bytes()
                        .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
            })
        })
        .ok_or_else(|| conflict("missing or invalid expected_version"))?;
    let raw = std::fs::read(path).map_err(|error| match error.kind() {
        ErrorKind::NotFound => conflict("target no longer exists"),
        _ => ToolError::Message(error.to_string()),
    })?;
    if file_version(&raw) != version {
        return Err(conflict("expected_version does not match the current file"));
    }
    decode_text(&raw)
}

fn save(
    path: &Path,
    bytes: &[u8],
    before: Option<&str>,
    after: &str,
    action: &str,
    cancel: &CancellationToken,
    check: Option<&WriteCheck>,
) -> Result<ToolResult, ToolError> {
    let create = before.is_none();
    let version = file_version(bytes);
    if cancel.is_cancelled() {
        return Ok(cancelled());
    }
    // Under the shared mutation lock, after approval, validation and encoding.
    // Even creating a parent directory is a side effect.
    if let Some(check) = check {
        check.verify(path)?;
    }
    if cancel.is_cancelled() {
        return Ok(cancelled());
    }
    if create
        && let Some(parent) = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
    {
        std::fs::create_dir_all(parent).map_err(|error| ToolError::Message(error.to_string()))?;
        if cancel.is_cancelled() {
            return Ok(cancelled());
        }
    }
    // Never recreate a missing overwrite target, even if removed after validation.
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(create)
        .truncate(!create)
        .open(path)
        .map_err(|error| match error.kind() {
            ErrorKind::AlreadyExists if create => {
                conflict("target exists; prefer edit_file or explicitly overwrite")
            }
            ErrorKind::NotFound if !create => conflict("target no longer exists"),
            _ => ToolError::Message(error.to_string()),
        })?;
    file.write_all(bytes).map_err(|error| {
        ToolError::Message(format!(
            "Write failed, file may have changed: {error}. Use read_file before retrying."
        ))
    })?;
    Ok(ToolResult::new(
        ToolOutcome::ExecSuccess,
        diff::receipt(action, &path.to_string_lossy(), &version, before, after),
    ))
}

pub struct EditFileTool {}

#[async_trait]
impl AgentTool for EditFileTool {
    fn schema(&self) -> &Tool {
        &EDIT_FILE_SCHEMA
    }

    fn description(&self) -> ToolDescription {
        ToolDescription {
            id: (&EDIT_FILE_SCHEMA.name).into(),
            introduction: None,
            capabilities: ToolCapabilities::READ_FILE | ToolCapabilities::WRITE_FILE,
        }
    }

    async fn execute(
        &self,
        input: ToolInput,
        cancel_token: CancellationToken,
    ) -> Result<ToolResult, ToolError> {
        self.execute_in(Path::new("."), input, cancel_token, None)
            .await
    }

    async fn execute_in(
        &self,
        workspace: &Path,
        input: ToolInput,
        cancel_token: CancellationToken,
        _progress: Option<&crate::ToolProgress>,
    ) -> Result<ToolResult, ToolError> {
        Self::with_lock(Arc::default())
            .execute_in(workspace, input, cancel_token, None)
            .await
    }
}

impl EditFileTool {
    pub(super) fn with_lock(lock: Arc<Mutex<()>>) -> impl AgentTool {
        FileMutation {
            tool: &Self {},
            lock,
            apply: Self::apply,
        }
    }

    fn apply(
        workspace: &Path,
        input: &ToolInput,
        cancel: &CancellationToken,
        check: Option<&WriteCheck>,
    ) -> Result<ToolResult, ToolError> {
        let path = &workspace.join(required_string(input, "path")?);
        let (text, encoding) = checked_text(path, input)?;
        let edits = input
            .get("edits")
            .and_then(|v| v.as_array())
            .filter(|a| !a.is_empty())
            .ok_or_else(|| ToolError::ArgumentError("edits must be a non-empty array".into()))?;
        let mut ranges = Vec::new();
        for (index, edit) in edits.iter().enumerate() {
            let invalid =
                |reason: &str| ToolError::ArgumentError(format!("edits[{index}]: {reason}"));
            let edit = edit
                .as_object()
                .ok_or_else(|| invalid("expected an object"))?;
            let old = required_string(edit, "old_string")?;
            let new = required_string_allow_empty(edit, "new_string")?;
            if old == new {
                return Err(invalid("new_string must be different from old_string"));
            }
            let all = flag(edit, "replace_all")?;
            let mut start = text
                .find(old)
                .ok_or_else(|| invalid("old_string was not found"))?;
            loop {
                let end = start + old.len();
                ranges.push((start, end, new));
                // Also detect overlapping occurrences such as "aa" in "aaa".
                let next = start + old.chars().next().unwrap().len_utf8();
                let Some(offset) = text[next..].find(old) else {
                    break;
                };
                start = next + offset;
                if start < end {
                    return Err(invalid("overlapping matches"));
                }
                if !all {
                    return Err(invalid(
                        "multiple matches; narrow old_string or set replace_all=true",
                    ));
                }
            }
        }
        ranges.sort_unstable_by_key(|r| r.0);
        let mut edited = String::with_capacity(text.len());
        let mut cursor = 0;
        for (start, end, new) in ranges {
            if start < cursor {
                return Err(ToolError::ArgumentError("overlapping edits".into()));
            }
            edited.push_str(&text[cursor..start]);
            edited.push_str(new);
            cursor = end;
        }
        edited.push_str(&text[cursor..]);
        let encoded = encode_text(&edited, encoding)?;
        save(
            path,
            &encoded,
            Some(&text),
            &edited,
            "Edited",
            cancel,
            check,
        )
    }
}

#[derive(Clone, Copy)]
struct TextEncoding {
    encoding: &'static Encoding,
    bom: &'static [u8],
    name: &'static str,
}

fn decode_text(raw: &[u8]) -> Result<(String, TextEncoding), ToolError> {
    let candidates = if raw.starts_with(&[0xEF, 0xBB, 0xBF]) {
        vec![(UTF_8, &raw[3..], &b"\xEF\xBB\xBF"[..], "utf-8-sig")]
    } else if raw.starts_with(&[0xFF, 0xFE]) {
        vec![(UTF_16LE, &raw[2..], &b"\xFF\xFE"[..], "utf-16")]
    } else if raw.starts_with(&[0xFE, 0xFF]) {
        vec![(UTF_16BE, &raw[2..], &b"\xFE\xFF"[..], "utf-16")]
    } else if raw.iter().take(4096).any(|byte| *byte == 0) {
        let (even_zeroes, odd_zeroes) = raw.iter().enumerate().fold((0, 0), |counts, (i, byte)| {
            if *byte != 0 {
                counts
            } else if i % 2 == 0 {
                (counts.0 + 1, counts.1)
            } else {
                (counts.0, counts.1 + 1)
            }
        });
        if odd_zeroes >= even_zeroes {
            vec![
                (UTF_16LE, raw, &b""[..], "utf-16-le"),
                (UTF_16BE, raw, &b""[..], "utf-16-be"),
            ]
        } else {
            vec![
                (UTF_16BE, raw, &b""[..], "utf-16-be"),
                (UTF_16LE, raw, &b""[..], "utf-16-le"),
            ]
        }
    } else {
        vec![
            (UTF_8, raw, &b""[..], "utf-8"),
            (GB18030, raw, &b""[..], "gb18030"),
        ]
    };

    for (encoding, bytes, bom, name) in candidates {
        let (text, had_errors) = encoding.decode_without_bom_handling(bytes);
        if !had_errors {
            return Ok((
                text.into_owned(),
                TextEncoding {
                    encoding,
                    bom,
                    name,
                },
            ));
        }
    }
    Err(ToolError::Message("file is not a supported text encoding; supported encodings are utf-8-sig, utf-8, utf-16, utf-16-le, utf-16-be, gb18030".to_string()))
}

fn encode_text(text: &str, encoding: TextEncoding) -> Result<Vec<u8>, ToolError> {
    let encoded = if encoding.encoding == UTF_16LE {
        text.encode_utf16()
            .flat_map(u16::to_le_bytes)
            .collect::<Vec<_>>()
    } else if encoding.encoding == UTF_16BE {
        text.encode_utf16()
            .flat_map(u16::to_be_bytes)
            .collect::<Vec<_>>()
    } else {
        let (encoded, _, had_errors) = encoding.encoding.encode(text);
        if had_errors {
            return Err(ToolError::Message(format!(
                "edited content cannot be encoded as {}",
                encoding.name
            )));
        }
        encoded.into_owned()
    };
    let mut result = Vec::with_capacity(encoding.bom.len() + encoded.len());
    result.extend_from_slice(encoding.bom);
    result.extend_from_slice(&encoded);
    Ok(result)
}

static READ_FILE_SCHEMA: Lazy<Tool> = Lazy::new(|| Tool {
    name: "read_file".to_string(),
    description: include_str!("descriptions/read_file.md").trim().to_string(),
    parameters: serde_json::json!({
        "type": "object",
        "properties": {
            "path": { "type": "string" },
            "offset": { "type": "integer", "default": 1 },
            "limit": { "type": "integer", "default": 200 }
        },
        "required": ["path"],
        "additionalProperties": false
    }),
});

static WRITE_FILE_SCHEMA: Lazy<Tool> = Lazy::new(|| Tool {
    name: "write_file".to_string(),
    description: include_str!("descriptions/write_file.md")
        .trim()
        .to_string(),
    parameters: serde_json::json!({
        "type": "object",
        "properties": {
            "path": { "type": "string" },
            "content": { "type": "string" },
            "overwrite": { "type": "boolean", "default": false },
            "expected_version": { "type": "string", "description": "Required for overwrite=true only" }
        },
        "required": ["path", "content"],
        "additionalProperties": false
    }),
});

static EDIT_FILE_SCHEMA: Lazy<Tool> = Lazy::new(|| Tool {
    name: "edit_file".to_string(),
    description: include_str!("descriptions/edit_file.md").trim().to_string(),
    parameters: serde_json::json!({
        "type": "object",
        "properties": {
            "path": { "type": "string" },
            "expected_version": { "type": "string" },
            "edits": { "type": "array", "minItems": 1, "items": {
                "type": "object",
                "properties": {
                    "old_string": { "type": "string", "minLength": 1 },
                    "new_string": { "type": "string" },
                    "replace_all": { "type": "boolean", "default": false }
                },
                "required": ["old_string", "new_string"],
                "additionalProperties": false
            }}
        },
        "required": ["path", "expected_version", "edits"],
        "additionalProperties": false
    }),
});

#[cfg(test)]
mod tests {
    mod mutations;
    mod versions;
    use super::*;
    use serde_json::json;
    use uuid::Uuid;

    fn input(value: serde_json::Value) -> ToolInput {
        value.as_object().unwrap().clone()
    }

    fn temp_path(name: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!("knuth-agent-{}-{name}", Uuid::new_v4()))
    }

    #[tokio::test]
    async fn read_file_bounds_the_snapshot_and_spools_numbered_ranges_losslessly() {
        use tokio::io::AsyncSeekExt;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("long");
        let raw = format!(
            "skip\n{}🧪\r\n{}\nlast\n",
            "汉".repeat(35_000),
            "b".repeat(42_000)
        );
        fs::write(&path, raw.as_bytes()).await.unwrap();
        let tool = ReadFileTool {};
        let args = input(json!({"path":path,"offset":2,"limit":2}));
        let result = tool
            .execute(args.clone(), CancellationToken::new())
            .await
            .unwrap();
        assert!(result.outcome.is_success() && result.is_preview());
        assert!(result.content.contains(&file_version(raw.as_bytes())));
        let mut file = fs::File::from_std(tempfile::tempfile().unwrap());
        result.write_full_output(&mut file).await.unwrap();
        file.rewind().await.unwrap();
        let mut full = String::new();
        file.read_to_string(&mut full).await.unwrap();
        assert!(full.ends_with(&format!(
            "\n   2: {}🧪\n   3: {}",
            "汉".repeat(35_000),
            "b".repeat(42_000)
        )));
        assert!(full.contains("Lines 2-3 of 4 total"));
        fs::File::create(&path)
            .await
            .unwrap()
            .set_len(MAX_FILE_BYTES + 1)
            .await
            .unwrap();
        let err = tool
            .execute(args, CancellationToken::new())
            .await
            .unwrap_err();
        assert!(err.to_string().contains("32 MiB"));
    }

    #[tokio::test]
    async fn versioned_reads_hash_whole_original_bytes_including_bom_and_line_endings() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("settings");
        for raw in [
            b"".as_slice(),
            b"\xef\xbb\xbfalpha\r\nbeta\r\n",
            b"alpha\nbeta\n",
            b"\xff\xfea\0\r\0\n\0b\0",
            b"\xfe\xff\0a\0\n\0b",
            b"\xc4\xe3\xba\xc3\nbeta",
        ] {
            fs::write(&path, raw).await.unwrap();
            let result = ReadFileTool {}
                .execute(
                    input(json!({"path":path, "offset":if raw.is_empty(){1}else{2}, "limit":1})),
                    CancellationToken::new(),
                )
                .await
                .unwrap();
            assert!(result.outcome.is_success());
            let expected = if raw.is_empty() {
                "sha256:e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855".to_owned()
            } else {
                assert!(result.content.contains("   2: b"), "{}", result.content);
                file_version(raw)
            };
            assert_eq!(
                result.content.lines().nth(1).unwrap(),
                format!("Version: {expected}")
            );
        }
    }

    #[tokio::test]
    async fn write_then_read_file() {
        let path = temp_path("notes/hello.txt");
        let path_string = path.to_string_lossy();
        WriteFileTool {}
            .execute(
                input(json!({ "path": path_string, "content": "alpha\nbeta\n" })),
                CancellationToken::new(),
            )
            .await
            .unwrap();
        let result = ReadFileTool {}
            .execute(
                input(json!({ "path": path_string, "offset": 2, "limit": 1 })),
                CancellationToken::new(),
            )
            .await
            .unwrap();

        assert!(matches!(result.outcome, ToolOutcome::ExecSuccess));
        let content = result.content;
        assert!(content.contains("   2: beta"), "content={content}");
        fs::remove_dir_all(path.parent().unwrap()).await.unwrap();
    }

    #[tokio::test]
    async fn edit_file_preserves_supported_encodings() {
        for encoding in [
            TextEncoding {
                encoding: UTF_16LE,
                bom: b"\xFF\xFE",
                name: "utf-16",
            },
            TextEncoding {
                encoding: GB18030,
                bom: b"",
                name: "gb18030",
            },
        ] {
            let path = temp_path("encoded.txt");
            fs::write(&path, encode_text("你好\nbeta\n", encoding).unwrap())
                .await
                .unwrap();
            EditFileTool {}
                .execute(
                    input(json!({ "path": path, "expected_version":file_version(&fs::read(&path).await.unwrap()), "edits":[{"old_string": "beta", "new_string": "BETA"}] })),
                    CancellationToken::new(),
                )
                .await
                .unwrap();

            let raw = fs::read(&path).await.unwrap();
            let (text, detected) = decode_text(&raw).unwrap();
            assert_eq!(text, "你好\nBETA\n");
            assert_eq!(detected.name, encoding.name);
            fs::remove_file(path).await.unwrap();
        }
    }

    #[tokio::test]
    async fn write_file_error_reports_mistyped_content_key() {
        let error = WriteFileTool {}
            .execute(
                input(json!({ "path": "/tmp/x.txt", "conTENT": "Hello" })),
                CancellationToken::new(),
            )
            .await
            .unwrap_err();

        let message = error.to_string();
        assert!(
            message.contains("missing required argument \"content\""),
            "message={message}"
        );
        assert!(
            message.contains("\"conTENT\" (string)"),
            "message={message}"
        );
        assert!(message.contains("case-sensitive"), "message={message}");
    }

    #[tokio::test]
    async fn edit_file_error_reports_non_string_value_type() {
        let path = tempfile::NamedTempFile::new().unwrap();
        let error = EditFileTool {}
            .execute(
                input(json!({ "path":path.path(), "expected_version":file_version(b""), "edits":[{"old_string":12345,"new_string":"world"}] })),
                CancellationToken::new(),
            )
            .await
            .unwrap_err();

        let message = error.to_string();
        assert!(
            message
                .contains("argument \"old_string\" must be a string, but received number (12345)"),
            "message={message}"
        );
    }
}
