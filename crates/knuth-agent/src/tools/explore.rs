//! Stateless read-only queries. One ordered walk and result format for all three tools.
use std::{
    collections::VecDeque,
    fs,
    io::Read,
    path::{Path, PathBuf},
    sync::Arc,
};

use ai::Tool;
use async_trait::async_trait;
use globset::{GlobBuilder, GlobMatcher};
use ignore::WalkBuilder;
use knuth_core::ToolOutcome;
use regex::{Regex, RegexBuilder};
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;

use super::{
    AgentTool, AgentToolRegistry, ToolCapabilities, ToolDescription, ToolError, ToolInput,
    ToolResult, required_string,
};

const MAX_RESULTS: usize = 50;
// Include pagination metadata inside the default output-offload threshold.
const MAX_OUTPUT: usize = 4000;
const MAX_ENTRIES: usize = 20_000;
const MAX_FILE: usize = 1024 * 1024;
const MAX_SCAN: usize = 32 * MAX_FILE;

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    List,
    Glob,
    Grep,
}

struct Explore {
    kind: Kind,
    schema: Tool,
}

pub(super) fn register(registry: &mut AgentToolRegistry) {
    for kind in [Kind::List, Kind::Glob, Kind::Grep] {
        let (name, purpose) = match kind {
            Kind::List => (
                "list_dir",
                "List immediate entries including hidden and ignored names. Returns path and type (dir/file/symlink/other).",
            ),
            Kind::Glob => (
                "glob",
                "Find files recursively. Match pattern against file names, or paths relative to path if it contains / (e.g. src/**/*.rs).",
            ),
            Kind::Grep => (
                "grep",
                "Search UTF-8 text lines recursively or in one file. Literal pattern by default, regex=true for Rust regex. Optional glob filters names or relative paths. Pass result path and 1-based line to read_file as path and offset. Snippets can be shortened.",
            ),
        };
        let mut properties = json!({
            "path":{"type":"string","description":"Directory, defaults to current directory."},
            "offset":{"type":"integer","minimum":1,"default":1},
            "limit":{"type":"integer","minimum":1,"maximum":MAX_RESULTS,"default":MAX_RESULTS}
        });
        let mut required = vec![];
        let mut description = purpose.to_owned();
        if kind != Kind::List {
            properties["pattern"] = json!({"type":"string","minLength":1});
            required.push("pattern");
            description.push_str(" Patterns up to 1024 bytes. Skips hidden, ignored, target and node_modules entries.");
        }
        if kind == Kind::Grep {
            properties["path"]["description"] =
                "Directory or file, defaults to current directory.".into();
            properties["glob"] = json!({"type":"string","minLength":1});
            properties["regex"] = json!({"type":"boolean","default":false});
            properties["ignore_case"] = json!({"type":"boolean","default":false});
            properties["context"] = json!({"type":"integer","minimum":0,"maximum":3,"default":0,
                "description":"Nearby lines on each side of each match, as before and after arrays in file order."});
            properties["files_only"] = json!({"type":"boolean","default":false,
                "description":"Only paths, once per matching file. Requires context=0."});
        }
        description.push_str(" No symlink traversal. JSON results, up to 50 rows or 4000 bytes. Repeat with offset=next_offset for more. If incomplete, narrow path or pattern.");
        let schema = Tool {
            name: name.into(),
            description,
            parameters: json!({
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": false
            }),
        };
        registry.register(Arc::new(Explore { kind, schema }));
    }
}

#[async_trait]
impl AgentTool for Explore {
    fn schema(&self) -> &Tool {
        &self.schema
    }

    fn description(&self) -> ToolDescription {
        ToolDescription {
            id: (&self.schema.name).into(),
            introduction: None,
            capabilities: ToolCapabilities::READ_FILE,
        }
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
        if cancel.is_cancelled() {
            return Ok(cancelled());
        }
        let workspace = workspace.to_owned();
        let kind = self.kind;
        let token = cancel.child_token();
        let _on_drop = token.clone().drop_guard();
        tokio::select! {
            biased;
            _ = cancel.cancelled() => Ok(cancelled()),
            result = tokio::task::spawn_blocking(move || search(&workspace, kind, &input, &token)) => {
                result.map_err(|e| ToolError::Message(e.to_string()))?
            }
        }
    }
}

fn cancelled() -> ToolResult {
    ToolResult {
        outcome: ToolOutcome::Cancelled,
        content: "Search cancelled".into(),
    }
}

struct Page {
    offset: usize,
    limit: usize,
    seen: usize,
    rows: Vec<String>,
    bytes: usize,
    more: bool,
    skipped: usize,
    incomplete: Option<&'static str>,
}

impl Page {
    fn new(input: &ToolInput) -> Result<Self, ToolError> {
        let positive = |key: &str, default| match input.get(key) {
            None => Ok(default),
            Some(v) => v
                .as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .filter(|&n| n > 0)
                .ok_or_else(|| {
                    ToolError::ArgumentError(format!("{key} must be a positive integer"))
                }),
        };
        let limit = positive("limit", MAX_RESULTS)?;
        if limit > MAX_RESULTS {
            return Err(ToolError::ArgumentError(format!(
                "limit cannot exceed {MAX_RESULTS}"
            )));
        }
        Ok(Self {
            offset: positive("offset", 1)?,
            limit,
            seen: 0,
            rows: vec![],
            bytes: 0,
            more: false,
            skipped: 0,
            incomplete: None,
        })
    }

    // Look ahead one match. A page that happens to fit exactly needs no continuation.
    fn push(&mut self, row: Value) -> bool {
        self.seen += 1;
        if self.seen < self.offset {
            return true;
        }
        let row = row.to_string();
        // Leave room for metadata. Never shorten a path the caller will reuse.
        if row.len() + 2 > MAX_OUTPUT - 256 {
            self.skipped += 1;
            self.incomplete = Some("result too large to return");
            return true;
        }
        if self.rows.len() == self.limit || self.bytes + row.len() + 2 > MAX_OUTPUT - 256 {
            self.more = true;
            return false;
        }
        self.bytes += row.len() + 2;
        self.rows.push(row);
        true
    }

    fn finish(self) -> ToolResult {
        let next = self.more.then_some(self.seen);
        let reason = self
            .incomplete
            .or_else(|| (self.skipped > 0).then_some("skipped large, binary or non-UTF-8 entries"));
        let content = format!(
            "{{\"next_offset\":{},\"incomplete\":{},\"skipped\":{},\"results\":[\n{}\n]}}",
            json!(next),
            json!(reason),
            self.skipped,
            self.rows.join(",\n")
        );
        debug_assert!(content.len() <= MAX_OUTPUT);
        ToolResult {
            outcome: ToolOutcome::ExecSuccess,
            content,
        }
    }
}

fn file_pattern(pattern: &str) -> Result<GlobMatcher, ToolError> {
    // Globset matches complete paths. A bare filename pattern applies at every depth.
    let pattern = if pattern.contains('/') {
        pattern.to_owned()
    } else {
        format!("**/{pattern}")
    };
    GlobBuilder::new(&pattern)
        .literal_separator(true)
        .build()
        .map(|g| g.compile_matcher())
        .map_err(|e| ToolError::ArgumentError(e.to_string()))
}

struct Grep {
    re: Regex,
    context: usize,
    files_only: bool,
}

fn grep_options(input: &ToolInput) -> Result<Grep, ToolError> {
    let flag = |key: &str| match input.get(key) {
        None => Ok(false),
        Some(Value::Bool(b)) => Ok(*b),
        _ => Err(ToolError::ArgumentError(format!("{key} must be a boolean"))),
    };
    let context = match input.get("context") {
        None => 0,
        Some(v) => v.as_u64().filter(|n| *n <= 3).ok_or_else(|| {
            ToolError::ArgumentError("context must be an integer from 0 to 3".into())
        })? as usize,
    };
    let files_only = flag("files_only")?;
    if files_only && context != 0 {
        return Err(ToolError::ArgumentError(
            "files_only requires context=0".into(),
        ));
    }
    let pattern = required_string(input, "pattern")?;
    let pattern = if flag("regex")? {
        pattern.to_owned()
    } else {
        regex::escape(pattern)
    };
    let re = RegexBuilder::new(&pattern)
        .case_insensitive(flag("ignore_case")?)
        .size_limit(1024 * 1024)
        .build()
        .map_err(|e| ToolError::ArgumentError(e.to_string()))?;
    Ok(Grep {
        re,
        context,
        files_only,
    })
}

fn traversal(root: &Path, shallow: bool) -> WalkBuilder {
    let mut walk = WalkBuilder::new(root);
    walk.follow_links(false).sort_by_file_name(Ord::cmp);
    if shallow {
        walk.standard_filters(false).max_depth(Some(1));
    } else {
        walk.git_global(false)
            .git_exclude(false)
            .require_git(false)
            .filter_entry(|e| {
                !(e.file_type().is_some_and(|t| t.is_dir())
                    && matches!(
                        e.file_name().to_str(),
                        Some(".git" | "target" | "node_modules")
                    ))
            });
    }

    walk
}

/// Best-effort relative names for client completion. Same traversal budget and
/// ignore rules as glob. Never open candidate files or descend through links.
pub fn workspace_paths(root: &Path) -> impl Iterator<Item = PathBuf> {
    traversal(root, false)
        .build()
        .skip(1)
        .take(MAX_ENTRIES)
        .filter_map(move |item| {
            let entry = item.ok()?;
            let ty = entry.file_type()?;
            if !ty.is_file() && !ty.is_dir() {
                return None;
            }
            Some(entry.path().strip_prefix(root).ok()?.to_owned())
        })
}

fn search(
    workspace: &Path,
    kind: Kind,
    input: &ToolInput,
    cancel: &CancellationToken,
) -> Result<ToolResult, ToolError> {
    for key in ["pattern", "glob"] {
        if input
            .get(key)
            .and_then(Value::as_str)
            .is_some_and(|p| p.len() > 1024)
        {
            return Err(ToolError::ArgumentError(format!(
                "{key} exceeds 1024 bytes"
            )));
        }
    }
    let mut page = Page::new(input)?;
    let path = if input.contains_key("path") {
        required_string(input, "path")?
    } else {
        "."
    };
    // A trailing slash would make symlink_metadata follow the final link on Unix.
    let root: PathBuf = std::path::absolute(workspace.join(path))
        .map_err(|e| ToolError::Message(e.to_string()))?
        .components()
        .collect();
    let ty = fs::symlink_metadata(&root)
        .map_err(|e| ToolError::Message(e.to_string()))?
        .file_type();
    if !(ty.is_dir() || kind == Kind::Grep && ty.is_file()) {
        return Err(ToolError::ArgumentError(
            "expected a directory (grep also accepts a regular file); symlinks are not followed"
                .into(),
        ));
    }
    let files = match kind {
        Kind::Glob => Some(file_pattern(required_string(input, "pattern")?)?),
        Kind::Grep if input.contains_key("glob") => {
            Some(file_pattern(required_string(input, "glob")?)?)
        }
        _ => None,
    };
    let grep = (kind == Kind::Grep)
        .then(|| grep_options(input))
        .transpose()?;
    let mut remaining = MAX_SCAN;
    let walk = traversal(&root, kind == Kind::List);
    for (n, entry) in walk.build().enumerate() {
        if cancel.is_cancelled() {
            break;
        }
        if n > MAX_ENTRIES {
            page.incomplete = Some("entry budget reached; narrow path");
            break;
        }
        let entry = match entry {
            Ok(entry) => entry,
            Err(e) => return Err(ToolError::Message(e.to_string())),
        };
        if entry.error().is_some() {
            page.incomplete = Some("ignore file error; check ignore rules");
        }
        if entry.depth() == 0 && ty.is_dir() {
            continue;
        }
        let Some(t) = entry.file_type() else { continue };
        let Some(path) = entry.path().to_str() else {
            page.skipped += 1;
            continue;
        };
        if kind == Kind::List {
            let label = if t.is_dir() {
                "dir"
            } else if t.is_file() {
                "file"
            } else if t.is_symlink() {
                "symlink"
            } else {
                "other"
            };
            if !page.push(json!({"path":path, "type":label})) {
                break;
            }
            continue;
        }
        if !t.is_file() {
            continue;
        }
        let relative = if ty.is_file() {
            Path::new(entry.file_name())
        } else {
            entry.path().strip_prefix(&root).unwrap()
        };
        if files.as_ref().is_some_and(|g| !g.is_match(relative)) {
            continue;
        }
        if let Some(query) = &grep {
            if !grep_file(path, query, &mut page, &mut remaining, cancel)? {
                break;
            }
        } else if !page.push(json!({"path":path})) {
            break;
        }
    }
    Ok(if cancel.is_cancelled() {
        cancelled()
    } else {
        page.finish()
    })
}

fn grep_file(
    path: &str,
    query: &Grep,
    page: &mut Page,
    remaining: &mut usize,
    cancel: &CancellationToken,
) -> Result<bool, ToolError> {
    let mut data = Vec::new();
    let cap = MAX_FILE.min(*remaining);
    let io_error = |e: std::io::Error| ToolError::Message(format!("{path:?}: {e}"));
    let file = fs::File::open(path).map_err(io_error)?;
    if file.metadata().map_err(io_error)?.len() > MAX_FILE as u64 {
        page.skipped += 1;
        return Ok(true);
    }
    // Bound the read even if the file grows after metadata was checked.
    file.take((cap + 1) as u64)
        .read_to_end(&mut data)
        .map_err(io_error)?;
    if data.len() > *remaining {
        page.incomplete = Some("byte budget reached; narrow path or glob");
        return Ok(false);
    }
    *remaining -= data.len();
    let Some(text) = std::str::from_utf8(&data)
        .ok()
        .filter(|_| data.len() <= MAX_FILE && !data.contains(&0))
    else {
        page.skipped += 1;
        return Ok(true);
    };
    // Keep borrowed lines, not an index of the entire file. Look ahead
    // without consuming adjacent matches or changing the pagination unit.
    let mut before = VecDeque::with_capacity(query.context);
    let mut lines = text.lines().enumerate();
    while let Some((i, line)) = lines.next() {
        if cancel.is_cancelled() {
            return Ok(false);
        }
        if let Some(m) = query.re.find(line) {
            if query.files_only {
                return Ok(page.push(json!({"path":path})));
            }
            let start = line.ceil_char_boundary(m.start().saturating_sub(80));
            let end = line.floor_char_boundary(start + 240);
            let snippet = format!(
                "{}{}{}",
                if start > 0 { "…" } else { "" },
                &line[start..end],
                if end < line.len() { "…" } else { "" }
            );
            let mut hit = json!({"path":path,"line":i+1,"snippet":snippet});
            if query.context > 0 {
                hit["before"] = Value::Array(before.iter().copied().map(context_line).collect());
                hit["after"] = Value::Array(
                    lines
                        .clone()
                        .take(query.context)
                        .map(|(_, s)| context_line(s))
                        .collect(),
                );
            }
            if !page.push(hit) {
                return Ok(false);
            }
        }
        if query.context > 0 {
            if before.len() == query.context {
                before.pop_front();
            }
            before.push_back(line);
        }
    }
    Ok(true)
}

fn context_line(line: &str) -> Value {
    let end = line.floor_char_boundary(120);
    if end == line.len() {
        line.into()
    } else {
        format!("{}…", &line[..end]).into()
    }
}

#[cfg(test)]
mod tests;
