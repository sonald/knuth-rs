use super::{Server, internal, invalid, not_found, s};
use agent_client_protocol::Result;
use knuth_core::{SqliteEventStore, ids::SessionId};
use std::{
    cmp::Reverse,
    io::ErrorKind,
    path::{Path, PathBuf},
};
use uuid::Uuid;

pub fn id(value: &s::SessionId) -> Result<SessionId> {
    // Only canonical IDs can become local directory names.
    Uuid::parse_str(&value.0)
        .ok()
        .filter(|id| id.to_string() == value.0.as_ref())
        .map(SessionId::from)
        .ok_or_else(|| not_found(value))
}

fn workspace(path: &s::AbsolutePath) -> Result<PathBuf> {
    if !path.0.is_absolute() {
        return Err(invalid("cwd must be an absolute path"));
    }
    // A list filter may refer to a directory that no longer exists.
    Ok(path.0.canonicalize().unwrap_or_else(|_| path.0.clone()))
}

pub fn roots(cwd: &s::AbsolutePath, extra: &[s::AbsolutePath]) -> Result<(PathBuf, Vec<PathBuf>)> {
    let directory = |path: &s::AbsolutePath| {
        if !path.0.is_absolute() {
            return Err(invalid("Workspace directories must be absolute"));
        }
        path.0
            .canonicalize()
            .ok()
            .filter(|p| p.is_dir())
            .ok_or_else(|| invalid("Workspace directory not found"))
    };
    let cwd = directory(cwd)?;
    let mut additional = Vec::new();
    for path in extra {
        let path = directory(path)?;
        if path != cwd && !additional.contains(&path) {
            additional.push(path);
        }
    }
    Ok((cwd, additional))
}

pub async fn check_workspace(
    server: &Server,
    sid: &s::SessionId,
    cwd: &Path,
) -> Result<Option<String>> {
    let uuid = id(sid)?;
    let summary = SqliteEventStore::discover(uuid, &server.root.join(uuid.to_string()))
        .await
        .map_err(|_| internal("Cannot read saved session"))?
        .ok_or_else(|| not_found(sid))?;
    if summary.workspace != cwd {
        return Err(invalid("Session belongs to another workspace"));
    }
    Ok(summary.title)
}

pub async fn rename(
    root: &Path,
    sid: &s::SessionId,
    text: &str,
) -> Result<s::SetSessionTitleResponse> {
    let uuid = id(sid)?;
    let title = title(text).ok_or_else(|| invalid("A session title must contain visible text"))?;
    let found = SqliteEventStore::set_title(uuid, &root.join(uuid.to_string()), title.clone())
        .await
        .map_err(|_| internal("Cannot save the session title"))?;
    if !found {
        return Err(not_found(sid));
    }
    Ok(s::SetSessionTitleResponse::new(title))
}

pub async fn delete(root: &Path, sid: &s::SessionId) -> Result<s::DeleteSessionResponse> {
    // Deleting an unknown/already deleted ID is idempotent. Only canonical
    // Knuth IDs are ever joined to the session root.
    if let Ok(uuid) = id(sid) {
        SqliteEventStore::soft_delete(uuid, &root.join(uuid.to_string()))
            .await
            .map_err(|_| {
                internal("Cannot delete session. Check whether another process owns it.")
            })?;
    }
    Ok(s::DeleteSessionResponse::new())
}

pub fn title(text: &str) -> Option<String> {
    let label = text
        .split_whitespace()
        .flat_map(|word| word.chars().chain([' ']))
        .filter(|c| !c.is_control())
        .take(80)
        .collect::<String>();
    let label = label.trim_end();
    (!label.is_empty()).then(|| label.to_owned())
}

// Use the same plain text as the SQLite first-input preview, including
// presentation of links and embedded resources.
pub fn input_title(content: &ai::UserContent) -> Option<String> {
    match content {
        ai::UserContent::Text(t) => title(t),
        ai::UserContent::Blocks(blocks) => title(
            &blocks
                .iter()
                .filter_map(|block| match block {
                    ai::UserContentBlock::Text(t) => Some(t.text.as_str()),
                    _ => None,
                })
                .collect::<Vec<_>>()
                .join(" "),
        ),
    }
}

pub async fn list(
    server: &Server,
    request: s::ListSessionsRequest,
) -> Result<s::ListSessionsResponse> {
    const PAGE: usize = 50;
    let cwd = request.cwd.as_ref().map(workspace).transpose()?;
    let mut rows = vec![];
    let error = |_| internal("Cannot read Knuth session directory");
    let mut dirs = match tokio::fs::read_dir(&server.root).await {
        Ok(dirs) => Some(dirs),
        Err(e) if e.kind() == ErrorKind::NotFound => None,
        Err(e) => return Err(error(e)),
    };
    if let Some(ref mut dirs) = dirs {
        while let Some(entry) = dirs.next_entry().await.map_err(error)? {
            if !entry.file_type().await.map_err(error)?.is_dir() {
                continue;
            }
            let Some(name) = entry.file_name().to_str().map(s::SessionId::new) else {
                continue;
            };
            let Ok(uuid) = id(&name) else { continue };
            let Ok(Some(summary)) = SqliteEventStore::discover(uuid, &entry.path()).await else {
                continue;
            };
            if !summary.workspace.is_absolute()
                || cwd.as_ref().is_some_and(|p| *p != summary.workspace)
            {
                continue;
            }
            let title = summary.title.or_else(|| {
                summary
                    .first_input
                    .ok()
                    .flatten()
                    .as_deref()
                    .and_then(title)
            });
            let roots = server
                .access(&name)
                .unwrap_or_default()
                .additional_directories;
            let info = s::SessionInfo::new(name, summary.workspace)
                .additional_directories(roots)
                .title(title)
                .updated_at(summary.last_activity.to_rfc3339());
            rows.push((Reverse(summary.last_activity), uuid.as_uuid(), info));
        }
    }
    rows.sort_unstable_by_key(|(time, id, _)| (*time, *id));
    let offset = match request.cursor {
        None => 0,
        Some(cursor) => rows
            .iter()
            .position(|(_, _, info)| info.session_id.0 == cursor.0)
            .map(|pos| pos + 1)
            .ok_or_else(|| invalid("Unknown session list cursor"))?,
    };
    let more = rows.len() > offset + PAGE;
    let sessions: Vec<_> = rows
        .into_iter()
        .skip(offset)
        .take(PAGE)
        .map(|(_, _, s)| s)
        .collect();
    let cursor = more.then(|| s::SessionListCursor::new(sessions[PAGE - 1].session_id.0.clone()));
    Ok(s::ListSessionsResponse::new(sessions).next_cursor(cursor))
}
