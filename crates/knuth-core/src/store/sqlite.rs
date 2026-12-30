//! A single ordered event stream per session directory.
use super::{AgentEvent, EventStore, EventStoreError, StoredEvent};
use crate::ids::SessionId;
use ai::{UserContent, UserContentBlock};
use async_trait::async_trait;
use chrono::{DateTime, Utc};
use rusqlite::{Connection, OpenFlags, OptionalExtension, TransactionBehavior, params};
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokio::sync::Mutex;
use uuid::Uuid;

type DbResult<T> = Result<T, Box<dyn std::error::Error + Send + Sync>>;

const SCHEMA: &str = "
CREATE TABLE session (
    singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
    session_id BLOB NOT NULL UNIQUE,
    workspace BLOB NOT NULL,
    created_at TEXT NOT NULL,
    title TEXT,
    deleted INTEGER NOT NULL DEFAULT 0 CHECK (deleted IN (0, 1))
) STRICT;
CREATE TABLE events (
    seq INTEGER PRIMARY KEY CHECK (seq >= 0),
    event_id BLOB NOT NULL UNIQUE,
    timestamp TEXT NOT NULL,
    event_type TEXT NOT NULL,
    payload BLOB NOT NULL,
    parent_hash TEXT,
    hash TEXT NOT NULL
) STRICT;";

#[derive(Debug)]
struct SessionLock(File);

fn private_file() -> std::fs::OpenOptions {
    let mut options = File::options();
    options.read(true).write(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    options
}

impl SessionLock {
    fn acquire(dir: &Path, id: SessionId) -> DbResult<Self> {
        let owner = private_file().create(true).open(dir.join("events.lock"))?;
        owner
            .try_lock()
            .map_err(|e| format!("cannot lock session {id}: {e}"))?;
        Ok(Self(owner))
    }
}

impl Drop for SessionLock {
    fn drop(&mut self) {
        // Closing our descriptor alone can leave the lock held by a concurrent
        // fork until exec. Release it explicitly after the connection closes.
        if let Err(error) = self.0.unlock() {
            tracing::warn!("Failed to unlock session: {error}");
        }
    }
}

#[derive(Debug)]
struct Database {
    conn: Connection,
    session_id: SessionId,
    // SQLite locks transactions. This separate lock covers the whole running
    // session, including recovery and any outstanding blocking operations.
    _owner: SessionLock,
}

/// A session can share this store between producers, but has only one owner.
#[derive(Debug)]
pub struct SqliteEventStore {
    db: Arc<Mutex<Database>>,
}

/// Discovery metadata only. A listed session may still fail replay or admission.
pub struct SessionSummary {
    pub workspace: PathBuf,
    pub last_activity: DateTime<Utc>,
    /// Explicit user label, independent of any generated first-input preview.
    pub title: Option<String>,
    /// Optional raw text. A failed preview does not invalidate the listing metadata.
    /// Sanitize before displaying on a terminal.
    pub first_input: Result<Option<String>, EventStoreError>,
}

// Mutable directory metadata belongs to the session row. It never changes
// the execution log, its hash chain, or what the model sees on recovery.
struct SessionRow {
    workspace: Vec<u8>,
    created_at: String,
    title: Option<String>,
    deleted: bool,
}

fn session_row(conn: &Connection, id: SessionId) -> DbResult<SessionRow> {
    // Existing databases remain read-only during listing and replay.
    let query = if conn.column_exists(None, "session", "title")? {
        "SELECT workspace, created_at, title, deleted FROM session WHERE singleton = 1 AND session_id = ?1"
    } else {
        "SELECT workspace, created_at, NULL, 0 FROM session WHERE singleton = 1 AND session_id = ?1"
    };
    Ok(conn.query_row(query, [id.as_uuid().into_bytes()], |r| {
        Ok(SessionRow {
            workspace: r.get(0)?,
            created_at: r.get(1)?,
            title: r.get(2)?,
            deleted: r.get(3)?,
        })
    })?)
}

enum MetadataEdit {
    Title(String),
    SoftDelete,
}

fn initialized(conn: &Connection) -> rusqlite::Result<bool> {
    conn.query_row(
        "SELECT EXISTS(SELECT 1 FROM events WHERE event_type = 'system_prompt.set')",
        [],
        |row| row.get(0),
    )
}

impl SqliteEventStore {
    /// Change only the user-visible label. SQLite serializes this independent
    /// metadata write with appends, including while the session is running.
    pub async fn set_title(
        id: SessionId,
        dir: &Path,
        title: String,
    ) -> Result<bool, EventStoreError> {
        Self::edit_metadata(id, dir, MetadataEdit::Title(title)).await
    }

    /// Requires exclusive ownership. Returns false for an unknown, already
    /// deleted or uninitialized session. No event or attachment is erased.
    pub async fn soft_delete(id: SessionId, dir: &Path) -> Result<bool, EventStoreError> {
        Self::edit_metadata(id, dir, MetadataEdit::SoftDelete).await
    }

    async fn edit_metadata(
        id: SessionId,
        dir: &Path,
        edit: MetadataEdit,
    ) -> Result<bool, EventStoreError> {
        let dir = dir.to_owned();
        tokio::task::spawn_blocking(move || -> DbResult<_> {
            let path = dir.join("events.sqlite3");
            if !path.try_exists()? {
                return Ok(false);
            }
            // A running actor must finish before a deletion. Acquire in the
            // same order as open(), before the SQLite write transaction.
            let _owner = matches!(edit, MetadataEdit::SoftDelete)
                .then(|| SessionLock::acquire(&dir, id)).transpose()?;
            let mut conn = Connection::open_with_flags(path, OpenFlags::SQLITE_OPEN_READ_WRITE)?;
            conn.pragma_update(None, "synchronous", "FULL")?;
            let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
            let row = session_row(&tx, id)?;
            if row.deleted || !initialized(&tx)? {
                return Ok(false);
            }
            if !tx.column_exists(None, "session", "title")? {
                tx.execute_batch("ALTER TABLE session ADD COLUMN title TEXT;
                    ALTER TABLE session ADD COLUMN deleted INTEGER NOT NULL DEFAULT 0 CHECK (deleted IN (0, 1));")?;
            }
            match edit {
                MetadataEdit::Title(title) => {
                    tx.execute("UPDATE session SET title = ?1 WHERE singleton = 1", [title])?;
                }
                MetadataEdit::SoftDelete => {
                    tx.execute("UPDATE session SET deleted = 1 WHERE singleton = 1", [])?;
                }
            }
            tx.commit()?;
            Ok(true)
        }).await
        .map_err(|e| EventStoreError::MetadataFailed(e.to_string()))?
        .map_err(|e| EventStoreError::MetadataFailed(e.to_string()))
    }

    /// Read a committed snapshot without acquiring the running session's owner lock.
    pub async fn read_summary(
        session_id: SessionId,
        dir: &Path,
        workspace: &Path,
        preview: bool,
    ) -> Result<Option<SessionSummary>, EventStoreError> {
        Self::summary(session_id, dir, Some(workspace), preview).await
    }

    /// A protocol client can list across projects and resume initialized but
    /// still empty sessions. Do not expose a partially-created session.
    pub async fn discover(
        session_id: SessionId,
        dir: &Path,
    ) -> Result<Option<SessionSummary>, EventStoreError> {
        Self::summary(session_id, dir, None, true).await
    }

    async fn summary(
        session_id: SessionId,
        dir: &Path,
        workspace: Option<&Path>,
        preview: bool,
    ) -> Result<Option<SessionSummary>, EventStoreError> {
        let path = dir.join("events.sqlite3");
        let workspace = workspace.map(Path::to_owned);
        tokio::task::spawn_blocking(move || -> DbResult<_> {
            if !path.try_exists()? {
                return Ok(None);
            }
            let mut conn = Connection::open_with_flags(path, OpenFlags::SQLITE_OPEN_READ_ONLY)?;
            let tx = conn.transaction()?;
            let row = session_row(&tx, session_id)?;
            if row.deleted {
                return Ok(None);
            }
            let listing = workspace.is_none();
            let workspace = if let Some(root) = workspace {
                if root.as_os_str().as_encoded_bytes() != row.workspace {
                    return Ok(None);
                }
                root
            } else {
                // Protocol paths must be representable as Unicode.
                if !initialized(&tx)? {
                    return Ok(None);
                }
                PathBuf::from(String::from_utf8(row.workspace)?)
            };
            let timestamp = tx
                .query_row(
                    "SELECT timestamp FROM events
                     WHERE event_type NOT IN ('session.started', 'session.ended', 'system_prompt.set')
                     ORDER BY seq DESC LIMIT 1",
                    [],
                    |row| row.get::<_, String>(0),
                )
                .optional()?;
            let Some(timestamp) = timestamp.or_else(|| listing.then_some(row.created_at)) else {
                return Ok(None);
            };
            Ok(Some(SessionSummary {
                workspace,
                last_activity: timestamp.parse()?,
                title: row.title,
                first_input: if preview {
                    first_input(&tx).map_err(|e| EventStoreError::RangeFailed(e.to_string()))
                } else {
                    Ok(None)
                },
            }))
        })
        .await
        .map_err(|err| EventStoreError::OpenFailed(err.to_string()))?
        .map_err(|err| EventStoreError::OpenFailed(err.to_string()))
    }

    pub async fn open(
        session_id: SessionId,
        dir: &Path,
        workspace: &Path,
        resume: bool,
    ) -> Result<Self, EventStoreError> {
        let dir = dir.to_owned();
        let workspace = workspace.to_owned();
        let db = tokio::task::spawn_blocking(move || {
            Database::open(session_id, &dir, &workspace, resume)
        })
        .await
        .map_err(|err| EventStoreError::OpenFailed(err.to_string()))?
        .map_err(|err| EventStoreError::OpenFailed(err.to_string()))?;
        Ok(Self {
            db: Arc::new(Mutex::new(db)),
        })
    }

    async fn run<T: Send + 'static>(
        &self,
        op: impl FnOnce(&mut Database) -> DbResult<T> + Send + 'static,
    ) -> DbResult<T> {
        // Queue at the async lock, not on Tokio's blocking thread pool.
        let mut db = self.db.clone().lock_owned().await;
        tokio::task::spawn_blocking(move || op(&mut db)).await?
    }
}

fn first_input(conn: &Connection) -> DbResult<Option<String>> {
    // Queued originals always precede the merged turn. Direct insertions
    // have no queue entry. Never use UserMessageCommitted (also hook hints).
    let mut stmt = conn.prepare(
        "SELECT payload FROM events WHERE event_type IN ('message.accepted', 'turn.started') ORDER BY seq LIMIT 1",
    )?;
    let mut rows = stmt.query([])?;
    let Some(row) = rows.next()? else {
        return Ok(None);
    };
    let event =
        serde_json::from_slice(row.get_ref(0)?.as_blob()?).map_err(|_| "invalid accepted input")?;
    let content = match event {
        AgentEvent::MessageAccepted { content, .. }
        | AgentEvent::AgentTurnStarted {
            content,
            submission: Some(_),
            ..
        } => content,
        _ => return Err("accepted input event type mismatch".into()),
    };
    let text = match content {
        UserContent::Text(text) => text,
        UserContent::Blocks(blocks) => blocks
            .into_iter()
            .filter_map(|block| match block {
                UserContentBlock::Text(t) => Some(t.text),
                UserContentBlock::Image(_) => None,
            })
            .collect::<Vec<_>>()
            .join(" "),
    };
    Ok(Some(text))
}

impl Database {
    fn open(session_id: SessionId, dir: &Path, workspace: &Path, resume: bool) -> DbResult<Self> {
        let path = dir.join("events.sqlite3");
        if resume && !path.try_exists()? {
            return Err(format!("missing SQLite event log: {}", path.display()).into());
        }
        let owner = SessionLock::acquire(dir, session_id)?;
        if !resume {
            // Exclusive creation also sets private permissions before SQLite opens it.
            private_file().create_new(true).open(&path)?;
        }
        let mut conn = Connection::open_with_flags(&path, OpenFlags::SQLITE_OPEN_READ_WRITE)?;
        let id = session_id.as_uuid().into_bytes();
        let workspace = workspace.as_os_str().as_encoded_bytes();
        if resume {
            let row = session_row(&conn, session_id)?;
            if row.deleted || row.workspace != workspace {
                return Err("invalid session or different workspace".into());
            }
        }
        let journal: String = conn.query_row("PRAGMA journal_mode=WAL", [], |row| row.get(0))?;
        if journal != "wal" {
            return Err("SQLite WAL unavailable".into());
        }
        conn.pragma_update(None, "synchronous", "FULL")?;
        if !resume {
            let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
            tx.execute_batch(SCHEMA)?;
            tx.execute(
                "INSERT INTO session (singleton, session_id, workspace, created_at) VALUES (1, ?1, ?2, ?3)",
                params![id, workspace, Utc::now().to_rfc3339()],
            )?;
            tx.commit()?;
        }
        Ok(Self {
            conn,
            session_id,
            _owner: owner,
        })
    }

    fn check_session(&self, event: &AgentEvent) -> DbResult<()> {
        if let AgentEvent::SessionStarted { session_id } = event
            && *session_id != self.session_id
        {
            return Err("event belongs to a different session".into());
        }
        Ok(())
    }

    fn append(&mut self, event: AgentEvent) -> DbResult<StoredEvent> {
        self.check_session(&event)?;
        let tx = self
            .conn
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        let tail: Option<(i64, String)> = tx
            .query_row(
                "SELECT seq, hash FROM events ORDER BY seq DESC LIMIT 1",
                [],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()?;
        let (seq, parent) = match tail {
            Some((last, hash)) => (
                last.checked_add(1).ok_or("event sequence overflow")?,
                Some(hash),
            ),
            None => (0, None),
        };
        let stored = StoredEvent::with_parent_hash(event, seq.try_into()?, parent)?;
        tx.execute(
            "INSERT INTO events (seq, event_id, timestamp, event_type, payload, parent_hash, hash)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            params![
                seq,
                stored.id.as_bytes().as_slice(),
                stored.timestamp.to_rfc3339(),
                stored.event.event_type(),
                serde_json::to_vec(&stored.event)?,
                stored.parent_hash,
                stored.hash
            ],
        )?;
        tx.commit()?;
        Ok(stored)
    }

    fn range(&self, from: u64, limit: usize) -> DbResult<Vec<StoredEvent>> {
        let Ok(from) = i64::try_from(from) else {
            return Ok(Vec::new());
        };
        let mut statement = self.conn.prepare_cached(
            "SELECT seq, event_id, timestamp, event_type, payload, parent_hash, hash
             FROM events WHERE seq >= ?1 ORDER BY seq LIMIT ?2",
        )?;
        let mut rows = statement.query(params![from, i64::try_from(limit).unwrap_or(i64::MAX)])?;
        let mut page = Vec::new();
        while let Some(row) = rows.next()? {
            let stream_seq = row.get(0)?;
            let event: AgentEvent = serde_json::from_slice(row.get_ref(4)?.as_blob()?)?;
            self.check_session(&event)?;
            if event.event_type() != row.get_ref(3)?.as_str()? {
                return Err(format!("event type mismatch at seq {stream_seq}").into());
            }
            page.push(StoredEvent {
                event,
                stream_seq,
                id: Uuid::from_slice(row.get_ref(1)?.as_blob()?)?,
                timestamp: row.get_ref(2)?.as_str()?.parse::<DateTime<Utc>>()?,
                parent_hash: row.get(5)?,
                hash: row.get(6)?,
            });
        }
        Ok(page)
    }
}

#[async_trait]
impl EventStore for SqliteEventStore {
    async fn append(&self, event: AgentEvent) -> Result<StoredEvent, EventStoreError> {
        self.run(move |db| db.append(event))
            .await
            .map_err(|err| EventStoreError::AppendFailed(err.to_string()))
    }

    async fn range(
        &self,
        from_seq: u64,
        limit: usize,
    ) -> Result<Vec<StoredEvent>, EventStoreError> {
        self.run(move |db| db.range(from_seq, limit))
            .await
            .map_err(|err| EventStoreError::RangeFailed(err.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn prompt(text: &str) -> AgentEvent {
        AgentEvent::SystemPromptSet {
            prompt: text.into(),
        }
    }

    #[tokio::test]
    async fn discovery_reads_live_work_without_changing_the_store() {
        use crate::{SessionEndReason, UserMessageIntent, ids::MessageId};
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path();
        let id = SessionId::new();
        let summary = |preview| SqliteEventStore::read_summary(id, path, path, preview);
        assert!(summary(true).await.unwrap().is_none());
        assert_eq!(path.read_dir().unwrap().count(), 0);
        let db = SqliteEventStore::open(id, path, path, false).await.unwrap();
        db.append(AgentEvent::SessionStarted { session_id: id })
            .await
            .unwrap();
        assert!(
            SqliteEventStore::discover(id, path)
                .await
                .unwrap()
                .is_none()
        );
        db.append(prompt("private")).await.unwrap();
        let empty = SqliteEventStore::discover(id, path).await.unwrap().unwrap();
        assert_eq!(empty.workspace, path);
        assert!(empty.first_input.unwrap().is_none());
        assert!(summary(true).await.unwrap().is_none());

        let input = |text: &str| AgentEvent::MessageAccepted {
            message_id: MessageId::new(),
            content: UserContent::Text(text.into()),
            intent: UserMessageIntent::Normal,
        };
        let first = db.append(input("first")).await.unwrap();
        let metadata = summary(false).await.unwrap().unwrap();
        assert_eq!(metadata.last_activity, first.timestamp);
        assert!(metadata.first_input.unwrap().is_none());
        assert!(
            SqliteEventStore::read_summary(id, path, Path::new("other"), true)
                .await
                .unwrap()
                .is_none()
        );
        assert!(
            SqliteEventStore::read_summary(SessionId::new(), path, path, true)
                .await
                .is_err()
        );

        let second = db.append(input("second")).await.unwrap();
        assert_eq!(second.stream_seq, first.stream_seq + 1);
        db.append(AgentEvent::SessionEnded {
            reason: SessionEndReason::Success,
        })
        .await
        .unwrap();
        let saved = summary(true).await.unwrap().unwrap();
        assert_eq!(saved.last_activity, second.timestamp);
        assert_eq!(saved.first_input.unwrap().as_deref(), Some("first"));

        // Malformed content should affect only the opt-in preview, never row membership.
        db.run(move |db| {
            db.conn.execute(
                "UPDATE events SET payload = X'FF' WHERE seq = ?1",
                [first.stream_seq],
            )?;
            Ok(())
        })
        .await
        .unwrap();
        assert!(
            summary(false)
                .await
                .unwrap()
                .unwrap()
                .first_input
                .unwrap()
                .is_none()
        );
        assert!(summary(true).await.unwrap().unwrap().first_input.is_err());
    }

    #[tokio::test]
    async fn session_metadata_edits_preserve_legacy_events_and_require_idle_deletion() {
        use crate::{UserMessageIntent, ids::MessageId};
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path();
        let id = SessionId::new();
        let other = SessionId::new();
        let rename = |text: &str| SqliteEventStore::set_title(id, path, text.into());
        let delete = || SqliteEventStore::soft_delete(id, path);
        let discover = || SqliteEventStore::discover(id, path);
        assert!(!rename("missing").await.unwrap());
        assert!(!delete().await.unwrap());
        assert_eq!(path.read_dir().unwrap().count(), 0);

        let store = SqliteEventStore::open(id, path, path, false).await.unwrap();
        assert!(!rename("uninitialized").await.unwrap());
        let first = store.append(prompt("system")).await.unwrap();
        let input = store
            .append(AgentEvent::MessageAccepted {
                message_id: MessageId::new(),
                content: UserContent::Text("original".into()),
                intent: UserMessageIntent::Normal,
            })
            .await
            .unwrap();
        store
            .run(|db| {
                db.conn.execute_batch(
                    "ALTER TABLE session DROP COLUMN title;
                ALTER TABLE session DROP COLUMN deleted;",
                )?;
                Ok(())
            })
            .await
            .unwrap();
        drop(store);
        let store = SqliteEventStore::open(id, path, path, true).await.unwrap();
        assert!(discover().await.unwrap().unwrap().title.is_none());
        assert!(
            !store
                .run(|db| Ok(db.conn.column_exists(None, "session", "title")?))
                .await
                .unwrap()
        );
        assert!(
            SqliteEventStore::set_title(other, path, "wrong".into())
                .await
                .is_err()
        );
        assert!(delete().await.is_err(), "cannot delete a running session");
        assert!(rename("标题").await.unwrap());
        assert!(rename("标题").await.unwrap());
        let saved = discover().await.unwrap().unwrap();
        assert_eq!(saved.title.as_deref(), Some("标题"));
        assert_eq!(saved.first_input.unwrap().as_deref(), Some("original"));
        assert_eq!(saved.last_activity, input.timestamp);
        let next = store.append(prompt("again")).await.unwrap();
        assert_eq!(next.parent_hash.as_ref(), Some(&input.hash));
        drop(store);
        assert!(rename("closed").await.unwrap());
        assert_eq!(
            discover().await.unwrap().unwrap().title.as_deref(),
            Some("closed")
        );
        assert!(SqliteEventStore::soft_delete(other, path).await.is_err());
        assert!(delete().await.unwrap());
        assert!(!delete().await.unwrap());
        assert!(!rename("not revived").await.unwrap());
        assert!(discover().await.unwrap().is_none());
        assert!(
            SqliteEventStore::read_summary(id, path, path, true)
                .await
                .unwrap()
                .is_none()
        );
        assert!(SqliteEventStore::open(id, path, path, true).await.is_err());
        let db = Connection::open_with_flags(
            path.join("events.sqlite3"),
            OpenFlags::SQLITE_OPEN_READ_ONLY,
        )
        .unwrap();
        let hashes: Vec<String> = db
            .prepare("SELECT hash FROM events ORDER BY seq")
            .unwrap()
            .query_map([], |row| row.get(0))
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap();
        assert_eq!(hashes, [first.hash, input.hash, next.hash]);
    }

    #[tokio::test]
    async fn sqlite_session_is_exclusive_and_bound_to_its_workspace() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path();
        let id = SessionId::new();
        let other = SessionId::new();
        std::fs::write(path.join("messages.jsonl"), "legacy").unwrap();
        assert!(SqliteEventStore::open(id, path, path, true).await.is_err());
        assert!(!path.join("events.sqlite3").exists());
        assert!(!path.join("events.lock").exists());
        let store = SqliteEventStore::open(id, path, path, false).await.unwrap();
        assert!(SqliteEventStore::open(id, path, path, true).await.is_err());
        assert!(
            store
                .append(AgentEvent::SessionStarted { session_id: other })
                .await
                .is_err()
        );
        let first = store.append(prompt("test")).await.unwrap();
        assert_eq!(first.stream_seq, 0);
        drop(store);
        assert!(
            SqliteEventStore::open(other, path, path, true)
                .await
                .is_err()
        );
        assert!(
            SqliteEventStore::open(id, path, Path::new("elsewhere"), true)
                .await
                .is_err()
        );
        assert!(SqliteEventStore::open(id, path, path, false).await.is_err());
        let reopened = SqliteEventStore::open(id, path, path, true).await.unwrap();
        assert_eq!(reopened.range(0, 1).await.unwrap()[0].hash, first.hash);
        assert_eq!(
            std::fs::read_to_string(path.join("messages.jsonl")).unwrap(),
            "legacy"
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn sqlite_close_releases_lock_even_if_a_child_inherited_the_descriptor() {
        let dir = tempfile::tempdir().unwrap();
        let id = SessionId::new();
        let store = SqliteEventStore::open(id, dir.path(), dir.path(), false)
            .await
            .unwrap();
        // try_clone shares the same open file description, as fork does.
        let inherited = store.run(|db| Ok(db._owner.0.try_clone()?)).await.unwrap();
        drop(store);
        let reopened = SqliteEventStore::open(id, dir.path(), dir.path(), true)
            .await
            .unwrap();
        drop(inherited);
        assert!(
            SqliteEventStore::open(id, dir.path(), dir.path(), true)
                .await
                .is_err()
        );
        drop(reopened);
    }

    #[tokio::test]
    async fn sqlite_concurrent_appends_and_reopen_share_one_sequence() {
        let dir = tempfile::tempdir().unwrap();
        let id = SessionId::new();
        let store = Arc::new(
            SqliteEventStore::open(id, dir.path(), dir.path(), false)
                .await
                .unwrap(),
        );
        let mut tasks = tokio::task::JoinSet::new();
        for n in 0..64 {
            let store = store.clone();
            tasks.spawn(async move { store.append(prompt(&n.to_string())).await.unwrap() });
        }
        let mut committed = tasks.join_all().await;
        committed.sort_by_key(|e| e.stream_seq);
        drop(store);
        let store = SqliteEventStore::open(id, dir.path(), dir.path(), true)
            .await
            .unwrap();
        let next = store.append(prompt("after restart")).await.unwrap();
        assert_eq!(next.stream_seq, 64);
        committed.push(next);
        let events = store.range(0, usize::MAX).await.unwrap();
        store.verify_hash_chain(&events).await.unwrap();
        assert_eq!(
            serde_json::to_vec(&events).unwrap(),
            serde_json::to_vec(&committed).unwrap()
        );
    }

    #[tokio::test]
    async fn sqlite_failed_insert_rolls_back_without_advancing_the_tail() {
        let dir = tempfile::tempdir().unwrap();
        let store = SqliteEventStore::open(SessionId::new(), dir.path(), dir.path(), false)
            .await
            .unwrap();
        let first = store.append(prompt("before")).await.unwrap();
        store
            .run(|db| {
                let mode: String = db.conn.query_row("PRAGMA journal_mode", [], |r| r.get(0))?;
                let sync: i32 = db.conn.query_row("PRAGMA synchronous", [], |r| r.get(0))?;
                assert_eq!((mode.as_str(), sync), ("wal", 2));
                db.conn.execute_batch(
                    "CREATE TEMP TRIGGER reject AFTER INSERT ON events
                BEGIN SELECT RAISE(ABORT, 'test failed insert'); END;",
                )?;
                Ok(())
            })
            .await
            .unwrap();
        assert!(matches!(
            store.append(prompt("failed")).await,
            Err(EventStoreError::AppendFailed(_))
        ));
        assert_eq!(store.range(0, 8).await.unwrap().len(), 1);
        store
            .run(|db| Ok(db.conn.execute_batch("DROP TRIGGER reject;")?))
            .await
            .unwrap();
        let after = store.append(prompt("after")).await.unwrap();
        assert_eq!(after.stream_seq, 1);
        assert_eq!(after.parent_hash, Some(first.hash));
    }
}
