//! Private, invocation-scoped text files shared by the offload hook and read_output.
use ai::Tool;
use async_trait::async_trait;
use knuth_agent::{
    AgentTool, ToolCapabilities, ToolDescription, ToolError, ToolInput, ToolResult, required_string,
};
use knuth_core::{ToolOutcome, ids::ToolInvocationId};
use std::{
    io,
    path::{Path, PathBuf},
};
use tokio::{
    fs,
    io::{AsyncReadExt, AsyncSeekExt, AsyncWriteExt},
};
use tokio_util::sync::CancellationToken;

pub(super) const OFFLOAD_SUBDIR: &str = "offload";

async fn directory(root: &Path, create: bool) -> io::Result<PathBuf> {
    let dir = root.join(OFFLOAD_SUBDIR);
    if create {
        let mut builder = fs::DirBuilder::new();
        #[cfg(unix)]
        builder.mode(0o700);
        if let Err(e) = builder.create(&dir).await
            && e.kind() != io::ErrorKind::AlreadyExists
        {
            return Err(e);
        }
    }
    if !fs::symlink_metadata(&dir).await?.is_dir() {
        return Err(io::Error::other("expected a private output directory"));
    }
    Ok(dir)
}

// Only a fully written file may acquire a stable ID. Dropping the future
// removes the staging file, also when the actor cancels post-processing.
pub(super) async fn save(root: &Path, id: ToolInvocationId, result: &ToolResult) -> io::Result<()> {
    let dir = directory(root, true).await?;
    let path = dir.join(format!("{id}.txt"));
    let (file, temp) = tempfile::NamedTempFile::new_in(dir)?.into_parts();
    let mut file = fs::File::from_std(file);
    result.write_full_output(&mut file).await?;
    file.flush().await?;
    drop(file);
    match temp.persist_noclobber(&path) {
        Ok(_) => Ok(()),
        Err(e) if e.error.kind() == io::ErrorKind::AlreadyExists => {
            if fs::symlink_metadata(&path).await?.is_file() && identical(&path, &e.path).await? {
                Ok(())
            } else {
                Err(e.error)
            }
        }
        Err(e) => Err(e.error),
    }
}

async fn identical(first: &Path, second: &Path) -> io::Result<bool> {
    let mut a = fs::File::open(first).await?;
    let mut b = fs::File::open(second).await?;
    if a.metadata().await?.len() != b.metadata().await?.len() {
        return Ok(false);
    }
    let (mut left, mut right) = ([0; 8192], [0; 8192]);
    loop {
        let n = a.read(&mut left).await?;
        if n == 0 {
            return Ok(true);
        }
        b.read_exact(&mut right[..n]).await?;
        if left[..n] != right[..n] {
            return Ok(false);
        }
    }
}

pub(crate) struct ReadOutput {
    schema: Tool,
    root: PathBuf,
    budget: usize,
}

impl ReadOutput {
    pub(crate) fn new(root: PathBuf, budget: usize) -> Self {
        Self {
            root, budget,
            schema: Tool {
                name: "read_output".into(),
                description: "Read a saved tool output in this session by its output_id. Use zero-based byte offset and follow next_offset to read more. Does not run the tool again.".into(),
                parameters: serde_json::json!({
                    "type":"object", "additionalProperties":false, "required":["output_id"],
                    "properties":{
                        "output_id":{"type":"string","description":"UUID shown in the truncated result"},
                        "offset":{"type":"integer","minimum":0,"default":0},
                        "limit":{"type":"integer","minimum":4,"description":"Maximum bytes of text, subject to the session budget"}
                    }
                }),
            },
        }
    }

    async fn page(&self, id: ToolInvocationId, offset: u64, limit: usize) -> io::Result<String> {
        let dir = directory(&self.root, false).await?;
        let path = dir.join(format!("{id}.txt"));
        if !fs::symlink_metadata(&path).await?.is_file() {
            return Err(io::Error::other("not a saved output"));
        }
        let mut file = fs::File::open(path).await?;
        let size = file.metadata().await?.len();
        if offset > size {
            return Err(io::Error::other("offset exceeds output size"));
        }
        file.seek(io::SeekFrom::Start(offset)).await?;
        let mut buf = Vec::new();
        file.take(limit as u64).read_to_end(&mut buf).await?;
        let mut data = buf.as_slice();
        if offset + (data.len() as u64) < size {
            // A partial code point belongs to the next page.
            if let Err(e) = std::str::from_utf8(data)
                && e.error_len().is_none()
            {
                data = &data[..e.valid_up_to()];
            }
        }
        let text =
            std::str::from_utf8(data).map_err(|_| io::Error::other("invalid UTF-8 boundary"))?;
        let next = offset + data.len() as u64;
        if next < size {
            Ok(format!("next_offset={next}\n{text}"))
        } else {
            Ok(format!("EOF\n{text}"))
        }
    }
}

#[async_trait]
impl AgentTool for ReadOutput {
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
        args: ToolInput,
        cancel: CancellationToken,
    ) -> Result<ToolResult, ToolError> {
        let key = required_string(&args, "output_id")?;
        let id = uuid::Uuid::parse_str(key)
            .ok()
            .filter(|u| u.to_string() == key)
            .ok_or_else(|| ToolError::ArgumentError("expected an output UUID".into()))?;
        let number = |key: &str, default| {
            args.get(key).map_or(Ok(default), |v| {
                v.as_u64()
                    .ok_or_else(|| ToolError::ArgumentError(format!("invalid {key}")))
            })
        };
        let offset = number("offset", 0)?;
        let limit = number("limit", 64 * 1024)?.min(64 * 1024) as usize;
        // Leave space for next_offset and never recursively offload a page.
        let limit = limit.min(self.budget.saturating_sub(33));
        if limit < 4 {
            return Err(ToolError::ArgumentError(
                "output budget or limit too small".into(),
            ));
        }
        tokio::select! {
            biased;
            _ = cancel.cancelled() => Ok(ToolResult::new(ToolOutcome::Cancelled, "Read cancelled".into())),
            page = self.page(id.into(), offset, limit) => Ok(ToolResult::new(ToolOutcome::ExecSuccess, page.map_err(|e| ToolError::Message(format!("Cannot read saved output: {e}")))?)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    async fn save(root: &Path, id: ToolInvocationId, text: &str) -> io::Result<()> {
        super::save(
            root,
            id,
            &ToolResult::new(ToolOutcome::ExecSuccess, text.into()),
        )
        .await
    }

    fn args(id: ToolInvocationId, offset: u64, limit: u64) -> ToolInput {
        json!({"output_id": id,"offset":offset,"limit":limit})
            .as_object()
            .unwrap()
            .clone()
    }

    #[tokio::test]
    async fn output_store_utf8_pages_are_lossless_and_scoped() {
        let dir = tempfile::tempdir().unwrap();
        let other = tempfile::tempdir().unwrap();
        let id = ToolInvocationId::new();
        let text = "alpha\n中🦀文\r\n最后一行".repeat(7);
        save(dir.path(), id, &text).await.unwrap();
        let tool = ReadOutput::new(dir.path().into(), 90);
        let mut joined = String::new();
        loop {
            let p = tool
                .execute(args(id, joined.len() as u64, 7), CancellationToken::new())
                .await
                .unwrap();
            assert!(p.content.len() <= 90);
            let (status, data) = p.content.split_once('\n').unwrap();
            assert!(!data.is_empty() && data.len() <= 7);
            joined.push_str(data);
            if status == "EOF" {
                break;
            }
            assert_eq!(status, format!("next_offset={}", joined.len()));
        }
        assert_eq!(joined, text);
        let foreign = ReadOutput::new(other.path().into(), 90);
        assert!(
            foreign
                .execute(args(id, 0, 40), CancellationToken::new())
                .await
                .is_err()
        );
        for invalid in [
            args(id, 7, 10),
            args(id, 0, 0),
            args(id, 9999, 20),
            json!({"output_id":"../secret"})
                .as_object()
                .unwrap()
                .clone(),
        ] {
            assert!(
                tool.execute(invalid, CancellationToken::new())
                    .await
                    .is_err()
            );
        }
        let cancelled = CancellationToken::new();
        cancelled.cancel();
        assert_eq!(
            tool.execute(args(id, 0, 20), cancelled)
                .await
                .unwrap()
                .outcome,
            ToolOutcome::Cancelled
        );
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let path = dir.path().join("offload").join(format!("{id}.txt"));
            assert_eq!(
                std::fs::metadata(path).unwrap().permissions().mode() & 0o077,
                0
            );
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn output_store_rejects_symlinks_and_never_overwrites_existing_files() {
        use std::os::unix::fs::symlink;
        let dir = tempfile::tempdir().unwrap();
        let other = tempfile::tempdir().unwrap();
        let id = ToolInvocationId::new();
        let path = dir.path().join("offload");
        symlink(other.path(), &path).unwrap();
        save(other.path(), id, "private").await.unwrap();
        let tool = ReadOutput::new(dir.path().into(), 200);
        assert!(save(dir.path(), id, "new").await.is_err());
        assert!(
            tool.execute(args(id, 0, 20), CancellationToken::new())
                .await
                .is_err()
        );
        std::fs::remove_file(&path).unwrap();
        std::fs::create_dir(&path).unwrap();
        let target = other.path().join("offload").join(format!("{id}.txt"));
        symlink(&target, path.join(format!("{id}.txt"))).unwrap();
        assert!(save(dir.path(), id, "new").await.is_err());
        assert!(
            tool.execute(args(id, 0, 20), CancellationToken::new())
                .await
                .is_err()
        );
        assert_eq!(std::fs::read_to_string(&target).unwrap(), "private");
        assert_eq!(std::fs::read_dir(path).unwrap().count(), 1);
    }
}
