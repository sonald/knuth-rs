//! Bounded capture. The policy for what goes into a receipt lives in the hook.
use super::ToolResult;
use knuth_core::ToolOutcome;
use std::{io, sync::Arc};
use tokio::{
    fs::File,
    io::{AsyncSeekExt, AsyncWrite, AsyncWriteExt},
    sync::Mutex,
};

const WINDOW: usize = 32 * 1024;
const MAX_BYTES: usize = 16 * 1024 * 1024;

#[derive(Debug, Default)]
pub(super) struct OutputCollector {
    text: String,
    len: usize,
    spill: Option<File>,
}

impl OutputCollector {
    pub(super) async fn push(&mut self, mut text: &str) {
        while !text.is_empty() {
            let (chunk, rest) = text.split_at(text.floor_char_boundary(8192));
            self.append(chunk).await;
            text = rest;
        }
    }

    async fn append(&mut self, text: &str) {
        let old = self.len;
        self.len = old.saturating_add(text.len());
        if self.len > 2 * WINDOW {
            if self.len > MAX_BYTES {
                self.spill = None;
            } else if let Err(error) = self.spill(text, old).await {
                // Keep draining the producer. A partial file must never become an archive.
                tracing::warn!(%error, "tool output spool failed");
                self.spill = None;
            }
        }

        // Compact in batches, not on every small pipe read.
        self.text.push_str(text);
        if self.text.len() > 3 * WINDOW {
            self.compact();
        }
    }

    async fn spill(&mut self, text: &str, old: usize) -> io::Result<()> {
        if old <= 2 * WINDOW {
            let mut file = File::from_std(tempfile::tempfile()?);
            file.write_all(self.text.as_bytes()).await?;
            self.spill = Some(file);
        }
        if let Some(file) = &mut self.spill {
            file.write_all(text.as_bytes()).await?;
        }
        Ok(())
    }

    fn compact(&mut self) {
        let left = self.text.floor_char_boundary(WINDOW);
        let right = self.text.ceil_char_boundary(self.text.len() - WINDOW);
        self.text.replace_range(left..right, "\n… [truncated] …\n");
    }

    pub(super) fn bound_pair(&mut self, other: &mut Self) {
        if self.len.saturating_add(other.len) > MAX_BYTES {
            self.spill = None;
            other.spill = None;
        }
    }

    pub(super) fn preview(&self) -> String {
        let text = self.text.trim_end();
        let last = &text[text.ceil_char_boundary(text.len().saturating_sub(256))..];
        last.split_whitespace().collect::<Vec<_>>().join(" ")
    }

    async fn copy_to(&mut self, dest: &mut (impl AsyncWrite + Unpin)) -> io::Result<()> {
        if let Some(file) = &mut self.spill {
            file.flush().await?;
            file.rewind().await?;
            if tokio::io::copy(file, dest).await? != self.len as u64 {
                return Err(io::Error::other("incomplete tool output"));
            }
            Ok(())
        } else {
            dest.write_all(self.text.as_bytes()).await
        }
    }
}

#[derive(Debug)]
pub(super) enum Capture {
    Unavailable,
    Spilled(usize, Mutex<Vec<(String, OutputCollector)>>),
}

impl ToolResult {
    pub(super) fn collected(
        outcome: ToolOutcome,
        mut parts: Vec<(String, OutputCollector)>,
        complete: bool,
    ) -> Self {
        let mut content = String::new();
        let mut total: usize = 0;
        let mut available = complete;
        for (prefix, part) in &mut parts {
            total = total.saturating_add(prefix.len()).saturating_add(part.len);
            content.push_str(prefix);
            if part.len > 2 * WINDOW {
                part.compact();
                available &= part.spill.is_some();
            }
            content.push_str(&part.text);
        }
        let capture = if !available || total > MAX_BYTES {
            Some(Arc::new(Capture::Unavailable))
        } else if parts.iter().any(|(_, p)| p.spill.is_some()) {
            Some(Arc::new(Capture::Spilled(total, Mutex::new(parts))))
        } else {
            None
        };
        Self {
            outcome,
            content,
            capture,
        }
    }

    pub fn is_preview(&self) -> bool {
        self.capture.is_some()
    }

    /// Size in bytes before previewing, if the complete text is available.
    pub fn full_output_len(&self) -> Option<usize> {
        match self.capture.as_deref() {
            Some(Capture::Unavailable) => None,
            Some(Capture::Spilled(bytes, _)) => Some(*bytes),
            None => Some(self.content.len()),
        }
    }

    /// Copy the exact text, including stream labels, or fail without claiming completeness.
    pub async fn write_full_output(&self, dest: &mut (impl AsyncWrite + Unpin)) -> io::Result<()> {
        match self.capture.as_deref() {
            Some(Capture::Unavailable) => {
                Err(io::Error::other("incomplete or oversized tool output"))
            }
            Some(Capture::Spilled(_, parts)) => {
                for (prefix, part) in parts.lock().await.iter_mut() {
                    dest.write_all(prefix.as_bytes()).await?;
                    part.copy_to(dest).await?;
                }
                Ok(())
            }
            None if self.content.len() <= MAX_BYTES => {
                dest.write_all(self.content.as_bytes()).await
            }
            None => Err(io::Error::other("output exceeds storage limit")),
        }
    }
}

// Decode only whole UTF-8 sequences. Keep a trailing CR until CRLF is known.
#[derive(Default)]
pub(super) struct Pipe {
    pub output: OutputCollector,
    pending: Vec<u8>,
}

impl Pipe {
    pub async fn push(&mut self, bytes: &[u8]) {
        self.pending.extend_from_slice(bytes);
        let mut end = self.pending.len();
        if !bytes.is_empty() {
            let tail = &self.pending[end.saturating_sub(3)..];
            if let Some(start) = tail.iter().rposition(|b| b & 0xc0 != 0x80) {
                let last = &tail[start..];
                if last == b"\r"
                    || std::str::from_utf8(last).is_err_and(|e| e.error_len().is_none())
                {
                    end -= last.len();
                }
            }
        }
        let text = safe_display(&String::from_utf8_lossy(&self.pending[..end]));
        self.output.push(&text).await;
        self.pending.drain(..end);
    }
}

pub(crate) fn safe_display(text: &str) -> String {
    text.replace("\r\n", "\n")
        .chars()
        .map(|c| match c {
            '\n' | '\t' => c,
            '\r' => '\n',
            c if c.is_control()
                || matches!(c, '\u{061c}' | '\u{200e}'..='\u{200f}' | '\u{202a}'..='\u{202e}' | '\u{2066}'..='\u{2069}') =>
            {
                ' '
            }
            _ => c,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::AsyncReadExt;

    async fn read(result: &ToolResult) -> io::Result<String> {
        let mut file = File::from_std(tempfile::tempfile()?);
        result.write_full_output(&mut file).await?;
        file.rewind().await?;
        let mut text = String::new();
        file.read_to_string(&mut text).await?;
        Ok(text)
    }

    #[tokio::test]
    async fn pipe_preserves_split_utf8_and_sanitizes_controls_before_spooling() {
        let mut pipe = Pipe::default();
        for byte in "开始\x1b[31m\u{202e}进度\r\n🧪".bytes().chain([0xff]) {
            pipe.push(&[byte]).await;
        }
        let start = "开始 [31m 进度\n🧪�";
        assert_eq!(pipe.output.preview(), "开始 [31m 进度 🧪�");
        let chunk = "测".repeat(2500);
        for _ in 0..23 {
            pipe.push(chunk.as_bytes()).await;
        }
        pipe.push(b"end\xe4").await;
        pipe.push(&[]).await;
        assert!(pipe.output.preview().len() <= 256);
        let result =
            ToolResult::collected(ToolOutcome::Error, vec![("".into(), pipe.output)], true);
        assert!(result.content.starts_with(start) && result.content.ends_with("end�"));
        assert!(result.is_preview());
        let expected = format!("{start}{}end�", chunk.repeat(23));
        let (a, b) = tokio::join!(read(&result), read(&result));
        assert_eq!(a.unwrap(), expected);
        assert_eq!(b.unwrap(), expected);
    }

    #[tokio::test]
    async fn collector_keeps_draining_after_storage_limit_and_never_publishes_partial_data() {
        let mut output = OutputCollector::default();
        let chunk = "0".repeat(8192);
        output.push("start").await;
        for _ in 0..MAX_BYTES / chunk.len() {
            output.push(&chunk).await;
            assert!(output.text.len() <= 3 * WINDOW);
        }
        output.push("end").await;
        assert!(output.spill.is_none());
        let result =
            ToolResult::collected(ToolOutcome::ExecSuccess, vec![("".into(), output)], true);
        assert!(result.content.starts_with("start") && result.content.ends_with("end"));
        assert!(result.is_preview() && read(&result).await.is_err());
    }
}
