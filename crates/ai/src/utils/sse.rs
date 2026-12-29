//! Server-Sent-Events parser. No 1:1 TS counterpart — the TS package depends on the third-party
//! `eventsource-parser`. We inline a minimal parser here so providers don't have to.
//!
//! Spec: <https://html.spec.whatwg.org/multipage/server-sent-events.html#event-stream-interpretation>
//! We deliberately implement only what providers use (`event:` and `data:` fields; comments
//! starting with `:` are dropped).

use bytes::{Bytes, BytesMut};
use futures::Stream;
use std::pin::Pin;
use std::task::{Context, Poll};

#[derive(Clone, Debug, Default)]
pub struct SseEvent {
    pub event: Option<String>,
    pub data: String,
}

/// Stream adapter: turns an HTTP body byte stream into a stream of parsed `SseEvent`s.
pub struct SseStream<S, E = reqwest::Error> {
    inner: S,
    buf: BytesMut,
    current: SseEvent,
    has_data: bool,
    pending: Vec<Result<SseEvent, E>>,
    invalid_utf8: Option<fn(std::str::Utf8Error) -> E>,
    upstream_done: bool,
}

#[cfg(any(
    feature = "anthropic",
    feature = "openai-responses",
    feature = "azure-openai-responses",
    feature = "openai-codex-responses"
))]
#[derive(Debug, thiserror::Error)]
pub(crate) enum StrictSseError {
    #[error(transparent)]
    Http(#[from] reqwest::Error),
    #[error("invalid UTF-8 in SSE line: {0}")]
    Utf8(std::str::Utf8Error),
}

impl<S> SseStream<S> {
    pub fn new(inner: S) -> Self {
        Self::with_decoder(inner, None)
    }

    #[cfg(any(
        feature = "anthropic",
        feature = "openai-responses",
        feature = "azure-openai-responses",
        feature = "openai-codex-responses"
    ))]
    pub(crate) fn strict(inner: S) -> SseStream<S, StrictSseError> {
        SseStream::with_decoder(inner, Some(StrictSseError::Utf8))
    }
}

impl<S, E> SseStream<S, E> {
    fn with_decoder(inner: S, invalid_utf8: Option<fn(std::str::Utf8Error) -> E>) -> Self {
        Self {
            inner,
            invalid_utf8,
            buf: BytesMut::new(),
            current: SseEvent::default(),
            has_data: false,
            pending: Vec::new(),
            upstream_done: false,
        }
    }

    fn flush_current(&mut self) {
        if self.has_data || self.current.event.is_some() {
            self.has_data = false;
            self.pending.push(Ok(std::mem::take(&mut self.current)));
        }
    }

    fn drain_lines(&mut self) {
        // Find each complete line in `self.buf`.
        loop {
            let nl = match self.buf.iter().position(|&b| b == b'\n') {
                Some(i) => i,
                None => return,
            };
            let line = self.buf.split_to(nl + 1);
            // Validate complete lines, not network chunks. Queue errors in wire order.
            let line = match std::str::from_utf8(&line[..line.len() - 1]) {
                Ok(line) => line.trim_end_matches('\r'),
                Err(error) => match self.invalid_utf8 {
                    Some(report) => {
                        self.pending.push(Err(report(error)));
                        self.current = SseEvent::default();
                        self.upstream_done = true;
                        return;
                    }
                    None => "", // Preserve the original behavior for other providers.
                },
            };
            if line.is_empty() {
                self.flush_current();
                continue;
            }
            if line.starts_with(':') {
                // Comment — ignore.
                continue;
            }
            let (field, raw) = match line.find(':') {
                Some(i) => (&line[..i], &line[i + 1..]),
                None => (line, ""),
            };
            match field {
                "event" => {
                    self.current.event = Some(raw.strip_prefix(' ').unwrap_or(raw).to_string())
                }
                "data" => {
                    if self.has_data {
                        self.current.data.push('\n');
                    }
                    self.current
                        .data
                        .push_str(raw.strip_prefix(' ').unwrap_or(raw));
                    // Strict SSE distinguishes an empty data field from no field.
                    self.has_data = self.invalid_utf8.is_some() || !self.current.data.is_empty();
                }
                _ => {} // ignore `id`, `retry`, etc.
            }
        }
    }
}

impl<S, E> Stream for SseStream<S, E>
where
    E: From<reqwest::Error> + Unpin,
    S: Stream<Item = Result<Bytes, reqwest::Error>> + Unpin,
{
    type Item = Result<SseEvent, E>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        loop {
            if let Some(ev) = self.pending.pop() {
                return Poll::Ready(Some(ev));
            }
            if self.upstream_done {
                return Poll::Ready(None);
            }
            match Pin::new(&mut self.inner).poll_next(cx) {
                Poll::Pending => return Poll::Pending,
                Poll::Ready(Some(Err(e))) => return Poll::Ready(Some(Err(e.into()))),
                Poll::Ready(None) => {
                    self.upstream_done = true;
                    if let Some(report) = self.invalid_utf8 {
                        // EOF never supplies a missing blank line. Still reject
                        // malformed bytes in an unterminated final line.
                        if let Err(error) = std::str::from_utf8(&self.buf) {
                            return Poll::Ready(Some(Err(report(error))));
                        }
                    } else {
                        if !self.buf.is_empty() {
                            self.buf.extend_from_slice(b"\n");
                            self.drain_lines();
                        }
                        self.flush_current();
                        self.pending.reverse();
                    }
                }
                Poll::Ready(Some(Ok(chunk))) => {
                    self.buf.extend_from_slice(&chunk);
                    self.drain_lines();
                    // Order: FIFO. drain_lines pushes to back; we pop from back. Reverse so the
                    // first event we parsed comes out first.
                    self.pending.reverse();
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures::{TryStreamExt, stream};

    async fn parse(input: &'static [u8]) -> Vec<SseEvent> {
        parse_chunks(&[input]).await
    }

    async fn parse_chunks(chunks: &[&'static [u8]]) -> Vec<SseEvent> {
        SseStream::new(stream::iter(
            chunks
                .iter()
                .map(|chunk| Ok::<_, reqwest::Error>(Bytes::from_static(chunk))),
        ))
        .try_collect()
        .await
        .expect("SSE input is valid")
    }

    #[cfg(any(
        feature = "anthropic",
        feature = "openai-responses",
        feature = "azure-openai-responses",
        feature = "openai-codex-responses"
    ))]
    #[tokio::test]
    async fn strict_utf8_preserves_order_and_all_chunk_boundaries() {
        let data = "data: 工具\n\ndata: ".as_bytes();
        let bytes = [data, b"\xff\n\ndata: hidden\n\n"].concat();
        for cut in 0..=bytes.len() {
            let mut events = SseStream::strict(stream::iter([
                Ok(Bytes::copy_from_slice(&bytes[..cut])),
                Ok(Bytes::copy_from_slice(&bytes[cut..])),
            ]));
            assert_eq!(events.try_next().await.unwrap().unwrap().data, "工具");
            assert!(matches!(
                events.try_next().await,
                Err(StrictSseError::Utf8(_))
            ));
            assert!(events.try_next().await.unwrap().is_none());
        }
        let mut truncated =
            SseStream::strict(stream::iter([Ok(Bytes::from_static(b"data: \xe4\xb8"))]));
        assert!(matches!(
            truncated.try_next().await,
            Err(StrictSseError::Utf8(_))
        ));
        assert_eq!(
            parse(b"data: a\n\ndata: \xff\n\ndata: b\n\n").await.len(),
            2
        );
    }

    #[cfg(any(
        feature = "anthropic",
        feature = "openai-responses",
        feature = "azure-openai-responses",
        feature = "openai-codex-responses"
    ))]
    #[tokio::test]
    async fn strict_data_fields_require_a_blank_line_even_at_eof() {
        for (wire, expected) in [
            ("data:\n\ndata\n\n", vec!["", ""]),
            (": comment\n\ndata: \r\n\r\n", vec![""]),
            ("data:\ndata: a\ndata:\n\n", vec!["\na\n"]),
            ("data: ok\n\ndata: incomplete", vec!["ok"]),
            ("data: ok\n\ndata: incomplete\n", vec!["ok"]),
        ] {
            for cut in 0..=wire.len() {
                let (a, b) = wire.as_bytes().split_at(cut);
                let actual = SseStream::strict(stream::iter([
                    Ok(Bytes::copy_from_slice(a)),
                    Ok(Bytes::copy_from_slice(b)),
                ]))
                .map_ok(|e| e.data)
                .try_collect::<Vec<_>>()
                .await
                .unwrap();
                assert_eq!(actual, expected, "{wire:?} at {cut}");
            }
        }
        // The other providers retain their old empty-data and EOF behavior.
        let legacy = parse(b"data:\n\ndata\n\ndata: last").await;
        assert_eq!(legacy.len(), 1);
        assert_eq!(legacy[0].data, "last");
    }

    #[tokio::test]
    async fn data_field_removes_only_one_leading_space() {
        let cases = [
            (b"data: one\ndata: two\n\n".as_slice(), vec!["one\ntwo"]),
            (b"data:no-space\n\n".as_slice(), vec!["no-space"]),
            (
                b"data:  two-leading-spaces\n\n".as_slice(),
                vec![" two-leading-spaces"],
            ),
            (b"data:\n\n".as_slice(), vec![]),
            (b"data: crlf\r\n\r\n".as_slice(), vec!["crlf"]),
        ];

        for (input, expected) in cases {
            let events = parse(input).await;
            assert_eq!(
                events
                    .into_iter()
                    .map(|event| event.data)
                    .collect::<Vec<_>>(),
                expected
            );
        }
    }

    #[tokio::test]
    async fn multiple_events_are_emitted_fifo() {
        let events = parse(b"event: first\ndata: one\n\nevent: second\ndata: two\n\n").await;

        assert_eq!(events.len(), 2);
        assert_eq!(events[0].event.as_deref(), Some("first"));
        assert_eq!(events[0].data, "one");
        assert_eq!(events[1].event.as_deref(), Some("second"));
        assert_eq!(events[1].data, "two");
    }

    #[tokio::test]
    async fn line_and_data_split_across_chunks_are_reassembled() {
        let events = parse_chunks(&[b"eve", b"nt: split\ndata: hel", b"lo\ndata: world\n\n"]).await;

        assert_eq!(events.len(), 1);
        assert_eq!(events[0].event.as_deref(), Some("split"));
        assert_eq!(events[0].data, "hello\nworld");
    }

    #[tokio::test]
    async fn eof_without_final_line_feed_flushes_current_event() {
        let events = parse(b"event: final\ndata: done").await;

        assert_eq!(events.len(), 1);
        assert_eq!(events[0].event.as_deref(), Some("final"));
        assert_eq!(events[0].data, "done");
    }
}
