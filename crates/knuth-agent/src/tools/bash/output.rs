//! Keep both ends of each pipe independently. Never accumulate a whole line or transcript.
use std::collections::VecDeque;

const END_BYTES: usize = 800;
const END_LINES: usize = 16;
#[derive(Default)]
pub(super) struct Output {
    head: Vec<u8>,
    tail: VecDeque<u8>,
    total: u64,
}

impl Output {
    pub fn push(&mut self, bytes: &[u8]) {
        self.total += bytes.len() as u64;
        let split = (END_BYTES - self.head.len()).min(bytes.len());
        self.head.extend_from_slice(&bytes[..split]);
        let rest = &bytes[split..];
        let keep = END_BYTES.saturating_sub(rest.len());
        self.tail.drain(..self.tail.len().saturating_sub(keep));
        self.tail
            .extend(&rest[rest.len().saturating_sub(END_BYTES)..]);
    }

    fn text(&self) -> String {
        let mut raw = self.head.clone();
        raw.extend(&self.tail);
        // Decode after joining chunks. A real omission must not splice a UTF-8 sequence.
        if self.total > raw.len() as u64 {
            format!(
                "{}\n…\n{}",
                safe(&raw[..self.head.len()]),
                safe(&raw[self.head.len()..])
            )
        } else {
            safe(&raw)
        }
    }

    pub fn preview(&self) -> String {
        let text = self.text();
        let end = text.trim_end();
        let last = &end[end.ceil_char_boundary(end.len().saturating_sub(256))..];
        last.split_whitespace().collect::<Vec<_>>().join(" ")
    }

    pub fn summary(&self) -> String {
        let text = self.text();
        if self.total <= (END_BYTES * 2) as u64
            && text.len() <= END_BYTES * 2
            && text.lines().count() <= END_LINES * 2
        {
            return text;
        }
        let head = &text[..text.floor_char_boundary(END_BYTES)];
        let tail = &text[text.ceil_char_boundary(text.len().saturating_sub(END_BYTES))..];
        let head: String = head.split_inclusive('\n').take(END_LINES).collect();
        let tail = tail
            .rsplit('\n')
            .take(END_LINES)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect::<Vec<_>>()
            .join("\n");
        format!(
            "{head}\n… [truncated, {} bytes total] …\n{tail}",
            self.total
        )
    }
}

fn safe(bytes: &[u8]) -> String {
    safe_display(&String::from_utf8_lossy(bytes))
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
    #[test]
    fn split_utf8_controls_and_bounded_ends() {
        let mut output = Output::default();
        for byte in "开始\x1b[31m\u{202e}进度".bytes() {
            output.push(&[byte]);
        }
        assert_eq!(output.preview(), "开始 [31m 进度");
        assert_eq!(output.summary(), output.preview());
        for _ in 0..200 {
            output.push(&[0xff; 8192]);
        }
        output.push("结束".as_bytes());
        let text = output.summary();
        assert!(text.starts_with("开始") && text.contains("truncated") && text.ends_with("结束"));
        assert!(text.len() < 1700 && output.preview().len() <= 256);
        assert_eq!(output.head.len() + output.tail.len(), END_BYTES * 2);
    }
}
