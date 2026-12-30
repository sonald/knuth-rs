use ai::{AssistantMessage, ContentBlock};
use knuth_core::ToolArgumentPreview;

// Keep neither complete arguments nor an unbounded number of open calls.
// The provider alone assembles the authoritative message.
const PREFIX_BYTES: usize = 4096;
const MAX_FILES: usize = 3;

#[derive(Default)]
pub(super) struct Previews {
    files: Vec<Draft>,
    dirty: bool,
}

struct Draft {
    index: usize,
    bytes: usize,
    prefix: String,
}

impl Previews {
    pub fn start(&mut self, index: usize, partial: &AssistantMessage) {
        if matches!(partial.content.get(index), Some(ContentBlock::ToolCall(call)) if call.name == "write_file")
            && self.files.len() < MAX_FILES
        {
            self.files.push(Draft {
                index,
                bytes: 0,
                prefix: String::new(),
            });
        }
    }

    pub fn delta(&mut self, index: usize, delta: &str) {
        if let Some(file) = self.files.iter_mut().find(|f| f.index == index) {
            let room = PREFIX_BYTES.saturating_sub(file.bytes);
            file.bytes = file.bytes.saturating_add(delta.len());
            file.prefix
                .push_str(&delta[..delta.floor_char_boundary(room)]);
            self.dirty = true;
        }
    }

    pub fn end(&mut self, index: usize) {
        if let Some(i) = self.files.iter().position(|f| f.index == index) {
            self.files.remove(i);
            self.dirty = true;
        }
    }

    pub fn snapshot(&mut self) -> Option<Vec<ToolArgumentPreview>> {
        std::mem::take(&mut self.dirty).then(|| self.files.iter().map(Draft::preview).collect())
    }
}

impl Draft {
    fn preview(&self) -> ToolArgumentPreview {
        // The transport or our byte cap can split a JSON escape.
        let json = ai::parse_partial_json(&self.prefix)
            .ok()
            .or_else(|| ai::parse_partial_json(self.prefix.rsplit_once('\\')?.0).ok())
            .unwrap_or_default();
        let field = |key: &str| json[key].as_str().map(|s| s.chars().take(160).collect());
        ToolArgumentPreview {
            content_index: self.index,
            tool_name: "write_file".into(),
            argument_bytes: self.bytes,
            path: field("path"),
            snippet: field("content"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ai::providers::faux::{faux_assistant_message, faux_tool_call};

    #[test]
    fn preview_coalesces_interleaved_files_and_bounds_prefixes() {
        let partial = faux_assistant_message(
            ["write_file", "bash", "write_file"]
                .into_iter()
                .map(|name| faux_tool_call(name, Default::default()))
                .collect(),
        );
        let mut previews = Previews::default();
        for i in 0..3 {
            previews.start(i, &partial);
        }
        previews.delta(1, r#"{"path":"hidden"}"#);
        assert!(previews.snapshot().is_none());

        let a = r#"{"path":"a","content":"界"#;
        let b = r#"{"path":"b","content":"two\"#;
        previews.delta(0, a);
        previews.delta(2, b);
        for _ in 0..20_000 {
            previews.delta(0, "雪");
        }
        let files = previews.snapshot().unwrap();
        assert_eq!(files.len(), 2);
        assert_eq!(files[0].content_index, 0);
        assert_eq!(files[0].path.as_deref(), Some("a"));
        assert_eq!(files[0].argument_bytes, a.len() + 60_000);
        assert_eq!(files[0].snippet.as_ref().unwrap().chars().count(), 160);
        assert!(previews.files[0].prefix.len() <= PREFIX_BYTES);
        assert_eq!(files[1].content_index, 2);
        assert_eq!(files[1].snippet.as_deref(), Some("two"));
        assert!(previews.snapshot().is_none());
        previews.delta(2, "nmore");
        previews.end(0);
        let files = previews.snapshot().unwrap();
        assert_eq!(files.len(), 1);
        assert_eq!(files[0].path.as_deref(), Some("b"));
        assert_eq!(files[0].snippet.as_deref(), Some("two\nmore"));
        previews.end(2);
        assert!(previews.snapshot().unwrap().is_empty());
    }
}
