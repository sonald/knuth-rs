//! Interactive chat UI in the style of Claude Code / Codex: committed output is
//! printed normally (so it lands in the terminal's native scrollback), and a
//! live region (status, input box, footer) is redrawn at the bottom.

use std::io::{self, Stdout, Write};
use std::path::PathBuf;
use std::time::{Duration, Instant};

use anyhow::Result;
use crossterm::{
    cursor,
    event::{
        DisableBracketedPaste, EnableBracketedPaste, Event, EventStream, KeyCode, KeyEvent,
        KeyEventKind, KeyModifiers, KeyboardEnhancementFlags, PopKeyboardEnhancementFlags,
        PushKeyboardEnhancementFlags,
    },
    execute, queue,
    style::{Color, PrintStyledContent, StyledContent, Stylize},
    terminal::{self, BeginSynchronizedUpdate, Clear, ClearType, EndSynchronizedUpdate},
};
use futures::StreamExt;
use knuth_agent::{
    DispatchFailure, InputEcho, ResumeTranscript, TranscriptEntry, harness::AgentSession,
};
use knuth_core::ids::{MessageId, StepId, ToolInvocationId, TurnId};
use knuth_core::{AgentEvent, AgentSubscription, LiveEvent, SessionEvent, ToolArgumentPreview};
use serde::Deserialize;
use serde_json::{Map, Value};
use unicode_width::UnicodeWidthChar;

use crate::config::UserSettings;
use crate::output::{OutputStyle, format_tool_finished, format_tool_running};
use crate::status;
use knuth_kit::policy::CommandApproval;
use tokio::sync::mpsc::Receiver;
mod approval;
mod local;
mod paths;
use approval::{Choice, Review};
pub(crate) use local::{Client, describe_skills};

const SPINNER: [&str; 10] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];
const MAX_INPUT_ROWS: usize = 10;
const MAX_TOOL_ROWS: usize = 3;
const HISTORY_LIMIT: usize = 1000;
/// Same escaping as reedline's `FileBackedHistory`, so the old history file keeps working.
const NEWLINE_ESCAPE: &str = "<\\n>";

mod markdown;
mod menu;
mod view;

use menu::Menu;

const ACCENT: Color = Color::AnsiValue(215);
const MUTED: Color = Color::AnsiValue(245);
const EDGE: Color = Color::AnsiValue(240);

type Line = Vec<StyledContent<String>>;

fn char_width(c: char) -> usize {
    c.width().unwrap_or(0)
}

fn str_width(s: &str) -> usize {
    s.chars().map(char_width).sum()
}

/// Truncates `s` to at most `max` display columns, marking the cut with `…`.
fn fit(s: &str, max: usize) -> String {
    if max == 0 {
        return String::new();
    }
    if str_width(s) <= max {
        return s.to_string();
    }
    let mut out = String::new();
    let mut used = 0;
    for c in s.chars() {
        let w = char_width(c);
        if used + w + 1 > max {
            break;
        }
        used += w;
        out.push(c);
    }
    out.push('…');
    out
}

// ---------------------------------------------------------------------------
// Composer: the multi-line input editor. Pure state, unit-tested.
// ---------------------------------------------------------------------------

const UNDO_LIMIT: usize = 100;

/// Incremental reverse history search (Ctrl+R).
struct Search {
    query: String,
    /// History index of the current match.
    hit: Option<usize>,
    failed: bool,
    saved: (Vec<char>, usize),
}

#[derive(Default)]
struct Composer {
    buf: Vec<char>,
    cursor: usize,
    history: Vec<String>,
    history_pos: Option<usize>,
    draft: String,
    /// Emacs kill buffer; consecutive kills accumulate into it.
    kill_buf: String,
    last_kill: bool,
    /// Consecutive typed characters share one undo step.
    last_insert: bool,
    undo: Vec<(Vec<char>, usize)>,
    search: Option<Search>,
}

impl Composer {
    fn text(&self) -> String {
        self.buf.iter().collect()
    }

    fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }

    fn set_text(&mut self, text: &str) {
        self.buf = text.chars().collect();
        self.cursor = self.buf.len();
    }

    fn clear(&mut self) {
        self.snapshot();
        self.set_text("");
        self.history_pos = None;
    }

    fn take(&mut self) -> String {
        let text = self.text();
        self.set_text("");
        self.history_pos = None;
        self.undo.clear();
        text
    }

    fn snapshot(&mut self) {
        if self.undo.len() == UNDO_LIMIT {
            self.undo.remove(0);
        }
        self.undo.push((self.buf.clone(), self.cursor));
    }

    fn undo(&mut self) {
        if let Some((buf, cursor)) = self.undo.pop() {
            self.buf = buf;
            self.cursor = cursor;
        }
    }

    fn insert(&mut self, text: &str) {
        let chars: Vec<char> = text.chars().collect();
        let n = chars.len();
        self.buf.splice(self.cursor..self.cursor, chars);
        self.cursor += n;
    }

    /// Insert as its own undo step (paste, newline, yank).
    fn insert_step(&mut self, text: &str) {
        self.snapshot();
        self.insert(text);
    }

    fn backspace(&mut self) {
        if self.cursor > 0 {
            self.cursor -= 1;
            self.buf.remove(self.cursor);
        }
    }

    fn delete(&mut self) {
        if self.cursor < self.buf.len() {
            self.buf.remove(self.cursor);
        }
    }

    fn line_start(&self) -> usize {
        self.buf[..self.cursor]
            .iter()
            .rposition(|&c| c == '\n')
            .map_or(0, |i| i + 1)
    }

    fn line_end(&self) -> usize {
        self.buf[self.cursor..]
            .iter()
            .position(|&c| c == '\n')
            .map_or(self.buf.len(), |i| self.cursor + i)
    }

    fn word_left_pos(&self) -> usize {
        let mut i = self.cursor;
        while i > 0 && !self.buf[i - 1].is_alphanumeric() {
            i -= 1;
        }
        while i > 0 && self.buf[i - 1].is_alphanumeric() {
            i -= 1;
        }
        i
    }

    /// Ctrl+W boundary: back to the previous whitespace (unix-word-rubout).
    fn bigword_left_pos(&self) -> usize {
        let mut i = self.cursor;
        while i > 0 && self.buf[i - 1].is_whitespace() {
            i -= 1;
        }
        while i > 0 && !self.buf[i - 1].is_whitespace() {
            i -= 1;
        }
        i
    }

    fn word_right_pos(&self) -> usize {
        let len = self.buf.len();
        let mut i = self.cursor;
        while i < len && !self.buf[i].is_alphanumeric() {
            i += 1;
        }
        while i < len && self.buf[i].is_alphanumeric() {
            i += 1;
        }
        i
    }

    /// Cuts `start..end` into the kill buffer, appending (or prepending, for
    /// backward kills) when the previous command was also a kill.
    fn kill(&mut self, start: usize, end: usize, append: bool) {
        if start >= end {
            return;
        }
        self.snapshot();
        let text: String = self.buf.drain(start..end).collect();
        let backward = end == self.cursor;
        if !append {
            self.kill_buf = text;
        } else if backward {
            self.kill_buf.insert_str(0, &text);
        } else {
            self.kill_buf.push_str(&text);
        }
        self.cursor = start;
        self.last_kill = true;
    }

    fn transpose(&mut self) {
        if self.cursor == 0 || self.buf.len() < 2 {
            return;
        }
        if self.cursor == self.buf.len() {
            self.cursor -= 1;
        }
        self.snapshot();
        self.buf.swap(self.cursor - 1, self.cursor);
        self.cursor += 1;
    }

    /// Alt+U / Alt+L / Alt+C on the word at or after the cursor.
    fn change_case(&mut self, mode: char) {
        let end = self.word_right_pos();
        let start = (self.cursor..end)
            .find(|&i| self.buf[i].is_alphanumeric())
            .unwrap_or(end);
        if start == end {
            return;
        }
        self.snapshot();
        let word: String = self.buf[start..end].iter().collect();
        let changed: Vec<char> = match mode {
            'u' => word.to_uppercase().chars().collect(),
            'l' => word.to_lowercase().chars().collect(),
            _ => {
                let mut chars = word.chars();
                let first = chars.next().into_iter().flat_map(char::to_uppercase);
                first.chain(chars.as_str().to_lowercase().chars()).collect()
            }
        };
        let n = changed.len();
        self.buf.splice(start..end, changed);
        self.cursor = start + n;
    }

    /// Moves to the previous logical line; false when already on the first.
    fn up(&mut self) -> bool {
        let start = self.line_start();
        if start == 0 {
            return false;
        }
        let col = self.cursor - start;
        let prev_start = self.buf[..start - 1]
            .iter()
            .rposition(|&c| c == '\n')
            .map_or(0, |i| i + 1);
        self.cursor = prev_start + col.min(start - 1 - prev_start);
        true
    }

    /// Moves to the next logical line; false when already on the last.
    fn down(&mut self) -> bool {
        let end = self.line_end();
        if end == self.buf.len() {
            return false;
        }
        let col = self.cursor - self.line_start();
        let next_start = end + 1;
        let next_end = self.buf[next_start..]
            .iter()
            .position(|&c| c == '\n')
            .map_or(self.buf.len(), |i| next_start + i);
        self.cursor = next_start + col.min(next_end - next_start);
        true
    }

    fn history_prev(&mut self) {
        if self.history.is_empty() {
            return;
        }
        let pos = match self.history_pos {
            None => {
                self.draft = self.text();
                self.history.len() - 1
            }
            Some(0) => return,
            Some(pos) => pos - 1,
        };
        self.history_pos = Some(pos);
        let text = self.history[pos].clone();
        self.set_text(&text);
    }

    fn history_next(&mut self) {
        match self.history_pos {
            None => {}
            Some(pos) if pos + 1 < self.history.len() => {
                self.history_pos = Some(pos + 1);
                let text = self.history[pos + 1].clone();
                self.set_text(&text);
            }
            Some(_) => {
                self.history_pos = None;
                let draft = std::mem::take(&mut self.draft);
                self.set_text(&draft);
            }
        }
    }

    /// Emacs (readline-style) editing keys. Keys it does not know are ignored.
    fn edit_key(&mut self, key: KeyEvent) {
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        let alt = key.modifiers.contains(KeyModifiers::ALT);
        let append = std::mem::take(&mut self.last_kill);
        let was_insert = std::mem::take(&mut self.last_insert);
        let len = self.buf.len();
        match key.code {
            // Movement
            KeyCode::Char('b') if ctrl => self.cursor = self.cursor.saturating_sub(1),
            KeyCode::Char('f') if ctrl => self.cursor = (self.cursor + 1).min(len),
            KeyCode::Left if ctrl || alt => self.cursor = self.word_left_pos(),
            KeyCode::Right if ctrl || alt => self.cursor = self.word_right_pos(),
            KeyCode::Char('b') if alt => self.cursor = self.word_left_pos(),
            KeyCode::Char('f') if alt => self.cursor = self.word_right_pos(),
            KeyCode::Left => self.cursor = self.cursor.saturating_sub(1),
            KeyCode::Right => self.cursor = (self.cursor + 1).min(len),
            KeyCode::Char('a') if ctrl => self.cursor = self.line_start(),
            KeyCode::Char('e') if ctrl => self.cursor = self.line_end(),
            KeyCode::Home => self.cursor = self.line_start(),
            KeyCode::End => self.cursor = self.line_end(),
            KeyCode::Char('<') if alt => self.cursor = 0,
            KeyCode::Char('>') if alt => self.cursor = len,
            KeyCode::Char('p') if ctrl => {
                if !self.up() {
                    self.history_prev();
                }
            }
            KeyCode::Up => {
                if !self.up() {
                    self.history_prev();
                }
            }
            KeyCode::Char('n') if ctrl => {
                if !self.down() {
                    self.history_next();
                }
            }
            KeyCode::Down => {
                if !self.down() {
                    self.history_next();
                }
            }
            // Kills
            KeyCode::Char('w') if ctrl => self.kill(self.bigword_left_pos(), self.cursor, append),
            KeyCode::Backspace if ctrl || alt => {
                self.kill(self.word_left_pos(), self.cursor, append)
            }
            KeyCode::Char('d') if alt => self.kill(self.cursor, self.word_right_pos(), append),
            KeyCode::Delete if alt => self.kill(self.cursor, self.word_right_pos(), append),
            KeyCode::Char('k') if ctrl => {
                let end = self.line_end();
                let end = if end == self.cursor {
                    (end + 1).min(len)
                } else {
                    end
                };
                self.kill(self.cursor, end, append);
            }
            KeyCode::Char('u') if ctrl => {
                let start = self.line_start();
                let start = if start == self.cursor {
                    start.saturating_sub(1)
                } else {
                    start
                };
                self.kill(start, self.cursor, append);
            }
            KeyCode::Char('y') if ctrl => {
                let text = self.kill_buf.clone();
                self.insert_step(&text);
            }
            // Edits
            KeyCode::Char('h') if ctrl => {
                self.snapshot();
                self.backspace();
            }
            KeyCode::Backspace => {
                self.snapshot();
                self.backspace();
            }
            KeyCode::Char('d') if ctrl => {
                self.snapshot();
                self.delete();
            }
            KeyCode::Delete => {
                self.snapshot();
                self.delete();
            }
            KeyCode::Char('t') if ctrl => self.transpose(),
            KeyCode::Char(c @ ('u' | 'l' | 'c')) if alt => self.change_case(c),
            // Ctrl+_ and Ctrl+/ arrive as Ctrl+7 in legacy terminal encoding.
            KeyCode::Char('z' | '_' | '/' | '7') if ctrl => self.undo(),
            KeyCode::Char(c) if !ctrl && !alt => {
                if !was_insert || c.is_whitespace() {
                    self.snapshot();
                }
                self.insert(&c.to_string());
                self.last_insert = true;
            }
            _ => {}
        }
    }

    fn search_start(&mut self) {
        self.search = Some(Search {
            query: String::new(),
            hit: None,
            failed: false,
            saved: (self.buf.clone(), self.cursor),
        });
    }

    /// Finds the newest entry before `before` containing the query and shows it.
    fn search_from(&mut self, before: usize) {
        let Some(search) = &mut self.search else {
            return;
        };
        if search.query.is_empty() {
            search.hit = None;
            search.failed = false;
            (self.buf, self.cursor) = search.saved.clone();
            return;
        }
        let end = before.min(self.history.len());
        match self.history[..end]
            .iter()
            .rposition(|h| h.contains(&search.query))
        {
            Some(i) => {
                search.hit = Some(i);
                search.failed = false;
                let entry = &self.history[i];
                let at = entry[..entry.find(&search.query).unwrap_or(0)]
                    .chars()
                    .count();
                self.buf = entry.chars().collect();
                self.cursor = at;
            }
            None => search.failed = true,
        }
    }

    /// Handles a key during Ctrl+R search. Returns false when the key ended
    /// the search (accepting the match) and should be processed normally.
    fn search_key(&mut self, key: KeyEvent) -> bool {
        let Some(search) = &mut self.search else {
            return false;
        };
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        let hit = search.hit.unwrap_or(self.history.len());
        match key.code {
            KeyCode::Char('r') if ctrl => self.search_from(hit),
            KeyCode::Char('g') if ctrl => {
                (self.buf, self.cursor) = search.saved.clone();
                self.search = None;
            }
            KeyCode::Esc => {
                (self.buf, self.cursor) = search.saved.clone();
                self.search = None;
            }
            KeyCode::Backspace => {
                search.query.pop();
                self.search_from(self.history.len());
            }
            KeyCode::Char(c) if !ctrl && !key.modifiers.contains(KeyModifiers::ALT) => {
                search.query.push(c);
                self.search_from(hit + 1);
            }
            KeyCode::Enter => self.search = None,
            _ => {
                self.search = None;
                return false;
            }
        }
        true
    }

    /// Wraps the buffer into rows of at most `width` display columns and
    /// returns them with the cursor's (row, column).
    fn layout(&self, width: usize) -> (Vec<String>, (usize, usize)) {
        let width = width.max(2);
        let mut rows = Vec::new();
        let mut row = String::new();
        let mut used = 0;
        let mut cursor = None;
        for (i, &c) in self.buf.iter().enumerate() {
            if c == '\n' {
                if i == self.cursor {
                    cursor = Some((rows.len(), used));
                }
                rows.push(std::mem::take(&mut row));
                used = 0;
                continue;
            }
            let w = char_width(c);
            if used + w > width {
                rows.push(std::mem::take(&mut row));
                used = 0;
            }
            if i == self.cursor {
                cursor = Some((rows.len(), used));
            }
            row.push(c);
            used += w;
        }
        let cursor = cursor.unwrap_or((rows.len(), used));
        rows.push(row);
        (rows, cursor)
    }
}

/// Pasted or file-loaded text for the composer: newlines normalized, tabs
/// expanded, other control chars dropped — the layout assumes every char has
/// a real display width.
fn sanitize_input(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '\r' => {
                if chars.peek() == Some(&'\n') {
                    chars.next();
                }
                out.push('\n');
            }
            '\t' => out.push_str("    "),
            c if c.is_control() && c != '\n' => {}
            c => out.push(c),
        }
    }
    out
}

fn load_history(path: &PathBuf) -> Vec<String> {
    let Ok(text) = std::fs::read_to_string(path) else {
        return Vec::new();
    };
    let mut entries: Vec<String> = text
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| sanitize_input(&line.replace(NEWLINE_ESCAPE, "\n")))
        .collect();
    let excess = entries.len().saturating_sub(HISTORY_LIMIT);
    entries.drain(..excess);
    // Same cap as reedline: rewrite the file once it holds twice the limit.
    if excess > HISTORY_LIMIT {
        let body: String = entries
            .iter()
            .map(|e| format!("{}\n", e.replace('\n', NEWLINE_ESCAPE)))
            .collect();
        let _ = std::fs::write(path, body);
    }
    entries
}

fn append_history(path: &PathBuf, entry: &str) {
    let line = format!("{}\n", entry.replace('\n', NEWLINE_ESCAPE));
    let _ = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .and_then(|mut file| file.write_all(line.as_bytes()));
}

// ---------------------------------------------------------------------------
// Screen: committed lines scroll up; the live region is redrawn at the bottom.
// ---------------------------------------------------------------------------

/// Tracks an in-progress ANSI escape sequence across `push` calls, so a
/// sequence split between two streaming chunks is still dropped whole.
#[derive(Clone, Copy, PartialEq)]
enum Ansi {
    Text,
    Esc,
    Csi,
    Osc,
    /// ESC + intermediate byte(s) (e.g. `ESC ( B`): one final byte follows.
    Charset,
}

struct Screen {
    out: Stdout,
    /// Complete lines not yet printed above the live region.
    committed: Vec<Line>,
    answer: Option<markdown::Answer>,
    /// Streaming text that has not reached a newline; shown on top of the region.
    pending: String,
    pending_color: Color,
    ansi: Ansi,
    /// Row of the cursor inside the drawn region (rows to move up to reach its top).
    cursor_row: u16,
}

impl Screen {
    fn new() -> Self {
        Self {
            out: io::stdout(),
            committed: Vec::new(),
            answer: None,
            pending: String::new(),
            pending_color: Color::Reset,
            ansi: Ansi::Text,
            cursor_row: 0,
        }
    }
    fn echo_user(&mut self, text: &str) {
        let mut echo = String::from("\n");
        for (i, line) in text.lines().enumerate() {
            echo.push_str(if i == 0 { "❯ " } else { "  " });
            echo.push_str(line);
            echo.push('\n');
        }
        echo.push('\n');
        self.block(&echo, ACCENT);
    }

    /// Queues `text` for output. ANSI escape sequences (e.g. colors in tool
    /// output) and other control characters are dropped whole so they neither
    /// corrupt the layout nor show up as `[31m` junk.
    fn push(&mut self, text: &str, color: Color) {
        if !self.pending.is_empty() && color != self.pending_color {
            self.commit_pending();
        }
        self.pending_color = color;
        for c in text.chars() {
            // A char that cannot belong to the sequence in progress (a newline,
            // or output cut off mid-sequence) aborts it, so a malformed
            // sequence never swallows the text after it.
            let consumed = match self.ansi {
                Ansi::Text => false,
                Ansi::Esc => match c {
                    '[' => {
                        self.ansi = Ansi::Csi;
                        true
                    }
                    ']' => {
                        self.ansi = Ansi::Osc;
                        true
                    }
                    ' '..='/' => {
                        self.ansi = Ansi::Charset;
                        true
                    }
                    c if c.is_control() => {
                        self.ansi = Ansi::Text;
                        false
                    }
                    // Two-character sequence (ESC c, ESC 7, …): drop both.
                    _ => {
                        self.ansi = Ansi::Text;
                        true
                    }
                },
                // Parameter/intermediate bytes, then one final byte @-~.
                Ansi::Csi => match c {
                    ' '..='?' => true,
                    '@'..='~' => {
                        self.ansi = Ansi::Text;
                        true
                    }
                    _ => {
                        self.ansi = Ansi::Text;
                        false
                    }
                },
                // OSC ends with BEL or ST (ESC \); the Esc arm eats the `\`.
                Ansi::Osc => match c {
                    '\x07' => {
                        self.ansi = Ansi::Text;
                        true
                    }
                    '\x1b' => {
                        self.ansi = Ansi::Esc;
                        true
                    }
                    c if c.is_control() => {
                        self.ansi = Ansi::Text;
                        false
                    }
                    _ => true,
                },
                Ansi::Charset => match c {
                    ' '..='/' => true,
                    '0'..='~' => {
                        self.ansi = Ansi::Text;
                        true
                    }
                    _ => {
                        self.ansi = Ansi::Text;
                        false
                    }
                },
            };
            if consumed {
                continue;
            }
            match c {
                '\x1b' => self.ansi = Ansi::Esc,
                '\n' => self.commit_pending(),
                '\t' => self.pending.push_str("    "),
                c if c.is_control() => {}
                c => self.pending.push(c),
            }
        }
    }

    // A self-contained tool result or notice may arrive in the middle of
    // streaming text. Keep their pending buffers and ANSI states independent.
    fn block(&mut self, text: &str, color: Color) {
        let mut block = Screen::new();
        block.push(text, color);
        block.end_answer();
        self.committed.extend(block.committed);
    }

    fn commit_pending(&mut self) {
        let line = std::mem::take(&mut self.pending);
        self.committed.push(match &mut self.answer {
            Some(answer) => answer.line(&line),
            None => vec![line.with(self.pending_color)],
        });
    }

    fn end_answer(&mut self) {
        if !self.pending.is_empty() {
            self.commit_pending();
        }
        self.answer = None;
        self.ansi = Ansi::Text;
    }

    // Keep long paragraphs intact in scrollback. While streaming, redraw just
    // the last few rows and leave the Markdown state untouched until commit.
    fn preview(&self, width: usize, limit: usize) -> Vec<Line> {
        if self.pending.is_empty() || limit == 0 {
            return vec![];
        }
        let tail = crate::tail(&self.pending, width * (limit + 1));
        let spans = match self.answer.clone() {
            Some(mut answer) if tail.len() == self.pending.len() => answer.line(tail),
            _ => vec![tail.to_owned().with(self.pending_color)],
        };
        let mut rows = vec![];
        let mut line = Line::new();
        let mut used = 0;
        for span in spans {
            let mut part = String::new();
            for c in span.content().chars() {
                let w = char_width(c);
                if used + w > width {
                    if !part.is_empty() {
                        line.push(span.style().apply(std::mem::take(&mut part)));
                    }
                    rows.push(std::mem::take(&mut line));
                    used = 0;
                }
                if w <= width {
                    part.push(c);
                    used += w;
                }
            }
            if !part.is_empty() {
                line.push(span.style().apply(part));
            }
        }
        rows.push(line);
        rows.drain(..rows.len().saturating_sub(limit));
        rows
    }

    /// Ctrl+L: clear the visible screen; the region is redrawn at the top.
    fn clear_all(&mut self) {
        let _ = queue!(self.out, Clear(ClearType::All), cursor::MoveTo(0, 0));
        self.cursor_row = 0;
    }

    fn erase_region(&mut self) -> io::Result<()> {
        queue!(self.out, cursor::MoveToColumn(0))?;
        if self.cursor_row > 0 {
            queue!(self.out, cursor::MoveUp(self.cursor_row))?;
        }
        queue!(self.out, Clear(ClearType::FromCursorDown))?;
        self.cursor_row = 0;
        Ok(())
    }

    fn flush_committed(&mut self) -> io::Result<()> {
        for line in self.committed.drain(..) {
            for span in line {
                queue!(self.out, PrintStyledContent(span))?;
            }
            queue!(self.out, crossterm::style::Print("\r\n"))?;
        }
        Ok(())
    }

    /// Flush committed lines and redraw the live region (including preview),
    /// leaving the terminal cursor at `cursor` (row, col) within `region`.
    fn draw(&mut self, region: &[Line], cursor: (usize, usize)) -> io::Result<()> {
        queue!(self.out, BeginSynchronizedUpdate)?;
        self.erase_region()?;
        self.flush_committed()?;

        for (i, line) in region.iter().enumerate() {
            if i > 0 {
                queue!(self.out, PrintStyledContent("\r\n".to_string().reset()))?;
            }
            for span in line {
                queue!(self.out, PrintStyledContent(span.clone()))?;
            }
        }
        let last = region.len().saturating_sub(1);
        let target = cursor.0;
        if last > target {
            queue!(self.out, cursor::MoveUp((last - target) as u16))?;
        }
        queue!(self.out, cursor::MoveToColumn(cursor.1 as u16))?;
        self.cursor_row = target as u16;
        queue!(self.out, EndSynchronizedUpdate)?;
        self.out.flush()
    }

    /// Removes the live region and prints whatever is left, for exit.
    fn finish(&mut self) -> io::Result<()> {
        if !self.pending.is_empty() {
            self.commit_pending();
        }
        self.erase_region()?;
        self.flush_committed()?;
        self.out.flush()
    }
}

/// Raw mode + bracketed paste (+ kitty key disambiguation for Shift+Enter),
/// undone on drop.
struct TermGuard {
    enhanced: bool,
}

impl TermGuard {
    fn enter() -> io::Result<Self> {
        let prev = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            restore_terminal(true);
            prev(info);
        }));
        terminal::enable_raw_mode()?;
        let enhanced = terminal::supports_keyboard_enhancement().unwrap_or(false);
        let mut out = io::stdout();
        execute!(out, EnableBracketedPaste)?;
        if enhanced {
            execute!(
                out,
                PushKeyboardEnhancementFlags(KeyboardEnhancementFlags::DISAMBIGUATE_ESCAPE_CODES)
            )?;
        }
        Ok(Self { enhanced })
    }
}

fn restore_terminal(enhanced: bool) {
    let mut out = io::stdout();
    if enhanced {
        let _ = execute!(out, PopKeyboardEnhancementFlags);
    }
    let _ = execute!(out, DisableBracketedPaste, cursor::Show);
    let _ = terminal::disable_raw_mode();
}

impl Drop for TermGuard {
    fn drop(&mut self) {
        restore_terminal(self.enhanced);
    }
}

// ---------------------------------------------------------------------------
// App: chat state, key handling, agent event rendering.
// ---------------------------------------------------------------------------

enum ToolRow {
    Other {
        id: ToolInvocationId,
        started: Instant,
        label: String,
        arguments: Map<String, Value>,
    },
    Command {
        id: ToolInvocationId,
        label: String,
        started: Instant,
        snapshot: String,
    },
}

struct Turn {
    id: TurnId,
    started: Instant,
    thinking: bool,
    finished: usize,
    step: Option<StepId>,
    drafts: Vec<ToolArgumentPreview>,
    tools: Vec<ToolRow>,
    cancel_requested: bool,
}

enum Action {
    None,
    Submit(String),
    Cancel,
    Exit,
}

struct App {
    ask: bool,
    review: Option<(CommandApproval, Review)>,
    style: OutputStyle,
    model: String,
    policy: String,
    provider: String,
    cwd: String,
    turns: usize,
    menu: Menu,
    last_tool: Option<String>,
    composer: Composer,
    paths: Option<paths::Menu>,
    history_file: Option<PathBuf>,
    turn: Option<Turn>,
    // Display only. The actor owns dispatch and determines the turn boundaries.
    queued: Vec<InputEcho>,
    // Older than all local submissions. Never preview or target these on Ctrl+C.
    restored: Vec<InputEcho>,
    exit_armed: bool,
    screen: Screen,
}

impl App {
    // Approval requests travel independently of the event stream. Wait for
    // the matching turn before displaying or accepting an answer.
    fn reviewing(&self) -> bool {
        self.review.as_ref().is_some_and(|(req, _)| {
            self.turn
                .as_ref()
                .is_some_and(|turn| turn.id == req.key().turn_id && !turn.cancel_requested)
        })
    }

    fn review_key(&mut self, key: KeyEvent) -> Action {
        let Some((_, prompt)) = &mut self.review else {
            return Action::None;
        };
        match prompt.key(key) {
            Choice::Wait => Action::None,
            Choice::Interrupt => Action::Cancel,
            Choice::Answer(allow) => {
                let (req, _) = self.review.take().unwrap();
                let id = req.key().invocation_id;
                let name = req.call().name.clone();
                if req.respond(allow) && allow {
                    self.screen.push(
                        &format!("Allowed once · {name} {}\n", id.short()),
                        Color::DarkGrey,
                    );
                    if let Some(turn) = &mut self.turn {
                        for row in &mut turn.tools {
                            if let ToolRow::Command {
                                id: row_id,
                                started,
                                ..
                            } = row
                                && *row_id == id
                            {
                                *started = Instant::now();
                            }
                        }
                    }
                }
                Action::None
            }
        }
    }

    fn on_key(&mut self, key: KeyEvent) -> Action {
        if self.reviewing() {
            return self.review_key(key);
        }
        if key.kind == KeyEventKind::Release {
            return Action::None;
        }
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        let alt = key.modifiers.contains(KeyModifiers::ALT);
        let shift = key.modifiers.contains(KeyModifiers::SHIFT);
        let exit_armed = std::mem::take(&mut self.exit_armed);
        let c = &mut self.composer;
        if paths::Menu::key(&mut self.paths, key.code, c) {
            return Action::None;
        }
        if c.search.is_some() && c.search_key(key) {
            return Action::None;
        }
        if self.menu.key(key, c) {
            return Action::None;
        }
        match key.code {
            KeyCode::Char('c') if ctrl => {
                if self.turn.is_some() {
                    return Action::Cancel;
                }
                if !c.is_empty() {
                    c.clear();
                } else if exit_armed {
                    return Action::Exit;
                } else {
                    self.exit_armed = true;
                }
            }
            KeyCode::Char('d') if ctrl && c.is_empty() => return Action::Exit,
            KeyCode::Char('r') if ctrl => c.search_start(),
            KeyCode::Char('l') if ctrl => self.screen.clear_all(),
            KeyCode::Esc if c.buf == ['?'] => c.clear(),
            KeyCode::Enter if c.buf == ['?'] && !shift && !alt => {
                c.take();
                return Action::Submit("/help".into());
            }
            KeyCode::Esc if self.turn.is_some() => return Action::Cancel,
            KeyCode::Char('o') if ctrl => {
                self.toggle_style();
                return Action::None;
            }
            KeyCode::Tab => self.paths = paths::Menu::start(c, false),
            KeyCode::Enter if shift || alt => c.insert_step("\n"),
            KeyCode::Char('j') if ctrl => c.insert_step("\n"),
            KeyCode::Enter => {
                if c.cursor > 0 && c.buf[c.cursor - 1] == '\\' {
                    c.backspace();
                    c.insert_step("\n");
                } else if !c.text().trim().is_empty() {
                    self.menu = Menu::default();
                    let text = c.take();
                    if c.history.last() != Some(&text) {
                        c.history.push(text.clone());
                        if let Some(path) = &self.history_file {
                            append_history(path, &text);
                        }
                    }
                    return Action::Submit(text);
                }
            }
            _ => {
                c.edit_key(key);
                if matches!(
                    key.code,
                    KeyCode::Char(_) | KeyCode::Backspace | KeyCode::Delete
                ) && !ctrl
                    && !alt
                    && c.buf[..c.cursor]
                        .iter()
                        .rev()
                        .take(257)
                        .any(|&ch| ch == '@')
                {
                    self.paths = paths::Menu::start(c, true);
                }
            }
        }
        self.menu.update(c);
        Action::None
    }

    fn toggle_style(&mut self) {
        self.style = match self.style {
            OutputStyle::Concise => OutputStyle::Default,
            OutputStyle::Default => OutputStyle::Concise,
        };
    }

    // Dispatch can race a withdrawal. Never recreate an already consumed message.
    fn recall(&mut self, withdrawn: bool) {
        if withdrawn && let Some(input) = self.queued.pop() {
            self.composer.set_text(&input.text);
        } else {
            self.screen
                .block("Already dispatched. Nothing withdrawn.", MUTED);
        }
    }

    // Only this run's queue can be recalled. Earlier inputs can still be
    // dispatched on the next submission, even though the editor is idle.
    fn show_restored_inputs(&mut self) {
        self.screen.block(
            &format!(
                "Pending inputs: {} (not started)\n\
                 Sending a message may run earlier inputs. Start a new chat to avoid this.\n\
                 /dequeue only works for messages queued in this run.",
                self.restored.len()
            ),
            Color::Yellow,
        );
    }

    fn discard_inputs(&mut self, ids: &[MessageId]) {
        for inputs in [&mut self.restored, &mut self.queued] {
            inputs.retain(|input| !ids.contains(&input.id));
        }
    }

    fn show_tool(&mut self, name: &str, outcome: &knuth_core::ToolOutcome, summary: &str) {
        let (mark, color) = if outcome.is_success() {
            ("✓", Color::Green)
        } else {
            ("✕", Color::Red)
        };
        self.screen
            .block(&format!("{mark} {name} [{outcome:?}]"), color);
        for line in summary.lines() {
            let color = if !outcome.is_success() {
                Color::Red
            } else if knuth_agent::is_file_mutation(name) && line.starts_with('+') {
                Color::Green
            } else if knuth_agent::is_file_mutation(name) && line.starts_with('-') {
                Color::Red
            } else {
                MUTED
            };
            self.screen.block(&format!("  {line}"), color);
        }
    }

    // History goes directly to scrollback, never through live turn/queue handling.
    fn render_transcript(&mut self, transcript: ResumeTranscript) {
        self.screen
            .push("── Previous conversation ──\n", Color::DarkGrey);
        for entry in transcript.entries {
            match entry {
                TranscriptEntry::TurnInputs {
                    start_seq,
                    originals,
                } => {
                    for text in &originals {
                        self.screen.echo_user(text);
                    }
                    if transcript.unconfirmed_turn_starts.contains(&start_seq) {
                        if originals.is_empty() {
                            self.screen.push(
                                &format!("(Turn at event #{start_seq}: end unconfirmed)\n"),
                                Color::DarkYellow,
                            );
                        } else {
                            self.screen
                                .push("(No confirmed end for this turn)\n", Color::DarkYellow);
                        }
                    }
                }
                TranscriptEntry::ModelStepCancelled => {
                    self.screen
                        .push("(Model step cancelled)\n", Color::DarkGrey);
                }
                TranscriptEntry::ModelStepFailed => {
                    self.screen.push("(Model step failed)\n", Color::Red);
                }
                TranscriptEntry::Assistant { text, truncated } => {
                    self.screen.answer = Some(markdown::Answer::default());
                    self.screen.push(&text, Color::Reset);
                    self.screen.end_answer();
                    if truncated {
                        self.screen.push("(truncated)\n", Color::DarkGrey);
                    }
                }
                TranscriptEntry::Tool {
                    name,
                    outcome,
                    summary,
                } => {
                    self.show_tool(&name, &outcome, &summary);
                }
            }
        }
        self.restored = transcript.pending;
        if !self.restored.is_empty() {
            self.show_restored_inputs();
        }
        self.screen.push("── Resumed ──\n", Color::DarkGrey);
    }

    fn busy(&self) -> bool {
        self.turn.is_some() || !self.queued.is_empty()
    }

    fn on_agent_event(&mut self, event: &SessionEvent) {
        match event {
            SessionEvent::Live(event) => self.on_live(event),
            SessionEvent::Durable(stored) => match &stored.event {
                AgentEvent::AgentTurnStarted {
                    turn_id,
                    trigger_message_ids,
                    ..
                } => {
                    // Echo each original submission exactly once, in acceptance order.
                    for inputs in [&mut self.restored, &mut self.queued] {
                        for input in inputs.extract_if(.., |p| trigger_message_ids.contains(&p.id))
                        {
                            self.screen.echo_user(&input.text);
                        }
                    }
                    self.turns += 1;
                    self.turn = Some(Turn {
                        id: *turn_id,
                        started: Instant::now(),
                        thinking: false,
                        finished: 0,
                        step: None,
                        drafts: Vec::new(),
                        tools: Vec::new(),
                        cancel_requested: false,
                    });
                }
                AgentEvent::ModelStepStarted { step_id, .. } => {
                    if let Some(turn) = &mut self.turn {
                        turn.step = Some(*step_id);
                        turn.drafts.clear();
                    }
                }
                AgentEvent::ModelStepEnded {
                    step_id, reason, ..
                } => {
                    if let Some(turn) = &mut self.turn
                        && turn.step == Some(*step_id)
                    {
                        self.screen.end_answer();
                        if matches!(reason, knuth_core::ModelStepEndReason::Length) {
                            self.screen.push("(truncated)\n", Color::DarkGrey);
                        }
                        turn.thinking = false;
                        turn.step = None;
                        turn.drafts.clear();
                    }
                }
                AgentEvent::PendingInputWithdrawn { message_id } => {
                    self.discard_inputs(&[*message_id]);
                }
                AgentEvent::ToolExecutionRequested {
                    invocation_id,
                    tool_name,
                    arguments,
                    ..
                } => {
                    if let Some(turn) = &mut self.turn {
                        let started = Instant::now();
                        let id = *invocation_id;
                        if crate::output::waits_for_receipt(tool_name) {
                            turn.tools.push(ToolRow::Command {
                                id,
                                started,
                                label: crate::output::command_label(tool_name, id, arguments),
                                snapshot: String::new(),
                            });
                        } else {
                            let label =
                                format_tool_running(OutputStyle::Concise, tool_name, arguments);
                            turn.tools.push(ToolRow::Other {
                                id,
                                started,
                                label: crate::output::preview_line(&label, 128),
                                arguments: arguments.clone(),
                            });
                        }
                    }
                }
                AgentEvent::ToolResultReceived {
                    invocation_id,
                    tool_name,
                    outcome,
                    content,
                    ..
                } => {
                    let row = self.turn.as_mut().and_then(|turn| {
                        turn.finished += 1;
                        let index = turn.tools.iter().position(|row| match row {
                            ToolRow::Other { id, .. } | ToolRow::Command { id, .. } => {
                                id == invocation_id
                            }
                        })?;
                        Some(turn.tools.remove(index))
                    });
                    let mut args = Map::new();
                    let elapsed = match row {
                        Some(ToolRow::Command {
                            started, snapshot, ..
                        }) if !snapshot.is_empty() => Some(started.elapsed()),
                        Some(ToolRow::Other {
                            arguments, started, ..
                        }) => {
                            args = arguments;
                            Some(started.elapsed())
                        }
                        _ => None,
                    };
                    let elapsed = elapsed
                        .map(|d| {
                            if d.as_secs() == 0 {
                                format!("  ·  {}ms", d.as_millis())
                            } else {
                                format!("  ·  {:.1}s", d.as_secs_f32())
                            }
                        })
                        .unwrap_or_default();
                    // Keep the shared, bounded receipt for file mutations and commands.
                    // Only the durable outcome can show a successful change.
                    if let Some(summary) = knuth_agent::committed_tool_summary(
                        *invocation_id,
                        tool_name,
                        outcome,
                        content,
                    ) {
                        self.show_tool(tool_name, outcome, &summary);
                        self.last_tool = Some(format!("{tool_name} [{outcome:?}]\n{summary}"));
                    } else {
                        let heading = format_tool_running(self.style, tool_name, &args);
                        let body = if self.style == OutputStyle::Concise {
                            crate::output::concise_body(tool_name, content)
                        } else {
                            content.clone()
                        };
                        let (mark, color) = if outcome.is_success() {
                            ("✓", Color::Green)
                        } else {
                            ("✕", Color::Red)
                        };
                        self.screen
                            .block(&format!("{mark} {heading}{elapsed}"), color);
                        self.screen.block(
                            &body,
                            if !outcome.is_success() {
                                Color::Red
                            } else if self.style == OutputStyle::Concise {
                                MUTED
                            } else {
                                Color::Reset
                            },
                        );
                        self.last_tool = Some(format_tool_finished(
                            OutputStyle::Default,
                            tool_name,
                            &args,
                            content,
                        ));
                    }
                }
                AgentEvent::ErrorOccurred { message, details } => {
                    if crate::output::redundant_tool_error(details) {
                        return;
                    }
                    if let Some(details) = details
                        && let Ok(failure) = DispatchFailure::deserialize(details)
                    {
                        self.discard_inputs(&failure.message_ids);
                    }
                    self.screen.block(&format!("✕ {message}"), Color::Red);
                }
                AgentEvent::AgentTurnEnded { turn_id } => {
                    if let Some(turn) = self.turn.take_if(|turn| turn.id == *turn_id) {
                        self.screen.end_answer();
                        let elapsed = turn.started.elapsed().as_secs();
                        let count = turn.finished;
                        let label = if turn.cancel_requested {
                            "Interrupted"
                        } else {
                            "Elapsed"
                        };
                        if elapsed >= 2 || count > 0 || turn.cancel_requested {
                            let mut summary = format!("  {label} {elapsed}s");
                            if count > 0 {
                                summary.push_str(&format!(
                                    "  ·  {count} tool call{}",
                                    if count == 1 { "" } else { "s" }
                                ));
                            }
                            self.screen.block(&summary, MUTED);
                        }
                    }
                }
                _ => {}
            },
        }
    }

    fn on_live(&mut self, event: &LiveEvent) {
        match event {
            LiveEvent::AssistantMessageTextStarted { .. } => {
                self.screen.end_answer();
                self.screen.answer = Some(markdown::Answer::default());
            }
            LiveEvent::AssistantMessageTextDelta { delta, .. } => {
                self.screen.answer.get_or_insert_default();
                self.screen.push(delta, Color::Reset);
            }
            LiveEvent::AssistantMessageTextCompleted { .. } => self.screen.end_answer(),
            LiveEvent::AssistantMessageThinkingStarted { .. }
            | LiveEvent::AssistantMessageThinkingDelta { .. } => {
                if let Some(turn) = &mut self.turn {
                    turn.thinking = true;
                }
            }
            LiveEvent::AssistantMessageThinkingCompleted { content, .. } => {
                if let Some(turn) = &mut self.turn {
                    turn.thinking = false;
                }
                if self.style == OutputStyle::Default && !content.is_empty() {
                    self.screen.block(&format!("Thinking\n{content}"), MUTED);
                }
            }
            LiveEvent::ToolArgumentPreviews { step_id, previews } => {
                if let Some(turn) = &mut self.turn
                    && turn.step == Some(*step_id)
                    && !turn.cancel_requested
                {
                    turn.drafts.clone_from(previews);
                }
            }
            // Tool rows follow committed invocation IDs, including duplicate model IDs.
            LiveEvent::ToolExecutionStarted { .. } | LiveEvent::ToolExecutionEnded { .. } => {}
            LiveEvent::ToolExecutionUpdated {
                invocation_id,
                snapshot,
                ..
            } => {
                if let Some(turn) = &mut self.turn
                    && !turn.cancel_requested
                {
                    for tool in &mut turn.tools {
                        if let ToolRow::Command {
                            id,
                            snapshot: current,
                            ..
                        } = tool
                            && id == invocation_id
                        {
                            current.clone_from(snapshot);
                            break;
                        }
                    }
                }
            }
        }
    }

    fn draw(&mut self) -> io::Result<()> {
        let (w, h) = terminal::size()?;
        if self.review.as_ref().is_some_and(|(req, _)| !req.pending()) {
            self.review = None;
        }
        let (region, cursor) = if self.reviewing() {
            self.review.as_mut().unwrap().1.draw(w as usize, h as usize)
        } else {
            self.region(w as usize, h as usize)
        };
        self.screen.draw(&region, cursor)
    }
}

pub async fn run(
    session: &mut AgentSession,
    subscription: &mut AgentSubscription,
    settings: &UserSettings,
    transcript: Option<ResumeTranscript>,
    osc_resume_reported: bool,
    client: Client,
) -> Result<()> {
    let Client {
        mut approvals,
        tools,
        skills,
    } = client;
    let mut usage = session.usage_at_open;
    let history_file = crate::config::default_history_file().ok();
    let mut app = App {
        ask: approvals.is_some(),
        review: None,
        paths: None,
        style: settings.output_style,
        model: crate::output::preview_line(&settings.base.model.id, 120),
        policy: settings.base.policy_mode.as_str().into(),
        provider: crate::output::preview_line(&settings.base.model.provider.0, 80),
        cwd: crate::output::preview_line(&std::env::current_dir()?.display().to_string(), 512),
        turns: usize::from(transcript.is_some()),
        menu: Menu::default(),
        last_tool: None,
        composer: Composer {
            history: history_file.as_ref().map(load_history).unwrap_or_default(),
            ..Composer::default()
        },
        history_file,
        turn: None,
        queued: Vec::new(),
        restored: Vec::new(),
        exit_armed: false,
        screen: Screen::new(),
    };
    let (width, height) = terminal::size()?;
    app.screen
        .committed
        .extend(app.banner(width as usize, height as usize));
    if app.ask {
        app.screen.push(
            "Ask mode · file edits allowed · Bash and Python require approval\n",
            Color::DarkGrey,
        );
    }

    if let Some(history) = transcript {
        app.render_transcript(history);
    }

    let guard = TermGuard::enter()?;
    status::report("idle");
    let mut outcome = "idle";
    let mut events = EventStream::new();
    let mut request_number = 0;
    let mut tick = tokio::time::interval(Duration::from_millis(80));
    tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

    let result: Result<()> = async {
        let mut redraw = true;
        loop {
            // An accepted input can precede its start (or dispatch failure).
            // Avoid an idle flash or targeting Ctrl+C without a known turn ID.
            let awaiting_start = app.turn.is_none() && !app.queued.is_empty();
            if !awaiting_start && redraw {
                app.draw()?;
            }
            redraw = true;
            let action = tokio::select! {
                event = events.next(), if !awaiting_start => {
                    if !app.busy() && outcome != "idle"
                        && matches!(&event, Some(Ok(Event::Key(key))) if key.kind != KeyEventKind::Release)
                    {
                        outcome = "idle";
                        status::report(outcome);
                    }
                    match event {
                        None => anyhow::bail!("terminal input stream closed"),
                        Some(Err(err)) => return Err(err.into()),
                        Some(Ok(Event::Paste(_))) if app.reviewing() => Action::None,
                        Some(Ok(Event::Key(key))) => app.on_key(key),
                        Some(Ok(Event::Paste(text))) => {
                            app.paths = None;
                            app.menu = Menu::default();
                            app.composer.search = None;
                            app.composer.insert_step(&sanitize_input(&text));
                            Action::None
                        }
                        // ponytail: on resize we just redraw; terminals that reflow
                        // the old region may leave a stale copy above it.
                        Some(Ok(_)) => Action::None,
                    }
                },
                request = async { approvals.as_mut().unwrap().recv().await },
                    if approvals.is_some() && app.review.is_none() => {
                    if let Some(request) = request {
                        request_number += 1;
                        let prompt = Review::new(&request, request_number);
                        app.paths = None;
                        app.menu = Menu::default();
                        app.review = Some((request, prompt));
                    } else {
                        approvals = None;
                    }
                    Action::None
                }
                event = subscription.next() => {
                    let Some(event) = event else {
                        anyhow::bail!("event stream closed unexpectedly");
                    };
                    status::observe(&event, &mut outcome);
                    if let Some(stored) = event.as_durable() {
                        usage.observe(&stored.event);
                    }
                    let was_busy = app.busy();
                    let cancelled = app.turn.as_ref().is_some_and(|turn| turn.cancel_requested);
                    // Coalesce streaming deltas at the spinner cadence. Approval
                    // prompts, keyboard input and durable events repaint immediately.
                    redraw = !matches!(event, SessionEvent::Live(
                        LiveEvent::AssistantMessageTextDelta { .. } |
                        LiveEvent::AssistantMessageThinkingDelta { .. }
                    ));
                    app.on_agent_event(&event);
                    if was_busy && !app.busy() {
                        if cancelled {
                            outcome = "idle";
                        }
                        status::report(outcome);
                    }
                    Action::None
                }
                _ = paths::Menu::resolve(&mut app.paths) => Action::None,
                _ = tick.tick(), if app.turn.is_some() => Action::None,
            };
            match action {
                Action::None => {}
                Action::Exit => return Ok(()),
                Action::Cancel => {
                    let Some(turn) = &mut app.turn else { continue };
                    if turn.cancel_requested {
                        app.screen.end_answer();
                        app.screen.push("force quit\n", Color::Red);
                        let _ = app.screen.finish();
                        restore_terminal(guard.enhanced); // exit() skips Drop
                        status::report("idle");
                        if osc_resume_reported { crate::clear_resume(); }
                        std::process::exit(130);
                    }
                    let ids = app.queued.iter().map(|input| input.id).collect();
                    match session.interrupt(turn.id, ids).await {
                        Ok(matched) => {
                            turn.cancel_requested = matched;
                            if matched {
                                turn.drafts.clear();
                            }
                        }
                        Err(err) => app.screen.push(&format!("Interrupt failed: {err}\n"), Color::Red),
                    }
                }
                Action::Submit(text) => match text.trim() {
                    "/exit" | "/quit" => return Ok(()),
                    "/help" => app.help(),
                    "/status" => {
                        app.screen.block(&local::status(settings, &app.cwd, session.id, app.style), Color::Cyan);
                        app.screen.block(&local::usage(usage), MUTED);
                    }
                    "/usage" => app.screen.block(&local::usage(usage), Color::Cyan),
                    "/tools" => app.screen.block(&tools, Color::Cyan),
                    "/skills" => app.screen.block(&skills, Color::Cyan),
                    "/clear" => app.screen.clear_all(),
                    "/style" => app.toggle_style(),
                    "/last" => app.screen.block(
                        app.last_tool.as_deref().unwrap_or("No completed tools in this run."),
                        Color::Reset,
                    ),
                    "/dequeue" => {
                        if let Some(input) = app.queued.last() {
                            let result = session.withdraw_pending_input(input.id).await;
                            match result {
                                Ok(withdrawn) => app.recall(withdrawn),
                                Err(err) => app.screen.block(&format!("Withdrawal failed: {err}"), Color::Red),
                            }
                        } else if !app.restored.is_empty() {
                            app.show_restored_inputs();
                        } else {
                            app.screen.block("The queue is empty.", MUTED);
                        }
                    }
                    _ => {
                        let id = session.submit_input(text.clone(), vec![]).await?;
                        if !app.busy() {
                            outcome = "done";
                            status::report("working");
                        }
                        app.queued.push(InputEcho { id, text });
                    }
                },
            }
        }
    }
    .await;

    let _ = app.screen.finish();
    if result.is_ok() {
        status::report("clear");
    }
    drop(guard);
    result
}

#[cfg(test)]
mod interaction_tests;

#[cfg(test)]
mod tests {
    use super::*;

    fn plain(line: &Line) -> String {
        line.iter().map(|span| span.content().as_str()).collect()
    }

    pub(super) fn queued_app(ids: &[MessageId]) -> App {
        App {
            ask: false,
            review: None,
            paths: None,
            style: OutputStyle::default(),
            model: "test".into(),
            policy: "auto".into(),
            provider: "provider".into(),
            cwd: "/work".into(),
            menu: Menu::default(),
            turns: 0,
            last_tool: None,
            composer: Composer::default(),
            history_file: None,
            turn: None,
            restored: Vec::new(),
            queued: ids
                .iter()
                .enumerate()
                .map(|(n, &id)| InputEcho {
                    id,
                    text: format!("M{}", n + 1),
                })
                .collect(),
            exit_armed: false,
            screen: Screen::new(),
        }
    }

    pub(super) fn durable(event: AgentEvent) -> SessionEvent {
        SessionEvent::Durable(knuth_core::StoredEvent::new(event, 0, None).unwrap())
    }

    #[test]
    fn live_step_reports_truncation_even_without_text() {
        let mut app = queued_app(&[]);
        app.on_agent_event(&durable(AgentEvent::AgentTurnStarted {
            submission: None,
            turn_id: TurnId::new(),
            trigger_message_ids: vec![],
            content: serde_json::from_value(serde_json::json!("go")).unwrap(),
        }));
        let step_id = StepId::new();
        app.on_agent_event(&durable(AgentEvent::ModelStepStarted {
            step_id,
            context: None,
        }));
        app.on_agent_event(&durable(AgentEvent::ModelStepEnded {
            step_id,
            reason: knuth_core::ModelStepEndReason::Length,
            assistant_message: None,
        }));
        assert!(
            app.screen
                .committed
                .iter()
                .any(|line| plain(line).contains("truncated"))
        );
    }

    #[test]
    fn preview_only_appears_in_the_active_step_live_region() {
        use knuth_core::ModelStepEndReason;
        let mut app = queued_app(&[]);
        app.on_agent_event(&durable(AgentEvent::AgentTurnStarted {
            submission: None,
            turn_id: TurnId::new(),
            trigger_message_ids: vec![],
            content: serde_json::from_value(serde_json::json!("go")).unwrap(),
        }));
        let step_id = StepId::new();
        let draft = SessionEvent::Live(LiveEvent::ToolArgumentPreviews {
            step_id,
            previews: vec![ToolArgumentPreview {
                content_index: 0,
                tool_name: "write_file".into(),
                argument_bytes: 420,
                path: Some("a.html".into()),
                snippet: Some("界\n\u{1b}]0;title\u{7}\u{202e}".into()),
            }],
        });
        let rows = |app: &App| {
            app.region(60, 20)
                .0
                .into_iter()
                .flatten()
                .map(|span| span.content().clone())
                .collect::<String>()
        };
        app.on_agent_event(&durable(AgentEvent::ModelStepStarted {
            step_id,
            context: None,
        }));
        app.on_agent_event(&draft);
        let live = rows(&app);
        assert!(live.contains("Preparing write_file") && live.contains("420 B args"));
        assert!(live.contains("a.html") && live.contains("界"));
        assert!(!live.contains(['\x1b', '\n', '\x07', '\u{202e}']));
        assert!(app.screen.committed.is_empty() && app.screen.pending.is_empty());
        app.on_agent_event(&durable(AgentEvent::ModelStepEnded {
            step_id,
            reason: ModelStepEndReason::Error("broken".into()),
            assistant_message: None,
        }));
        assert!(!rows(&app).contains("a.html"));
        app.on_agent_event(&durable(AgentEvent::ModelStepStarted {
            step_id: StepId::new(),
            context: None,
        }));
        app.on_agent_event(&draft);
        assert!(!rows(&app).contains("a.html"));
    }

    #[test]
    fn bash_rows_use_invocations_and_only_receipts_reach_scrollback() {
        let mut app = queued_app(&[]);
        app.on_agent_event(&durable(AgentEvent::AgentTurnStarted {
            submission: None,
            turn_id: TurnId::new(),
            trigger_message_ids: vec![],
            content: serde_json::from_value(serde_json::json!("go")).unwrap(),
        }));
        let step_id = StepId::new();
        let a = ToolInvocationId::new();
        let b = ToolInvocationId::new();
        for id in [a, b] {
            app.on_agent_event(&durable(AgentEvent::ToolExecutionRequested {
                invocation_id: id,
                step_id,
                tool_call_id: "same".into(),
                tool_name: "bash".into(),
                arguments: serde_json::json!({"command":"run"})
                    .as_object()
                    .unwrap()
                    .clone(),
            }));
        }
        let progress = |invocation_id, s: &str| {
            SessionEvent::Live(LiveEvent::ToolExecutionUpdated {
                step_id,
                invocation_id,
                tool_call_id: "same".into(),
                snapshot: format!("stdout: {s}\nstderr: "),
            })
        };
        let rows = |app: &App| {
            app.region(90, 30)
                .0
                .into_iter()
                .flatten()
                .map(|span| span.content().clone())
                .collect::<String>()
        };
        assert!(!rows(&app).contains("Running"));
        app.on_agent_event(&progress(b, ""));
        assert!(rows(&app).contains("Running"));
        app.on_agent_event(&progress(b, "second"));
        app.on_agent_event(&progress(a, "first\x1b\u{202e}"));
        let live = rows(&app);
        assert!(live.find("first").unwrap() < live.find("second").unwrap());
        assert!(!live.contains(['\x1b', '\u{202e}']));
        app.on_agent_event(&SessionEvent::Live(LiveEvent::ToolExecutionEnded {
            step_id,
            tool_call_id: "same".into(),
            tool_name: "bash".into(),
            result: "uncommitted".into(),
        }));
        assert!(app.screen.committed.is_empty());
        app.on_agent_event(&durable(AgentEvent::ToolResultReceived {
            invocation_id: b,
            tool_call_id: "same".into(),
            tool_name: "bash".into(),
            outcome: knuth_core::ToolOutcome::Error,
            content: "committed".into(),
        }));
        app.on_agent_event(&progress(b, "late"));
        let live = rows(&app);
        assert!(live.contains("first") && !live.contains("second") && !live.contains("late"));
        assert_eq!(app.screen.committed.len(), 2);
        assert!(plain(&app.screen.committed[0]).contains("bash [Error]"));
        assert!(plain(&app.screen.committed[1]).ends_with(" committed"));
        app.turn.as_mut().unwrap().cancel_requested = true;
        app.on_agent_event(&progress(a, "more"));
        let live = rows(&app);
        assert!(!live.contains("first") && !live.contains("more"));
    }

    #[test]
    fn local_command_completion_never_submits_or_alters_a_path() {
        let mut app = queued_app(&[]);
        for (text, expected) in [
            ("/st", "/status"),
            ("/s", "/s"),
            ("/tmp/log", "/tmp/log"),
            ("hello /st", "hello /st"),
        ] {
            app.composer.set_text(text);
            assert!(matches!(app.on_key(KeyCode::Tab.into()), Action::None));
            assert_eq!(app.composer.text(), expected);
        }
        assert!(local::usage(Default::default()).contains("unavailable"));
        app.help();
        assert!(
            app.screen
                .committed
                .iter()
                .any(|l| plain(l).contains("/skills"))
        );
    }

    #[test]
    fn ask_python_denial_appears_once_only_after_commit() {
        let mut app = queued_app(&[]);
        app.ask = true;
        app.on_agent_event(&durable(AgentEvent::AgentTurnStarted {
            submission: None,
            turn_id: TurnId::new(),
            trigger_message_ids: vec![],
            content: serde_json::from_value(serde_json::json!("go")).unwrap(),
        }));
        let step_id = StepId::new();
        let name = "python_exec";
        app.on_live(&LiveEvent::ToolExecutionStarted {
            step_id,
            tool_call_id: "same".into(),
            tool_name: name.into(),
            arguments: Map::new(),
        });
        assert!(app.turn.as_ref().unwrap().tools.is_empty());
        app.on_agent_event(&durable(AgentEvent::ErrorOccurred {
            message: "denied".into(),
            details: Some(serde_json::json!({"phase":"after_tool_use","tool_name":name})),
        }));
        assert!(app.screen.committed.is_empty());
        app.on_agent_event(&durable(AgentEvent::ToolResultReceived {
            invocation_id: ToolInvocationId::new(),
            tool_call_id: "same".into(),
            tool_name: name.into(),
            outcome: knuth_core::ToolOutcome::PolicyDenied,
            content: "denied".into(),
        }));
        app.on_live(&LiveEvent::ToolExecutionEnded {
            step_id,
            tool_call_id: "same".into(),
            tool_name: name.into(),
            result: "denied".into(),
        });
        assert_eq!(app.screen.committed.len(), 2);
        assert!(plain(&app.screen.committed[0]).contains("python_exec [PolicyDenied]"));
        assert!(plain(&app.screen.committed[1]).ends_with("denied"));
    }

    #[test]
    fn file_diff_only_appears_once_from_committed_success() {
        use knuth_core::{ToolOutcome::*, ids::ToolInvocationId};
        let result = format!(
            "Edited path\nVersion: sha256:{}\n--- path\n+++ path\n@@ -1 +1 @@\n-old\n+changed",
            "b".repeat(64)
        );
        for outcome in [ExecSuccess, Cancelled, PolicyDenied, Error, Interrupted] {
            let mut app = queued_app(&[]);
            let end = SessionEvent::Live(LiveEvent::ToolExecutionEnded {
                step_id: StepId::new(),
                tool_call_id: "call".into(),
                tool_name: "edit_file".into(),
                result: result.clone(),
            });
            app.on_agent_event(&end);
            assert!(app.screen.committed.is_empty());
            app.on_agent_event(&durable(AgentEvent::ToolResultReceived {
                invocation_id: ToolInvocationId::new(),
                tool_call_id: "call".into(),
                tool_name: "edit_file".into(),
                outcome: outcome.clone(),
                content: result.clone(),
            }));
            app.on_agent_event(&end);
            let lines = &app.screen.committed;
            assert_eq!(
                lines
                    .iter()
                    .filter(|line| plain(line).contains("+changed"))
                    .count(),
                usize::from(outcome.is_success())
            );
            assert_eq!(
                lines
                    .iter()
                    .filter(|line| plain(line).contains("edit_file"))
                    .count(),
                1
            );
        }
        assert_eq!(
            knuth_agent::file_mutation_summary("write_file", &ExecSuccess, "Wrote x").unwrap(),
            "Wrote x"
        );
    }

    #[test]
    fn history_is_scrollback_only_and_leaves_the_input_region_idle() {
        let mut app = queued_app(&[]);
        app.render_transcript(ResumeTranscript {
            entries: vec![
                TranscriptEntry::TurnInputs {
                    start_seq: 7,
                    originals: vec!["one".into()],
                },
                TranscriptEntry::Assistant {
                    text: "two".into(),
                    truncated: true,
                },
                TranscriptEntry::Tool {
                    name: "read_file".into(),
                    outcome: knuth_core::ToolOutcome::PolicyDenied,
                    summary: "safe\x1b]52;c;secret\x07".into(),
                },
            ],
            unconfirmed_turn_starts: Default::default(),
            pending: vec![InputEcho {
                id: MessageId::new(),
                text: "pending".into(),
            }],
        });
        let lines: Vec<_> = app.screen.committed.iter().map(plain).collect();
        assert!(lines.windows(9).any(|w| w
            == [
                "❯ one",
                "",
                "● two",
                "(truncated)",
                "✕ read_file [PolicyDenied]",
                "  safe",
                "Pending inputs: 1 (not started)",
                "Sending a message may run earlier inputs. Start a new chat to avoid this.",
                "/dequeue only works for messages queued in this run."
            ]));
        assert!(app.screen.pending.is_empty());
        assert!(!app.busy());
        assert!(app.composer.history.is_empty());
    }

    #[test]
    fn unconfirmed_turns_are_marked_once_after_their_own_originals() {
        let mut app = queued_app(&[]);
        let inputs = |start_seq, count| TranscriptEntry::TurnInputs {
            start_seq,
            originals: vec!["same".into(); count],
        };
        app.render_transcript(ResumeTranscript {
            entries: vec![
                inputs(4, 2),
                TranscriptEntry::ModelStepCancelled,
                inputs(9, 1),
                TranscriptEntry::ModelStepFailed,
                inputs(16, 1),
                TranscriptEntry::Assistant {
                    text: "saved reply".into(),
                    truncated: false,
                },
            ],
            unconfirmed_turn_starts: [4, 16].into(),
            ..Default::default()
        });
        let lines: Vec<_> = app
            .screen
            .committed
            .iter()
            .map(plain)
            .filter(|s| !s.is_empty())
            .collect();
        let marker = "(No confirmed end for this turn)";
        assert_eq!(
            lines,
            [
                "── Previous conversation ──",
                "❯ same",
                "❯ same",
                marker,
                "(Model step cancelled)",
                "❯ same",
                "(Model step failed)",
                "❯ same",
                marker,
                "● saved reply",
                "── Resumed ──"
            ]
        );
        assert!(!app.busy());
    }

    #[test]
    fn restored_echoes_follow_consumption_and_never_become_local_previews() {
        let [a, b, c, new] = [(); 4].map(|_| MessageId::new());
        let mut app = queued_app(&[]);
        app.render_transcript(ResumeTranscript {
            pending: [a, b, c]
                .map(|id| InputEcho {
                    id,
                    text: "same".into(),
                })
                .into(),
            ..Default::default()
        });
        assert!(!app.busy() && app.queued.is_empty());
        let start = |ids| {
            durable(AgentEvent::AgentTurnStarted {
                submission: None,
                turn_id: TurnId::new(),
                trigger_message_ids: ids,
                content: serde_json::from_value(serde_json::json!("rewritten")).unwrap(),
            })
        };
        app.on_agent_event(&start(vec![a]));
        assert_eq!(
            app.restored.iter().map(|p| p.id).collect::<Vec<_>>(),
            [b, c]
        );
        app.queued.push(InputEcho {
            id: new,
            text: "new".into(),
        });
        let merged = start(vec![b, c, new]);
        app.on_agent_event(&merged);
        app.on_agent_event(&merged);
        assert!(app.restored.is_empty() && app.queued.is_empty());
        let echoes: Vec<_> = app
            .screen
            .committed
            .iter()
            .filter_map(|line| plain(line).strip_prefix("❯ ").map(str::to_owned))
            .collect();
        assert_eq!(echoes, ["same", "same", "same", "new"]);
    }

    #[test]
    fn queued_previews_follow_trigger_ids_and_matching_turn_end() {
        let [first, second, third, later] = [(); 4].map(|_| MessageId::new());
        let mut app = queued_app(&[first, second, third, later]);
        let turn_id = TurnId::new();
        app.on_agent_event(&durable(AgentEvent::PendingInputWithdrawn {
            message_id: second,
        }));
        app.on_agent_event(&durable(AgentEvent::AgentTurnStarted {
            submission: None,
            turn_id,
            trigger_message_ids: vec![first, third],
            content: serde_json::from_value(serde_json::json!("transformed")).unwrap(),
        }));
        assert_eq!(app.queued.len(), 1);
        assert_eq!(app.queued[0].id, later);
        let echoes: Vec<_> = app
            .screen
            .committed
            .iter()
            .filter_map(|line| plain(line).strip_prefix("❯ ").map(str::to_owned))
            .collect();
        assert_eq!(echoes, ["M1", "M3"]);
        app.on_agent_event(&durable(AgentEvent::AgentTurnEnded {
            turn_id: TurnId::new(),
        }));
        assert_eq!(app.turn.as_ref().unwrap().id, turn_id);
        app.on_agent_event(&durable(AgentEvent::AgentTurnEnded { turn_id }));
        assert!(app.turn.is_none());
        assert_eq!(app.queued[0].id, later);
        assert!(app.busy());
    }

    #[test]
    fn queued_previews_ignore_unrelated_errors_and_remove_failed_batch() {
        let ids = [(); 3].map(|_| MessageId::new());
        let mut app = queued_app(&ids);
        let [withdrawn, failed] = [(); 2].map(|_| MessageId::new());
        app.restored = queued_app(&[withdrawn, failed]).queued;
        app.on_agent_event(&durable(AgentEvent::PendingInputWithdrawn {
            message_id: withdrawn,
        }));
        assert_eq!(app.restored.len(), 1);
        assert_eq!(app.restored[0].id, failed);
        let error = |details| {
            durable(AgentEvent::ErrorOccurred {
                message: "error".into(),
                details: Some(details),
            })
        };
        app.on_agent_event(&error(
            serde_json::json!({"message_ids": ids, "turn_id": TurnId::new(), "phase":"tool"}),
        ));
        assert_eq!(app.queued.len(), 3);
        app.on_agent_event(&error(
            serde_json::json!({"message_ids": [failed,ids[0],ids[1]], "turn_id": TurnId::new()}),
        ));
        assert_eq!(app.queued.len(), 1);
        assert_eq!(app.queued[0].id, ids[2]);
        assert!(app.restored.is_empty());
        app.on_agent_event(&durable(AgentEvent::PendingInputWithdrawn {
            message_id: ids[2],
        }));
        assert!(!app.busy());
    }

    fn composer(text: &str) -> Composer {
        let mut c = Composer::default();
        c.set_text(text);
        c
    }

    #[test]
    fn layout_wraps_by_display_width_and_tracks_cursor() {
        // "你" and "好" are two columns wide each.
        let mut c = composer("ab你好");
        assert_eq!(c.layout(4), (vec!["ab你".into(), "好".into()], (1, 2)));
        c.cursor = 2; // before 你
        assert_eq!(c.layout(4).1, (0, 2));
        c.cursor = 3; // before 好, which wraps
        assert_eq!(c.layout(4).1, (1, 0));

        let c = composer("hi\n");
        assert_eq!(c.layout(10), (vec!["hi".into(), "".into()], (1, 0)));
    }

    #[test]
    fn editing_and_line_navigation() {
        let mut c = composer("one two\nthree");
        assert!(c.up());
        assert_eq!(c.cursor, 5); // column 5 on "one two"
        assert!(!c.up());
        assert!(c.down());
        c.cursor = c.line_end();
        c.insert("你");
        assert_eq!(c.text(), "one two\nthree你");
    }

    fn press(c: &mut Composer, mods: KeyModifiers, code: KeyCode) {
        c.edit_key(KeyEvent::new(code, mods));
    }

    #[test]
    fn emacs_kill_yank_undo() {
        let (ctrl, alt, none) = (KeyModifiers::CONTROL, KeyModifiers::ALT, KeyModifiers::NONE);
        let mut c = composer("foo bar-baz qux");
        press(&mut c, ctrl, KeyCode::Char('w')); // kills "qux"
        press(&mut c, ctrl, KeyCode::Char('w')); // consecutive: prepends "bar-baz "
        assert_eq!(c.text(), "foo ");
        assert_eq!(c.kill_buf, "bar-baz qux");
        press(&mut c, ctrl, KeyCode::Char('a'));
        press(&mut c, ctrl, KeyCode::Char('y'));
        assert_eq!(c.text(), "bar-baz quxfoo ");
        press(&mut c, ctrl, KeyCode::Char('z'));
        assert_eq!(c.text(), "foo ");
        press(&mut c, ctrl, KeyCode::Char('7')); // Ctrl+_ in legacy encoding
        press(&mut c, ctrl, KeyCode::Char('7'));
        assert_eq!(c.text(), "foo bar-baz qux");

        // Alt+D stops at punctuation; Alt+U uppercases the next word.
        c.cursor = 4;
        press(&mut c, alt, KeyCode::Char('d'));
        assert_eq!(c.text(), "foo -baz qux");
        press(&mut c, alt, KeyCode::Char('u'));
        assert_eq!(c.text(), "foo -BAZ qux");
        press(&mut c, alt, KeyCode::Char('c'));
        assert_eq!(c.text(), "foo -BAZ Qux");

        // Typing a word is one undo step; Ctrl+T swaps the last two chars.
        let mut c = composer("");
        for ch in "ab cd".chars() {
            press(&mut c, none, KeyCode::Char(ch));
        }
        press(&mut c, ctrl, KeyCode::Char('t'));
        assert_eq!(c.text(), "ab dc");
        press(&mut c, ctrl, KeyCode::Char('z'));
        assert_eq!(c.text(), "ab cd");
        press(&mut c, ctrl, KeyCode::Char('z'));
        assert_eq!(c.text(), "ab");
    }

    #[test]
    fn reverse_search_finds_older_matches_and_cancels() {
        let ctrl = KeyModifiers::CONTROL;
        let key = |code, mods| KeyEvent::new(code, mods);
        let mut c = composer("draft");
        c.history = vec!["cargo build".into(), "ls".into(), "cargo test".into()];
        c.search_start();
        for ch in "cargo".chars() {
            assert!(c.search_key(key(KeyCode::Char(ch), KeyModifiers::NONE)));
        }
        assert_eq!(c.text(), "cargo test");
        assert!(c.search_key(key(KeyCode::Char('r'), ctrl)));
        assert_eq!(c.text(), "cargo build");
        assert!(c.search_key(key(KeyCode::Char('r'), ctrl)));
        assert!(c.search.as_ref().unwrap().failed);
        assert!(c.search_key(key(KeyCode::Char('g'), ctrl)));
        assert_eq!(c.text(), "draft");
        assert!(c.search.is_none());

        c.search_start();
        c.search_key(key(KeyCode::Char('l'), KeyModifiers::NONE));
        assert_eq!(c.text(), "ls");
        assert!(!c.search_key(key(KeyCode::Right, KeyModifiers::NONE)));
        assert!(c.search.is_none());
        assert_eq!(c.text(), "ls");
    }

    #[test]
    fn history_navigation_restores_draft() {
        let mut c = composer("draft");
        c.history = vec!["first".into(), "second".into()];
        c.history_prev();
        assert_eq!(c.text(), "second");
        c.history_prev();
        c.history_prev();
        assert_eq!(c.text(), "first");
        c.history_next();
        c.history_next();
        assert_eq!(c.text(), "draft");
    }

    #[test]
    fn screen_commits_complete_lines_and_previews_long_pending() {
        let mut s = Screen::new();
        s.push("hello\nwor\x1b[31mld", Color::Green);
        assert_eq!(s.committed, vec![vec!["hello".to_string().green()]]);
        assert_eq!(s.pending, "world");
        assert_eq!(s.preview(4, 1), vec![vec!["d".to_string().green()]]);
        assert_eq!(s.pending, "world");
        s.push("x", Color::Red); // color change commits the pending line
        assert_eq!(s.committed.last().unwrap()[0].content(), "world");
        assert_eq!(s.pending, "x");
    }

    #[test]
    fn screen_drops_ansi_sequences_even_across_chunks() {
        let mut s = Screen::new();
        s.push("a\x1b]0;window title\x07b", Color::Reset); // OSC + BEL
        s.push("\x1b[1;3", Color::Reset); // CSI split across pushes
        s.push("8mc\x1b(Bd", Color::Reset); // …continued, then ESC ( B
        assert_eq!(s.pending, "abcd");
    }

    #[test]
    fn screen_aborts_malformed_ansi_instead_of_swallowing_text() {
        // An unterminated OSC must not eat the rest of the stream.
        let mut s = Screen::new();
        s.push("\x1b]0;no terminator\nvisible", Color::Reset);
        assert_eq!(s.pending, "visible");
        // A newline inside a CSI aborts it and still breaks the line.
        let mut s = Screen::new();
        s.push("x\x1b[3\ny", Color::Reset);
        assert_eq!(s.committed.last().unwrap()[0].content(), "x");
        assert_eq!(s.pending, "y");
    }

    #[test]
    fn sanitize_input_normalizes_control_chars() {
        assert_eq!(sanitize_input("a\tb"), "a    b");
        assert_eq!(sanitize_input("a\r\nb\rc\nd"), "a\nb\nc\nd");
        assert_eq!(sanitize_input("a\x1b[31mb\x07"), "a[31mb");
    }

    #[test]
    fn fit_truncates_by_width() {
        assert_eq!(fit("hello", 10), "hello");
        assert_eq!(fit("hello world", 6), "hello…");
        assert_eq!(fit("你好世界", 5), "你好…");
    }
}
