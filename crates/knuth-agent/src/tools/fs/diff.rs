//! A display excerpt stored with the successful receipt, never a patch to reapply.
use similar::TextDiff;
use std::time::Duration;

pub(crate) const MAX_BYTES: usize = 3072;
pub(crate) const MAX_LINES: usize = 40;

fn clip(s: &str, limit: usize) -> String {
    if s.len() <= limit {
        return s.to_owned();
    }
    let half = (limit - '…'.len_utf8()) / 2;
    format!(
        "{}…{}",
        &s[..s.floor_char_boundary(half)],
        &s[s.ceil_char_boundary(s.len() - half)..]
    )
}

pub(super) fn receipt(
    action: &str,
    path: &str,
    version: &str,
    before: Option<&str>,
    after: &str,
) -> String {
    let path = clip(&path.escape_debug().to_string(), 180);
    let summary = format!("{action} {path}\nVersion: {version}");
    // The write already succeeded. No presentation failure may turn it into a retry.
    let body =
        std::panic::catch_unwind(|| unified(&path, before, after, MAX_BYTES - summary.len() - 1))
            .unwrap_or_else(|_| "[diff unavailable]".into());
    format!("{summary}\n{body}")
}

fn unified(path: &str, before: Option<&str>, after: &str, budget: usize) -> String {
    let old = before.unwrap_or_default();
    if old.len() + after.len() > 512 * 1024 || old.lines().count() + after.lines().count() > 20_000
    {
        return "[diff omitted: input too large]".into();
    }
    if old == after {
        return "[no text changes]".into();
    }
    let changes = TextDiff::configure()
        .timeout(Duration::from_millis(80))
        .diff_lines(old, after);
    let patch = changes
        .unified_diff()
        .context_radius(1)
        .header(if before.is_some() { path } else { "/dev/null" }, path)
        .to_string();
    let mut safe = String::new();
    for c in patch.trim_end_matches('\n').chars() {
        match c {
            '\n' | '\t' => safe.push(c),
            c if c.is_control() || matches!(c, '\u{202a}'..='\u{202e}'|'\u{2066}'..='\u{2069}') => {
                safe.extend(c.escape_debug())
            }
            _ => safe.push(c),
        }
    }
    if safe.len() <= budget && safe.lines().count() <= MAX_LINES - 2 {
        return safe;
    }

    // Reserve space for both sides even when a large deletion precedes all additions.
    let mut lines = safe.lines();
    let mut out = lines.by_ref().take(2).collect::<Vec<_>>().join("\n");
    let marker = "\n[diff truncated: selected changes only]";
    let mut remaining = [(budget - out.len() - marker.len()) / 2; 2];
    let mut counts = [0; 2];
    let mut hunk = None;
    for line in lines {
        let side = match line.as_bytes().first() {
            Some(b'@') => {
                hunk = Some(line);
                continue;
            }
            Some(b'-') => 0,
            Some(b'+') => 1,
            _ => continue,
        };
        if counts[side] >= 8 {
            continue;
        }
        let header = hunk.map_or(0, |s| s.len() + 1);
        if remaining[side] < header + 16 {
            continue;
        }
        let excerpt = clip(line, (remaining[side] - header - 1).min(480));
        if let Some(label) = hunk.take() {
            out.push('\n');
            out.push_str(label);
        }
        out.push('\n');
        out.push_str(&excerpt);
        remaining[side] -= header + excerpt.len() + 1;
        counts[side] += 1;
    }
    out.push_str(marker);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn diff_bounds_both_sides_and_omits_oversized_inputs() {
        let version = format!("sha256:{}", "f".repeat(64));
        let long = "中文".repeat(400);
        for body in [
            "old\n".repeat(400),
            format!("old{long}end\n"),
            "old\nx\ny\n".repeat(80),
        ] {
            let result = receipt(
                "Edited",
                &"长".repeat(140),
                &version,
                Some(&body),
                &body.replace("old", "new"),
            );
            assert!(result.len() <= MAX_BYTES && result.lines().count() <= MAX_LINES);
            for needle in [&version[..], "-old", "+new", "diff truncated"] {
                assert!(result.contains(needle), "{result}");
            }
        }
        let huge = "x".repeat(524289);
        let result = receipt("Created", "test", &version, None, &huge);
        assert!(result.contains("diff omitted") && result.contains(&version));
    }

    #[test]
    fn full_diff_preserves_context_and_escapes_control_sequences() {
        let result = unified("test", Some("a\nb\nc\n"), "a\nB\nc\n", 3000);
        assert_eq!(
            result,
            "--- test\n+++ test\n@@ -1,3 +1,3 @@\n a\n-b\n+B\n c"
        );
        let created = unified("test", None, "x\x1b[1m\r\n", 3000);
        assert!(created.contains("--- /dev/null") && created.contains("+x"));
        assert!(!created.contains(['\x1b', '\r']));
    }
}
