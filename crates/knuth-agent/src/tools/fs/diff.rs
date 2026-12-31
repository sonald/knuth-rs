//! Full unified text within the diff computation limits. The hook budgets the receipt.
use similar::TextDiff;
use std::time::Duration;

pub(super) fn receipt(
    action: &str,
    path: &str,
    version: &str,
    before: Option<&str>,
    after: &str,
) -> String {
    let path = path.escape_debug().to_string();
    let summary = format!("{action} {path}\nVersion: {version}");
    // The write already succeeded. No presentation failure may turn it into a retry.
    let body = std::panic::catch_unwind(|| unified(&path, before, after))
        .unwrap_or_else(|_| "[diff unavailable]".into());
    format!("{summary}\n{body}")
}

fn unified(path: &str, before: Option<&str>, after: &str) -> String {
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
    safe
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn diff_keeps_both_sides_and_omits_oversized_inputs() {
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
            assert!(!result.contains("truncated"));
            assert_eq!(result.matches("-old").count(), body.matches("old").count());
            assert_eq!(result.matches("+new").count(), body.matches("old").count());
            for needle in [&version[..], "-old", "+new"] {
                assert!(result.contains(needle), "{result}");
            }
        }
        let huge = "x".repeat(524289);
        let result = receipt("Created", "test", &version, None, &huge);
        assert!(result.contains("diff omitted") && result.contains(&version));
    }

    #[test]
    fn full_diff_preserves_context_and_escapes_control_sequences() {
        let result = unified("test", Some("a\nb\nc\n"), "a\nB\nc\n");
        assert_eq!(
            result,
            "--- test\n+++ test\n@@ -1,3 +1,3 @@\n a\n-b\n+B\n c"
        );
        let created = unified("test", None, "x\x1b[1m\r\n");
        assert!(created.contains("--- /dev/null") && created.contains("+x"));
        assert!(!created.contains(['\x1b', '\r']));
    }
}
