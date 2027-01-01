//! Probe just the workspace root and the ancestor chains of effective targets.
//! A missing file is a negative observation. Other failures are not deletions.
use knuth_agent::hooks::ProjectInstructionHook;
use knuth_core::ProjectInstructions;
use std::{
    collections::BTreeSet,
    fs,
    io::{ErrorKind, Read},
    path::{Component, Path, PathBuf},
};

pub struct AgentsMd;
const MAX_FILE: u64 = 32 * 1024;

fn read(dir: &Path) -> Result<Option<String>, String> {
    let file = dir.join("AGENTS.md");
    let failure = |e: std::io::Error| format!("Cannot read {}: {e}", file.display());
    match fs::symlink_metadata(&file) {
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(failure(e)),
        Ok(meta) if !meta.is_file() => {
            return Err(format!(
                "Expected a regular, non-symlink file at {}",
                file.display()
            ));
        }
        Ok(_) => {}
    }
    let mut body = String::new();
    fs::File::open(&file)
        .map_err(failure)?
        .take(MAX_FILE + 1)
        .read_to_string(&mut body)
        .map_err(failure)?;
    if body.len() as u64 > MAX_FILE {
        return Err(format!(
            "{} exceeds the 32 KiB instruction limit",
            file.display()
        ));
    }
    Ok((!body.trim().is_empty()).then_some(body))
}

impl ProjectInstructionHook for AgentsMd {
    fn scan(
        &self,
        workspace: &Path,
        directories: &[PathBuf],
    ) -> Result<ProjectInstructions, String> {
        let root = workspace
            .canonicalize()
            .map_err(|e| format!("Cannot resolve AGENTS.md workspace: {e}"))?;
        let mut scopes = BTreeSet::from([Path::new("")]);
        for dir in directories {
            let relative = dir
                .strip_prefix(&root)
                .map_err(|_| "AGENTS.md target outside workspace")?;
            if relative
                .components()
                .any(|c| !matches!(c, Component::Normal(_)))
            {
                return Err("Invalid AGENTS.md scope".into());
            }
            scopes.extend(relative.ancestors());
        }
        let mut observed = ProjectInstructions::new();
        for scope in scopes {
            let dir = root.join(scope);
            // A resolved ancestor may have been replaced since preflight.
            // Inspect parents before children, never follow a new symlink.
            match fs::symlink_metadata(&dir) {
                Ok(meta) if !meta.is_dir() => {
                    return Err(format!(
                        "Cannot verify AGENTS.md directory {}",
                        dir.display()
                    ));
                }
                Err(e) if e.kind() != ErrorKind::NotFound => {
                    return Err(format!(
                        "Cannot inspect AGENTS.md directory {}: {e}",
                        dir.display()
                    ));
                }
                _ => {}
            }
            let key = scope.to_str().ok_or("Non-UTF-8 AGENTS.md scope")?;
            observed.insert(key.replace(std::path::MAIN_SEPARATOR, "/"), read(&dir)?);
        }
        Ok(observed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probes_the_union_of_real_ancestor_chains_including_absent_files() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        let ai = root.join("crates/ai");
        let cli = root.join("crates/knuth-cli");
        fs::create_dir_all(&ai).unwrap();
        fs::create_dir_all(&cli).unwrap();
        fs::write(root.join("AGENTS.md"), "root").unwrap();
        fs::write(ai.join("AGENTS.md"), "child").unwrap();
        let targets = [ai.clone(), ai.join("new"), cli.clone(), ai.clone()];
        let observed = AgentsMd.scan(&root, &targets).unwrap();
        assert_eq!(
            observed.keys().map(String::as_str).collect::<Vec<_>>(),
            [
                "",
                "crates",
                "crates/ai",
                "crates/ai/new",
                "crates/knuth-cli"
            ]
        );
        assert_eq!(observed[""].as_deref(), Some("root"));
        assert_eq!(observed["crates/ai"].as_deref(), Some("child"));
        assert_eq!(observed["crates"], None);
        fs::write(cli.join("AGENTS.md"), vec![b'x'; MAX_FILE as usize + 1]).unwrap();
        assert!(
            AgentsMd
                .scan(&root, &targets)
                .unwrap_err()
                .contains("32 KiB")
        );
        assert_eq!(AgentsMd.scan(&root, &[ai]).unwrap().len(), 3);
        assert_eq!(AgentsMd.scan(&root, &[]).unwrap().len(), 1);
        fs::write(cli.join("AGENTS.md"), [255]).unwrap();
        assert!(AgentsMd.scan(&root, &targets).is_err());
        assert!(AgentsMd.scan(&root, &[root.join("../outside")]).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn never_imports_linked_files_or_retargeted_directories() {
        use std::os::unix::fs::symlink;
        let home = tempfile::tempdir().unwrap();
        let root = home.path().canonicalize().unwrap();
        let other = tempfile::tempdir().unwrap();
        fs::write(other.path().join("AGENTS.md"), "outside").unwrap();
        symlink(other.path(), root.join("linked")).unwrap();
        assert!(AgentsMd.scan(&root, &[root.join("linked/sub")]).is_err());
        symlink(other.path().join("AGENTS.md"), root.join("AGENTS.md")).unwrap();
        assert!(AgentsMd.scan(&root, &[]).is_err());
    }
}
