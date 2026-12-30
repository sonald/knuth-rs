use crate::output::OutputStyle;
use anyhow::{Result, anyhow};
use knuth_kit::config::{Settings, default_config_dir, env_value};
use std::path::{Path, PathBuf};

const HISTORY_FILE_NAME: &str = "history.txt";

/// The shared settings plus what only the terminal front end cares about.
pub struct UserSettings {
    pub base: Settings,
    pub output_style: OutputStyle,
}

impl UserSettings {
    pub async fn load(
        model_override: Option<&str>,
        config_override: Option<&Path>,
        fallback: OutputStyle,
    ) -> Result<Self> {
        let base = Settings::load(model_override, config_override).await?;
        let from_file: Option<OutputStyle> = base.section("output_style")?;
        let output_style = env_value("KNUTH_OUTPUT_STYLE")
            .map(|s| s.parse::<OutputStyle>())
            .transpose()
            .map_err(|e| anyhow!("KNUTH_OUTPUT_STYLE: {e}"))?
            .or(from_file)
            .unwrap_or(fallback);
        Ok(Self { base, output_style })
    }
}

pub fn default_history_file() -> Result<PathBuf> {
    default_config_dir().map(|dir| dir.join(HISTORY_FILE_NAME))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{env, fs};

    struct EnvGuard {
        saved: Vec<(&'static str, Option<String>)>,
    }

    impl EnvGuard {
        fn set(vars: &[(&'static str, Option<&str>)]) -> Self {
            let saved = vars
                .iter()
                .map(|(name, _)| (*name, env::var(name).ok()))
                .collect();
            for (name, value) in vars {
                unsafe {
                    match value {
                        Some(value) => env::set_var(name, value),
                        None => env::remove_var(name),
                    }
                }
            }
            Self { saved }
        }
    }

    impl Drop for EnvGuard {
        fn drop(&mut self) {
            for (name, value) in &self.saved {
                unsafe {
                    match value {
                        Some(value) => env::set_var(name, value),
                        None => env::remove_var(name),
                    }
                }
            }
        }
    }

    #[tokio::test]
    async fn output_style_prefers_env_then_yaml_then_mode_fallback() {
        let dir = env::temp_dir().join(format!("knuth-output-style-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&dir).unwrap();
        let config_path = dir.join("knuth.yaml");
        fs::write(
            &config_path,
            r#"
model: chatgpt/gpt-5.4-mini
base_url: https://aicoding.2233.ai
output_style: concise
"#,
        )
        .unwrap();

        let _env = EnvGuard::set(&[
            ("KNUTH_MODEL", None),
            ("KNUTH_BASE_URL", None),
            ("KNUTH_API_KEY", None),
            ("CODEX_AUTH_TOKEN", None),
            ("CODEX_ACCOUNT_ID", None),
            ("KNUTH_CONFIG", None),
            ("KNUTH_PROVIDER", None),
            ("KNUTH_API", None),
            ("KNUTH_POLICY_MODE", None),
            ("KNUTH_OUTPUT_STYLE", None),
        ]);
        let settings = UserSettings::load(None, Some(&config_path), OutputStyle::Default)
            .await
            .unwrap();
        assert_eq!(settings.output_style, OutputStyle::Concise);
        let contents = fs::read_to_string(&config_path).unwrap();
        fs::write(&config_path, contents.replace("output_style: concise", "")).unwrap();
        for fallback in [OutputStyle::Default, OutputStyle::Concise] {
            let settings = UserSettings::load(None, Some(&config_path), fallback)
                .await
                .unwrap();
            assert_eq!(settings.output_style, fallback);
        }
        fs::write(&config_path, contents).unwrap();
        drop(_env);

        let _env = EnvGuard::set(&[
            ("KNUTH_OUTPUT_STYLE", Some("default")),
            ("KNUTH_MODEL", None),
            ("KNUTH_API_KEY", None),
            ("KNUTH_CONFIG", None),
            ("KNUTH_BASE_URL", None),
        ]);
        let settings = UserSettings::load(None, Some(&config_path), OutputStyle::Default)
            .await
            .unwrap();
        assert_eq!(settings.output_style, OutputStyle::Default);

        fs::remove_dir_all(dir).unwrap();
    }
}
