use anyhow::{Context, Result};
use dotenvy::dotenv;
use indicatif::{MultiProgress, ProgressBar, ProgressStyle};
use std::{
    collections::HashMap,
    io::{self, BufRead, IsTerminal, Write},
    path::PathBuf,
    sync::Arc,
    time::Duration,
};

use futures::StreamExt;
use knuth_agent::{
    ResumeTranscript,
    harness::{AgentConfig, AgentSession},
    hooks::HookRegistry,
};
use knuth_agent::{hooks::Hook, policy::PolicyContext};
use knuth_core::{AgentEvent, AgentSubscription, LiveEvent, SessionEvent};

mod config;
mod output;
mod pipe;
mod sessions;
mod status;
mod tui;

use knuth_kit::hooks::{OffloadConfig, OutputOffloadHook, RepeatedToolCallWarning, ToolCountHook};

use config::UserSettings;
use knuth_core::ids::{MessageId, SessionId};
use knuth_kit::config::{build_user_guidance, default_config_dir};
use knuth_kit::policy::{DefaultPolicyEngine, PolicyMode};
use knuth_kit::skill::{SkillSet, SkillTool};
use output::{OutputStyle, format_tool_finished, format_tool_running};

use clap::{Parser, Subcommand};
use crossterm::style::Stylize;
use serde_json::Value;
use tracing::{debug, info};
use tracing_subscriber::EnvFilter;

#[derive(Debug, Parser)]
#[command(version, about = "Explore, edit and test code from your terminal")]
struct Args {
    /// Override KNUTH_MODEL with a provider/model selector.
    #[arg(short('m'), long)]
    model: Option<String>,

    /// Use a specific YAML configuration file.
    #[arg(short('c'), long, value_name = "FILE")]
    config: Option<PathBuf>,

    /// Print the effective chat configuration before starting.
    #[arg(long)]
    print_config: bool,

    /// How tool calls are printed: `default` dumps arguments and results;
    /// `concise` shows a short summary (the interactive default).
    #[arg(
        short('s'),
        long,
        value_enum,
        global = true,
        ignore_case = true,
        value_name = "STYLE"
    )]
    output_style: Option<OutputStyle>,

    #[command(subcommand)]
    commands: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Start interactive chat, read piped input or send a single prompt.
    Chat {
        /// Continue a saved conversation in its original working directory.
        #[arg(long, value_name = "ID", conflicts_with = "input")]
        resume: Option<uuid::Uuid>,
        /// Send one prompt without starting an interactive session.
        #[arg(short('p'), long)]
        input: Option<String>,
        /// Attach an image to a single prompt (-p). Repeat for more images.
        #[arg(short('i'), long)]
        images: Option<Vec<String>>,
    },

    /// List saved work in the current directory, most recent first.
    Sessions {
        /// Show the first accepted input on one line (64 Unicode characters, then …).
        #[arg(long)]
        preview: bool,
        /// Match a substring of the session ID or full first input, ignoring case.
        #[arg(long, value_name = "TEXT", value_parser = sessions::keyword)]
        search: Option<String>,
        /// Show only the N most recent matches.
        #[arg(short = 'n', long, value_name = "N")]
        limit: Option<std::num::NonZeroUsize>,
    },
}

#[tokio::main]
async fn main() -> Result<()> {
    dotenv().ok();

    tracing_subscriber::fmt()
        .with_env_filter(EnvFilter::from_default_env())
        .with_ansi(true)
        .with_ansi_sanitization(false)
        .init();

    let args = Args::parse();
    let model = args.model;
    let config = args.config;

    match args.commands {
        Commands::Chat {
            input,
            images,
            resume,
        } => {
            let interactive =
                input.is_none() && io::stdin().is_terminal() && io::stdout().is_terminal();
            let fallback = if interactive {
                OutputStyle::Concise
            } else {
                OutputStyle::Default
            };
            let mut user_settings =
                UserSettings::load(model.as_deref(), config.as_deref(), fallback)
                    .await
                    .inspect_err(|_| status::report("error"))?;
            if let Some(style) = args.output_style {
                user_settings.output_style = style;
            }
            if args.print_config {
                print_effective_config(&user_settings);
            }
            match input {
                Some(input) => {
                    oneshot(input, images.unwrap_or_default(), user_settings)
                        .await
                        .inspect_err(|_| status::report("error"))?;
                }
                None => {
                    chat_loop(user_settings, resume, model, config, args.output_style)
                        .await
                        .inspect_err(|_| status::report("error"))?;
                }
            }
        }
        Commands::Sessions {
            preview,
            search,
            limit,
        } => {
            sessions::list_sessions(preview, search.as_deref(), limit).await?;
        }
    }
    Ok(())
}

fn build_environment() -> String {
    let shell = std::env::var("SHELL").unwrap_or_else(|_| "<unknown>".into());
    let user = std::env::var("USER")
        .or_else(|_| std::env::var("USERNAME"))
        .unwrap_or_else(|_| "<unknown>".into());

    let os = os_info::get();
    let current_date = chrono::Utc::now().format("%Y-%m-%d").to_string();
    let current_dir = std::env::current_dir()
        .unwrap_or_else(|_| "<unknown>".into())
        .display()
        .to_string();

    format!(
        "\n## Environment
- You are running on the following OS: {}, take care of the commands you run, some flags might not be available on your system.
- current login user: {user}
- Shell: {shell}
- Today's Date: {current_date}
- current directory: {current_dir}
",
        format_args!("{} {}", os.os_type(), os.version())
    )
}

fn build_system_prompt() -> String {
    let mut system_prompt = String::new();
    system_prompt.push_str(include_str!("../data/system.md"));
    system_prompt.push_str(&build_environment());
    debug!("system prompt:\n{}", system_prompt);

    if let Some(user_guidance) = build_user_guidance() {
        system_prompt.push_str(&user_guidance);
    }

    system_prompt
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SessionMode {
    CreateInMemory,
    CreatePersistent,
    Resume { id: SessionId, interactive: bool },
}

impl SessionMode {
    fn for_chat(resume: Option<uuid::Uuid>, interactive: bool) -> Self {
        match resume {
            Some(id) => Self::Resume {
                id: id.into(),
                interactive,
            },
            None if interactive => Self::CreatePersistent,
            None => Self::CreateInMemory,
        }
    }
}

async fn build_session(
    user_settings: &UserSettings,
    mode: SessionMode,
) -> Result<(
    AgentSession,
    AgentSubscription,
    Option<ResumeTranscript>,
    Option<tui::Client>,
)> {
    let workspace = std::env::current_dir().context("failed to determine current directory")?;

    let skills = SkillSet::discover(&workspace);
    info!("loaded {} skills", skills.len());

    let mut policy_engine =
        DefaultPolicyEngine::with_default_tools(user_settings.base.policy_mode.clone());
    let interactive = matches!(
        mode,
        SessionMode::CreatePersistent
            | SessionMode::Resume {
                interactive: true,
                ..
            }
    );
    let skill_list = interactive.then(|| tui::describe_skills(&skills));
    if let Some(skill_tool) = SkillTool::new(skills) {
        policy_engine.register(Arc::new(skill_tool));
    }
    let client = skill_list
        .map(|list| tui::Client::new(&mut policy_engine, &user_settings.base.policy_mode, list));

    let session_id = match mode {
        SessionMode::Resume { id, .. } => id,
        SessionMode::CreatePersistent | SessionMode::CreateInMemory => SessionId::new(),
    };
    let session_dir = default_config_dir()?
        .join("sessions")
        .join(session_id.to_string());
    if !matches!(mode, SessionMode::Resume { .. }) {
        tokio::fs::create_dir_all(&session_dir)
            .await
            .with_context(|| format!("creating directory for session {session_id}"))?;
    }

    let offload_config: OffloadConfig = user_settings.base.hook_config("output_offload");

    let mut hooks = HookRegistry::new();
    hooks.register(Hook::AfterToolUse(Arc::new(ToolCountHook::new(20))));
    hooks.register(Hook::AfterToolUse(Arc::new(RepeatedToolCallWarning::new(
        3,
    ))));
    hooks.register(Hook::AfterToolUse(Arc::new(OutputOffloadHook::new(
        offload_config,
    ))));

    let config = AgentConfig {
        model: user_settings.base.model.clone(),
        options: user_settings.base.options.clone(),
        policy_engine: Arc::new(policy_engine),
        policy_context: PolicyContext::default(),
        hooks: Arc::new(hooks),
        workspace,
        session_dir,
    };
    let mut session = match mode {
        SessionMode::Resume {
            interactive: true, ..
        } => {
            let (session, subscription, transcript) = AgentSession::resume_with_transcript(
                session_id,
                "test".into(),
                "test".into(),
                config,
            )
            .await
            .with_context(|| format!("resuming session {session_id}"))?;
            return Ok((session, subscription, Some(transcript), client));
        }
        SessionMode::Resume {
            interactive: false, ..
        } => AgentSession::resume_with_required_system_prompt(
            session_id,
            "test".into(),
            "test".into(),
            config,
        )
        .await
        .with_context(|| format!("resuming session {session_id}"))?,
        SessionMode::CreatePersistent => {
            AgentSession::open(session_id, "test".into(), "test".into(), config, false)
                .await
                .with_context(|| format!("opening session {session_id}"))?
        }
        SessionMode::CreateInMemory => {
            AgentSession::build_with_id(session_id, "test".into(), "test".into(), config).await
        }
    };

    let subscription = session.subscribe(None).await?;
    if !matches!(mode, SessionMode::Resume { .. }) {
        session
            .set_system_prompt(build_system_prompt())
            .await
            .with_context(|| format!("initializing system prompt for session {session_id}"))?;
    }
    Ok((session, subscription, None, client))
}

struct InFlightTool {
    spinner: ProgressBar,
    arguments: serde_json::Map<String, Value>,
}

struct BashSpinner {
    label: String,
    bar: Option<ProgressBar>,
}

struct CliRenderer {
    ask: bool,
    progress: MultiProgress,
    thinking: Option<ProgressBar>,
    thinking_content: String,
    tools: HashMap<String, InFlightTool>,
    bash: HashMap<knuth_core::ids::ToolInvocationId, BashSpinner>,
    style: OutputStyle,
}

/// How many characters of the in-progress thinking text are shown next to the
/// spinner; the full content is printed once thinking completes.
const THINKING_PREVIEW_CHARS: usize = 60;

impl CliRenderer {
    fn new(style: OutputStyle, ask: bool) -> Self {
        Self {
            ask,
            progress: MultiProgress::new(),
            thinking: None,
            thinking_content: String::new(),
            tools: HashMap::new(),
            bash: HashMap::new(),
            style,
        }
    }

    fn spinner(&self, message: String) -> ProgressBar {
        let spinner = self.progress.add(ProgressBar::new_spinner());
        spinner.set_style(
            ProgressStyle::with_template("{spinner:.cyan} {msg}")
                .expect("hard-coded spinner template is valid")
                .tick_strings(&["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]),
        );
        spinner.set_message(message);
        spinner.enable_steady_tick(Duration::from_millis(80));
        spinner
    }

    fn print(&self, text: impl std::fmt::Display) {
        self.progress.suspend(|| {
            print!("{text}");
            let _ = io::stdout().flush();
        });
    }

    fn render(&mut self, event: &SessionEvent) {
        match event {
            SessionEvent::Live(event) => self.render_live(event),
            SessionEvent::Durable(stored) => self.render_durable(&stored.event),
        }
    }

    /// Streaming output: everything the user watches arrive token by token.
    fn render_live(&mut self, event: &LiveEvent) {
        match event {
            LiveEvent::AssistantMessageTextDelta { delta, .. } => {
                self.print(delta.as_str().green());
            }
            LiveEvent::AssistantMessageTextCompleted { .. } => {
                self.print('\n');
            }
            LiveEvent::AssistantMessageThinkingStarted { .. } => {
                self.thinking_content.clear();
                if self.thinking.is_none() {
                    self.thinking = Some(self.spinner("Thinking".to_string()));
                }
            }
            LiveEvent::AssistantMessageThinkingDelta { delta, .. } => {
                self.thinking_content.push_str(delta);
                if self.thinking.is_none() {
                    self.thinking = Some(self.spinner("Thinking".to_string()));
                }
                let spinner = self.thinking.as_ref().expect("just ensured above");
                spinner.set_message(format!(
                    "Thinking {}",
                    tail(&self.thinking_content, THINKING_PREVIEW_CHARS).dark_grey()
                ));
            }
            LiveEvent::AssistantMessageThinkingCompleted { content, .. } => {
                self.thinking_content.clear();
                if let Some(spinner) = self.thinking.take() {
                    spinner.finish_and_clear();
                }
                self.print(format!("* Thinking:\n{content}\n").blue());
            }
            LiveEvent::ToolExecutionStarted {
                tool_call_id,
                tool_name,
                arguments,
                ..
            } => {
                if output::waits_for_receipt(self.ask, tool_name) {
                    return;
                }
                let message = format_tool_running(self.style, tool_name, arguments);
                self.tools.insert(
                    tool_call_id.clone(),
                    InFlightTool {
                        spinner: self.spinner(message),
                        arguments: arguments.clone(),
                    },
                );
            }
            LiveEvent::ToolExecutionEnded {
                tool_call_id,
                tool_name,
                result,
                ..
            } => {
                if output::waits_for_receipt(self.ask, tool_name) {
                    return;
                }
                let arguments = self.tools.remove(tool_call_id).map(|tool| {
                    tool.spinner.finish_and_clear();
                    tool.arguments
                });
                if knuth_agent::is_file_mutation(tool_name) {
                    return;
                }
                match (self.style, arguments) {
                    (OutputStyle::Default, None) => {
                        self.print(format!("* Result:\n{result}\n").cyan());
                    }
                    (style, arguments) => {
                        let arguments = arguments.unwrap_or_default();
                        self.print(
                            format_tool_finished(style, tool_name, &arguments, result).cyan(),
                        );
                    }
                }
            }
            LiveEvent::ToolArgumentPreviews { .. } => {}
            LiveEvent::ToolExecutionUpdated {
                invocation_id,
                snapshot,
                ..
            } => {
                if let Some(running) = self.bash.get_mut(invocation_id) {
                    let bar = running.bar.get_or_insert_with(|| {
                        let bar = self.progress.add(ProgressBar::new_spinner());
                        bar.set_style(
                            ProgressStyle::with_template(
                                "{spinner:.cyan} {elapsed_precise} {prefix} {wide_msg}",
                            )
                            .expect("valid Bash spinner template"),
                        );
                        bar.set_prefix(running.label.clone());
                        bar.enable_steady_tick(Duration::from_millis(100));
                        bar
                    });
                    bar.set_message(output::preview_line(snapshot, 120));
                }
            }
            LiveEvent::AssistantMessageTextStarted { .. } => {
                debug!("Live: {}", format!("{event}").dark_yellow());
            }
        }
    }

    /// Only the durable outcome can finalize a reviewed command or file change.
    fn render_durable(&mut self, event: &AgentEvent) {
        match event {
            AgentEvent::ToolExecutionRequested {
                invocation_id,
                tool_name,
                arguments,
                ..
            } if tool_name == "bash" && io::stderr().is_terminal() => {
                // Wait for actual progress before showing a spinner on the terminal.
                self.bash.insert(
                    *invocation_id,
                    BashSpinner {
                        label: output::bash_label(*invocation_id, arguments),
                        bar: None,
                    },
                );
            }
            AgentEvent::ToolResultReceived {
                invocation_id,
                tool_name,
                outcome,
                content,
                ..
            } => {
                if let Some(bar) = self.bash.remove(invocation_id).and_then(|b| b.bar) {
                    bar.finish_and_clear();
                }
                if let Some(summary) =
                    output::receipt_summary(self.ask, *invocation_id, tool_name, outcome, content)
                {
                    let block = format!("* {tool_name} [{outcome:?}]\n{summary}\n");
                    self.print(if outcome.is_success() {
                        block.cyan()
                    } else {
                        block.red()
                    });
                }
            }
            AgentEvent::ErrorOccurred { message, details } => {
                if output::redundant_tool_error(self.ask, details) {
                    return;
                }
                self.progress
                    .suspend(|| eprintln!("{}", message.as_str().red()));
            }
            _ => {
                debug!("Ev: {}", format!("{event}").dark_yellow());
            }
        }
    }
}

impl Drop for CliRenderer {
    fn drop(&mut self) {
        if let Some(spinner) = self.thinking.take() {
            spinner.finish_and_clear();
        }
        for bar in self.bash.drain().filter_map(|(_, b)| b.bar) {
            bar.finish_and_clear();
        }
        for (_, tool) in self.tools.drain() {
            tool.spinner.finish_and_clear();
        }
    }
}

/// Renders events until the current turn ends. The first Ctrl+C cancels the
/// turn (it finishes with a `Cancelled` step and ends normally); a second
/// Ctrl+C force-quits in case the turn cannot end (e.g. a wedged connection).
async fn run_turn(
    session: &mut AgentSession,
    subscription: &mut AgentSubscription,
    pipe_input: Option<MessageId>,
    settings: &UserSettings,
) -> Result<()> {
    status::report("working");
    let mut outcome = "done";
    let mut cancel_requested = false;
    let mut renderer = CliRenderer::new(
        settings.output_style,
        matches!(settings.base.policy_mode, PolicyMode::Ask),
    );
    let mut pipe_turn = pipe_input.map(pipe::PipeTurn::new);
    loop {
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {
                if cancel_requested {
                    status::report("idle");
                    eprintln!("force quit");
                    std::process::exit(130);
                }
                cancel_requested = true;
                info!("Cancelling current turn...");
                session.cancel_current_turn().await?;
            }
            maybe_event = subscription.next() => {
                let Some(event) = maybe_event else {
                    anyhow::bail!("event stream closed unexpectedly");
                };
                if let Some(target) = &mut pipe_turn && !target.includes(&event)? {
                    continue;
                }
                status::observe(&event, &mut outcome);
                renderer.render(&event);
                if matches!(
                    event.as_durable().map(|stored| &stored.event),
                    Some(AgentEvent::AgentTurnEnded { .. })
                ) {
                    println!();
                    status::report(if cancel_requested { "idle" } else { outcome });
                    return Ok(());
                }
            }
        }
    }
}

async fn oneshot(input: String, images: Vec<String>, user_settings: UserSettings) -> Result<()> {
    let (mut session, mut subscription, _, _) =
        build_session(&user_settings, SessionMode::CreateInMemory).await?;

    session.submit_input(input, images).await?;
    run_turn(&mut session, &mut subscription, None, &user_settings).await?;

    session.close().await?;
    Ok(())
}

fn resume_report(
    id: SessionId,
    model: Option<String>,
    config: Option<PathBuf>,
    style: Option<OutputStyle>,
) -> Option<String> {
    let token = osc7577::token_from_env()?;
    if !(22..=64).contains(&token.len())
        || !token
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
    {
        return None;
    }
    let mut argv = vec![
        std::env::current_exe()
            .ok()?
            .into_os_string()
            .into_string()
            .ok()?,
    ];
    if let Some(model) = model {
        argv.push(format!("--model={model}"));
    }
    if let Some(path) = config {
        argv.push(format!("--config={}", path.to_str()?));
    }
    if let Some(style) = style {
        argv.push(format!("--output-style={}", style.as_str()));
    }
    argv.extend(["chat".into(), "--resume".into(), id.to_string()]);
    osc7577::format_report(
        std::process::id(),
        chrono::Utc::now().timestamp() as u64,
        argv,
        Some(std::env::current_dir().ok()?.to_str()?),
        &token,
    )
    .ok()
}

fn emit_resume(sequence: &str) {
    let mut out = io::stdout().lock();
    let _ = out.write_all(sequence.as_bytes());
    let _ = out.flush();
}

fn clear_resume() {
    if let Some(token) = osc7577::token_from_env()
        && let Ok(sequence) = osc7577::format_clear(
            std::process::id(),
            chrono::Utc::now().timestamp() as u64,
            &token,
        )
    {
        emit_resume(&sequence);
    }
}

async fn chat_loop(
    user_settings: UserSettings,
    resume: Option<uuid::Uuid>,
    model: Option<String>,
    config: Option<PathBuf>,
    style: Option<OutputStyle>,
) -> Result<()> {
    let interactive = io::stdin().is_terminal() && io::stdout().is_terminal();
    let mode = SessionMode::for_chat(resume, interactive);
    let (mut session, mut subscription, transcript, client) =
        build_session(&user_settings, mode).await?;

    if let Some(client) = client {
        // OSC 7577 advertises an initialized session; it never selects its storage.
        let report = resume_report(session.id, model, config, style);
        if let Some(sequence) = &report {
            emit_resume(sequence);
        }
        tui::run(
            &mut session,
            &mut subscription,
            &user_settings,
            transcript,
            report.is_some(),
            client,
        )
        .await?;
        if report.is_some() {
            clear_resume();
        }
    } else {
        // Piped input: one message per line, plain output.
        for line in io::stdin().lock().lines() {
            let line = line?;
            if line.trim().is_empty() {
                continue;
            }
            let id = session.submit_input(line, vec![]).await?;
            run_turn(&mut session, &mut subscription, Some(id), &user_settings).await?;
        }
    }

    session.close().await?;
    Ok(())
}

fn print_effective_config(settings: &UserSettings) {
    let model = &settings.base.model;
    let options = &settings.base.options;

    eprintln!("{}", "Effective config".bold());
    eprintln!("  model: {}", model.id);
    eprintln!("  name: {}", model.name);
    eprintln!("  provider: {}", model.provider.0);
    eprintln!("  api: {}", model.api.0);
    eprintln!("  base_url: {}", empty_dash(&model.base_url));
    eprintln!("  policy_mode: {}", settings.base.policy_mode.as_str());
    eprintln!("  output_style: {}", settings.output_style.as_str());
    eprintln!("  context_window: {}", model.context_window);
    eprintln!("  model_max_tokens: {}", model.max_tokens);
    eprintln!("  model_reasoning: {}", model.reasoning);
    eprintln!("  input: {:?}", model.input);
    eprintln!("  options:");
    eprintln!("    max_tokens: {}", opt(options.max_tokens));
    eprintln!("    temperature: {}", opt(options.temperature));
    eprintln!("    cache_retention: {}", opt(options.cache_retention));
    eprintln!(
        "    api_key: {}",
        redacted_presence(options.api_key.as_deref())
    );
    eprintln!("    headers: {}", jsonish(&options.headers));
    eprintln!("    provider_extras: {}", jsonish(&options.provider_extras));
}

fn opt<T: std::fmt::Debug>(value: Option<T>) -> String {
    value
        .map(|value| format!("{value:?}"))
        .unwrap_or_else(|| "-".to_string())
}

fn empty_dash(value: &str) -> &str {
    if value.is_empty() { "-" } else { value }
}

/// Last `max_chars` of `text`, without splitting a UTF-8 code point.
fn tail(text: &str, max_chars: usize) -> &str {
    match text.char_indices().nth_back(max_chars.saturating_sub(1)) {
        Some((idx, _)) => &text[idx..],
        None => text,
    }
}

fn redacted_presence(value: Option<&str>) -> String {
    match value {
        Some(value) if !value.is_empty() => format!("<set, {} chars>", value.len()),
        _ => "-".to_string(),
    }
}

fn jsonish<T: serde::Serialize>(value: &T) -> String {
    let mut value = serde_json::to_value(value).unwrap_or(Value::Null);
    redact_json_value(&mut value);
    match value {
        Value::Null => "-".to_string(),
        Value::Object(ref map) if map.is_empty() => "-".to_string(),
        _ => serde_json::to_string_pretty(&value).unwrap_or_else(|_| format!("{value:?}")),
    }
}

fn redact_json_value(value: &mut Value) {
    match value {
        Value::Object(map) => {
            for (key, value) in map {
                if key.to_ascii_lowercase().contains("key")
                    || key.to_ascii_lowercase().contains("token")
                    || key.to_ascii_lowercase().contains("secret")
                {
                    *value = Value::String("<redacted>".to_string());
                } else {
                    redact_json_value(value);
                }
            }
        }
        Value::Array(values) => values.iter_mut().for_each(redact_json_value),
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;
    use knuth_core::ids::StepId;
    use std::path::Path;

    #[test]
    fn chat_persists_interactive_sessions_and_resumes_in_either_mode() {
        assert_eq!(
            SessionMode::for_chat(None, true),
            SessionMode::CreatePersistent
        );
        assert_eq!(
            SessionMode::for_chat(None, false),
            SessionMode::CreateInMemory
        );
        let id = SessionId::new();
        for interactive in [true, false] {
            assert_eq!(
                SessionMode::for_chat(Some(id.as_uuid()), interactive),
                SessionMode::Resume { id, interactive }
            );
        }
    }

    #[test]
    fn parses_config_path() {
        let args = Args::parse_from(["knuth", "--config", "/tmp/knuth.yaml", "chat"]);

        assert_eq!(args.config.as_deref(), Some(Path::new("/tmp/knuth.yaml")));
    }

    #[test]
    fn parses_print_config() {
        let args = Args::parse_from(["knuth", "--print-config", "chat"]);

        assert!(args.print_config);
    }

    #[test]
    fn parses_output_style_short_flag() {
        let args = Args::parse_from(["knuth", "-s", "concise", "chat"]);

        assert_eq!(args.output_style, Some(OutputStyle::Concise));
    }

    #[test]
    fn parses_output_style_after_subcommand() {
        let args = Args::parse_from(["knuth", "chat", "--output-style", "default"]);

        assert_eq!(args.output_style, Some(OutputStyle::Default));
    }

    #[test]
    fn rejects_unknown_output_style() {
        let err = Args::try_parse_from(["knuth", "-s", "verbose", "chat"]).unwrap_err();
        let message = err.to_string();
        assert!(
            message.contains("concise") || message.contains("invalid"),
            "message={message}"
        );
    }

    #[test]
    fn redacts_secret_like_json_keys() {
        let mut value = serde_json::json!({
            "api_key": "secret",
            "nested": { "access_token": "token", "safe": "shown" }
        });

        redact_json_value(&mut value);

        assert_eq!(value["api_key"], "<redacted>");
        assert_eq!(value["nested"]["access_token"], "<redacted>");
        assert_eq!(value["nested"]["safe"], "shown");
    }

    #[test]
    fn tail_keeps_last_chars_without_splitting_codepoints() {
        assert_eq!(tail("hello", 3), "llo");
        assert_eq!(tail("hi", 60), "hi");
        assert_eq!(tail("你好世界啊", 3), "世界啊");
    }

    #[test]
    fn renderer_tracks_thinking_and_tool_lifetimes() {
        let mut renderer = CliRenderer::new(OutputStyle::Default, false);
        let step_id = StepId::new();

        renderer.render_live(&LiveEvent::AssistantMessageThinkingStarted {
            step_id,
            content_index: 0,
        });
        assert!(renderer.thinking.is_some());

        renderer.render_live(&LiveEvent::AssistantMessageThinkingDelta {
            step_id,
            content_index: 0,
            delta: "thinking hard".to_string(),
        });
        assert!(renderer.thinking.is_some());
        assert!(
            renderer
                .thinking
                .as_ref()
                .unwrap()
                .message()
                .contains("thinking hard")
        );

        renderer.render_live(&LiveEvent::AssistantMessageThinkingCompleted {
            step_id,
            content_index: 0,
            content: "done".to_string(),
        });
        assert!(renderer.thinking.is_none());

        renderer.render_live(&LiveEvent::ToolExecutionStarted {
            step_id,
            tool_call_id: "call-1".to_string(),
            tool_name: "python_exec".to_string(),
            arguments: serde_json::Map::new(),
        });
        assert!(renderer.tools.contains_key("call-1"));

        renderer.render_live(&LiveEvent::ToolExecutionEnded {
            step_id,
            tool_call_id: "call-1".to_string(),
            tool_name: "python_exec".to_string(),
            result: "ok".to_string(),
        });
        assert!(renderer.tools.is_empty());
    }
}
