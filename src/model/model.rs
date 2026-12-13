//! Model execution layer over `genai` 0.6.
//!
//! Studied from the genai source (registry `genai-0.6.5`):
//! - [`genai::Client::default()`] builds a client that reads API keys from
//!   the process environment on every call site via each adapter's
//!   `API_KEY_DEFAULT_ENV_NAME`;
//! - [`genai::Client::exec_chat()`] takes a model name, a [`ChatRequest`],
//!   and optional [`ChatOptions`], returning a [`ChatResponse`] that carries
//!   the text plus [`Usage`] token counts and the provider-resolved model id;
//! - model names may be namespaced (`openai::gpt-4o`, `anthropic::claude-…`)
//!   or bare (`gpt-4o`), in which case genai infers the adapter.
//!
//! This module keeps one shared client (rebuilt when the user sets a key),
//! maps every known provider namespace/model family to its env var, and
//! surfaces usage + provider model identity so runs store real evidence.

use genai::chat::{ChatMessage as GenAiMessage, ChatOptions, ChatRequest};
use genai::Client;
use std::sync::{Arc, Mutex};
use crate::database::ChatMessage;

// Dynamic client container allowing client re-instantiation when API keys change
static CLIENT: Mutex<Option<Arc<Client>>> = Mutex::new(None);

pub fn get_client() -> Arc<Client> {
    let mut lock = CLIENT.lock().unwrap();
    if let Some(ref client) = *lock {
        client.clone()
    } else {
        let client = Arc::new(Client::default());
        *lock = Some(client.clone());
        client
    }
}

pub fn reset_client() {
    let mut lock = CLIENT.lock().unwrap();
    *lock = Some(Arc::new(Client::default()));
}

/// Every provider namespace genai 0.6 supports: (namespace, env var, notes).
/// `None` env var means local/keyless (e.g. ollama).
pub const PROVIDERS: &[(&str, Option<&str>, &str)] = &[
    ("openai", Some("OPENAI_API_KEY"), "gpt-4o, gpt-4.1, o3…"),
    ("openai_resp", Some("OPENAI_API_KEY"), "Responses API for OpenAI models"),
    ("anthropic", Some("ANTHROPIC_API_KEY"), "claude-sonnet-4-5, claude-opus-4…"),
    ("gemini", Some("GEMINI_API_KEY"), "gemini-2.0-flash, gemini-2.5-pro…"),
    ("xai", Some("XAI_API_KEY"), "grok-3, grok-4…"),
    ("deepseek", Some("DEEPSEEK_API_KEY"), "deepseek-chat, deepseek-reasoner"),
    ("groq", Some("GROQ_API_KEY"), "llama-3.3-70b, mixtral… (fast inference)"),
    ("together", Some("TOGETHER_API_KEY"), "open-weight models gateway"),
    ("fireworks", Some("FIREWORKS_API_KEY"), "open-weight models gateway"),
    ("cohere", Some("COHERE_API_KEY"), "command-r, command-r-plus"),
    ("mistral", Some("MISTRAL_API_KEY"), "mistral-large, mixtral (alias family)"),
    ("moonshot", Some("MOONSHOT_API_KEY"), "kimi / moonshot-v1 models"),
    ("minimax", Some("MINIMAX_API_KEY"), "MiniMax models"),
    ("zai", Some("ZAI_API_KEY"), "glm-4, glm-4.5…"),
    ("bigmodel", Some("BIGMODEL_API_KEY"), "BigModel / GLM coding models"),
    ("aliyun", Some("ALIYUN_API_KEY"), "qwen-max, qwen-plus…"),
    ("baidu", Some("BAIDU_API_KEY"), "ernie models"),
    ("nebius", Some("NEBIUS_API_KEY"), "open-weight models gateway"),
    ("mimo", Some("MIMO_API_KEY"), "mimo models"),
    ("vertex", Some("VERTEX_API_KEY"), "vertex::gemini-… / vertex::claude-…"),
    ("bedrock_api", Some("BEDROCK_API_KEY"), "bedrock_api::anthropic.…"),
    ("github_copilot", Some("GITHUB_TOKEN"), "github_copilot::openai/…, ::anthropic/…"),
    ("opencode_go", Some("OPENCODE_GO_API_KEY"), "opencode_go::model-name gateway"),
    ("open_router", Some("OPEN_ROUTER_API_KEY"), "open_router::openai/…, ::anthropic/…"),
    ("aihubmix", Some("AIHUBMIX_API_KEY"), "AIHubMix gateway"),
    ("ollama", None, "local models, e.g. ollama::llama3.1 (no key)"),
    ("ollama_cloud", Some("OLLAMA_API_KEY"), "hosted ollama.com models"),
];

/// Detect the provider namespace from a model name. Handles explicit
/// `namespace::model` form first, then well-known model-family substrings.
pub fn provider_for_model(model_name: &str) -> Option<&'static str> {
    let lower = model_name.to_lowercase();
    if let Some((ns, _)) = lower.split_once("::") {
        let ns = ns.trim();
        if PROVIDERS.iter().any(|(name, _, _)| *name == ns) {
            return PROVIDERS.iter().find(|(name, _, _)| *name == ns).map(|(n, _, _)| *n);
        }
    }
    // Bare model names: match by family substring, longest/most specific wins.
    const FAMILY: &[(&str, &str)] = &[
        ("claude", "anthropic"),
        ("gemini", "gemini"),
        ("gpt", "openai"),
        ("o1", "openai"),
        ("o3", "openai"),
        ("o4", "openai"),
        ("grok", "xai"),
        ("deepseek", "deepseek"),
        ("llama", "groq"),
        ("mixtral", "groq"),
        ("mistral", "mistral"),
        ("command", "cohere"),
        ("qwen", "aliyun"),
        ("glm", "zai"),
        ("kimi", "moonshot"),
        ("moonshot", "moonshot"),
        ("ernie", "baidu"),
        ("minimax", "minimax"),
        ("mimo", "mimo"),
        ("gwen", "aliyun"),
    ];
    for (family, provider) in FAMILY {
        if lower.contains(family) {
            return Some(provider);
        }
    }
    None
}

/// API key state for one provider namespace. This type never carries the
/// key itself, only whether one is present.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeyState {
    /// Local or keyless provider such as ollama.
    Local,
    /// A non-empty key is present in the environment.
    Set,
    /// No key found, so provider calls will fail.
    Missing,
}

impl KeyState {
    pub fn as_str(&self) -> &'static str {
        match self {
            KeyState::Local => "local",
            KeyState::Set => "set",
            KeyState::Missing => "missing",
        }
    }
}

/// Pure classifier so tests never touch the real environment. A blank value
/// counts as missing, matching the check in `ensure_api_key`.
pub fn classify_key(env_var: Option<&str>, value: Option<&str>) -> KeyState {
    match env_var {
        None => KeyState::Local,
        Some(_) => match value {
            Some(v) if !v.trim().is_empty() => KeyState::Set,
            _ => KeyState::Missing,
        },
    }
}

/// One status row per supported provider namespace.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProviderKeyStatus {
    pub namespace: &'static str,
    pub env_var: Option<&'static str>,
    pub state: KeyState,
}

/// Read-only scan of the current environment. Reports only set or missing,
/// never key material.
pub fn provider_key_statuses() -> Vec<ProviderKeyStatus> {
    PROVIDERS
        .iter()
        .map(|(ns, env, _)| {
            let value = env.and_then(|e| std::env::var(e).ok());
            ProviderKeyStatus {
                namespace: ns,
                env_var: *env,
                state: classify_key(*env, value.as_deref()),
            }
        })
        .collect()
}

pub fn resolve_api_key_env_var(model_name: &str) -> &'static str {
    let m = model_name.to_lowercase();
    // Explicit namespace always wins.
    if let Some((ns, _)) = m.split_once("::") {
        let ns = ns.trim();
        for (name, env, _) in PROVIDERS {
            if *name == ns {
                return env.unwrap_or("OLLAMA_HOST");
            }
        }
    }
    // Provider table substring match (covers bare namespaces too).
    for (name, env, _) in PROVIDERS {
        if m.contains(name) {
            return env.unwrap_or("OLLAMA_HOST");
        }
    }
    // Model-family fallbacks.
    if let Some(provider) = provider_for_model(model_name) {
        for (name, env, _) in PROVIDERS {
            if *name == provider {
                return env.unwrap_or("OLLAMA_HOST");
            }
        }
    }
    if m.contains("openai") || m.contains("gpt") {
        "OPENAI_API_KEY"
    } else if m.contains("google") {
        "GEMINI_API_KEY"
    } else {
        "API_KEY"
    }
}

/// Full evidence from one chat call: text plus usage and provider identity.
#[derive(Debug, Clone, Default)]
pub struct ChatOutcome {
    pub text: String,
    pub prompt_tokens: Option<i32>,
    pub completion_tokens: Option<i32>,
    pub total_tokens: Option<i32>,
    /// Provider-resolved model id (may differ from the requested name).
    pub provider_model: Option<String>,
}

fn build_request(
    system_instruction: Option<&str>,
    history: &[ChatMessage],
    prompt: &str,
) -> ChatRequest {
    let mut messages = Vec::new();
    if let Some(sys) = system_instruction {
        if !sys.trim().is_empty() {
            messages.push(GenAiMessage::system(sys));
        }
    }
    for msg in history {
        match msg.role.to_lowercase().as_str() {
            "system" => messages.push(GenAiMessage::system(&msg.content)),
            "assistant" | "model" => messages.push(GenAiMessage::assistant(&msg.content)),
            _ => messages.push(GenAiMessage::user(&msg.content)),
        }
    }
    messages.push(GenAiMessage::user(prompt));
    ChatRequest::new(messages)
}

pub async fn exec_model_chat_full(
    model_name: &str,
    system_instruction: Option<&str>,
    history: &[ChatMessage],
    prompt: &str,
    options: Option<&ChatOptions>,
) -> Result<ChatOutcome, Box<dyn std::error::Error + Send + Sync>> {
    let client = get_client();
    let chat_req = build_request(system_instruction, history, prompt);
    let chat_res = client.exec_chat(model_name, chat_req, options).await?;
    let prompt_tokens = chat_res.usage.prompt_tokens;
    let completion_tokens = chat_res.usage.completion_tokens;
    let total = chat_res.usage.total_tokens.or(match (prompt_tokens, completion_tokens) {
        (Some(p), Some(c)) => Some(p + c),
        _ => None,
    });
    let provider_model = chat_res.provider_model_iden.to_string();
    Ok(ChatOutcome {
        text: chat_res.into_first_text().unwrap_or_else(|| "No text response".into()),
        prompt_tokens,
        completion_tokens,
        total_tokens: total,
        provider_model: Some(provider_model),
    })
}

pub async fn exec_model_chat(
    model_name: &str,
    system_instruction: Option<&str>,
    history: &[ChatMessage],
    prompt: &str,
) -> Result<String, Box<dyn std::error::Error + Send + Sync>> {
    Ok(exec_model_chat_full(model_name, system_instruction, history, prompt, None)
        .await?
        .text)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn namespace_resolution_covers_all_providers() {
        assert_eq!(resolve_api_key_env_var("openai::gpt-4o"), "OPENAI_API_KEY");
        assert_eq!(resolve_api_key_env_var("anthropic::claude-x"), "ANTHROPIC_API_KEY");
        assert_eq!(resolve_api_key_env_var("gemini::gemini-2.0-flash"), "GEMINI_API_KEY");
        assert_eq!(resolve_api_key_env_var("open_router::openai/gpt-4.1"), "OPEN_ROUTER_API_KEY");
        assert_eq!(resolve_api_key_env_var("github_copilot::openai/gpt-4o"), "GITHUB_TOKEN");
        assert_eq!(resolve_api_key_env_var("bedrock_api::anthropic.x"), "BEDROCK_API_KEY");
        assert_eq!(resolve_api_key_env_var("ollama::llama3.1"), "OLLAMA_HOST");
        assert_eq!(resolve_api_key_env_var("zai::glm-4"), "ZAI_API_KEY");
        assert_eq!(resolve_api_key_env_var("moonshot::kimi-k2"), "MOONSHOT_API_KEY");
    }

    #[test]
    fn key_classification_never_needs_real_env() {
        assert_eq!(classify_key(None, None), KeyState::Local);
        assert_eq!(classify_key(None, Some("anything")), KeyState::Local);
        assert_eq!(
            classify_key(Some("OPENAI_API_KEY"), Some("sk-live")),
            KeyState::Set
        );
        assert_eq!(
            classify_key(Some("OPENAI_API_KEY"), None),
            KeyState::Missing
        );
        assert_eq!(
            classify_key(Some("OPENAI_API_KEY"), Some("   ")),
            KeyState::Missing
        );
        assert_eq!(KeyState::Set.as_str(), "set");
        assert_eq!(KeyState::Missing.as_str(), "missing");
        assert_eq!(KeyState::Local.as_str(), "local");
    }

    #[test]
    fn key_status_covers_every_provider() {
        let rows = provider_key_statuses();
        assert_eq!(rows.len(), PROVIDERS.len());
        // Ollama needs no key, so its row is Local whatever the env holds.
        assert!(rows
            .iter()
            .any(|r| r.namespace == "ollama" && r.env_var.is_none() && r.state == KeyState::Local));
        assert!(rows
            .iter()
            .any(|r| r.namespace == "openai" && r.env_var == Some("OPENAI_API_KEY")));
    }

    #[test]
    fn bare_model_family_resolution() {
        assert_eq!(resolve_api_key_env_var("gpt-4o"), "OPENAI_API_KEY");
        assert_eq!(resolve_api_key_env_var("claude-sonnet-4-5"), "ANTHROPIC_API_KEY");
        assert_eq!(resolve_api_key_env_var("gemini-1.5-flash"), "GEMINI_API_KEY");
        assert_eq!(resolve_api_key_env_var("deepseek-chat"), "DEEPSEEK_API_KEY");
        assert_eq!(resolve_api_key_env_var("grok-3"), "XAI_API_KEY");
        assert_eq!(provider_for_model("qwen-max"), Some("aliyun"));
        assert_eq!(provider_for_model("command-r-plus"), Some("cohere"));
    }
}
