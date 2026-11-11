//! HTTP/HTTPS proxy support. TODO: 1:1 port of `packages/ai/src/utils/node-http-proxy.ts`.
//!
//! TS uses `undici`'s `ProxyAgent`; Rust uses `reqwest::Proxy`. Honors `HTTP_PROXY`,
//! `HTTPS_PROXY`, and `NO_PROXY` env vars.

use std::env;

/// Return a `reqwest::Proxy` configured from env vars, or `None` if no proxy is set.
pub fn proxy_from_env() -> Option<reqwest::Proxy> {
    let url = env::var("HTTPS_PROXY")
        .ok()
        .or_else(|| env::var("https_proxy").ok())
        .or_else(|| env::var("HTTP_PROXY").ok())
        .or_else(|| env::var("http_proxy").ok())?;
    // Without an explicit NoProxy, `Proxy::all` ignores NO_PROXY entirely and
    // would route even localhost traffic through the proxy.
    Some(
        reqwest::Proxy::all(&url)
            .ok()?
            .no_proxy(reqwest::NoProxy::from_env()),
    )
}

/// Idle timeout between reads. Streaming responses can legitimately run for
/// many minutes, so an overall request timeout would break them; but a healthy
/// SSE stream delivers bytes (data or keepalives) far more often than this. A
/// connection silent this long is dead — erroring out lets the caller's
/// retry/error path run instead of hanging forever.
const READ_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(120);

/// Build a `reqwest::Client` honoring proxy env vars and pie-ai defaults.
pub fn build_client(timeout_ms: Option<u64>) -> reqwest::Result<reqwest::Client> {
    let mut b = reqwest::Client::builder()
        .user_agent(crate::utils::headers::user_agent())
        .connect_timeout(std::time::Duration::from_secs(15))
        .read_timeout(READ_TIMEOUT);
    if let Some(p) = proxy_from_env() {
        b = b.proxy(p);
    }
    if let Some(ms) = timeout_ms {
        b = b.timeout(std::time::Duration::from_millis(ms));
    }
    b.build()
}
