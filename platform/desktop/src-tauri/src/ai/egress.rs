//! Egress safety for the AI proxy.
//!
//! Provider base URLs are configured by the desktop user (management-plane), but
//! the proxy still forwards outbound with a stored key, so a mistyped or hostile
//! base URL must not become an SSRF into the local network. Adapted from
//! [`crate::services::downloads`]'s `is_disallowed_ip` + URL validation (NOT the
//! heavier DNS-pinning egress module): require `https`, reject embedded
//! credentials, and reject a host that IS or RESOLVES TO an internal address.
//! Redirects are disabled on the client, so a 3xx to a fresh host is surfaced,
//! never followed.
//!
//! `allow_local` relaxes this for a user-declared on-device endpoint (an ollama /
//! LM Studio server): `http` + loopback/private become reachable, but link-local
//! (169.254.x, incl. the 169.254.169.254 cloud-metadata address) stays blocked.

use std::net::{IpAddr, ToSocketAddrs};
use std::time::Duration;

const CONNECT_TIMEOUT: Duration = Duration::from_secs(30);
/// Whole-request cap for buffered (non-streaming) calls. Streaming omits it.
const REQUEST_TIMEOUT: Duration = Duration::from_secs(120);
/// Idle cap: fires when NO bytes arrive within the window (unlike the whole-request
/// timeout). This is what reclaims a stalled streaming upstream — a misbehaving
/// provider that returns 200 then goes silent can't pin the connection forever —
/// without cutting off a legitimately long but active stream.
const READ_IDLE_TIMEOUT: Duration = Duration::from_secs(120);
/// OAIY's own engine holds a chat while it loads its model, up to its own limit (15 minutes: a card handed back
/// from a picture model takes a minute or two to load the language model again), so neither cap above may cut
/// it: the whole request and the silence before its first token get the engine's wait.
const ENGINE_WAIT: Duration = Duration::from_secs(15 * 60);
/// What is waited for by a clock of the asker's own, who drops the request when its time is up: pictures, which are
/// answered once all of them are made, with not a byte before, and the questions apps ask (`orchestrate`).
const PATIENT_WAIT: Duration = Duration::from_secs(60 * 60);

/// Reject any address a proxy must never reach (identical predicate to
/// `downloads::is_disallowed_ip`): loopback, RFC1918 private, link-local incl.
/// 169.254.169.254 metadata, CGNAT 100.64/10, unspecified, unique-local v6, etc.
fn is_disallowed_ip(ip: IpAddr) -> bool {
    use std::net::Ipv4Addr;
    match ip {
        IpAddr::V4(v4) => {
            let o = v4.octets();
            v4.is_loopback()
                || v4.is_private()
                || v4.is_link_local()
                || v4.is_broadcast()
                || v4.is_documentation()
                || v4.is_unspecified()
                || v4.is_multicast()
                || o[0] == 0
                || (o[0] == 100 && (o[1] & 0xc0) == 0x40) // 100.64.0.0/10 CGNAT
                || (o[0] == 198 && (o[1] & 0xfe) == 18) // 198.18.0.0/15 benchmarking
                || o[0] >= 240 // 240.0.0.0/4 reserved
        }
        IpAddr::V6(v6) => {
            if v6.is_loopback() || v6.is_unspecified() || v6.is_multicast() {
                return true;
            }
            // IPv4-mapped (::ffff:a.b.c.d) and IPv4-compatible (::a.b.c.d)
            if let Some(v4) = v6.to_ipv4_mapped().or_else(|| v6.to_ipv4()) {
                return is_disallowed_ip(IpAddr::V4(v4));
            }
            let segs = v6.segments();
            // NAT64 well-known prefix 64:ff9b::/96 (embedded IPv4 in low 32 bits)
            if segs[..6] == [0x0064, 0xff9b, 0, 0, 0, 0] {
                let v4 = Ipv4Addr::from(((segs[6] as u32) << 16) | (segs[7] as u32));
                return is_disallowed_ip(IpAddr::V4(v4));
            }
            // NAT64 local-use prefix 64:ff9b:1::/48 (RFC 8215)
            if segs[0] == 0x0064 && segs[1] == 0xff9b && segs[2] == 0x0001 {
                return true;
            }
            // 6to4 2002::/16 (embedded IPv4 in bits 16..48)
            if segs[0] == 0x2002 {
                let v4 = Ipv4Addr::from(((segs[1] as u32) << 16) | (segs[2] as u32));
                return is_disallowed_ip(IpAddr::V4(v4));
            }
            // Teredo 2001:0000::/32 (tunneled IPv4)
            if segs[0] == 0x2001 && segs[1] == 0x0000 {
                return true;
            }
            (segs[0] & 0xfe00) == 0xfc00 // unique-local fc00::/7
                || (segs[0] & 0xffc0) == 0xfe80 // link-local fe80::/10
                || (segs[0] & 0xffc0) == 0xfec0 // deprecated site-local fec0::/10
        }
    }
}

/// Addresses that stay blocked even for a user-declared local endpoint: cloud
/// metadata (169.254.169.254) and any link-local, which a loopback dev server
/// never legitimately uses.
fn is_link_local_or_metadata(ip: IpAddr) -> bool {
    use std::net::Ipv4Addr;
    match ip {
        IpAddr::V4(v4) => v4.is_link_local(),
        IpAddr::V6(v6) => {
            if !v6.is_loopback() && !v6.is_unspecified() {
                if let Some(v4) = v6.to_ipv4_mapped().or_else(|| v6.to_ipv4()) {
                    return v4.is_link_local();
                }
            }
            let segs = v6.segments();
            // NAT64 well-known prefix 64:ff9b::/96
            if segs[..6] == [0x0064, 0xff9b, 0, 0, 0, 0] {
                let v4 = Ipv4Addr::from(((segs[6] as u32) << 16) | (segs[7] as u32));
                return v4.is_link_local();
            }
            // NAT64 local-use prefix 64:ff9b:1::/48 (check all RFC 6052 prefix embeddings)
            if segs[0] == 0x0064 && segs[1] == 0xff9b && segs[2] == 0x0001 {
                let o = v6.octets();
                let candidates = [
                    Ipv4Addr::new(o[6], o[7], o[9], o[10]),
                    Ipv4Addr::new(o[7], o[9], o[10], o[11]),
                    Ipv4Addr::new(o[9], o[10], o[11], o[12]),
                    Ipv4Addr::new(o[12], o[13], o[14], o[15]),
                ];
                return candidates.into_iter().any(|v4| v4.is_link_local());
            }
            // 6to4 2002::/16
            if segs[0] == 0x2002 {
                let v4 = Ipv4Addr::from(((segs[1] as u32) << 16) | (segs[2] as u32));
                return v4.is_link_local();
            }
            // Teredo 2001:0000::/32 (server IPv4 in segs[2..4], XORed client IPv4 in segs[6..8])
            if segs[0] == 0x2001 && segs[1] == 0x0000 {
                let server_v4 = Ipv4Addr::from(((segs[2] as u32) << 16) | (segs[3] as u32));
                let client_v4 = Ipv4Addr::from(!(((segs[6] as u32) << 16) | (segs[7] as u32)));
                return server_v4.is_link_local() || client_v4.is_link_local();
            }
            (segs[0] & 0xffc0) == 0xfe80
        }
    }
}

pub(crate) fn ip_blocked(ip: IpAddr, allow_local: bool) -> bool {
    if allow_local {
        is_link_local_or_metadata(ip)
    } else {
        is_disallowed_ip(ip)
    }
}

/// [`ip_blocked`] for an address a NAME resolved to, where 198.18.0.0/15 is let through. It is the pool "fake-IP"
/// DNS answers from (a system proxy or VPN in TUN mode gives every public name an address in it and carries the
/// connection on itself), so refusing it refused every provider for a person behind one. Nothing of this computer or
/// its network answers there, and a URL that writes such an address itself is still refused.
pub(crate) fn resolved_ip_blocked(ip: IpAddr, allow_local: bool) -> bool {
    let fake_ip_pool = matches!(ip, IpAddr::V4(v4) if v4.octets()[0] == 198 && (v4.octets()[1] & 0xfe) == 18);
    !fake_ip_pool && ip_blocked(ip, allow_local)
}

fn check_scheme_and_creds(url: &reqwest::Url, allow_local: bool) -> Result<(), String> {
    let ok_scheme = url.scheme() == "https" || (allow_local && url.scheme() == "http");
    if !ok_scheme {
        return Err(if allow_local {
            "provider base URL must use http or https".into()
        } else {
            "provider base URL must use https".into()
        });
    }
    if !url.username().is_empty() || url.password().is_some() {
        return Err("provider URL must not embed credentials".into());
    }
    if url.host_str().is_none() {
        return Err("provider URL has no host".into());
    }
    Ok(())
}

/// Offline-safe syntactic check for config time (upsert): parse + scheme + creds
/// + host present, with NO DNS resolution (so configuring a provider works while
/// offline). The full resolve-and-check runs per-request in [`validate`].
pub fn check_base_url_syntax(base_url: &str, allow_local: bool) -> Result<(), String> {
    if base_url.trim().is_empty() {
        return Err("provider base URL is required".into());
    }
    if base_url.chars().any(|c| c.is_control() || c == ' ') {
        return Err("provider base URL contains invalid characters".into());
    }
    let url = reqwest::Url::parse(base_url).map_err(|_| "provider base URL is invalid".to_string())?;
    check_scheme_and_creds(&url, allow_local)?;
    // A bare-IP base URL (including bracketed IPv6 literals like `[::1]` or `[fe80::1]`)
    // is checked syntactically via parsed `url.host()`, so obviously-bad configs fail fast offline.
    match url.host() {
        Some(url::Host::Ipv4(ip)) if ip_blocked(IpAddr::V4(ip), allow_local) => {
            return Err(format!("provider URL points at a disallowed address ({ip})"));
        }
        Some(url::Host::Ipv6(ip)) if ip_blocked(IpAddr::V6(ip), allow_local) => {
            return Err(format!("provider URL points at a disallowed address ({ip})"));
        }
        _ => {}
    }
    Ok(())
}

/// Full request-time validation: join `base_url` + `path` (path can't escape the
/// base), require https (or http when `allow_local`), reject creds, and reject a
/// host that is / resolves to an internal address. Returns the outbound URL.
pub(super) fn request_url(base_url: &str, path: &str, allow_local: bool) -> Result<reqwest::Url, String> {
    if base_url.len() > 4096 || base_url.chars().any(|c| c.is_control() || c == ' ') {
        return Err("provider base URL is invalid".into());
    }
    let base = base_url.trim_end_matches('/');
    // OpenAI-compatible settings commonly include /v1 already. Keep custom
    // proxy prefixes while adding the protocol version only once. Google's
    // OpenAI-compatible address (`…/v1beta/openai`) carries its own version and
    // takes `/models` and `/chat/completions` straight under it.
    // (Gemini's alone: another `/openai` base, Groq's `https://api.groq.com/openai`, takes `/v1/...` under it)
    let path = if base.ends_with("/v1") || base.ends_with("/v1beta/openai") {
        path.strip_prefix("/v1/").unwrap_or(path)
    } else {
        path
    };
    let joined = if path.is_empty() {
        base.to_string()
    } else {
        format!("{base}/{}", path.trim_start_matches('/'))
    };
    let url = reqwest::Url::parse(&joined).map_err(|_| "provider URL is invalid".to_string())?;
    check_scheme_and_creds(&url, allow_local)?;
    Ok(url)
}

pub fn validate(base_url: &str, path: &str, allow_local: bool) -> Result<reqwest::Url, String> {
    let url = request_url(base_url, path, allow_local)?;
    // Bare IP literal (an IPv6 one in brackets, `[::1]`, too) — check directly, no DNS.
    let host = match url.host() {
        Some(url::Host::Ipv4(ip)) => return if ip_blocked(IpAddr::V4(ip), allow_local) { Err(format!("provider URL points at a disallowed address ({ip})")) } else { Ok(url) },
        Some(url::Host::Ipv6(ip)) => return if ip_blocked(IpAddr::V6(ip), allow_local) { Err(format!("provider URL points at a disallowed address ({ip})")) } else { Ok(url) },
        Some(url::Host::Domain(d)) => d.to_string(),
        None => return Err("provider URL has no host".into()),
    };
    let host = host.as_str();

    // Hostname — resolve and reject if ANY resolved address is internal (a name
    // resolving to several addresses can't smuggle a private one through).
    let port = url.port_or_known_default().unwrap_or(443);
    let mut saw_any = false;
    let addrs = (host, port)
        .to_socket_addrs()
        .map_err(|e| format!("cannot resolve provider host '{host}': {e}"))?;
    for addr in addrs {
        saw_any = true;
        if resolved_ip_blocked(addr.ip(), allow_local) {
            return Err(format!(
                "provider host '{host}' resolves to a disallowed address ({})",
                addr.ip()
            ));
        }
    }
    if !saw_any {
        return Err(format!("provider host '{host}' did not resolve"));
    }
    Ok(url)
}

/// Async request-time validation for bounded scoped calls: DNS work must not
/// block the handler's deadline/cancel select. The resolver may complete its OS
/// lookup in the background after cancellation, without making a provider call.
pub(super) async fn validate_async(base_url: &str, path: &str, allow_local: bool) -> Result<reqwest::Url, String> {
    target(base_url, path, allow_local).await.map(|t| t.url)
}

/// A provider's address, checked: its URL, and the addresses its name resolved to when it was checked, which the
/// call is then made to and to no other (a name that resolved to a public address at the check and to an internal one
/// at the connection, a DNS rebinding, reaches nothing it was not checked for).
pub struct Target {
    pub url: reqwest::Url,
    pinned: Option<(String, Vec<std::net::SocketAddr>)>,
}

impl Target {
    /// `builder`, held to the addresses checked.
    fn pin(&self, builder: reqwest::ClientBuilder) -> reqwest::ClientBuilder {
        match &self.pinned {
            Some((host, addrs)) => builder.resolve_to_addrs(host, addrs),
            None => builder,
        }
    }
}

/// [`validate_async`], its name resolved once and kept with it ([`Target`]).
pub(super) async fn target(base_url: &str, path: &str, allow_local: bool) -> Result<Target, String> {
    let url = request_url(base_url, path, allow_local)?;
    let host = match url.host() {
        Some(url::Host::Ipv4(ip)) => {
            if ip_blocked(IpAddr::V4(ip), allow_local) { return Err("provider URL points at a disallowed address".into()); }
            return Ok(Target { url, pinned: None });
        }
        Some(url::Host::Ipv6(ip)) => {
            if ip_blocked(IpAddr::V6(ip), allow_local) { return Err("provider URL points at a disallowed address".into()); }
            return Ok(Target { url, pinned: None });
        }
        Some(url::Host::Domain(d)) => d.to_string(),
        None => return Err("provider URL has no host".into()),
    };
    let port = url.port_or_known_default().unwrap_or(443);
    let addrs: Vec<std::net::SocketAddr> = tokio::net::lookup_host((host.as_str(), port)).await.map_err(|_| format!("cannot resolve provider host '{host}'"))?.collect();
    if addrs.is_empty() {
        return Err(format!("provider host '{host}' did not resolve"));
    }
    if let Some(bad) = addrs.iter().find(|a| resolved_ip_blocked(a.ip(), allow_local)) {
        return Err(format!("provider host '{host}' resolves to a disallowed address ({})", bad.ip()));
    }
    Ok(Target { url, pinned: Some((host, addrs)) })
}

/// A reqwest client for a provider call: redirects DISABLED (a 3xx must never be
/// followed to an unvalidated host). Streaming omits the whole-request timeout so
/// a long SSE response isn't cut off; non-streaming keeps the 120s cap.
pub fn client(streaming: bool, target: &Target) -> Result<reqwest::Client, String> {
    provider_client(streaming, false, target)
}

/// Scoped local qualification calls must not inherit a proxy that can carry
/// loopback prompts off this computer. Ordinary configured gateways keep their
/// existing proxy behavior.
pub(super) fn provider_client(streaming: bool, direct: bool, target: &Target) -> Result<reqwest::Client, String> {
    let (whole, idle) = (REQUEST_TIMEOUT, READ_IDLE_TIMEOUT);
    #[cfg(test)]
    let (whole, idle) = tests::SHORT.get().map_or((whole, idle), |short| (short, short));
    let mut builder = target.pin(reqwest::Client::builder())
        .user_agent(concat!("oaiy-desktop/", env!("CARGO_PKG_VERSION")))
        .redirect(reqwest::redirect::Policy::none())
        .connect_timeout(CONNECT_TIMEOUT)
        // Idle-read guard on BOTH paths: a stalled upstream is reclaimed even on
        // the streaming path, which omits the whole-request timeout below.
        .read_timeout(idle);
    if !streaming {
        builder = builder.timeout(whole);
    }
    if direct { builder = builder.no_proxy(); }
    builder.build().map_err(|e| format!("http client build failed: {e}"))
}

/// The client for OAIY's own engine (on this computer, so never through a proxy): see `ENGINE_WAIT`.
pub(super) fn engine_client(streaming: bool, target: &Target) -> Result<reqwest::Client, String> {
    waiting_client(ENGINE_WAIT, !streaming, true, target)
}

/// The client of an asker that keeps the time itself: see `PATIENT_WAIT`.
pub(super) fn patient_client(direct: bool, target: &Target) -> Result<reqwest::Client, String> {
    waiting_client(PATIENT_WAIT, true, direct, target)
}

/// A client that hears nothing for as long as `wait` before it gives up, or has the `whole` answer within it.
fn waiting_client(wait: Duration, whole: bool, direct: bool, target: &Target) -> Result<reqwest::Client, String> {
    let mut builder = target.pin(reqwest::Client::builder())
        .user_agent(concat!("oaiy-desktop/", env!("CARGO_PKG_VERSION")))
        .redirect(reqwest::redirect::Policy::none())
        .connect_timeout(CONNECT_TIMEOUT)
        .read_timeout(wait);
    if whole {
        builder = builder.timeout(wait);
    }
    if direct {
        builder = builder.no_proxy();
    }
    builder.build().map_err(|e| format!("http client build failed: {e}"))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    thread_local! {
        /// What a test on this thread has in place of the two minutes `provider_client` gives a call.
        pub(crate) static SHORT: std::cell::Cell<Option<Duration>> = const { std::cell::Cell::new(None) };
    }

    #[test]
    fn blocks_non_https_and_internal_targets() {
        assert!(validate("http://api.example.com", "/v1/models", false).is_err(), "http rejected");
        assert!(validate("https://127.0.0.1", "/v1/models", false).is_err(), "loopback rejected");
        assert!(validate("https://10.0.0.5", "/v1/chat", false).is_err(), "private rejected");
        assert!(validate("https://169.254.169.254", "/v1/models", false).is_err(), "metadata rejected");
        assert!(validate("https://user:pw@api.example.com", "/v1", false).is_err(), "creds rejected");
    }

    #[test]
    fn allow_local_permits_loopback_but_not_metadata() {
        // Loopback http is allowed for a declared local endpoint...
        assert!(validate("http://127.0.0.1:11434", "/v1/models", true).is_ok(), "loopback ok when allow_local");
        // ...but the metadata / link-local address never is.
        assert!(validate("http://169.254.169.254", "/v1/models", true).is_err(), "metadata still blocked");
    }

    #[test]
    fn path_joins_without_escaping_base() {
        let u = validate("https://api.openai.com/", "/v1/chat/completions", false).unwrap();
        assert_eq!(u.as_str(), "https://api.openai.com/v1/chat/completions");
    }

    #[test]
    fn syntax_check_is_offline_and_matches_scheme_rules() {
        assert!(check_base_url_syntax("https://api.openai.com", false).is_ok());
        assert!(check_base_url_syntax("http://localhost:11434", false).is_err());
        assert!(check_base_url_syntax("http://localhost:11434", true).is_ok());
        assert!(check_base_url_syntax("https://10.0.0.1", false).is_err());
    }

    #[test]
    fn versioned_provider_urls_work_for_models_and_chat() {
        for base in ["http://127.0.0.1:18080", "http://127.0.0.1:18080/v1", "http://127.0.0.1:18080/v1/"] {
            for endpoint in ["models", "chat/completions", "messages"] {
                let url = validate(base, &format!("/v1/{endpoint}"), true).unwrap();
                assert_eq!(url.as_str(), format!("http://127.0.0.1:18080/v1/{endpoint}"));
            }
        }
        let url = validate("http://127.0.0.1:18080/proxy/v1/", "/v1/models", true).unwrap();
        assert_eq!(url.path(), "/proxy/v1/models");
        let url = validate("http://127.0.0.1:18080/proxy", "/v1/models", true).unwrap();
        assert_eq!(url.path(), "/proxy/v1/models");
        // Google Gemini's OpenAI-compatible address: its own version, no /v1 added under it
        for base in ["https://generativelanguage.googleapis.com/v1beta/openai", "https://generativelanguage.googleapis.com/v1beta/openai/"] {
            for endpoint in ["models", "chat/completions"] {
                let url = request_url(base, &format!("/v1/{endpoint}"), false).unwrap();
                assert_eq!(url.as_str(), format!("https://generativelanguage.googleapis.com/v1beta/openai/{endpoint}"));
            }
        }
        // Another `/openai` base, Groq's typed without /v1, takes /v1/... under it as it always did
        let url = request_url("https://api.groq.com/openai", "/v1/models", false).unwrap();
        assert_eq!(url.as_str(), "https://api.groq.com/openai/v1/models");
    }

    /// A provider on this computer at an IPv6 address (`http://[::1]:port`) is reached, as one at 127.0.0.1 is; a
    /// checked target is held to what it was checked as.
    #[tokio::test]
    async fn an_ipv6_literal_is_checked_as_an_address_not_a_name() {
        let url = validate("http://[::1]:18080", "/v1/models", true).unwrap();
        assert_eq!(url.as_str(), "http://[::1]:18080/v1/models");
        assert!(validate("https://[::1]:18080", "/v1/models", false).is_err(), "loopback refused unless local is allowed");
        let t = target("http://[::1]:18080", "/v1/chat/completions", true).await.unwrap();
        assert!(t.pinned.is_none(), "an address needs no name held");
        assert!(target("http://[::1]:18080", "/v1/models", false).await.is_err());
        let t = target("http://localhost:18080", "/v1/models", true).await.unwrap();
        let (host, addrs) = t.pinned.as_ref().expect("a name is held to what it resolved to");
        assert_eq!(host, "localhost");
        assert!(addrs.iter().all(|a| a.ip().is_loopback()), "{addrs:?}");
    }

    #[test]
    fn syntax_check_and_blocklist_catch_bracketed_ipv6_and_transition_ranges() {
        // Bracketed IPv6 literals must be caught offline at config time.
        assert!(check_base_url_syntax("https://[::1]:8080", false).is_err());
        assert!(check_base_url_syntax("http://[::1]:8080", true).is_ok());
        assert!(check_base_url_syntax("http://[fe80::1]/", true).is_err());
        assert!(check_base_url_syntax("https://[fe80::1]/", false).is_err());
        assert!(check_base_url_syntax("http://[::169.254.169.254]/", true).is_err());
        assert!(check_base_url_syntax("http://[::ffff:169.254.169.254]/", true).is_err());
        assert!(check_base_url_syntax("http://[64:ff9b::169.254.169.254]/", true).is_err());
        assert!(check_base_url_syntax("http://[64:ff9b:1::169.254.169.254]/", true).is_err());
        assert!(check_base_url_syntax("http://[2002:a9fe:a9fe::]/", true).is_err());
        // Teredo encoding XORed client IPv4 169.254.169.254 -> !0xa9fea9fe = 0x56015601
        assert!(check_base_url_syntax("http://[2001:0000:0101:0101:0000:0000:5601:5601]/", true).is_err());

        for ip in [
            "::127.0.0.1",
            "::169.254.169.254",
            "64:ff9b::127.0.0.1",
            "64:ff9b::10.0.0.1",
            "64:ff9b:1::1.1.1.1",
            "2002:7f00:0001::",
            "2002:0a00:0001::",
            "2001:0000:4136:e378:8000:63bf:3fff:fdd2",
            "224.0.0.1",
            "ff02::1",
            "198.18.0.1",
            "198.19.255.254",
            "240.0.0.1",
        ] {
            assert!(is_disallowed_ip(ip.parse::<IpAddr>().unwrap()), "{ip} should be disallowed");
        }
        for ip in ["1.1.1.1", "2606:4700:4700::1111", "64:ff9b::1.1.1.1", "2002:0101:0101::"] {
            assert!(!is_disallowed_ip(ip.parse::<IpAddr>().unwrap()), "{ip} should be allowed");
        }
        // What a name resolved to: the fake-IP pool is let through (a proxy's DNS answers every public name from it),
        // and nothing else that is refused when written is.
        for ip in ["198.18.0.1", "198.19.255.254"] {
            assert!(!resolved_ip_blocked(ip.parse::<IpAddr>().unwrap(), false), "{ip} should be allowed when resolved");
        }
        for ip in ["127.0.0.1", "10.0.0.1", "169.254.169.254", "::ffff:198.18.0.1", "64:ff9b::127.0.0.1"] {
            assert!(resolved_ip_blocked(ip.parse::<IpAddr>().unwrap(), false), "{ip} stays refused when resolved");
        }
        // (the pool's neighbours are public addresses either way)
        for ip in ["198.17.255.255", "198.20.0.1"] {
            assert!(!resolved_ip_blocked(ip.parse::<IpAddr>().unwrap(), false) && !is_disallowed_ip(ip.parse::<IpAddr>().unwrap()), "{ip}");
        }
        assert!(resolved_ip_blocked("169.254.169.254".parse::<IpAddr>().unwrap(), true), "metadata stays refused for a local endpoint");
    }
}
