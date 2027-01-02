//! Reaching a site: which addresses may be, and a page fetched from one.

use std::net::{IpAddr, SocketAddr};
use std::time::Duration;

use serde::Deserialize;

use crate::ai::egress::{ip_blocked, resolved_ip_blocked};

/// The most of a page that is read.
pub const MOST_BYTES: usize = 4 << 20;
/// How long a page may take, its redirects with it.
const PAGE_TIME: Duration = Duration::from_secs(25);
const CONNECT_TIME: Duration = Duration::from_secs(12);
const MOST_REDIRECTS: usize = 8;
/// What a site is told is reading it: an automated reader, and no browser it is not.
pub const READER: &str = "Mozilla/5.0 (compatible; WebReader/1.0)";

/// The Agent's `/internet` rules (`app/src/gate/netgate.ts`), as they were when it asked: open but for the hosts denied,
/// only the hosts allowed, or shut. A rule for a host holds for its subdomains.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default)]
pub struct Gate {
    pub mode: String,
    pub allow: Vec<String>,
    pub deny: Vec<String>,
}

impl Gate {
    pub fn check(&self, host: &str) -> Result<(), String> {
        let host = bare(host).trim_end_matches('.').to_ascii_lowercase();
        let holds = |list: &[String]| list.iter().map(|e| bare(e.trim()).trim_end_matches('.').to_ascii_lowercase()).any(|e| !e.is_empty() && (host == e || host.ends_with(&format!(".{e}"))));
        if holds(&self.deny) {
            return Err(format!("{host} is on the deny list (/internet)"));
        }
        match self.mode.as_str() {
            "blocked" => Err("the internet is off for the Agent (/internet)".into()),
            "allowlist" if !holds(&self.allow) => Err(format!("{host} is not on the allow list (/internet)")),
            _ => Ok(()),
        }
    }
}

/// An address of six parts as it is written in a URL, `[2001:db8::1]`, without its brackets.
fn bare(host: &str) -> &str {
    host.trim_start_matches('[').trim_end_matches(']')
}

/// Whether `ip` is this computer's own, or its network's, though it is a public one: as every computer's is where there
/// is IPv6, and a server's. A site learns it from a visit, and what listens here is not for its pages. The address this
/// computer would speak to `ip` from says so; nothing is sent to ask.
fn is_ours(ip: IpAddr) -> bool {
    let from = if ip.is_ipv4() { "0.0.0.0:0" } else { "[::]:0" };
    let here = std::net::UdpSocket::bind(from).and_then(|s| s.connect((ip, 443)).and_then(|()| s.local_addr()));
    here.is_ok_and(|here| beside(here.ip(), ip))
}

/// The same computer, or the same network of its own (IPv6: a /64 is one network's).
fn beside(here: IpAddr, ip: IpAddr) -> bool {
    match (here, ip) {
        (IpAddr::V6(a), IpAddr::V6(b)) => a.segments()[..4] == b.segments()[..4],
        _ => here == ip,
    }
}

/// `host`'s addresses, every one of them on the public internet: a name that answers one that is not is refused whole.
/// Who connects, connects to these, so that the name cannot answer another address in between.
pub async fn resolve(host: &str, port: u16) -> Result<Vec<SocketAddr>, String> {
    let refused = |ip: IpAddr| format!("{host} is an address of this computer or its network ({ip}), which the Agent does not open");
    let bare = bare(host);
    // (a test's own site, by a name that is nobody's: the one way to a server on this computer, and in no build but a test's)
    #[cfg(test)]
    if let Some(at) = tests::SITE.get().filter(|_| matches!(bare, "site.test" | "shop.test")) {
        return Ok(vec![*at]);
    }
    if let Ok(ip) = bare.parse::<IpAddr>() {
        return if ip_blocked(ip, false) || is_ours(ip) { Err(refused(ip)) } else { Ok(vec![SocketAddr::new(ip, port)]) };
    }
    let addrs: Vec<SocketAddr> = tokio::time::timeout(CONNECT_TIME, tokio::net::lookup_host((bare, port)))
        .await
        .map_err(|_| format!("{host} could not be looked up in time"))?
        .map_err(|_| format!("there is no site at {host} (its name was not found)"))?
        .collect();
    match addrs.iter().find(|a| resolved_ip_blocked(a.ip(), false) || is_ours(a.ip())) {
        Some(bad) => Err(refused(bad.ip())),
        None if addrs.is_empty() => Err(format!("there is no site at {host} (its name was not found)")),
        None => Ok(addrs),
    }
}

/// `text` as the address of a page: http or https (`example.com` is https), with a host and no name or password in it.
pub fn page_url(text: &str) -> Result<url::Url, String> {
    let text = text.trim();
    if text.is_empty() {
        return Err("give the page's url".into());
    }
    if text.len() > 8192 {
        return Err("the url is too long".into());
    }
    let parsed = match url::Url::parse(text) {
        // ("localhost:3000" and "example.com:8080" parse as a scheme of that name)
        Ok(u) if text.contains("://") || matches!(u.scheme(), "http" | "https" | "file" | "data" | "javascript" | "about" | "blob" | "view-source") => u,
        _ if text.contains("://") => return Err(format!("{text} is not a web address")),
        _ => url::Url::parse(&format!("https://{text}")).map_err(|_| format!("{text} is not a web address"))?,
    };
    if !matches!(parsed.scheme(), "http" | "https") {
        return Err(format!("only http and https pages are opened, not {}:", parsed.scheme()));
    }
    if !parsed.username().is_empty() || parsed.password().is_some() {
        return Err("the url has a name or password in it: leave them out".into());
    }
    if parsed.host_str().is_none_or(str::is_empty) {
        return Err(format!("{text} is not a web address"));
    }
    Ok(parsed)
}

/// A page as it came.
pub struct Page {
    /// Where it was in the end, its redirects followed.
    pub url: String,
    pub status: u16,
    pub content_type: String,
    pub body: Vec<u8>,
    /// It was longer than what was read.
    pub cut: bool,
}

/// What a request says of who reads (the page's language, as the Agent's window has it): only what a header may hold.
pub fn language(asked: &str) -> String {
    let ok = !asked.is_empty() && asked.len() <= 64 && asked.bytes().all(|b| b.is_ascii_alphanumeric() || b"-,;=. ".contains(&b));
    if ok { asked.to_string() } else { "en".into() }
}

/// How a page is asked for.
#[derive(Clone, Copy)]
pub struct Asked<'a> {
    pub gate: &'a Gate,
    pub lang: &'a str,
    /// An address of the owner's own, which may be on their network (their SearXNG).
    pub own: bool,
    /// A header with the owner's key, for the one address asked.
    pub key: Option<(&'static str, &'a str)>,
}

/// The page at `url`, each redirect checked as the first address was; none is followed from an address of the owner's own
/// or from one that was given their key.
pub async fn get(url: url::Url, most: usize, asked: Asked<'_>) -> Result<Page, String> {
    tokio::time::timeout(PAGE_TIME, get_within(url, most, asked)).await.map_err(|_| format!("the page did not answer within {} seconds", PAGE_TIME.as_secs()))?
}

async fn get_within(mut url: url::Url, most: usize, Asked { gate, lang, own, key }: Asked<'_>) -> Result<Page, String> {
    for _ in 0..=MOST_REDIRECTS {
        let host = url.host_str().unwrap_or("").to_string();
        let mut client = reqwest::Client::builder()
            .user_agent(READER)
            // (one in between would look the name up again, and might find this computer under it)
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .connect_timeout(CONNECT_TIME);
        if !own {
            gate.check(&host)?;
            let addrs = resolve(&host, url.port_or_known_default().unwrap_or(443)).await?;
            client = client.resolve_to_addrs(&host, &addrs);
        }
        let client = client.build().map_err(|e| format!("no connection could be made: {e}"))?;
        let mut request = client.get(url.clone());
        if let Some((name, value)) = key {
            let value = reqwest::header::HeaderValue::from_str(value).map_err(|_| "the key is not one a request can carry")?;
            request = request.header(name, value);
        }
        let mut answer = request
            .header("accept", "text/html,application/xhtml+xml,application/json;q=0.9,text/plain;q=0.9,*/*;q=0.5")
            .header("accept-language", language(lang))
            .send()
            .await
            .map_err(|e| said(&host, &e))?;
        let status = answer.status();
        let header = |name: &str| answer.headers().get(name).and_then(|v| v.to_str().ok()).unwrap_or("").to_string();
        if status.is_redirection() && !header("location").is_empty() {
            if own || key.is_some() {
                return Err(format!("{host} sends its reader on to another address"));
            }
            let next = url.join(&header("location")).map_err(|_| format!("{host} sends its reader on to something that is no address"))?;
            url = page_url(next.as_str())?;
            continue;
        }
        let content_type = header("content-type");
        let mut body = Vec::new();
        let mut cut = false;
        while let Some(chunk) = answer.chunk().await.map_err(|e| said(&host, &e))? {
            let room = most.saturating_sub(body.len());
            body.extend_from_slice(&chunk[..chunk.len().min(room)]);
            if chunk.len() > room {
                cut = true;
                break;
            }
        }
        return Ok(Page { url: url.into(), status: status.as_u16(), content_type, body, cut });
    }
    Err(format!("the page was sent on more than {MOST_REDIRECTS} times"))
}

/// A failed request in the words of someone who was waiting for a page.
fn said(host: &str, e: &reqwest::Error) -> String {
    let mut cause = String::new();
    let mut source = std::error::Error::source(e);
    while let Some(s) = source {
        cause = s.to_string();
        source = s.source();
    }
    if e.is_timeout() {
        format!("{host} did not answer in time")
    } else if e.is_connect() {
        format!("{host} could not be connected to{}", if cause.is_empty() { String::new() } else { format!(" ({cause})") })
    } else {
        format!("{host} did not answer as a site does{}", if cause.is_empty() { String::new() } else { format!(" ({cause})") })
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    pub static SITE: std::sync::OnceLock<SocketAddr> = std::sync::OnceLock::new();

    #[test]
    fn a_pages_address_is_http_or_https_and_carries_no_name() {
        for (given, want) in [("example.com/a b", "https://example.com/a%20b"), ("  http://example.com ", "http://example.com/"), ("example.com:8080/x", "https://example.com:8080/x"), ("HTTPS://Example.com", "https://example.com/")] {
            assert_eq!(page_url(given).unwrap().as_str(), want, "{given}");
        }
        for (given, why) in [("file:///etc/passwd", "only http"), ("javascript:alert(1)", "only http"), ("data:text/html,x", "only http"), ("about:blank", "only http"), ("ftp://example.com/x", "only http"), ("https://me:secret@example.com", "name or password"), ("", "give the page"), ("https://", "not a web address")] {
            let e = page_url(given).unwrap_err();
            assert!(e.contains(why), "{given}: {e}");
        }
    }

    #[test]
    fn the_gate_holds_for_a_host_and_its_subdomains() {
        let gate = |mode: &str, allow: &[&str], deny: &[&str]| Gate { mode: mode.into(), allow: allow.iter().map(|s| s.to_string()).collect(), deny: deny.iter().map(|s| s.to_string()).collect() };
        assert!(gate("open", &[], &[]).check("example.com").is_ok());
        assert!(Gate::default().check("example.com").is_ok());
        assert!(gate("open", &[], &["example.com"]).check("www.Example.com.").unwrap_err().contains("deny list"));
        assert!(gate("open", &[], &["example.com"]).check("notexample.com").is_ok());
        assert!(gate("allowlist", &["example.com"], &[]).check("a.b.example.com").is_ok());
        assert!(gate("allowlist", &["example.com"], &[]).check("example.org").unwrap_err().contains("allow list"));
        assert!(gate("allowlist", &["example.com"], &["bad.example.com"]).check("bad.example.com").is_err());
        assert!(gate("blocked", &["example.com"], &[]).check("example.com").unwrap_err().contains("off"));
        assert!(gate("open", &[], &["2001:db8::1"]).check("[2001:DB8::1]").is_err() && gate("open", &[], &["[2001:db8::1]"]).check("2001:db8::1").is_err());
    }

    #[test]
    fn a_public_address_of_this_computers_own_network_is_known_for_what_it_is() {
        let ip = |s: &str| s.parse::<IpAddr>().unwrap();
        assert!(beside(ip("2001:db8:1:2::10"), ip("2001:db8:1:2:abcd::1")) && !beside(ip("2001:db8:1:2::10"), ip("2001:db8:1:3::10")));
        assert!(beside(ip("203.0.113.7"), ip("203.0.113.7")) && !beside(ip("203.0.113.7"), ip("203.0.113.8")));
        // What speaks to itself speaks from the address it speaks to, whichever it is.
        assert!(is_ours(ip("127.0.0.1")));
        assert!(!is_ours(ip("1.1.1.1")));
    }

    #[tokio::test]
    async fn no_address_of_this_computer_or_its_network_is_resolved() {
        for host in ["127.0.0.1", "localhost", "[::1]", "192.168.1.1", "10.0.0.8", "172.16.3.4", "169.254.169.254", "100.64.0.1", "0.0.0.0", "[::ffff:127.0.0.1]", "[fd00::1]"] {
            let e = resolve(host, 80).await.unwrap_err();
            assert!(e.contains("this computer or its network"), "{host}: {e}");
        }
        assert_eq!(resolve("1.1.1.1", 443).await.unwrap(), vec!["1.1.1.1:443".parse().unwrap()]);
    }

    #[tokio::test]
    async fn a_page_on_this_computer_is_not_fetched_and_the_owners_own_is() {
        let server = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = server.local_addr().unwrap().port();
        let app = axum::Router::new()
            .route("/long", axum::routing::get(|| async { "x".repeat(5000) }))
            .route("/away", axum::routing::get(|| async { axum::response::Redirect::temporary("http://127.0.0.1/") }));
        tokio::spawn(async move { axum::serve(server, app).await.unwrap() });
        let at = |path: &str| page_url(&format!("http://127.0.0.1:{port}{path}")).unwrap();
        let gate = Gate::default();
        let anyones = Asked { gate: &gate, lang: "en", own: false, key: None };
        let owners = Asked { own: true, ..anyones };
        assert!(get(at("/long"), 100, anyones).await.err().unwrap().contains("this computer"));
        let page = get(at("/long"), 100, owners).await.unwrap();
        assert_eq!((page.status, page.body.len(), page.cut), (200, 100, true));
        assert!(get(at("/away"), 100, owners).await.err().unwrap().contains("another address"));
    }

    #[test]
    fn a_language_is_a_header_or_english() {
        assert_eq!(language("en-AU,en;q=0.9"), "en-AU,en;q=0.9");
        assert_eq!(language("en\r\nx: y"), "en");
        assert_eq!(language(""), "en");
    }
}
