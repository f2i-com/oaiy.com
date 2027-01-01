//! The way out of the Agent's browser: a proxy on this computer that every request of its pages goes through, and that
//! opens no address of this computer or its network, nor one the Agent's `/internet` rules refuse.
//!
//! A browser asked not to open such an address still would for a page: a picture, a redirect, a script's request or
//! socket, a name that answers a public address when it is looked at and an inner one when it is connected to. Here the
//! name is resolved once, checked, and that address connected to, whatever asked.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::watch;

use super::net::{resolve, Gate};

const MOST_HEAD: usize = 64 << 10;
const HEAD_TIME: Duration = Duration::from_secs(30);
const CONNECT_TIME: Duration = Duration::from_secs(12);

/// What was refused lately, and why: the browser itself only says that a connection failed.
type Refused = Arc<Mutex<VecDeque<(String, String)>>>;

pub struct Proxy {
    pub port: u16,
    gate: Arc<watch::Sender<Gate>>,
    refused: Refused,
    task: tokio::task::JoinHandle<()>,
}

impl Drop for Proxy {
    fn drop(&mut self) {
        self.task.abort();
    }
}

impl Proxy {
    pub async fn start(gate: Gate) -> Result<Proxy, String> {
        let listener = TcpListener::bind("127.0.0.1:0").await.map_err(|e| format!("the browser's way out could not be opened: {e}"))?;
        let port = listener.local_addr().map_err(|e| e.to_string())?.port();
        let (gate, rules) = watch::channel(gate);
        let gate = Arc::new(gate);
        let refused = Refused::default();
        let why = Arc::clone(&refused);
        let task = tokio::spawn(async move {
            // (the connections end with the browser's session: dropped with this task)
            let mut open = tokio::task::JoinSet::new();
            loop {
                tokio::select! {
                    made = listener.accept() => match made {
                        Ok((client, _)) => { open.spawn(serve(client, rules.clone(), Arc::clone(&why))); }
                        Err(_) => tokio::time::sleep(Duration::from_millis(50)).await,
                    },
                    Some(_) = open.join_next() => {}
                }
            }
        });
        Ok(Proxy { port, gate, refused, task })
    }

    /// Where its rules are changed: for what is asked from then on, and for what is open, which ends where they refuse it.
    pub fn rules(&self) -> Arc<watch::Sender<Gate>> {
        Arc::clone(&self.gate)
    }

    /// Why `host` was refused, when it was.
    pub fn why_refused(&self, host: &str) -> Option<String> {
        let refused = self.refused.lock().unwrap_or_else(|p| p.into_inner());
        refused.iter().rev().find(|(h, _)| h.eq_ignore_ascii_case(host)).map(|(_, why)| why.clone())
    }
}

/// A request's first line and headers, and what came after them.
async fn head(client: &mut TcpStream) -> Option<(String, Vec<u8>)> {
    let mut got = Vec::with_capacity(4096);
    loop {
        if let Some(end) = got.windows(4).position(|w| w == b"\r\n\r\n") {
            let rest = got.split_off(end + 4);
            return Some((String::from_utf8(got).ok()?, rest));
        }
        if got.len() > MOST_HEAD || client.read_buf(&mut got).await.ok()? == 0 {
            return None;
        }
    }
}

/// Where a request goes, and what is sent there first: for `CONNECT host:port` nothing; for `GET http://host/path` the
/// same request as the site itself is asked it.
fn route(head: &str) -> Option<(String, u16, Option<String>)> {
    let (first, rest) = head.split_once("\r\n")?;
    let mut words = first.split(' ');
    let (method, target, version) = (words.next()?, words.next()?, words.next()?);
    if method.eq_ignore_ascii_case("CONNECT") {
        let (host, port) = target.rsplit_once(':')?;
        return Some((host.to_string(), port.parse().ok()?, None));
    }
    // (a request for a path alone is a page's or a program's own, asked of this port as if it were a site)
    let url = url::Url::parse(target).ok().filter(|u| u.scheme() == "http")?;
    let host = url.host_str()?.to_string();
    let path = match url.query() {
        Some(q) => format!("{}?{q}", url.path()),
        None => url.path().to_string(),
    };
    let upgrade = rest.lines().any(|l| l.to_ascii_lowercase().starts_with("upgrade:"));
    let mut asked = format!("{method} {path} {version}\r\n");
    for line in rest.lines().filter(|l| !l.is_empty()) {
        let name = line.split(':').next().unwrap_or("").to_ascii_lowercase();
        if name.starts_with("proxy-") || (name == "connection" && !upgrade) {
            continue;
        }
        asked.push_str(line);
        asked.push_str("\r\n");
    }
    // One request a connection: the next may be for another site.
    if !upgrade {
        asked.push_str("Connection: close\r\n");
    }
    asked.push_str("\r\n");
    Some((host, url.port_or_known_default().unwrap_or(80), Some(asked)))
}

async fn serve(mut client: TcpStream, mut gate: watch::Receiver<Gate>, refused: Refused) {
    let Ok(Some((head, rest))) = tokio::time::timeout(HEAD_TIME, head(&mut client)).await else { return };
    let Some((host, port, first)) = route(&head) else {
        let _ = client.write_all(b"HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\nConnection: close\r\n\r\n").await;
        return;
    };
    let rules = gate.borrow_and_update().clone();
    let site = match rules.check(&host) {
        Ok(()) => connect(&host, port).await,
        Err(e) => Err(e),
    };
    let mut site = match site {
        Ok(s) => s,
        Err(why) => {
            {
                let mut list = refused.lock().unwrap_or_else(|p| p.into_inner());
                if list.len() >= 64 {
                    list.pop_front();
                }
                list.push_back((host.clone(), why));
            }
            let _ = client.write_all(b"HTTP/1.1 403 Forbidden\r\nContent-Type: text/plain\r\nContent-Length: 11\r\nConnection: close\r\n\r\nnot opened\n").await;
            return;
        }
    };
    let begun = match &first {
        Some(request) => site.write_all(request.as_bytes()).await,
        None => client.write_all(b"HTTP/1.1 200 Connection established\r\n\r\n").await,
    };
    if begun.is_err() || (!rest.is_empty() && site.write_all(&rest).await.is_err()) {
        return;
    }
    both_ways(client, site, host, gate).await;
}

/// What the page and the site say to each other, until one ends it or the rules refuse the site: a page that is open holds
/// its connections for as long as it likes.
async fn both_ways(mut client: TcpStream, mut site: TcpStream, host: String, mut gate: watch::Receiver<Gate>) {
    let mut copied = std::pin::pin!(tokio::io::copy_bidirectional(&mut client, &mut site));
    loop {
        tokio::select! {
            _ = &mut copied => return,
            changed = gate.changed() => {
                if changed.is_err() || gate.borrow_and_update().check(&host).is_err() {
                    return;
                }
            }
        }
    }
}

async fn connect(host: &str, port: u16) -> Result<TcpStream, String> {
    let addrs = resolve(host, port).await?;
    match tokio::time::timeout(CONNECT_TIME, TcpStream::connect(&addrs[..])).await {
        Ok(Ok(s)) => Ok(s),
        Ok(Err(e)) => Err(format!("{host} could not be connected to ({e})")),
        Err(_) => Err(format!("{host} did not answer in time")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_request_is_passed_on_as_the_site_is_asked_it() {
        assert_eq!(route("CONNECT example.com:443 HTTP/1.1\r\nHost: example.com:443\r\n\r\n"), Some(("example.com".into(), 443, None)));
        assert_eq!(route("CONNECT [::1]:443 HTTP/1.1\r\n\r\n"), Some(("[::1]".into(), 443, None)));
        let (host, port, first) = route("GET http://example.com:8080/a?b=1 HTTP/1.1\r\nHost: example.com:8080\r\nProxy-Connection: keep-alive\r\nConnection: keep-alive\r\nAccept: */*\r\n\r\n").unwrap();
        assert_eq!((host.as_str(), port), ("example.com", 8080));
        assert_eq!(first.unwrap(), "GET /a?b=1 HTTP/1.1\r\nHost: example.com:8080\r\nAccept: */*\r\nConnection: close\r\n\r\n");
        let (_, _, socket) = route("GET http://example.com/live HTTP/1.1\r\nHost: example.com\r\nConnection: Upgrade\r\nUpgrade: websocket\r\n\r\n").unwrap();
        assert!(socket.unwrap().contains("Connection: Upgrade\r\nUpgrade: websocket\r\n"));
        for bad in ["GET / HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n", "GET ftp://example.com/ HTTP/1.1\r\n\r\n", "nonsense\r\n\r\n", "CONNECT example.com HTTP/1.1\r\n\r\n"] {
            assert_eq!(route(bad), None, "{bad}");
        }
    }

    #[tokio::test]
    async fn an_address_of_this_computer_is_refused_by_both_ways_and_said() {
        let inner = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = inner.local_addr().unwrap().port();
        let proxy = Proxy::start(Gate::default()).await.unwrap();
        for request in [format!("CONNECT 127.0.0.1:{port} HTTP/1.1\r\n\r\n"), format!("GET http://127.0.0.1:{port}/ HTTP/1.1\r\nHost: x\r\n\r\n"), format!("CONNECT localhost:{port} HTTP/1.1\r\n\r\n")] {
            let mut c = TcpStream::connect(("127.0.0.1", proxy.port)).await.unwrap();
            c.write_all(request.as_bytes()).await.unwrap();
            let mut answer = String::new();
            c.read_to_string(&mut answer).await.unwrap();
            assert!(answer.starts_with("HTTP/1.1 403"), "{request}: {answer}");
        }
        assert!(proxy.why_refused("LOCALHOST").unwrap().contains("this computer or its network"));
        // Nothing reached the inner server.
        assert!(tokio::time::timeout(Duration::from_millis(200), inner.accept()).await.is_err());
        proxy.rules().send_replace(Gate { mode: "blocked".into(), ..Default::default() });
        let mut c = TcpStream::connect(("127.0.0.1", proxy.port)).await.unwrap();
        c.write_all(b"CONNECT example.com:443 HTTP/1.1\r\n\r\n").await.unwrap();
        let mut answer = String::new();
        c.read_to_string(&mut answer).await.unwrap();
        assert!(answer.starts_with("HTTP/1.1 403") && proxy.why_refused("example.com").unwrap().contains("off"));
    }

    #[tokio::test]
    async fn what_is_open_to_a_site_ends_when_the_rules_refuse_it() {
        let (ours, theirs) = (TcpListener::bind("127.0.0.1:0").await.unwrap(), TcpListener::bind("127.0.0.1:0").await.unwrap());
        let (gate, rules) = watch::channel(Gate::default());
        let mut page = TcpStream::connect(ours.local_addr().unwrap()).await.unwrap();
        let (client, _) = ours.accept().await.unwrap();
        // (its connection to the site is made here: an address of this computer is refused by `connect`)
        let site = TcpStream::connect(theirs.local_addr().unwrap()).await.unwrap();
        let (mut server, _) = theirs.accept().await.unwrap();
        let held = tokio::spawn(both_ways(client, site, "live.example.com".into(), rules));
        let mut got = [0u8; 2];
        page.write_all(b"hi").await.unwrap();
        server.read_exact(&mut got).await.unwrap();
        // Rules that say nothing of it leave it be.
        gate.send_replace(Gate { deny: vec!["example.org".into()], ..Default::default() });
        server.write_all(b"yo").await.unwrap();
        page.read_exact(&mut got).await.unwrap();
        assert!(&got == b"yo" && !held.is_finished());
        gate.send_replace(Gate { deny: vec!["example.com".into()], ..Default::default() });
        assert_eq!(tokio::time::timeout(Duration::from_secs(5), page.read(&mut got)).await.unwrap().unwrap(), 0);
    }
}
