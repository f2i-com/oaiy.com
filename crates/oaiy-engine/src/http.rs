//! Just enough HTTP/1.1 for a JSON API: requests with a `Content-Length` or
//! chunked body, `Expect: 100-continue`, keep-alive, and responses that are
//! either whole (`Content-Length`) or streamed (chunked, for server-sent
//! events). A matching client ([`fetch`]) reads the same subset back, so a
//! host can proxy one of these servers without buffering its event streams.
//!
//! Shared by `oaiy-llm-server` and `oaiy-studio`; std-only like the rest of the core.

use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpStream, ToSocketAddrs};
use std::time::{Duration, Instant};

/// Largest request body accepted (images arrive inline as base64).
pub const MAX_BODY: usize = 64 << 20;

/// How long a request's line and headers may take to arrive once its first byte has, and its body besides that at
/// [`BODY_RATE`] at the least. Each read alone waits [`IDLE`], so without them a client sending a byte now and then held
/// its thread for as long as it liked.
const HEAD_WITHIN: Duration = Duration::from_secs(30);
const BODY_RATE: usize = 128 << 10;

pub struct Request {
    pub method: String,
    pub path: String,
    headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl Request {
    /// A request built in memory (tests, and hosts that dispatch internally).
    pub fn new(method: &str, path: &str, headers: Vec<(String, String)>, body: Vec<u8>) -> Request {
        Request { method: method.into(), path: path.into(), headers, body }
    }

    /// A header's value (case-insensitive name).
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers.iter().find(|(k, _)| k.eq_ignore_ascii_case(name)).map(|(_, v)| v.as_str())
    }

    pub fn headers(&self) -> &[(String, String)] {
        &self.headers
    }

    /// The path without its query string.
    pub fn route(&self) -> &str {
        self.path.split('?').next().unwrap_or("")
    }

    /// A query-string parameter, percent-decoded.
    pub fn query(&self, name: &str) -> Option<String> {
        let query = self.path.split_once('?')?.1;
        query.split('&').find_map(|pair| {
            let (k, v) = pair.split_once('=').unwrap_or((pair, ""));
            (percent_decode(k) == name).then(|| percent_decode(v))
        })
    }

    fn keep_alive(&self) -> bool {
        !self.header("connection").is_some_and(|v| v.eq_ignore_ascii_case("close"))
    }
}

/// `%XX` and `+` decoding for query strings; invalid escapes are kept as-is.
pub fn percent_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        match b[i] {
            b'+' => out.push(b' '),
            b'%' if i + 2 < b.len() => {
                let hex = std::str::from_utf8(&b[i + 1..i + 3]).ok().and_then(|h| u8::from_str_radix(h, 16).ok());
                match hex {
                    Some(v) => {
                        out.push(v);
                        i += 2;
                    }
                    None => out.push(b'%'),
                }
            }
            c => out.push(c),
        }
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

pub enum ReadError {
    /// The client closed the connection between requests.
    Closed,
    /// A malformed request: answer 400 and close.
    Bad(String),
    /// Refused on its head by the server's gate ([`serve_gated`]): answer it and close, its body unread.
    Refused(Refusal),
    Io,
}

/// A request refused on its head alone, before its body is read (a missing key, a page of another site): its
/// status and JSON body.
pub struct Refusal {
    pub status: u16,
    pub body: String,
}

impl Refusal {
    /// A refusal in the shape OpenAI clients read (`{"error": {"message", "type", "code"}}`).
    pub fn new(status: u16, message: &str, code: &str) -> Refusal {
        let error = crate::json::Json::obj([
            ("message", crate::json::Json::str(message)),
            ("type", crate::json::Json::str("invalid_request_error")),
            ("code", crate::json::Json::str(code)),
        ]);
        Refusal { status, body: crate::json::Json::obj([("error", error)]).to_json() }
    }
}

/// Whether a `Host` (or an origin's host), its port aside, is this computer's loopback: `localhost` (and names under
/// it, which browsers keep on loopback whatever DNS says) or a loopback address.
pub fn loopback_name(host: &str) -> bool {
    let host = host.trim().to_ascii_lowercase();
    if let Some(rest) = host.strip_prefix('[') {
        let Some((inner, after)) = rest.split_once(']') else {
            return false;
        };
        let port_ok = after.is_empty()
            || after
                .strip_prefix(':')
                .is_some_and(|p| !p.is_empty() && p.parse::<u16>().is_ok());
        return port_ok
            && inner
                .parse::<std::net::Ipv6Addr>()
                .is_ok_and(|ip| ip.to_canonical().is_loopback());
    }
    if let Ok(ip) = host.parse::<std::net::IpAddr>() {
        return ip.to_canonical().is_loopback();
    }
    let name = match host.rsplit_once(':') {
        Some((name, port)) if !port.is_empty() && port.parse::<u16>().is_ok() => name,
        Some(_) => return false,
        None => host.as_str(),
    };
    if let Ok(ip) = name.parse::<std::net::Ipv4Addr>() {
        return ip.is_loopback();
    }
    if name == "localhost" {
        return true;
    }
    if let Some(prefix) = name.strip_suffix(".localhost") {
        return !prefix.is_empty()
            && !prefix.starts_with('.')
            && !prefix.ends_with('.')
            && prefix.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'.');
    }
    false
}

/// Whether an `Origin` is a page served from this computer's loopback.
pub fn loopback_origin(origin: &str) -> bool {
    let origin = origin.trim();
    let rest = origin.strip_prefix("http://").or_else(|| origin.strip_prefix("https://"));
    rest.is_some_and(|host| !host.contains('/') && loopback_name(host))
}

/// Whether a listener's host (`127.0.0.1`, `::1`, `localhost`) is this computer's loopback alone: what reaches it then
/// should name loopback as its `Host` too ([`loopback_gate`]).
pub fn listens_on_loopback(host: &str) -> bool {
    let host = host.trim().trim_start_matches('[').trim_end_matches(']');
    host.eq_ignore_ascii_case("localhost") || host.parse::<std::net::IpAddr>().is_ok_and(|ip| ip.to_canonical().is_loopback())
}

/// Whether an `Authorization` header carries `key` as a bearer token: its scheme in any case (as RFC 9110 has it), the
/// key compared in a time that does not tell how much of it a guess had right.
pub fn key_matches(header: Option<&str>, key: &str) -> bool {
    let Some((scheme, given)) = header.map(str::trim).and_then(|h| h.split_once(' ')) else { return false };
    scheme.eq_ignore_ascii_case("bearer") && same_secret(given.trim().as_bytes(), key.as_bytes())
}

/// Two secrets compared in a time that does not depend on where they first differ.
pub fn same_secret(a: &[u8], b: &[u8]) -> bool {
    let mut diff = a.len() ^ b.len();
    for i in 0..a.len().max(b.len()) {
        diff |= usize::from(a.get(i).copied().unwrap_or(0) ^ b.get(i).copied().unwrap_or(0));
    }
    std::hint::black_box(diff) == 0
}

/// The gate of a server a web page in this computer's browser can reach, as `oaiy-llm-server`'s is (for
/// [`serve_gated`]): on one that listens on loopback only (`loopback`), a `Host` naming anything else (a site's name
/// pointed at 127.0.0.1, which a browser takes for that site's own server: DNS rebinding); with no key, a page of
/// another site (an `Origin` not of this computer's loopback); with a key, a request without it, but on the `open`
/// routes (a health probe's) and a preflight.
pub fn loopback_gate(key: Option<&str>, loopback: bool, req: &Request, open: &[&str]) -> Option<Refusal> {
    if loopback && req.header("host").is_some_and(|h| !loopback_name(h)) {
        return Some(Refusal::new(403, "this server answers to its loopback address only (localhost or 127.0.0.1)", "forbidden_host"));
    }
    match key.filter(|k| !k.is_empty()) {
        None if req.header("origin").is_some_and(|o| !loopback_origin(o)) => {
            Some(Refusal::new(403, "this server has no API key, so it answers no web page but this computer's own", "forbidden_origin"))
        }
        Some(key) if req.method != "OPTIONS" && !open.contains(&req.route()) && !key_matches(req.header("authorization"), key) => {
            Some(Refusal::new(401, "missing or wrong API key", "invalid_api_key"))
        }
        _ => None,
    }
}

/// The connection's reads held to a deadline: before each read from the socket, its timeout is what is left.
struct Within<'a> {
    r: &'a mut BufReader<TcpStream>,
    until: Instant,
}

impl Within<'_> {
    fn arm(&self) -> io::Result<()> {
        if !self.r.buffer().is_empty() {
            return Ok(());
        }
        let left = self.until.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Err(io::Error::new(io::ErrorKind::TimedOut, "the request took too long to arrive"));
        }
        self.r.get_ref().set_read_timeout(Some(left))
    }
}

impl Read for Within<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.arm()?;
        self.r.read(buf)
    }
}

impl BufRead for Within<'_> {
    fn fill_buf(&mut self) -> io::Result<&[u8]> {
        self.arm()?;
        self.r.fill_buf()
    }
    fn consume(&mut self, n: usize) {
        self.r.consume(n)
    }
}

/// `len` bytes of body, the buffer grown as they arrive: a `Content-Length` (or a chunk's size) is only a claim, and
/// 64 MiB made ready for each claim was 64 MiB a connection before a byte of it came.
fn read_exactly(r: &mut impl BufRead, body: &mut Vec<u8>, len: usize) -> Result<(), ReadError> {
    let at = body.len();
    body.reserve(len.min(1 << 20));
    r.take(len as u64).read_to_end(body)?;
    if body.len() - at < len {
        return Err(ReadError::Io); // closed inside the body
    }
    Ok(())
}

impl From<io::Error> for ReadError {
    fn from(_: io::Error) -> Self {
        ReadError::Io
    }
}

fn line(r: &mut impl BufRead) -> Result<String, ReadError> {
    let mut buf = Vec::new();
    let n = r.take(64 * 1024).read_until(b'\n', &mut buf)?;
    if n == 0 {
        return Err(ReadError::Closed);
    }
    if buf.last() != Some(&b'\n') {
        return Err(ReadError::Bad("header line too long".into()));
    }
    while matches!(buf.last(), Some(b'\n' | b'\r')) {
        buf.pop();
    }
    String::from_utf8(buf).map_err(|_| ReadError::Bad("header is not UTF-8".into()))
}

fn headers(r: &mut impl BufRead) -> Result<Vec<(String, String)>, ReadError> {
    let mut headers = Vec::new();
    loop {
        let h = line(r).map_err(|e| match e {
            ReadError::Closed => ReadError::Bad("connection closed inside the headers".into()),
            e => e,
        })?;
        if h.is_empty() {
            return Ok(headers);
        }
        let (k, v) = h.split_once(':').ok_or_else(|| ReadError::Bad(format!("bad header {h:?}")))?;
        headers.push((k.trim().to_string(), v.trim().to_string()));
        if headers.len() > 200 {
            return Err(ReadError::Bad("too many headers".into()));
        }
    }
}

fn chunked_body(r: &mut impl BufRead, limit: usize) -> Result<Vec<u8>, ReadError> {
    let mut body = Vec::new();
    loop {
        let size_line = line(r)?;
        let size = usize::from_str_radix(size_line.split(';').next().unwrap_or("").trim(), 16)
            .map_err(|_| ReadError::Bad("bad chunk size".into()))?;
        if size == 0 {
            // trailers, then the blank line
            while !line(r)?.is_empty() {}
            return Ok(body);
        }
        // `size` is attacker-chosen: compare without adding, which could wrap.
        if size > limit.saturating_sub(body.len()) {
            return Err(ReadError::Bad("body too large".into()));
        }
        read_exactly(r, &mut body, size)?;
        line(r)?; // the CRLF after the chunk
    }
}

/// Read one request. The client is sent the `100 Continue` interim response when it asks for it.
pub fn read_request(r: &mut BufReader<TcpStream>) -> Result<Request, ReadError> {
    read_gated(r, &mut |_| None)
}

/// [`read_request`], `gate` asked about the request's head (its body still empty) before a `100 Continue` is sent or
/// a byte of the body read. The socket's read timeout waits for the request to begin (the idle time between requests, or
/// [`FIRST_BYTE`] on a new connection); once it has, the rest has [`HEAD_WITHIN`] and its body's time at [`BODY_RATE`],
/// and the timeout is as it was after.
fn read_gated(r: &mut BufReader<TcpStream>, gate: &mut dyn FnMut(&Request) -> Option<Refusal>) -> Result<Request, ReadError> {
    if r.fill_buf()?.is_empty() {
        return Err(ReadError::Closed);
    }
    let before = r.get_ref().read_timeout().ok().flatten();
    let got = read_begun(r, gate);
    let _ = r.get_ref().set_read_timeout(before);
    got
}

fn read_begun(r: &mut BufReader<TcpStream>, gate: &mut dyn FnMut(&Request) -> Option<Refusal>) -> Result<Request, ReadError> {
    let mut r = Within { r, until: Instant::now() + HEAD_WITHIN };
    let r = &mut r;
    let mut first = line(r)?;
    while first.is_empty() {
        first = line(r)?; // tolerate stray blank lines between requests
    }
    let mut parts = first.split_whitespace();
    let (method, path) = match (parts.next(), parts.next(), parts.next()) {
        (Some(m), Some(p), Some(v)) if v.starts_with("HTTP/1.") => (m.to_string(), p.to_string()),
        _ => return Err(ReadError::Bad(format!("bad request line {first:?}"))),
    };
    let headers = headers(r)?;
    let mut req = Request { method, path, headers, body: Vec::new() };
    if let Some(refused) = gate(&req) {
        return Err(ReadError::Refused(refused));
    }
    let chunked = req.header("transfer-encoding").is_some_and(|v| v.to_ascii_lowercase().contains("chunked"));
    let len = match req.header("content-length") {
        Some(len) if !chunked => {
            let len: usize = len.parse().map_err(|_| ReadError::Bad("bad Content-Length".into()))?;
            if len > MAX_BODY {
                return Err(ReadError::Bad("request body too large".into()));
            }
            Some(len)
        }
        _ => None,
    };
    if req.header("expect").is_some_and(|v| v.eq_ignore_ascii_case("100-continue")) {
        r.r.get_mut().write_all(b"HTTP/1.1 100 Continue\r\n\r\n")?;
    }
    // (a chunked body says nothing of its size first: it has the time the largest would)
    let body_secs = if chunked { MAX_BODY } else { len.unwrap_or(0) } / BODY_RATE;
    r.until = Instant::now() + HEAD_WITHIN + Duration::from_secs(body_secs as u64);
    if chunked {
        req.body = chunked_body(r, MAX_BODY).map_err(|e| match e {
            ReadError::Bad(_) => ReadError::Bad("request body too large".into()),
            e => e,
        })?;
    } else if let Some(len) = len {
        read_exactly(r, &mut req.body, len)?;
    }
    Ok(req)
}

pub fn reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        206 => "Partial Content",
        201 => "Created",
        202 => "Accepted",
        204 => "No Content",
        304 => "Not Modified",
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        409 => "Conflict",
        413 => "Payload Too Large",
        416 => "Range Not Satisfiable",
        429 => "Too Many Requests",
        500 => "Internal Server Error",
        502 => "Bad Gateway",
        503 => "Service Unavailable",
        504 => "Gateway Timeout",
        _ => "Unknown",
    }
}

// `Authorization` is named: the `*` wildcard never covers it, so browser
// clients sending an API key would fail their preflight. Chrome also asks a
// loopback server before a page from the internet may reach it (Private
// Network Access); which origins are served is still the gateway's decision.
const COMMON: &str = "Access-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: Authorization, Content-Type, *\r\nAccess-Control-Allow-Methods: GET, POST, PUT, DELETE, OPTIONS\r\nAccess-Control-Allow-Private-Network: true\r\n";

fn valid_header_part(s: &str) -> bool {
    !s.bytes().any(|b| b == b'\r' || b == b'\n' || b == 0)
}

/// Only the head of a response whose `len`-byte body the caller writes next
/// (a file copied in pieces rather than read whole).
pub fn respond_head(w: &mut impl Write, status: u16, content_type: &str, extra: &[(&str, &str)], len: u64, keep_alive: bool) -> io::Result<()> {
    if !valid_header_part(content_type) {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "invalid response Content-Type header"));
    }
    let mut head = format!("HTTP/1.1 {status} {}\r\nContent-Type: {content_type}\r\nContent-Length: {len}\r\n{COMMON}", reason(status));
    for (k, v) in extra {
        if !valid_header_part(k) || !valid_header_part(v) {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "invalid response header"));
        }
        head.push_str(&format!("{k}: {v}\r\n"));
    }
    head.push_str(if keep_alive { "Connection: keep-alive\r\n\r\n" } else { "Connection: close\r\n\r\n" });
    w.write_all(head.as_bytes())
}

/// A whole response.
pub fn respond(w: &mut impl Write, status: u16, content_type: &str, body: &[u8], keep_alive: bool) -> io::Result<()> {
    respond_with(w, status, content_type, &[], body, keep_alive)
}

/// A whole response with extra headers (`Content-Disposition`, `Cache-Control`, ...).
pub fn respond_with(
    w: &mut impl Write,
    status: u16,
    content_type: &str,
    extra: &[(&str, &str)],
    body: &[u8],
    keep_alive: bool,
) -> io::Result<()> {
    if !valid_header_part(content_type) {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "invalid response Content-Type header"));
    }
    let mut head = format!(
        "HTTP/1.1 {status} {}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\n{COMMON}",
        reason(status),
        body.len(),
    );
    for (k, v) in extra {
        if !valid_header_part(k) || !valid_header_part(v) {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "invalid response header"));
        }
        head.push_str(&format!("{k}: {v}\r\n"));
    }
    head.push_str(if keep_alive { "Connection: keep-alive\r\n\r\n" } else { "Connection: close\r\n\r\n" });
    w.write_all(head.as_bytes())?;
    w.write_all(body)?;
    w.flush()
}

/// A streamed response: chunked transfer encoding, each `send` one chunk.
pub struct Stream<'a> {
    w: &'a mut TcpStream,
}

impl<'a> Stream<'a> {
    pub fn start(w: &'a mut TcpStream, content_type: &str) -> io::Result<Stream<'a>> {
        Self::start_status(w, 200, content_type)
    }

    /// A stream with a status other than 200 (a proxied error that streams, say).
    pub fn start_status(w: &'a mut TcpStream, status: u16, content_type: &str) -> io::Result<Stream<'a>> {
        if !valid_header_part(content_type) {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "invalid stream Content-Type header"));
        }
        let head = format!(
            "HTTP/1.1 {status} {}\r\nContent-Type: {content_type}\r\nCache-Control: no-cache\r\nTransfer-Encoding: chunked\r\n{COMMON}Connection: keep-alive\r\n\r\n",
            reason(status)
        );
        w.write_all(head.as_bytes())?;
        w.flush()?;
        Ok(Stream { w })
    }

    pub fn send(&mut self, data: &[u8]) -> io::Result<()> {
        if data.is_empty() {
            return Ok(());
        }
        write!(self.w, "{:x}\r\n", data.len())?;
        self.w.write_all(data)?;
        self.w.write_all(b"\r\n")?;
        self.w.flush()
    }

    /// The client's connection, to look at whether it is still there.
    pub fn client(&self) -> &TcpStream {
        self.w
    }

    pub fn finish(self) -> io::Result<()> {
        self.w.write_all(b"0\r\n\r\n")?;
        self.w.flush()
    }
}

/// How long a connection may sit idle between requests, and how long a write
/// may wait on a client that stopped reading (a stalled event-stream reader
/// must not hold its request -- and whatever that request holds -- forever).
const IDLE: std::time::Duration = std::time::Duration::from_secs(300);
const WRITE_STALL: std::time::Duration = std::time::Duration::from_secs(120);

/// How long a new connection may say nothing. Every server here counts its connections before anything can be asked of
/// them (a gate needs a head, and [`HEAD_WITHIN`] starts at the first byte), so a client with no key that opened them
/// and sent nothing held each slot for [`IDLE`], and the server's limit was everyone else's 503.
const FIRST_BYTE: std::time::Duration = std::time::Duration::from_secs(10);

/// Connections a server takes past its limit for a probe, each for one request: those holding the rest would otherwise
/// have a supervisor whose probe went unanswered start it again in the middle of its work.
pub const PROBE_SLOTS: usize = 4;

/// What a connection that finds `open` others is let do, on a server of `limit`: anything (`Some(false)`), one
/// probe's request (`Some(true)`, the [`PROBE_SLOTS`] past the limit), or nothing (`None`).
pub fn slot(open: usize, limit: usize) -> Option<bool> {
    (open < limit + PROBE_SLOTS).then_some(open >= limit)
}

/// Serve one connection: read requests and hand each to `handle` until the
/// client closes or asks to. `handle` returns whether the connection may be
/// kept open.
pub fn serve(stream: TcpStream, handle: impl FnMut(&Request, &mut TcpStream) -> io::Result<bool>) {
    serve_gated(stream, |_| None, handle)
}

/// [`serve`], `gate` asked about each request's head first (its body still empty): a refusal is answered at once and
/// the connection closed, without reading -- or waiting on -- a body that may be large, or slow.
pub fn serve_gated(
    stream: TcpStream,
    mut gate: impl FnMut(&Request) -> Option<Refusal>,
    mut handle: impl FnMut(&Request, &mut TcpStream) -> io::Result<bool>,
) {
    let _ = stream.set_nodelay(true);
    let _ = stream.set_read_timeout(Some(FIRST_BYTE));
    let _ = stream.set_write_timeout(Some(WRITE_STALL));
    // (One handle for both ways, not a duplicate to write to: on Windows a duplicate goes to every process started while
    // it is open. An engine started for a request would then hold that request's connection for as long as it runs, and
    // the client's would never end.)
    let mut reader = BufReader::new(stream);
    loop {
        match read_gated(&mut reader, &mut gate) {
            Ok(req) => {
                // (a client's now, that may keep it for its next request)
                let _ = reader.get_ref().set_read_timeout(Some(IDLE));
                let keep = req.keep_alive();
                match handle(&req, reader.get_mut()) {
                    Ok(true) if keep => continue,
                    _ => return,
                }
            }
            Err(ReadError::Bad(m)) => {
                let body = format!("{{\"error\":{{\"message\":{},\"type\":\"invalid_request_error\"}}}}", crate::json::Json::str(m).to_json());
                let _ = respond(reader.get_mut(), 400, "application/json", body.as_bytes(), false);
                return;
            }
            Err(ReadError::Refused(r)) => {
                let _ = respond(reader.get_mut(), r.status, "application/json", r.body.as_bytes(), false);
                linger(&mut reader);
                return;
            }
            Err(_) => return,
        }
    }
}

/// After a refusal sent with the body still coming: the rest of what is on its way (a little of it, briefly) read and
/// dropped before closing, as closing on unread bytes resets the connection, which can lose the refusal before the
/// client reads it.
fn linger(reader: &mut BufReader<TcpStream>) {
    let _ = reader.get_ref().shutdown(std::net::Shutdown::Write);
    let mut r = Within { r: reader, until: Instant::now() + Duration::from_secs(2) };
    let _ = io::copy(&mut (&mut r).take(1 << 20), &mut io::sink());
}

/// A response being read by [`fetch`]: the status and headers are in; the body
/// is read on demand, whole or chunk by chunk.
pub struct Response {
    pub status: u16,
    pub headers: Vec<(String, String)>,
    reader: BufReader<TcpStream>,
}

impl Response {
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers.iter().find(|(k, _)| k.eq_ignore_ascii_case(name)).map(|(_, v)| v.as_str())
    }

    fn chunked(&self) -> bool {
        self.header("transfer-encoding").is_some_and(|v| v.to_ascii_lowercase().contains("chunked"))
    }

    /// The whole body (at most `limit` bytes).
    pub fn body(mut self, limit: usize) -> io::Result<Vec<u8>> {
        let bad = |m: &str| io::Error::new(io::ErrorKind::InvalidData, m.to_string());
        if self.chunked() {
            return chunked_body(&mut self.reader, limit).map_err(|e| match e {
                ReadError::Bad(m) => bad(&m),
                _ => bad("connection closed inside the body"),
            });
        }
        match self.header("content-length").map(str::parse::<usize>) {
            Some(Ok(n)) if n > limit => Err(bad("response body too large")),
            Some(Ok(n)) => {
                let mut body = Vec::with_capacity(n.min(1 << 20));
                (&mut self.reader).take(n as u64).read_to_end(&mut body)?;
                if body.len() < n {
                    return Err(bad("connection closed inside the body"));
                }
                Ok(body)
            }
            Some(Err(_)) => Err(bad("bad Content-Length")),
            None => {
                let mut body = Vec::new();
                (&mut self.reader).take(limit as u64).read_to_end(&mut body)?;
                let mut extra = [0u8; 1];
                if self.reader.read(&mut extra)? > 0 {
                    return Err(bad("response body too large"));
                }
                Ok(body)
            }
        }
    }

    /// Pass the body on as it arrives: `each` gets every chunk (or read, for a
    /// body that is not chunked) and may stop the transfer by returning an error.
    pub fn for_each_chunk(mut self, mut each: impl FnMut(&[u8]) -> io::Result<()>) -> io::Result<()> {
        let bad = |m: &str| io::Error::new(io::ErrorKind::InvalidData, m.to_string());
        if self.chunked() {
            loop {
                let size_line = line(&mut self.reader).map_err(|_| bad("chunk header"))?;
                let size = usize::from_str_radix(size_line.split(';').next().unwrap_or("").trim(), 16)
                    .map_err(|_| bad("bad chunk size"))?;
                if size == 0 {
                    while !line(&mut self.reader).map_err(|_| bad("trailer"))?.is_empty() {}
                    return Ok(());
                }
                if size > 64 << 20 {
                    return Err(bad("chunk larger than 64 MiB"));
                }
                let mut chunk = Vec::with_capacity(size.min(1 << 20));
                (&mut self.reader).take(size as u64).read_to_end(&mut chunk)?;
                if chunk.len() < size {
                    return Err(bad("connection closed inside the body"));
                }
                line(&mut self.reader).map_err(|_| bad("chunk end"))?;
                each(&chunk)?;
            }
        }
        let mut left = match self.header("content-length").map(str::parse::<u64>) {
            Some(Ok(n)) => Some(n),
            Some(Err(_)) => return Err(bad("bad Content-Length")),
            None => None,
        };
        let mut buf = vec![0; 64 * 1024];
        loop {
            let want = left.map_or(buf.len(), |n| n.min(buf.len() as u64) as usize);
            if want == 0 {
                return Ok(());
            }
            let n = self.reader.read(&mut buf[..want])?;
            if n == 0 {
                return if left.is_some_and(|n| n > 0) { Err(bad("connection closed inside the body")) } else { Ok(()) };
            }
            if let Some(l) = left.as_mut() {
                *l -= n as u64;
            }
            each(&buf[..n])?;
        }
    }
}

/// One request to `addr` (`host:port`) on a fresh connection. `timeout` bounds
/// connecting and each read (a streamed reply may run far longer in total).
pub fn fetch(
    addr: &str,
    method: &str,
    path: &str,
    headers: &[(&str, &str)],
    body: &[u8],
    timeout: Duration,
) -> io::Result<Response> {
    let stream = send_request(addr, method, path, headers, body, timeout)?;
    read_response_head(stream)
}

/// How often [`fetch_while`] asks whether a reply is still wanted, while none of it has come.
pub const WATCH_EVERY: Duration = Duration::from_millis(250);

/// [`fetch`], for a reply that may be a long time coming (a language model's whole answer, which its server writes only
/// when it is done): until the first byte of it comes, `wanted` is asked every [`WATCH_EVERY`], and once it says the reply
/// is wanted no more (the client it was for has hung up), the connection is closed, which a server takes for the request
/// withdrawn (`oaiy-llm-server` stops the work), and the error is `ConnectionAborted`. `timeout` bounds connecting and the
/// wait for that first byte, as it bounds each read of [`fetch`], and each read after it.
pub fn fetch_while(
    addr: &str,
    method: &str,
    path: &str,
    headers: &[(&str, &str)],
    body: &[u8],
    timeout: Duration,
    wanted: &dyn Fn() -> bool,
) -> io::Result<Response> {
    let stream = send_request(addr, method, path, headers, body, timeout)?;
    let since = Instant::now();
    stream.set_read_timeout(Some(WATCH_EVERY.min(timeout).max(Duration::from_millis(1))))?;
    loop {
        match stream.peek(&mut [0u8; 1]) {
            // (a byte of the reply, or its end: either is read as `fetch` reads it)
            Ok(_) => break,
            Err(e) if matches!(e.kind(), io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut | io::ErrorKind::Interrupted) => {
                if !wanted() {
                    let _ = stream.shutdown(std::net::Shutdown::Both);
                    return Err(io::Error::new(io::ErrorKind::ConnectionAborted, "the reply is wanted no more: the request was withdrawn"));
                }
                if since.elapsed() >= timeout {
                    return Err(io::Error::new(io::ErrorKind::TimedOut, "no reply came in time"));
                }
            }
            Err(e) => return Err(e),
        }
    }
    stream.set_read_timeout(Some(timeout))?;
    read_response_head(stream)
}

/// [`fetch`]'s connection, made and with the request written on it.
fn send_request(addr: &str, method: &str, path: &str, headers: &[(&str, &str)], body: &[u8], timeout: Duration) -> io::Result<TcpStream> {
    let has_ctl = |s: &str| s.bytes().any(|b| matches!(b, b'\r' | b'\n' | b'\0'));
    if method.is_empty() || has_ctl(method) || method.bytes().any(|b| b.is_ascii_whitespace()) {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "invalid HTTP method"));
    }
    if has_ctl(addr) || has_ctl(path) || path.bytes().any(|b| b == b' ') {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "invalid HTTP request target or host"));
    }
    for (k, v) in headers {
        if k.is_empty() || has_ctl(k) || has_ctl(v) || k.bytes().any(|b| b == b':' || b.is_ascii_whitespace()) {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "invalid HTTP header"));
        }
    }
    let target: SocketAddr = addr
        .to_socket_addrs()?
        .next()
        .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("no address for {addr}")))?;
    let mut stream = TcpStream::connect_timeout(&target, timeout)?;
    stream.set_read_timeout(Some(timeout))?;
    stream.set_nodelay(true)?;
    let mut head = format!("{method} {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\nContent-Length: {}\r\n", body.len());
    for (k, v) in headers {
        if !k.eq_ignore_ascii_case("host") && !k.eq_ignore_ascii_case("content-length") && !k.eq_ignore_ascii_case("connection") {
            head.push_str(&format!("{k}: {v}\r\n"));
        }
    }
    head.push_str("\r\n");
    stream.write_all(head.as_bytes())?;
    stream.write_all(body)?;
    stream.flush()?;
    Ok(stream)
}

/// The status and the headers of the reply on `stream`, its body left to be read.
fn read_response_head(stream: TcpStream) -> io::Result<Response> {
    let mut reader = BufReader::new(stream);
    let bad = |m: String| io::Error::new(io::ErrorKind::InvalidData, m);
    let status_line = loop {
        let l = line(&mut reader).map_err(|_| bad("no response".into()))?;
        if l.is_empty() {
            continue;
        }
        let status: u16 = l.split_whitespace().nth(1).and_then(|s| s.parse().ok()).ok_or_else(|| bad(format!("bad status line {l:?}")))?;
        // Skip interim responses (100 Continue) and their headers.
        if (100..200).contains(&status) {
            headers_or(&mut reader)?;
            continue;
        }
        break status;
    };
    let headers = headers_or(&mut reader)?;
    Ok(Response { status: status_line, headers, reader })
}

fn headers_or(r: &mut BufReader<TcpStream>) -> io::Result<Vec<(String, String)>> {
    headers(r).map_err(|e| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            match e {
                ReadError::Bad(m) => m,
                _ => "connection closed inside the headers".into(),
            },
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;

    #[test]
    fn a_huge_chunk_size_is_refused_rather_than_wrapping() {
        // 5 bytes, then a size that would wrap `len + size` past the limit.
        let body = b"5\r\nhello\r\nfffffffffffffffd\r\nxx\r\n0\r\n\r\n";
        let mut r = BufReader::new(&body[..]);
        assert!(matches!(chunked_body(&mut r, 1 << 20), Err(ReadError::Bad(_))));
    }

    #[test]
    fn a_trickled_request_is_held_to_its_deadline_not_each_read_to_its_own() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let client = std::thread::spawn(move || {
            let mut c = TcpStream::connect(addr).unwrap();
            // a byte every 50 ms, never a whole line
            for _ in 0..40 {
                if c.write_all(b"G").is_err() {
                    return;
                }
                std::thread::sleep(Duration::from_millis(50));
            }
        });
        let (stream, _) = listener.accept().unwrap();
        stream.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        let mut reader = BufReader::new(stream);
        let started = Instant::now();
        let mut r = Within { r: &mut reader, until: Instant::now() + Duration::from_millis(300) };
        let got = line(&mut r);
        assert!(matches!(got, Err(ReadError::Io)), "the line should time out");
        assert!(started.elapsed() < Duration::from_secs(1), "{:?}", started.elapsed());
        drop(reader);
        client.join().unwrap();
    }

    #[test]
    fn a_gate_refuses_on_the_head_before_any_body_is_asked_for() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            let mut handled = false;
            serve_gated(
                stream,
                |req| (req.header("authorization") != Some("Bearer k")).then(|| Refusal::new(401, "missing or wrong API key", "invalid_api_key")),
                |_, _| {
                    handled = true;
                    Ok(false)
                },
            );
            handled
        });
        let mut c = TcpStream::connect(addr).unwrap();
        c.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        // 64 MiB claimed, and waiting to be told to send it
        c.write_all(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: 67108864\r\nExpect: 100-continue\r\n\r\n").unwrap();
        let mut reply = String::new();
        c.read_to_string(&mut reply).unwrap();
        assert!(reply.starts_with("HTTP/1.1 401 "), "{reply}");
        assert!(!reply.contains("100 Continue"), "{reply}");
        assert!(reply.contains("invalid_api_key"), "{reply}");
        assert!(!server.join().unwrap(), "the handler never ran");
    }

    #[test]
    fn the_loopback_gate_refuses_other_hosts_other_sites_and_a_missing_key() {
        for host in ["localhost", "localhost:8783", "127.0.0.1:1", "[::1]:80", "::1", "a.localhost:5", "[::ffff:127.0.0.1]:9"] {
            assert!(loopback_name(host), "{host}");
        }
        for host in [
            "evil.example",
            "evil.example:8783",
            "localhost.evil.example",
            "192.168.1.5:80",
            "0.0.0.0",
            "",
            "[::1].evil.com",
            "[127.0.0.1]evil.com",
            "[127.0.0.1]:80",
            "[localhost",
            "[localhost]:80",
            "[::1]:99999",
            "localhost:",
            ".localhost",
        ] {
            assert!(!loopback_name(host), "{host}");
        }
        assert!(loopback_origin("http://localhost:5173") && loopback_origin("https://127.0.0.1") && loopback_origin("http://tauri.localhost"));
        for origin in ["null", "https://evil.example", "http://localhost.evil.example", "file://", "http://localhost/x", "tauri://localhost"] {
            assert!(!loopback_origin(origin), "{origin}");
        }
        assert!(listens_on_loopback("127.0.0.1") && listens_on_loopback("::1") && listens_on_loopback("localhost"));
        assert!(!listens_on_loopback("0.0.0.0") && !listens_on_loopback("::") && !listens_on_loopback("192.168.1.5"));
        let req = |method: &str, path: &str, h: &[(&str, &str)]| Request::new(method, path, h.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect(), Vec::new());
        let status = |r: Option<Refusal>| r.map(|r| r.status);
        // DNS rebinding: a site's own name for 127.0.0.1
        assert_eq!(status(loopback_gate(None, true, &req("GET", "/v1/audio/voices", &[("Host", "evil.example:8783")]), &[])), Some(403));
        assert_eq!(status(loopback_gate(None, false, &req("GET", "/v1/audio/voices", &[("Host", "evil.example:8783")]), &[])), None);
        // another site's page, no key
        let page = req("POST", "/v1/audio/speech", &[("Host", "127.0.0.1:8783"), ("Origin", "https://evil.example")]);
        assert_eq!(status(loopback_gate(None, true, &page, &[])), Some(403));
        assert_eq!(status(loopback_gate(None, true, &req("POST", "/v1/audio/speech", &[("Host", "localhost:8783"), ("Origin", "http://localhost:3000")]), &[])), None);
        assert_eq!(status(loopback_gate(None, true, &req("POST", "/v1/audio/speech", &[("Host", "127.0.0.1:8783")]), &[])), None);
        // a key: wanted but on the open routes and a preflight, whatever the page
        assert_eq!(status(loopback_gate(Some("k"), true, &page, &[])), Some(401));
        assert_eq!(status(loopback_gate(Some("k"), true, &req("GET", "/health?x=1", &[("Host", "127.0.0.1")]), &["/health"])), None);
        assert_eq!(status(loopback_gate(Some("k"), true, &req("OPTIONS", "/v1/audio/speech", &[("Host", "127.0.0.1")]), &[])), None);
        let keyed = req("POST", "/v1/audio/speech", &[("Host", "127.0.0.1"), ("Origin", "https://evil.example"), ("Authorization", "bearer k")]);
        assert_eq!(status(loopback_gate(Some("k"), true, &keyed, &[])), None);
        assert_eq!(status(loopback_gate(Some("k2"), true, &keyed, &[])), Some(401));
        assert_eq!(status(loopback_gate(Some(""), true, &req("GET", "/x", &[("Host", "127.0.0.1")]), &[])), None, "an empty key is none");
        assert!(!key_matches(Some("Basic k"), "k") && !key_matches(None, "k") && key_matches(Some(" Bearer  k "), "k"));
    }

    /// A connection that said nothing held its slot for [`IDLE`], before any gate could look at it: 128 of them, opened
    /// again as they closed, were a server that told everyone else 503.
    #[test]
    fn a_connection_that_never_speaks_is_let_go_soon() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let _silent = TcpStream::connect(addr).unwrap();
        let (stream, _) = listener.accept().unwrap();
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            serve(stream, |_, _| Ok(true));
            let _ = tx.send(());
        });
        rx.recv_timeout(Duration::from_secs(20)).expect("the connection is still held");
    }

    /// The wait for a first byte is a first request's alone: a client's connection, kept for its next, has [`IDLE`].
    #[test]
    fn a_connection_that_has_spoken_waits_out_longer_silences_between_requests() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            serve(stream, |_, w| respond(w, 200, "text/plain", b"ok", true).map(|_| true));
        });
        let mut c = TcpStream::connect(addr).unwrap();
        c.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        let mut ask = || {
            c.write_all(b"GET / HTTP/1.1\r\nHost: x\r\n\r\n").unwrap();
            let (mut got, mut buf) = (Vec::new(), [0u8; 256]);
            while !got.ends_with(b"\r\n\r\nok") {
                let n = c.read(&mut buf).expect("an answer");
                assert!(n > 0, "closed: {:?}", String::from_utf8_lossy(&got));
                got.extend_from_slice(&buf[..n]);
            }
            assert!(got.starts_with(b"HTTP/1.1 200"), "{:?}", String::from_utf8_lossy(&got));
        };
        ask();
        std::thread::sleep(FIRST_BYTE + Duration::from_secs(1));
        ask();
        drop(c);
        server.join().unwrap();
    }

    /// Past the limit a few connections are still taken, for one request each, for a probe's sake: connections holding
    /// the rest must not make a supervisor think the server has died.
    #[test]
    fn a_connection_past_the_limit_is_for_a_probe_and_past_the_slots_is_refused() {
        assert_eq!(slot(0, 10), Some(false));
        assert_eq!(slot(9, 10), Some(false));
        assert_eq!(slot(10, 10), Some(true), "the first slot past the limit");
        assert_eq!(slot(10 + PROBE_SLOTS - 1, 10), Some(true), "the last");
        assert_eq!(slot(10 + PROBE_SLOTS, 10), None);
    }

    #[test]
    fn a_body_shorter_than_its_length_is_an_error_and_a_whole_one_arrives() {
        let mut short = BufReader::new(&b"hello"[..]);
        let mut body = Vec::new();
        assert!(matches!(read_exactly(&mut short, &mut body, 64 << 20), Err(ReadError::Io)));
        assert!(body.capacity() <= 2 << 20, "{}", body.capacity());
        let mut whole = BufReader::new(&b"hello world"[..]);
        let mut body = b">".to_vec();
        assert!(read_exactly(&mut whole, &mut body, 5).is_ok());
        assert_eq!(body, b">hello");
    }

    #[test]
    fn query_parameters_are_decoded() {
        let r = Request::new("GET", "/files/a?variant=thumb%20nail&x=1+2&bad=%zz", Vec::new(), Vec::new());
        assert_eq!(r.route(), "/files/a");
        assert_eq!(r.query("variant").as_deref(), Some("thumb nail"));
        assert_eq!(r.query("x").as_deref(), Some("1 2"));
        assert_eq!(r.query("bad").as_deref(), Some("%zz"));
        assert_eq!(r.query("missing"), None);
    }

    #[test]
    fn client_reads_whole_and_streamed_replies_from_the_server() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        let server = std::thread::spawn(move || {
            for _ in 0..2 {
                let (stream, _) = listener.accept().unwrap();
                serve(stream, |req, w| {
                    if req.route() == "/stream" {
                        let mut s = Stream::start(w, "text/event-stream")?;
                        s.send(b"data: 1\n\n")?;
                        s.send(b"data: 2\n\n")?;
                        s.finish()?;
                    } else {
                        let mut body = req.method.clone().into_bytes();
                        body.extend_from_slice(&req.body);
                        respond_with(w, 201, "text/plain", &[("X-Test", "yes")], &body, true)?;
                    }
                    Ok(false)
                });
            }
        });
        let t = Duration::from_secs(5);
        let whole = fetch(&addr, "POST", "/echo", &[("Content-Type", "text/plain")], b"hello", t).unwrap();
        assert_eq!((whole.status, whole.header("x-test")), (201, Some("yes")));
        assert_eq!(whole.body(1024).unwrap(), b"POSThello");
        let mut chunks = Vec::new();
        fetch(&addr, "GET", "/stream", &[], b"", t).unwrap().for_each_chunk(|c| {
            chunks.push(c.to_vec());
            Ok(())
        }).unwrap();
        assert_eq!(chunks, vec![b"data: 1\n\n".to_vec(), b"data: 2\n\n".to_vec()]);
        server.join().unwrap();
    }

    #[test]
    fn fetch_rejects_crlf_and_nul_injection() {
        let t = Duration::from_secs(1);
        assert!(fetch("127.0.0.1:80\r\nX-Injected: 1", "GET", "/", &[], b"", t).is_err());
        assert!(fetch("127.0.0.1:80", "GET", "/\r\nEvil: 1", &[], b"", t).is_err());
        assert!(fetch("127.0.0.1:80", "GET", "/\0", &[], b"", t).is_err());
        assert!(fetch("127.0.0.1:80", "GET", "/", &[("X-Test", "ok\r\nEvil: 1")], b"", t).is_err());
        assert!(fetch("127.0.0.1:80", "GET", "/", &[("X-Bad\n", "ok")], b"", t).is_err());
        assert!(fetch_while("127.0.0.1:80", "GET", "/\r\nEvil: 1", &[], b"", t, &|| true).is_err());
    }

    /// An engine started for a request runs on after it is answered: the request's connection ends with the answer, not
    /// with the engine.
    #[cfg(windows)]
    #[test]
    fn a_process_started_for_a_request_does_not_hold_its_connection() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let (started, engine) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            serve(stream, |_, w| {
                let engine = std::process::Command::new("ping").args(["-n", "30", "127.0.0.1"]).stdout(std::process::Stdio::null()).spawn().unwrap();
                started.send(engine).unwrap();
                respond(w, 200, "text/plain", b"ready", true).map(|_| true)
            });
        });
        let mut client = TcpStream::connect(addr).unwrap();
        client.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
        client.write_all(b"GET / HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n").unwrap();
        let mut answer = String::new();
        let ended = client.read_to_string(&mut answer);
        let mut engine = engine.recv_timeout(Duration::from_secs(10)).unwrap();
        let running = matches!(engine.try_wait(), Ok(None));
        let _ = engine.kill();
        let _ = engine.wait();
        assert!(ended.is_ok() && running && answer.ends_with("ready"), "{ended:?}, still running: {running}, {answer:?}");
    }

    /// A server that reads one request and then says nothing, as a language model's server does until its whole answer
    /// is written: `asked` is told when the request is in, and `let_go` when the client closed its end (or after a minute).
    fn a_server_that_thinks(answer_after: Option<Duration>) -> (String, std::sync::mpsc::Receiver<()>, std::sync::mpsc::Receiver<Instant>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        let (asked, asked_rx) = std::sync::mpsc::channel();
        let (let_go, let_go_rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let mut reader = BufReader::new(listener.accept().unwrap().0);
            let _ = line(&mut reader);
            let _ = headers(&mut reader);
            let _ = asked.send(());
            if let Some(after) = answer_after {
                std::thread::sleep(after);
                let _ = reader.get_mut().write_all(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}");
                return;
            }
            let _ = reader.get_ref().set_read_timeout(Some(Duration::from_secs(60)));
            let mut rest = Vec::new();
            let _ = reader.read_to_end(&mut rest);
            let _ = let_go.send(Instant::now());
        });
        (addr, asked_rx, let_go_rx)
    }

    #[test]
    fn a_reply_no_longer_wanted_is_let_go_while_it_is_awaited_and_one_that_comes_is_read() {
        // Wanted no more a moment after it was asked: the connection is closed then, not when a reply would have come.
        let (addr, asked, let_go) = a_server_that_thinks(None);
        let gone = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let flag = std::sync::Arc::clone(&gone);
        let waiting = std::thread::spawn(move || {
            let r = fetch_while(&addr, "POST", "/v1/chat/completions", &[], b"{}", Duration::from_secs(60), &|| !flag.load(std::sync::atomic::Ordering::SeqCst));
            (r.map(|r| r.status).map_err(|e| e.kind()), Instant::now())
        });
        asked.recv_timeout(Duration::from_secs(10)).expect("the request reached the server");
        let withdrawn = Instant::now();
        gone.store(true, std::sync::atomic::Ordering::SeqCst);
        let (result, returned) = waiting.join().unwrap();
        assert_eq!(result, Err(io::ErrorKind::ConnectionAborted));
        assert!(returned.duration_since(withdrawn) < Duration::from_secs(3), "{:?}", returned.duration_since(withdrawn));
        let closed = let_go.recv_timeout(Duration::from_secs(10)).expect("the server saw the connection closed");
        assert!(closed.duration_since(withdrawn) < Duration::from_secs(5));

        // Wanted all along: the reply that comes after some waits is read as `fetch` reads it.
        let (addr, _asked, _) = a_server_that_thinks(Some(Duration::from_millis(700)));
        let reply = fetch_while(&addr, "POST", "/v1/chat/completions", &[], b"{}", Duration::from_secs(60), &|| true).unwrap();
        assert_eq!((reply.status, reply.header("content-type")), (200, Some("application/json")));
        assert_eq!(reply.body(1024).unwrap(), b"{}");

        // Nothing comes within the timeout: the wait ends, as a read of `fetch` would.
        let (addr, _asked, _) = a_server_that_thinks(None);
        let started = Instant::now();
        let late = fetch_while(&addr, "POST", "/x", &[], b"", Duration::from_millis(600), &|| true).map(|r| r.status).map_err(|e| e.kind());
        assert_eq!(late, Err(io::ErrorKind::TimedOut));
        assert!(started.elapsed() < Duration::from_secs(10));
    }
}
