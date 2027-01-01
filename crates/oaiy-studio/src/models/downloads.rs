//! Getting models: a catalog of the mainstream models OAIY runs
//! (`catalog.json`), downloaded from Hugging Face (and GitHub releases) with
//! the system's `curl`, each into a folder of its own under the chosen folder,
//! then added as the Models page adds them.
//!
//! One download runs at a time; the others wait their turn. A download can be
//! paused (curl stops, and the partial file stays beside its name as `.part`)
//! and resumed (curl carries on from there), also after the studio restarts;
//! cancelling deletes the partial file. A model whose licence has to be
//! accepted on huggingface.co first (gated) needs a Hugging Face token.
//!
//! A finished part leaves `.oaiy-<id>.json` in its folder, which is how the
//! catalog knows the model is there.
//!
//! Nothing this computer has already is downloaded again: a file Hugging Face
//! publishes a SHA-256 for is looked for among the model files here first
//! ([`library`]), and used where it is (linked into the model's folder); each
//! file downloaded is checked against it. [`Downloads::plan_of`] says, before a
//! download, what is here already and what is left to fetch.
use crate::util::str_or;
use crate::{
    config,
    models::{library, neutrino, registry, sha256},
    Studio,
};
use oaiy_engine::json::Json;
use std::collections::HashMap;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Condvar, Mutex, OnceLock, RwLock};
use std::time::{Duration, Instant};

const CATALOG: &str = include_str!("catalog.json");

/// The catalog, parsed once.
pub fn catalog() -> &'static Json {
    static PARSED: OnceLock<Json> = OnceLock::new();
    PARSED.get_or_init(|| {
        let mut catalog = Json::parse(CATALOG.as_bytes()).expect("the built-in catalog is valid JSON");
        neutrino::select_files(&mut catalog, neutrino::METAL);
        catalog
    })
}

fn entries() -> &'static [Json] {
    catalog().get("models").and_then(Json::as_array).unwrap_or(&[])
}

fn entry(id: &str) -> Option<&'static Json> {
    entries().iter().find(|e| str_or(e, "id", "") == id)
}

/// Built-in catalog entries plus any `inference.modelCatalog` entries from active schemaVersion 5 plugins.
fn all_entries(studio: &Studio) -> Vec<Json> {
    let mut out: Vec<Json> = entries().to_vec();
    let mut seen: std::collections::HashSet<String> = out
        .iter()
        .map(|e| str_or(e, "id", "").to_string())
        .collect();
    for pe in studio.plugins.catalog_entries() {
        let id = str_or(&pe, "id", "").to_string();
        if !id.is_empty() && seen.insert(id) {
            out.push(pe);
        }
    }
    out
}

fn entry_for(studio: &Studio, id: &str) -> Option<Json> {
    if let Some(e) = entry(id) {
        return Some(e.clone());
    }
    studio
        .plugins
        .catalog_entries()
        .into_iter()
        .find(|e| str_or(e, "id", "") == id)
}

/// The catalog, the queue and the resumed worker all use the same host check.
fn unsupported_on_host(id: &str) -> Option<&'static str> {
    match id {
        neutrino::ID => neutrino::unsupported(),
        _ => None,
    }
}

fn strings(v: Option<&Json>) -> Vec<String> {
    v.and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Json::as_str).map(str::to_string).collect()
}

/// Does `path` (forward slashes) match `glob`: `*` within a folder, `**` across folders?
pub fn glob(pattern: &str, path: &str) -> bool {
    fn go(p: &[u8], s: &[u8]) -> bool {
        match p.first() {
            None => s.is_empty(),
            Some(b'*') if p.get(1) == Some(&b'*') => {
                let rest = if p.get(2) == Some(&b'/') { &p[3..] } else { &p[2..] };
                (0..=s.len()).any(|i| go(rest, &s[i..])) || (p.get(2) == Some(&b'/') && go(&p[3..], s))
            }
            Some(b'*') => (0..=s.len()).take_while(|&i| i == 0 || s[i - 1] != b'/').any(|i| go(&p[1..], &s[i..])),
            Some(c) => s.first() == Some(c) && go(&p[1..], &s[1..]),
        }
    }
    go(pattern.as_bytes(), path.as_bytes())
}

/// Where downloads go: `downloads.dir` (relative to the studio's folder), else its `models` folder.
pub fn default_dir(studio: &Studio) -> PathBuf {
    let cfg = studio.config();
    let dir = cfg.get("downloads").map_or("", |d| str_or(d, "dir", "")).trim().to_string();
    config::resolve(&studio.root, if dir.is_empty() { "models" } else { &dir })
}

/// The Hugging Face token: one given with a download (the desktop's, from its Settings), else the studio's own.
/// Refused where it has characters no token has ([`check_token`]).
fn token_for(cfg: &Json, given: Option<&str>) -> Result<Option<String>, String> {
    match given.map(str::trim).filter(|t| !t.is_empty()) {
        Some(t) => check_token(t).map(|_| Some(t.to_string())),
        None => token(cfg),
    }
}

/// The studio's own token: the settings', else the environment's (`HF_TOKEN`).
fn token(cfg: &Json) -> Result<Option<String>, String> {
    let t = cfg.get("downloads").map_or("", |d| str_or(d, "hf_token", "")).trim().to_string();
    if !t.is_empty() {
        return check_token(&t).map(|_| Some(t));
    }
    env_token()
}

/// The environment's token (`HF_TOKEN`, or the older `HUGGING_FACE_HUB_TOKEN`), as `var` reads the environment: what
/// a person set on this computer for every Hugging Face tool they run.
fn env_token_in(var: impl Fn(&str) -> Option<String>) -> Result<Option<String>, String> {
    let env = ["HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"].iter().find_map(|k| var(k).map(|v| v.trim().to_string()).filter(|v| !v.is_empty()));
    match env {
        Some(t) => check_token(&t).map(|_| Some(t)).map_err(|e| format!("HF_TOKEN: {e}")),
        None => Ok(None),
    }
}

fn env_token() -> Result<Option<String>, String> {
    env_token_in(|k| std::env::var(k).ok())
}

/// The token a download goes with where a host keeps it, and whether it is the environment's: the host's where it
/// has one; else the environment's, as before a host kept the token. (A person who set `HF_TOKEN` for their tools had
/// gated downloads working here with nothing saved anywhere; keeping the token in one place must not end that. The
/// settings' own is not read: that is the second place there used to be.)
fn hosted_token(hosts: Option<String>, env: impl FnOnce() -> Result<Option<String>, String>) -> Result<(Option<String>, bool), String> {
    match hosts.map(|t| t.trim().to_string()).filter(|t| !t.is_empty()) {
        Some(t) => check_token(&t).map(|_| (Some(t), false)),
        None => env().map(|t| {
            let found = t.is_some();
            (t, found)
        }),
    }
}

/// A host that keeps the Hugging Face token itself (OAIY Desktop, in its Settings → Storage): asked at each use, so a
/// token changed there is the next download's. None: no token is set there.
pub type TokenHost = Arc<dyn Fn() -> Option<String> + Send + Sync>;

/// Where a refusal says a token is saved, the studio on its own; and what it says instead in a host that keeps the
/// token ([`Downloads::in_host_words`]): the control page has no field for it there.
const OWN_PLACES: [&str; 3] = [" on Get models or in OAIY's Settings", " in OAIY's Settings or on Get models", " on Get models"];
const HOST_PLACE: &str = " in OAIY's Settings → Storage";

/// Whether `t` reads as a Hugging Face token (`hf_` and letters and digits): letters, digits, `_`, `.` and `-` alone.
/// It is written into curl's configuration ([`token_to_curl`]), where a line break would begin an option of its own
/// (one that writes a file anywhere, say), so nothing else is taken.
pub fn check_token(t: &str) -> Result<(), String> {
    if t.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-')) {
        Ok(())
    } else {
        Err("the Hugging Face token has characters no token has (only letters, digits, _ . and -): copy it again from huggingface.co/settings/tokens".into())
    }
}

/// [`Downloads::in_host_words`]'s change, by itself.
fn host_words(e: String) -> String {
    OWN_PLACES.iter().fold(e, |e, own| e.replace(own, HOST_PLACE))
}

fn curl_program(cfg: &Json) -> String {
    let c = cfg.get("downloads").map_or("", |d| str_or(d, "curl", "")).trim().to_string();
    if c.is_empty() {
        "curl".into()
    } else {
        c
    }
}

pub(super) fn command(program: &str) -> Command {
    // (curl with the computer's environment, where OAIY runs from an AppImage: the system's curl failed with its libraries)
    let mut c = oaiy_host_env::command(program);
    c.stdin(Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        c.creation_flags(0x0800_0000);
    }
    c
}

/// A file to fetch: from where, to where, and how large it is when known.
#[derive(Clone, Debug)]
struct Planned {
    url: String,
    dest: PathBuf,
    size: Option<u64>,
    /// Sent the Hugging Face token (a file on huggingface.co).
    hub: bool,
    /// Its SHA-256 as Hugging Face publishes it (a large file's), lowercase hex.
    sha256: Option<String>,
}

/// Include just the named files from Fermion's cache. Do not walk a folder
/// specified in the environment, or add it to the shared network library.
fn existing_files(studio: &Studio, cfg: &Json, dir: &Path, id: &str, files: &[Planned]) -> Vec<library::Found> {
    let mut here = library::scan(&library::roots(&studio.root, cfg, dir));
    if id == neutrino::ID {
        for file in files {
            let (Some(name), Some(sha)) = (file.dest.file_name(), file.sha256.as_deref()) else { continue };
            for path in neutrino::cached_files(name, &file.url, sha) {
                let Ok(meta) = path.metadata() else { continue };
                if meta.is_file() && !here.iter().any(|f| f.path == path) {
                    here.push(library::Found { path, size: meta.len() });
                }
            }
        }
    }
    here
}

/// `path` (forward slashes, from a catalog or the hub) under `base`, refusing anything that climbs out.
fn under(base: &Path, path: &str) -> Result<PathBuf, String> {
    let mut out = base.to_path_buf();
    for part in path.split('/') {
        if part.is_empty() || part == "." {
            continue;
        }
        if part == ".." || part.contains(':') || part.contains('\\') {
            return Err(format!("unsafe path in the catalog: {path}"));
        }
        out.push(part);
    }
    Ok(out)
}

fn percent_encode(path: &str) -> String {
    let mut out = String::new();
    for b in path.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' | b'/' => out.push(b as char),
            _ => out.push_str(&format!("%{b:02X}")),
        }
    }
    out
}

const NO_CURL: &str = "OAIY downloads models with the curl program, which Windows 10 and later, macOS and Linux include";

/// The Hugging Face token said to curl on its standard input (`--config -`), never on its command line, which any
/// program on the computer can read in the list of processes: what to write to curl once it is started.
fn token_to_curl(c: &mut Command, token: Option<&str>) -> Option<String> {
    // (checked where it was given; one that is not a token is never written into curl's configuration)
    let t = token.filter(|t| check_token(t).is_ok())?;
    c.args(["--config", "-"]).stdin(Stdio::piped());
    Some(format!("header = \"Authorization: Bearer {}\"\n", t.replace('\\', "\\\\").replace('"', "\\\"")))
}

/// Give a started curl what [`token_to_curl`] asked to be written to it.
fn feed(child: &mut Child, said: Option<String>) {
    use std::io::Write;
    if let (Some(text), Some(mut stdin)) = (said, child.stdin.take()) {
        let _ = stdin.write_all(text.as_bytes());
    }
}

/// Runs curl to completion, returning its stdout (text). `headers`: `-I` (the headers alone) or `-i` (the headers,
/// then the body). `gated`: the model's licence is accepted first (said so where Hugging Face refuses).
fn curl_text(cfg: &Json, url: &str, auth: Option<&str>, headers: Option<&str>, gated: bool) -> Result<String, String> {
    let mut c = command(&curl_program(cfg));
    c.args(["-sS", "-L", "--fail", "--connect-timeout", "30", "--max-time", "120", "-H", "User-Agent: oaiy-studio"]);
    if let Some(flag) = headers {
        c.arg(flag);
    }
    let said = token_to_curl(&mut c, auth);
    c.arg(url).stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = c.spawn().map_err(|e| format!("could not run curl ({e}): {NO_CURL}"))?;
    feed(&mut child, said);
    let out = child.wait_with_output().map_err(|e| format!("curl: {e}"))?;
    if !out.status.success() {
        return Err(curl_error(&String::from_utf8_lossy(&out.stderr), url, gated, auth.is_some()));
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

/// The most pages of one file list read ([`hub_list`]): Hugging Face answers a large repository's in parts (some
/// thousand entries each), and a list that never ends is not followed for ever.
const LIST_PAGES: usize = 50;

/// Every entry of a list Hugging Face answers in pages (`/api/models/{repo}/tree/{rev}`): each page's, and the next
/// page's where its `Link` header names one (`rel="next"`; at the same site alone, as the token goes with it).
fn hub_list(cfg: &Json, url: &str, token: Option<&str>, gated: bool) -> Result<Vec<Json>, String> {
    let origin = origin_of(url);
    let mut all = Vec::new();
    let mut next = Some(url.to_string());
    let mut pages = 0;
    while let Some(at) = next.take() {
        pages += 1;
        if pages > LIST_PAGES {
            return Err(format!("{url}: the file list runs on past {LIST_PAGES} pages"));
        }
        let text = curl_text(cfg, &at, token, Some("-i"), gated)?;
        let (head, body) = split_head(&text);
        match Json::parse(body.trim().as_bytes()).map_err(|e| format!("{at}: the file list did not read ({e})"))? {
            Json::Arr(items) => all.extend(items),
            _ => return Err(format!("{at}: the file list did not read (not a list)")),
        }
        next = next_link(head, &origin);
    }
    Ok(all)
}

/// `scheme://host[:port]` of a URL.
fn origin_of(url: &str) -> String {
    let after = url.find("://").map_or(0, |i| i + 3);
    let end = url[after..].find(['/', '?', '#']).map_or(url.len(), |i| after + i);
    url[..end].to_string()
}

/// What `curl -i -L` printed, as the last response's headers and its body (a redirect's, and a `100 Continue`'s,
/// headers come before them).
fn split_head(text: &str) -> (&str, &str) {
    let (mut head, mut rest) = ("", text);
    while rest.starts_with("HTTP/") {
        let Some((end, gap)) = rest.find("\r\n\r\n").map(|i| (i, 4)).or_else(|| rest.find("\n\n").map(|i| (i, 2))) else {
            return (rest, "");
        };
        head = &rest[..end];
        rest = &rest[end + gap..];
    }
    (head, rest)
}

/// The next page a `Link` header names (`<url>; rel="next"`), where it is at `origin` (a path alone is taken as one
/// there).
fn next_link(head: &str, origin: &str) -> Option<String> {
    for line in head.lines() {
        let Some((name, value)) = line.split_once(':') else { continue };
        if !name.trim().eq_ignore_ascii_case("link") {
            continue;
        }
        for item in value.split('<').skip(1) {
            let Some((url, params)) = item.split_once('>') else { continue };
            let params = params.split('<').next().unwrap_or("");
            let next = params.split(';').any(|p| {
                let p = p.trim().trim_end_matches(',').trim();
                p.split_once('=').is_some_and(|(k, v)| k.trim().eq_ignore_ascii_case("rel") && v.trim().trim_matches('"').split_whitespace().any(|r| r.eq_ignore_ascii_case("next")))
            });
            if !next {
                continue;
            }
            let url = url.trim();
            let full = if url.starts_with('/') { format!("{origin}{url}") } else { url.to_string() };
            // (the token goes with each page: only the site the list began at is asked)
            let rest = full.strip_prefix(origin)?;
            return (rest.is_empty() || rest.starts_with(['/', '?'])).then_some(full);
        }
    }
    None
}

/// The HTTP status curl's `--fail` said it was refused with ("The requested URL returned error: 403").
fn refused_with(stderr: &str) -> Option<u16> {
    let at = stderr.find("returned error: ")? + "returned error: ".len();
    stderr[at..].chars().take_while(char::is_ascii_digit).collect::<String>().parse().ok()
}

/// curl's complaint, in words a person can act on. `gated`: the model's licence is accepted on huggingface.co first;
/// `token_sent`: a Hugging Face token went with the request (one is saved, or was given for it).
fn curl_error(stderr: &str, url: &str, gated: bool, token_sent: bool) -> String {
    let e = stderr.trim();
    let repo = url.strip_prefix("https://huggingface.co/").map(|r| r.trim_start_matches("api/models/")).and_then(|r| {
        let mut p = r.split('/');
        Some(format!("{}/{}", p.next()?, p.next()?))
    });
    let host = url.split('/').take(3).collect::<Vec<_>>().join("/");
    // (curl's own error number, `curl: (28) …`: not any number in what it said, which may be a time or a size)
    let code = |n: u32| e.contains(&format!("curl: ({n})"));
    match refused_with(e) {
        // (with a token sent, it is the token's account that has not accepted the licence, or a token that is not
        // valid: "add a token" said to someone who has one saved sent them looking for what they had done)
        Some(401 | 403) if gated && token_sent => {
            return match repo {
                Some(r) => format!("{r} is gated, and Hugging Face refused the saved token for it: accept its licence at https://huggingface.co/{r} signed in as the account the token is from (or save a token, read access, of an account that has accepted it), then try again"),
                None => format!("{url} refused the download with the saved Hugging Face token: accept the model's licence with the token's account, then try again"),
            };
        }
        Some(401 | 403) if gated => {
            return match repo {
                Some(r) => format!("{r} is gated: accept its licence at https://huggingface.co/{r} (signed in on huggingface.co), then save a Hugging Face access token (read) on Get models or in OAIY's Settings, and try again"),
                None => format!("{url} refused the download: accept its licence on huggingface.co, then save a Hugging Face token (read) on Get models, and try again"),
            };
        }
        Some(401) => return format!("{host} asked for a sign-in (HTTP 401): the model may be private; a Hugging Face token (read) in OAIY's Settings or on Get models may let it download"),
        Some(403) => return format!("{host} refused the download (HTTP 403): its download link may have expired; try again"),
        Some(404) => return format!("{url} was not found (the catalog may be older than the model's page)"),
        Some(n) => return format!("{host} answered HTTP {n}: try again later"),
        None => {}
    }
    if code(23) || e.to_ascii_lowercase().contains("no space") {
        return "writing the file failed: is the disk full?".into();
    }
    if code(28) {
        return format!("{host} stopped sending (curl timed out): resume the download to carry on");
    }
    if code(6) || code(7) || code(35) {
        return format!("could not reach {host} ({e}); check the internet connection");
    }
    if e.is_empty() {
        "curl failed".into()
    } else {
        e.to_string()
    }
}

/// The files a catalog entry's parts name, with their sizes.
fn plan(cfg: &Json, entry: &Json, dir: &Path, token: Option<&str>) -> Result<Vec<Planned>, String> {
    let mut out = Vec::new();
    for part in entry.get("parts").and_then(Json::as_array).unwrap_or(&[]) {
        let into = under(dir, str_or(part, "into", ""))?;
        let repo = str_or(part, "repo", "");
        if !repo.is_empty() {
            let rev = str_or(part, "revision", "main");
            let gated = entry.get("gated").and_then(Json::as_bool).unwrap_or(false);
            let tree = hub_list(cfg, &format!("https://huggingface.co/api/models/{repo}/tree/{rev}?recursive=true"), token, gated)?;
            let (include, exclude) = (strings(part.get("include")), strings(part.get("exclude")));
            for f in &tree {
                if str_or(f, "type", "") != "file" {
                    continue;
                }
                let path = str_or(f, "path", "");
                if !include.iter().any(|g| glob(g, path)) || exclude.iter().any(|g| glob(g, path) || path.rsplit('/').next().is_some_and(|n| glob(g, n))) {
                    continue;
                }
                let size = f.get("lfs").and_then(|l| l.get("size")).and_then(Json::as_i64).or_else(|| f.get("size").and_then(Json::as_i64)).map(|s| s as u64);
                // (a large file's SHA-256, as Hugging Face keeps it: what it is checked against, and found here by)
                let sha256 = f.get("lfs").and_then(|l| l.get("oid")).and_then(Json::as_str).map(|o| o.trim_start_matches("sha256:").to_ascii_lowercase()).filter(|o| o.len() == 64 && o.bytes().all(|b| b.is_ascii_hexdigit()));
                out.push(Planned { url: format!("https://huggingface.co/{repo}/resolve/{rev}/{}", percent_encode(path)), dest: under(&into, path)?, size, hub: true, sha256 });
            }
            // Every file the catalog names exactly must be there.
            for name in include.iter().filter(|g| !g.contains('*')) {
                if !out.iter().any(|p| p.dest == under(&into, name).unwrap_or_default()) && !["LICENSE", "LICENSE.md", "README.md", "NOTICE"].contains(&name.as_str()) {
                    return Err(format!("{repo} has no {name} any more (the catalog may be older than the model's page)"));
                }
            }
        } else {
            let url = str_or(part, "url", "");
            let file = str_or(part, "file", "");
            if url.is_empty() || file.is_empty() {
                return Err(format!("{}: a part names neither a repo nor a url and file", str_or(entry, "id", "")));
            }
            let size = part.get("size").and_then(Json::as_i64).map(|s| s as u64).or_else(|| head_size(cfg, url));
            out.push(Planned { url: url.to_string(), dest: under(&into, file)?, size, hub: false, sha256: part.get("sha256").and_then(Json::as_str).map(str::to_ascii_lowercase) });
        }
    }
    Ok(out)
}

fn head_size(cfg: &Json, url: &str) -> Option<u64> {
    let headers = curl_text(cfg, url, None, Some("-I"), false).ok()?;
    headers.lines().filter_map(|l| l.split_once(':')).filter(|(k, _)| k.trim().eq_ignore_ascii_case("content-length")).filter_map(|(_, v)| v.trim().parse().ok()).last()
}

fn part_path(dest: &Path) -> PathBuf {
    let mut name = dest.file_name().map(|n| n.to_os_string()).unwrap_or_default();
    name.push(".part");
    dest.with_file_name(name)
}

fn size_of(p: &Path) -> u64 {
    std::fs::metadata(p).map(|m| m.len()).unwrap_or(0)
}

/// Free space on the drive holding `dir` (or its nearest existing parent), when it can be told.
pub fn free_space(dir: &Path) -> Option<u64> {
    let mut at = dir.to_path_buf();
    while !at.exists() {
        at = at.parent()?.to_path_buf();
    }
    #[cfg(windows)]
    {
        let s = at.to_string_lossy();
        let drive = s.get(..2).filter(|d| d.ends_with(':'))?;
        let out = command("powershell").args(["-NoProfile", "-NonInteractive", "-Command", &format!("(New-Object System.IO.DriveInfo('{drive}\\')).AvailableFreeSpace")]).output().ok()?;
        String::from_utf8_lossy(&out.stdout).trim().parse().ok()
    }
    #[cfg(not(windows))]
    {
        let out = command("df").args(["-Pk"]).arg(&at).output().ok()?;
        let text = String::from_utf8_lossy(&out.stdout);
        let kb: u64 = text.lines().nth(1)?.split_whitespace().nth(3)?.parse().ok()?;
        Some(kb * 1024)
    }
}

/// Whether planned file `f` is in place: as large as it should be, and not a file whose SHA-256 is known to be another
/// file's (one as large, but not it, is fetched again).
fn in_place(studio_root: &Path, f: &Planned) -> bool {
    match f.size {
        Some(s) => f.dest.is_file() && size_of(&f.dest) == s && !f.sha256.as_deref().is_some_and(|want| library::known(studio_root, &f.dest).is_some_and(|h| h != want)),
        None => f.dest.is_file(),
    }
}

fn marker(dir: &Path, part: &Json, id: &str) -> Option<PathBuf> {
    under(dir, str_or(part, "into", "")).ok().map(|p| p.join(format!(".oaiy-{id}.json")))
}

/// Whether the settings have a model of the catalog's `group` named `id` (as one added from the catalog is named, or a
/// person named it): a language model's `name`, a media model's key.
fn configured(cfg: &Json, group: &str, id: &str) -> bool {
    if id.is_empty() {
        return false;
    }
    match group {
        "llm" => cfg.get("llm").and_then(|l| l.get("models")).and_then(Json::as_array).unwrap_or(&[]).iter().any(|m| str_or(m, "name", "") == id),
        "picture" => false,
        section => cfg.get("media").and_then(|m| m.get(section)).and_then(|s| s.get("models")).and_then(|m| m.get(id)).is_some(),
    }
}

/// Whether `cfg` already configures catalog entry `e` under its exact id OR (for LLMs registered with a
/// quantization suffix like `gemma-4-31b-it-q4-k-m`) with a `path` matching `e.add[0]`'s filename.
fn configured_entry(cfg: &Json, e: &Json) -> bool {
    let id = str_or(e, "id", "");
    let group = str_or(e, "group", "");
    // A custom GGUF might already be named "neutrino-2". The Fermion
    // controls can only open a model with matching native weights.
    if id != neutrino::ID && configured(cfg, group, id) {
        return true;
    }
    if group == "llm" {
        let first_name = strings(e.get("add"))
            .into_iter()
            .next()
            .and_then(|rel| Path::new(&rel).file_name().map(|s| s.to_string_lossy().to_ascii_lowercase()));
        if let Some(want) = first_name {
            return cfg
                .get("llm")
                .and_then(|l| l.get("models"))
                .and_then(Json::as_array)
                .unwrap_or(&[])
                .iter()
                .any(|m| {
                    let p = str_or(m, "path", "");
                    !p.is_empty()
                        && Path::new(p)
                            .file_name()
                            .is_some_and(|n| n.to_string_lossy().eq_ignore_ascii_case(&want))
                });
        }
    }
    false
}

/// The gated repository URL where a gated catalog model's licence is accepted: prefers a part explicitly
/// marked `"gated": true` (e.g. DINOv3 for Pixal3D and TRELLIS.2), falling back to the first repo part.
fn licence_url_of(e: &Json) -> Option<String> {
    if !e.get("gated").and_then(Json::as_bool).unwrap_or(false) {
        return None;
    }
    let parts = e.get("parts").and_then(Json::as_array)?;
    let repo = parts
        .iter()
        .find(|p| p.get("gated").and_then(Json::as_bool).unwrap_or(false) && !str_or(p, "repo", "").is_empty())
        .or_else(|| parts.iter().find(|p| !str_or(p, "repo", "").is_empty()))
        .map(|p| str_or(p, "repo", ""))?;
    Some(format!("https://huggingface.co/{repo}"))
}

/// Compact capability tags derived from a catalog entry before `parts`/`add` are stripped for the UI.
fn capability_tags(e: &Json) -> Vec<Json> {
    let id = str_or(e, "id", "");
    let group = str_or(e, "group", "");
    let mut tags = Vec::new();
    if e.get("agent_tools").and_then(Json::as_bool).unwrap_or(false) {
        tags.push(Json::str("tools"));
    }
    if id == neutrino::ID {
        tags.push(Json::str("reasoning"));
    }
    if group == "llm" && id != "gemma-3-4b" {
        let adds = strings(e.get("add"));
        let has_vision = adds.iter().any(|a| a.to_ascii_lowercase().contains("mmproj"))
            || id == "inkling-2-mini-safetensors";
        if has_vision {
            tags.push(Json::str("vision"));
        }
    }
    if id.contains("3d-coder") {
        tags.push(Json::str("3d-code"));
    }
    if group == "model3d" {
        tags.push(Json::str("glb"));
    }
    tags
}

/// Whether the files a finished part's marker lists (relative to `dir`) are all still there. A file deleted since (to
/// make room, by a virus scanner, by a sync tool) made a model read as downloaded that could not be used, added again
/// or discarded, with nothing in OAIY to repair it: such a part reads as partly downloaded, which Resume completes by
/// fetching what is missing. A marker that lists no files, or cannot be read, is taken at its word, as before.
fn marker_whole(dir: &Path, marker: &Path) -> bool {
    let Some(listed) = std::fs::read(marker).ok().and_then(|b| Json::parse(&b).ok()) else { return true };
    listed
        .get("files")
        .and_then(Json::as_array)
        .unwrap_or(&[])
        .iter()
        .filter_map(Json::as_str)
        .all(|rel| under(dir, &rel.replace('\\', "/")).map_or(true, |p| p.is_file()))
}

/// What finished downloads of `id` put in `dir` themselves, as its parts' markers list it (`placed`): not a file of the
/// model's that was there before it was downloaded. A marker written before markers said so lists every file of the
/// model (`files`), and is taken at its word.
fn marker_placed(dir: &Path, id: &str) -> Vec<PathBuf> {
    let Some(e) = entry(id) else { return Vec::new() };
    let mut placed: Vec<PathBuf> = Vec::new();
    let markers = e.get("parts").and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(|p| marker(dir, p, id).filter(|m| m.is_file()));
    for listed in markers.filter_map(|m| std::fs::read(&m).ok().and_then(|b| Json::parse(&b).ok())) {
        let names = listed.get("placed").and_then(Json::as_array).or_else(|| listed.get("files").and_then(Json::as_array)).unwrap_or(&[]);
        for path in names.iter().filter_map(|f| f.as_str().and_then(|rel| under(dir, &rel.replace('\\', "/")).ok())) {
            if !placed.contains(&path) {
                placed.push(path);
            }
        }
    }
    placed
}

/// Whether `p`, a file or folder a model adds, is there: a folder only with a file in it that is not a marker or a
/// partial file. One a Discard emptied, but for markers kept beside a file another model uses elsewhere, is not the
/// model, and kept its markers, and so itself, for good.
fn there(p: &Path) -> bool {
    fn any_file(dir: &Path, depth: usize) -> bool {
        std::fs::read_dir(dir).is_ok_and(|rd| {
            rd.flatten().any(|e| {
                let path = e.path();
                if path.is_dir() {
                    return depth > 0 && any_file(&path, depth - 1);
                }
                let name = e.file_name().to_string_lossy().to_string();
                !name.starts_with(".oaiy-") && !name.ends_with(".part")
            })
        })
    }
    if p.is_dir() { any_file(p, 4) } else { p.exists() }
}

/// Said when a Discard kept the markers of a model whose files another model of the settings uses.
const KEPT_FOR_ANOTHER: &str = "another model in your settings uses its files, so they are kept and it is still partly there: Resume to fetch what is missing, or remove that model under Models first";

/// Every file of `id` in `dir`, as its parts' markers list them (`files`).
fn marker_files(dir: &Path, id: &str) -> Vec<PathBuf> {
    let Some(e) = entry(id) else { return Vec::new() };
    let markers = e.get("parts").and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(|p| marker(dir, p, id).filter(|m| m.is_file()));
    let mut files: Vec<PathBuf> = Vec::new();
    for listed in markers.filter_map(|m| std::fs::read(&m).ok().and_then(|b| Json::parse(&b).ok())) {
        for path in listed.get("files").and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(|f| f.as_str().and_then(|rel| under(dir, &rel.replace('\\', "/")).ok())) {
            if !files.contains(&path) {
                files.push(path);
            }
        }
    }
    files
}

/// Whether the settings have the model `e` downloaded into `dir`: its first file or folder (the model itself, not a
/// part it may share with another, as MOSS Image's text encoder is the Qwen3.5 language model) is one the settings
/// name, or holds one (the age check's weights in its MiVOLO folder).
fn in_models(e: &Json, dir: &Path, named: &[PathBuf]) -> bool {
    let Some(first) = strings(e.get("add")).into_iter().next() else { return false };
    let Ok(at) = under(dir, &first) else { return false };
    let overlap = |a: &Path, b: &Path| a.starts_with(b) || b.starts_with(a);
    let at_real = std::fs::canonicalize(&at).ok();
    named.iter().any(|n| overlap(n, &at) || at_real.as_deref().is_some_and(|r| std::fs::canonicalize(n).is_ok_and(|nr| overlap(&nr, r))))
}

/// Is the entry in `dir`: every part's marker written, with the files it lists in place, or (downloaded some other
/// way) everything it adds there, with no partial file beside it?
fn installed(entry: &Json, dir: &Path) -> bool {
    let id = str_or(entry, "id", "");
    let parts = entry.get("parts").and_then(Json::as_array).unwrap_or(&[]);
    // Only the main weights go in the model picker. The Engines bundle also
    // includes a platform-specific draft head, even if manually copied here.
    if id == neutrino::ID && !parts.iter().all(|p| {
        let file = under(dir, str_or(p, "into", "")).and_then(|base| under(&base, str_or(p, "file", "")));
        file.is_ok_and(|file| file.is_file() && p.get("size").and_then(Json::as_i64) == Some(size_of(&file) as i64))
    }) {
        return false;
    }
    let markers: Vec<Option<PathBuf>> = parts.iter().map(|p| marker(dir, p, id).filter(|m| m.is_file())).collect();
    if !parts.is_empty() && markers.iter().all(Option::is_some) {
        // Markers that list a file no longer there: partly downloaded (`partial`), not anything added some other way.
        return markers.iter().flatten().all(|m| marker_whole(dir, m));
    }
    let adds = strings(entry.get("add"));
    !adds.is_empty()
        && adds.iter().all(|a| under(dir, a).is_ok_and(|p| p.exists()))
        && !parts.iter().filter_map(|p| under(dir, str_or(p, "into", "")).ok()).any(|folder| has_part_file(&folder, 3))
}

/// Is part of the entry downloaded already (a partial file, or some parts done)?
fn partial(entry: &Json, dir: &Path) -> bool {
    let id = str_or(entry, "id", "");
    let parts = entry.get("parts").and_then(Json::as_array).unwrap_or(&[]);
    parts.iter().any(|p| marker(dir, p, id).is_some_and(|m| m.is_file()))
        || parts.iter().filter_map(|p| under(dir, str_or(p, "into", "")).ok()).any(|folder| has_part_file(&folder, 3))
}

fn has_part_file(dir: &Path, depth: usize) -> bool {
    let Ok(rd) = std::fs::read_dir(dir) else { return false };
    rd.flatten().any(|e| {
        let p = e.path();
        if p.is_dir() {
            depth > 0 && has_part_file(&p, depth - 1)
        } else {
            p.extension().is_some_and(|x| x == "part")
        }
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Want {
    Run,
    Pause,
    Cancel,
}

#[derive(Clone, Debug)]
struct Download {
    id: String,
    dir: PathBuf,
    /// queued | downloading | paused | adding | done | failed | cancelled
    status: &'static str,
    done: u64,
    total: u64,
    file: String,
    files_done: usize,
    files_total: usize,
    /// Bytes a second, smoothed.
    speed: f64,
    error: Option<String>,
    added: Vec<String>,
    /// The bytes and files found on this computer already, used where they are rather than downloaded.
    reused: u64,
    reused_files: usize,
    /// The bytes fetched from the network's other computers (OAIY Network), and from which.
    lan: u64,
    lan_from: Vec<String>,
    /// The Hugging Face token given with it (never said back).
    token: Option<String>,
    /// Where each of its files goes (a file another download wants is not deleted with this one), and the files this
    /// download put there (deleted with it when it is cancelled, unless another model uses them).
    planned: Vec<PathBuf>,
    fetched: Vec<PathBuf>,
}

impl Download {
    fn new(id: &str, dir: &Path, token: Option<String>) -> Download {
        Download {
            id: id.to_string(),
            dir: dir.to_path_buf(),
            status: "queued",
            done: 0,
            total: 0,
            file: String::new(),
            files_done: 0,
            files_total: 0,
            speed: 0.,
            error: None,
            added: Vec::new(),
            reused: 0,
            reused_files: 0,
            lan: 0,
            lan_from: Vec::new(),
            token,
            planned: Vec::new(),
            fetched: Vec::new(),
        }
    }

    fn to_json(&self) -> Json {
        Json::obj([
            ("id", Json::str(&self.id)),
            ("dir", Json::str(self.dir.to_string_lossy())),
            ("status", Json::str(self.status)),
            ("done", Json::Int(self.done as i64)),
            ("total", Json::Int(self.total as i64)),
            ("file", Json::str(&self.file)),
            ("files_done", Json::Int(self.files_done as i64)),
            ("files_total", Json::Int(self.files_total as i64)),
            ("speed", Json::Num((self.speed * 10.).round() / 10.)),
            ("error", self.error.as_ref().map_or(Json::Null, Json::str)),
            ("added", Json::Arr(self.added.iter().map(Json::str).collect())),
            ("reused", Json::Int(self.reused as i64)),
            ("reused_files", Json::Int(self.reused_files as i64)),
            ("lan", Json::Int(self.lan as i64)),
            ("lan_from", Json::Arr(self.lan_from.iter().map(Json::str).collect())),
        ])
    }
}

/// Model files on the other OAIY computers this one uses (OAIY Network), as the desktop that runs the studio reaches
/// them (`set_peer_files`): a file wanted is fetched from one of them, over the network, before Hugging Face is
/// asked; it is checked against its SHA-256 the same way.
pub trait PeerFiles: Send + Sync {
    /// For each of `files` (SHA-256, bytes), the name of a paired computer that has it (said from what it knows
    /// already: checked when it is fetched), or `None`.
    fn have(&self, files: &[(String, u64)]) -> Vec<Option<String>>;
    /// Fetch `sha256` (`size` bytes) into `part`, carrying on from what `part` holds, from a paired computer that has
    /// it: `Ok(Some(its name))` once `part` is whole, `Ok(None)` where none has it (or `stop` said to stop).
    /// `progress` is told the bytes in `part` as it grows; `stop` is asked between pieces.
    fn fetch(&self, sha256: &str, size: u64, part: &Path, progress: &dyn Fn(u64), stop: &dyn Fn() -> bool) -> Result<Option<String>, String>;
}

static PEER_FILES: RwLock<Option<Arc<dyn PeerFiles>>> = RwLock::new(None);

/// Where model files on the network's other computers are fetched from (`None`: from Hugging Face alone).
pub fn set_peer_files(peers: Option<Arc<dyn PeerFiles>>) {
    *PEER_FILES.write().unwrap_or_else(|p| p.into_inner()) = peers;
}

fn peer_files() -> Option<Arc<dyn PeerFiles>> {
    PEER_FILES.read().unwrap_or_else(|p| p.into_inner()).clone()
}

/// A model of another OAIY computer this one uses (OAIY Network), as [`PeerModels::models`] says it.
#[derive(Clone, Debug, PartialEq)]
pub struct PeerModel {
    /// The computer's id, which [`PeerModels::forward`] is told, and its name.
    pub node_id: String,
    pub node_name: String,
    /// What it makes, as the discovery document's lists name it: `llm`, `image`, `video`, `speech`, `music`, `sound`,
    /// `model3d`, `background` or `upscale`.
    pub kind: String,
    /// Its name on that computer.
    pub model: String,
    /// Its route on that computer's gateway (`/v1/images/generations`), or empty where it is not known; a language
    /// model's is the chat route.
    pub path: String,
    /// Whether that computer answers now with its engines up, and whether it answers at all (its engines aside).
    pub ready: bool,
    pub node_online: bool,
    /// The context a language model runs with there, where that computer says it.
    pub context_tokens: Option<i64>,
    /// Whether it is the default of its kind for OAIY's own requests here (the desktop's chat route, the Agent, a flow),
    /// in place of this computer's own. This studio's gateway and its Playground answer with this computer's own
    /// model unless a request names this one on its computer.
    pub default: bool,
}

/// A request for a model of another computer ([`PeerModels::forward`]): the method, the route on that computer's
/// gateway and its query (with its `?`, or empty), the body and what it is, the bytes asked for (`Range`), and `base`,
/// the address its answers name their files at (this studio's route for that computer: the files are fetched through
/// it).
pub struct PeerRequest<'a> {
    pub method: &'a str,
    pub path: &'a str,
    pub query: &'a str,
    pub content_type: Option<&'a str>,
    pub range: Option<&'a str>,
    pub base: Option<&'a str>,
    pub body: Vec<u8>,
}

/// That computer's answer: its status and type, the headers that say what its body is (its length, the bytes sent of
/// a range, a file's name), and the body as it arrives. Dropping the body ends the answer there: a client that leaves
/// cancels the request on that computer as it would here.
pub struct PeerReply {
    pub status: u16,
    pub content_type: String,
    pub headers: Vec<(String, String)>,
    pub body: Box<dyn Read + Send>,
}

/// The models of the other OAIY computers this one uses (OAIY Network), as the desktop that runs the studio reaches
/// them (`set_peer_models`): the Playground offers them beside this computer's own, and sends a request for one to its
/// computer through the desktop (`/api/play/node/…`). They are never in the discovery document: the desktop makes its
/// catalogue from it, and a computer that lends its engines would pass them on.
pub trait PeerModels: Send + Sync {
    /// Each paired computer's models, as last heard from it.
    fn models(&self) -> Vec<PeerModel>;
    /// `req` sent to the computer `node`: a chat to its language model, anything else to its engines' media routes and
    /// their files. `Err` where it could not be sent at all; a refusal there, or that computer not answering, is a reply.
    fn forward(&self, node: &str, req: PeerRequest) -> Result<PeerReply, String>;
}

static PEER_MODELS: RwLock<Option<Arc<dyn PeerModels>>> = RwLock::new(None);

/// Where the models of the network's other computers are listed and reached (`None`: this computer's own alone).
pub fn set_peer_models(peers: Option<Arc<dyn PeerModels>>) {
    *PEER_MODELS.write().unwrap_or_else(|p| p.into_inner()) = peers;
}

pub(crate) fn peer_models() -> Option<Arc<dyn PeerModels>> {
    PEER_MODELS.read().unwrap_or_else(|p| p.into_inner()).clone()
}

#[derive(Default)]
pub struct Downloads {
    list: Mutex<Vec<Download>>,
    want: Mutex<HashMap<String, Want>>,
    /// The curl fetching a file now, and whether it was stopped here (a pause), not failed.
    child: Mutex<Option<Child>>,
    stopped: Mutex<bool>,
    wake: Condvar,
    worker: Mutex<bool>,
    free: Mutex<Option<(PathBuf, Instant, Option<u64>)>>,
    /// Stopped for good ([`Downloads::shutdown`]): nothing is started, resumed or added to the models after.
    closed: std::sync::atomic::AtomicBool,
    /// Held while a download is added to the models (the settings saved): a shutdown waits for it, and none is
    /// added after one.
    adding: Mutex<()>,
    /// The host that keeps the Hugging Face token, where there is one ([`Downloads::keep_token_in`]).
    token_host: std::sync::RwLock<Option<TokenHost>>,
    /// Where downloads go is a host's to say ([`Downloads::keep_dir_in_host`]).
    dir_host: std::sync::atomic::AtomicBool,
}

/// What a download asked of a studio that is stopping is told.
const STOPPING: &str = "the studio is stopping: downloads carry on from where they were at its next start";

impl Downloads {
    pub fn new() -> Self {
        Self::default()
    }

    /// The Hugging Face token is `host`'s to keep from now on: the settings' own is not read. (The environment's
    /// still counts where the host has none: [`hosted_token`].)
    pub(crate) fn keep_token_in(&self, host: TokenHost) {
        *self.token_host.write().unwrap_or_else(|p| p.into_inner()) = Some(host);
    }

    /// Whether a host keeps the token ([`Downloads::keep_token_in`]).
    pub(crate) fn token_hosted(&self) -> bool {
        self.token_host.read().unwrap_or_else(|p| p.into_inner()).is_some()
    }

    /// Where downloads go is the host's to say from now on (OAIY Desktop, its Settings → Storage "Models folder",
    /// which it writes into `downloads.dir` as it starts the studio: [`crate::host_downloads_dir`]): the control page
    /// shows the folder and where it is changed, with no field for it, and a save of another one is refused.
    pub(crate) fn keep_dir_in_host(&self) {
        self.dir_host.store(true, std::sync::atomic::Ordering::SeqCst);
    }

    /// Whether a host says where downloads go ([`Downloads::keep_dir_in_host`]).
    pub(crate) fn dir_hosted(&self) -> bool {
        self.dir_host.load(std::sync::atomic::Ordering::SeqCst)
    }

    /// The token downloads go with: where a host keeps it, the host's (asked now) and else the environment's
    /// ([`hosted_token`]); with no host, the studio's own ([`token`]).
    fn token(&self, cfg: &Json) -> Result<Option<String>, String> {
        let host = self.token_host.read().unwrap_or_else(|p| p.into_inner()).clone();
        match host {
            Some(ask) => hosted_token(ask(), env_token).map(|(token, _)| token),
            None => token(cfg),
        }
    }

    /// Whether the token in use is the environment's, in a host that keeps the token and has none: the page says so,
    /// since nothing in the host's Settings shows it or can remove it.
    fn token_is_environments(&self) -> bool {
        let host = self.token_host.read().unwrap_or_else(|p| p.into_inner()).clone();
        host.is_some_and(|ask| hosted_token(ask(), env_token).is_ok_and(|(_, env)| env))
    }

    /// [`token_for`], with the host's token where one keeps it. There the host's is the only one, as it is now: a
    /// token that came with a download (the desktop's own, from its Settings as they were when it began) is not
    /// used past a change there. It was kept with the download, and a Try again after the person replaced or
    /// removed their token sent the old one again, then told them to set a token.
    fn token_for(&self, cfg: &Json, given: Option<&str>) -> Result<Option<String>, String> {
        if self.token_hosted() {
            return self.token(cfg);
        }
        match given.map(str::trim).filter(|t| !t.is_empty()) {
            Some(_) => token_for(cfg, given),
            None => self.token(cfg),
        }
    }

    /// A refusal's words where a host keeps the token: the place to save one is the host's Settings, not this
    /// page's Get models (which has no field for it there).
    fn in_host_words(&self, e: String) -> String {
        if self.token_hosted() {
            host_words(e)
        } else {
            e
        }
    }

    fn closed(&self) -> bool {
        self.closed.load(std::sync::atomic::Ordering::SeqCst)
    }

    /// Stop every download for good, as the studio stops (OAIY quits, updates, or puts a backup back and starts the
    /// studio again): each is paused where it is (its partial files kept: the next start resumes them), its curl
    /// killed and waited for, and nothing is started, resumed or added to the models after. Returns once a download
    /// being added to the models is added (its settings saved: none saved after this, over settings put back), and
    /// the worker has let go of its curl (a few seconds at most).
    pub fn shutdown(&self) {
        self.closed.store(true, std::sync::atomic::Ordering::SeqCst);
        {
            let mut list = self.list.lock().unwrap_or_else(|p| p.into_inner());
            let mut want = self.want.lock().unwrap_or_else(|p| p.into_inner());
            for d in list.iter_mut().filter(|d| matches!(d.status, "queued" | "downloading")) {
                want.insert(d.id.clone(), Want::Pause);
                if d.status == "queued" {
                    d.status = "paused";
                }
            }
        }
        if let Some(c) = self.child.lock().unwrap_or_else(|p| p.into_inner()).as_mut() {
            *self.stopped.lock().unwrap_or_else(|p| p.into_inner()) = true;
            let _ = c.kill();
            let _ = c.wait();
        }
        // (the worker, waiting for the next download, ends)
        self.wake.notify_all();
        drop(self.adding.lock().unwrap_or_else(|p| p.into_inner()));
        // (a curl started just before the pause was seen is killed by the worker within its next look, 0.4 s)
        let until = Instant::now() + Duration::from_secs(5);
        while Instant::now() < until && self.child.lock().unwrap_or_else(|p| p.into_inner()).is_some() {
            std::thread::sleep(Duration::from_millis(50));
        }
    }

    fn update(&self, id: &str, f: impl FnOnce(&mut Download)) {
        let mut list = self.list.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(d) = list.iter_mut().find(|d| d.id == id) {
            f(d);
        }
    }

    fn wanted(&self, id: &str) -> Want {
        *self.want.lock().unwrap_or_else(|p| p.into_inner()).get(id).unwrap_or(&Want::Run)
    }

    /// What a step of `id`'s that was stopped part-way (a copy, a check) stopped for: paused or cancelled, and paused
    /// where it has been asked for again since (never `Run`: the step is not done, and its model is not whole; the
    /// download then has its turn again, [`Downloads::run`]).
    fn stopped_as(&self, id: &str) -> Want {
        match self.wanted(id) {
            Want::Run => Want::Pause,
            other => other,
        }
    }

    fn stop_child(&self) {
        if let Some(c) = self.child.lock().unwrap_or_else(|p| p.into_inner()).as_mut() {
            *self.stopped.lock().unwrap_or_else(|p| p.into_inner()) = true;
            let _ = c.kill();
        }
    }

    fn free_cached(&self, dir: &Path) -> Option<u64> {
        let mut f = self.free.lock().unwrap_or_else(|p| p.into_inner());
        if let Some((d, at, v)) = f.as_ref() {
            if d == dir && at.elapsed() < Duration::from_secs(15) {
                return *v;
            }
        }
        let v = free_space(dir);
        *f = Some((dir.to_path_buf(), Instant::now(), v));
        v
    }

    /// Queue `id` (and what it needs that is not there yet) into `dir`; `token`: a Hugging Face token for it (the
    /// desktop's), else the studio's own.
    pub fn start(&self, studio: &Arc<Studio>, id: &str, dir: Option<PathBuf>, token: Option<String>) -> Result<Json, String> {
        if self.closed() {
            return Err(STOPPING.into());
        }
        let e = entry_for(studio, id).ok_or_else(|| format!("no model {id} in the catalog"))?;
        if let Some(why) = unsupported_on_host(id) {
            return Err(why.into());
        }
        if let Some(t) = token.as_deref() {
            check_token(t.trim())?;
        }
        let dir = chosen_dir(studio, dir)?;
        let mut ids: Vec<String> = strings(e.get("needs")).into_iter().filter(|n| entry_for(studio, n).is_some_and(|x| !installed(&x, &dir))).collect();
        ids.push(id.to_string());
        {
            let mut list = self.list.lock().unwrap_or_else(|p| p.into_inner());
            // (again under the list's lock: a shutdown pauses what it finds queued under it)
            if self.closed() {
                return Err(STOPPING.into());
            }
            let mut want = self.want.lock().unwrap_or_else(|p| p.into_inner());
            for id in &ids {
                want.insert(id.clone(), Want::Run);
                match list.iter_mut().find(|d| &d.id == id) {
                    Some(d) if matches!(d.status, "queued" | "downloading" | "adding") => {}
                    Some(d) => {
                        d.status = "queued";
                        d.error = None;
                        d.dir = dir.clone();
                        d.token = token.clone().or(d.token.take());
                    }
                    None => list.push(Download::new(id, &dir, token.clone())),
                }
            }
        }
        // (a folder other than where downloads go, kept: what is partly downloaded there is found after a restart)
        if dir != default_dir(studio) {
            remember_dir(studio, &dir);
        }
        self.ensure_worker(studio);
        self.wake.notify_all();
        Ok(self.state(studio))
    }

    /// Stop `id`, keeping what is downloaded so far.
    pub fn pause(&self, studio: &Studio, id: &str) -> Json {
        self.want.lock().unwrap_or_else(|p| p.into_inner()).insert(id.to_string(), Want::Pause);
        let active = self.list.lock().unwrap_or_else(|p| p.into_inner()).iter().any(|d| d.id == id && d.status == "downloading");
        if active {
            self.stop_child();
        } else {
            self.update(id, |d| {
                if d.status == "queued" {
                    d.status = "paused";
                }
            });
        }
        self.state(studio)
    }

    /// Stop `id` and delete what it downloaded: its partial files, and the files it put in place, except any another
    /// model uses. `dir`: where it is partly downloaded, where no download of it is listed (after a restart).
    pub fn cancel(&self, studio: &Studio, id: &str, dir: Option<PathBuf>) -> Result<Json, String> {
        // (being added to the models: its files are the model's now, not a download's to take away)
        let listed = self.list.lock().unwrap_or_else(|p| p.into_inner()).iter().find(|d| d.id == id).map(|d| (d.status, d.dir.clone()));
        // (the age check is under Models too, as one item of its own: its files are taken out of the settings there)
        let check = entry(id).is_some_and(|e| str_or(e, "group", "") == "check");
        let downloaded = if check { "it is downloaded: remove it under Models, Age check" } else { "it is downloaded: remove it under Models" };
        match &listed {
            Some(("adding", _)) => return Err("it is being added to your models now: remove it under Models once it is there".into()),
            // (downloaded whole: its files are a model's, in the settings or to be added again, not a download's to
            // take away; one with a file gone since is partly there, and is discarded like one)
            Some(("done", at)) if entry(id).is_some_and(|e| installed(e, at)) => return Err(downloaded.into()),
            None if entry(id).is_some_and(|e| installed(e, &dir.clone().unwrap_or_else(|| default_dir(studio)))) => {
                return Err(downloaded.into());
            }
            _ => {}
        }
        // Partly there and in the settings (a file of it deleted since it was downloaded and added): its files are the
        // model's the settings use, which a Discard keeps, and taking its markers away with the rest made it read as
        // downloaded again, with the file still missing and nothing offered to fetch it. Resume fetches what is missing.
        let at = listed.as_ref().map(|(_, d)| d.clone()).or_else(|| dir.clone()).unwrap_or_else(|| default_dir(studio));
        if entry(id).is_some_and(|e| configured_here(studio, e, &at)) {
            return Err(if check {
                "the age check uses its files: Resume to fetch what is missing".into()
            } else {
                "it is in your models, which use its files: Resume to fetch what is missing, or remove it under Models before discarding it".into()
            });
        }
        self.want.lock().unwrap_or_else(|p| p.into_inner()).insert(id.to_string(), Want::Cancel);
        let (active, dir) = {
            let list = self.list.lock().unwrap_or_else(|p| p.into_inner());
            let d = list.iter().find(|d| d.id == id);
            (d.is_some_and(|d| d.status == "downloading"), d.map(|d| d.dir.clone()).or(dir).unwrap_or_else(|| default_dir(studio)))
        };
        if active {
            self.stop_child();
        } else {
            if self.discard(studio, id, &dir) {
                // (off the list, so its card reads from its markers, partly there, as this says)
                self.list.lock().unwrap_or_else(|p| p.into_inner()).retain(|d| d.id != id);
                return Err(KEPT_FOR_ANOTHER.into());
            }
            self.update(id, |d| d.status = "cancelled");
        }
        Ok(self.state(studio))
    }

    /// What other models use: the files another download (listed, not cancelled) puts in place, and those another
    /// downloaded model's markers list, in `dir` and every other folder downloads went to (another drive's model may
    /// be a link to a file of this one's: [`library::place`]); and this model's own in those other folders.
    fn used_by_others(&self, studio: &Studio, id: &str, dir: &Path) -> std::collections::HashSet<PathBuf> {
        let (mut used, mut dirs): (std::collections::HashSet<PathBuf>, Vec<PathBuf>) = {
            let list = self.list.lock().unwrap_or_else(|p| p.into_inner());
            let used = list.iter().filter(|d| d.id != id && d.status != "cancelled").flat_map(|d| d.planned.iter().cloned()).collect();
            (used, list.iter().map(|d| d.dir.clone()).collect())
        };
        dirs.push(default_dir(studio));
        dirs.extend(remembered_dirs(studio));
        dirs.insert(0, dir.to_path_buf());
        let mut seen = Vec::new();
        for folder in dirs {
            if seen.contains(&folder) {
                continue;
            }
            seen.push(folder.clone());
            for other in entries() {
                let oid = str_or(other, "id", "");
                // (this model's own markers in `dir` are what is being taken away; elsewhere they are another copy's)
                if oid == id && folder == dir {
                    continue;
                }
                for part in other.get("parts").and_then(Json::as_array).unwrap_or(&[]) {
                    let Some(m) = marker(&folder, part, oid).filter(|m| m.is_file()) else { continue };
                    let listed = std::fs::read(&m).ok().and_then(|b| Json::parse(&b).ok());
                    for f in listed.as_ref().and_then(|l| l.get("files")).and_then(Json::as_array).unwrap_or(&[]) {
                        if let Some(rel) = f.as_str() {
                            used.insert(under(&folder, &rel.replace('\\', "/")).unwrap_or_else(|_| folder.join(rel)));
                        }
                    }
                }
            }
        }
        used
    }

    /// Write down beside `dir` what download `id` has put in place so far (`.oaiy-<id>.fetched.json`), so a Discard after
    /// a restart, with no download of it listed, still knows what to take away.
    /// Added to what the record says already: a download resumed after a restart lists only what this session fetched.
    fn keep_fetched(&self, id: &str, dir: &Path) {
        let mut fetched = read_fetched(dir, id);
        for f in self.list.lock().unwrap_or_else(|p| p.into_inner()).iter().find(|d| d.id == id).map(|d| d.fetched.clone()).unwrap_or_default() {
            if !fetched.contains(&f) {
                fetched.push(f);
            }
        }
        let _ = std::fs::write(fetched_record(dir, id), Json::Arr(fetched.iter().map(|f| Json::str(f.to_string_lossy())).collect()).to_json());
    }

    /// Delete what `id` downloaded into `dir`: its partial files and the files this download put in place (a link
    /// removed is the link alone), its markers, and the folders that leaves empty; never a file another model uses.
    fn discard(&self, studio: &Studio, id: &str, dir: &Path) -> bool {
        let used = self.used_by_others(studio, id, dir);
        // (what it put in place: as listed, as its record beside the folder says, and as its parts' markers list for a
        // finished download, all of them: one resumed after a restart lists only what this session fetched, and one with
        // a file gone since, discarded, otherwise left the rest of its files, and its folder, read again as the model)
        let mut fetched = self.list.lock().unwrap_or_else(|p| p.into_inner()).iter().find(|d| d.id == id).map(|d| d.fetched.clone()).unwrap_or_default();
        for f in read_fetched(dir, id).into_iter().chain(marker_placed(dir, id)) {
            if !fetched.contains(&f) {
                fetched.push(f);
            }
        }
        // (a file the settings name, a model or a part of one, is the settings': never removed with a download)
        let named = settings_files(studio);
        remove_partials(id, dir, &used);
        // (each also as the file it is: a link another model has on another drive leads to this one's file, and a
        // file the settings name may be such a link)
        let real = |p: &Path| std::fs::canonicalize(p).ok();
        let used_real: std::collections::HashSet<PathBuf> = used.iter().filter_map(|p| real(p)).collect();
        let named_real: Vec<PathBuf> = named.iter().filter_map(|p| real(p)).collect();
        let kept = |f: &Path| {
            if used.contains(f) || named.iter().any(|n| f.starts_with(n)) {
                return true;
            }
            // (a link of its own goes as a link: only the file itself is another's to keep)
            let is_link = std::fs::symlink_metadata(f).is_ok_and(|m| m.file_type().is_symlink());
            !is_link && real(f).is_some_and(|r| used_real.contains(&r) || named_real.iter().any(|n| r.starts_with(n)))
        };
        let listed = marker_files(dir, id);
        let (held, gone): (Vec<&PathBuf>, Vec<&PathBuf>) = fetched.iter().partition(|f| kept(f));
        for f in gone {
            let _ = std::fs::remove_file(f);
        }
        let _ = std::fs::remove_file(fetched_record(dir, id));
        // (its markers stay when what is kept, as another model of the settings uses it, would read without them as the
        // model downloaded whole, by the files and folders it adds, though a file of it is missing: Pixal3D keeps the
        // BiRefNet folder its weights went from. With them it reads as partly there, for Resume. Otherwise they go: a
        // model whose own first file went is no longer there, whatever another model keeps beside it)
        let reads_whole = entry(id).is_some_and(|e| {
            let adds = strings(e.get("add"));
            !adds.is_empty() && adds.iter().all(|rel| under(dir, rel).is_ok_and(|p| there(&p)))
        });
        let keep_markers = !held.is_empty() && reads_whole && listed.iter().any(|f| !f.exists());
        if let Some(e) = entry(id) {
            for part in e.get("parts").and_then(Json::as_array).unwrap_or(&[]) {
                if let Some(m) = marker(dir, part, id).filter(|_| !keep_markers) {
                    let _ = std::fs::remove_file(&m);
                }
                if let Ok(folder) = under(dir, str_or(part, "into", "")) {
                    remove_empty(&folder);
                }
            }
        }
        self.update(id, |d| {
            d.fetched.clear();
            d.done = 0;
        });
        library::forget_scan();
        keep_markers
    }

    /// Add a downloaded model to the model list again.
    pub fn add_again(&self, studio: &Arc<Studio>, id: &str, dir: Option<PathBuf>) -> Result<Json, String> {
        let e = entry_for(studio, id).ok_or_else(|| format!("no model {id} in the catalog"))?;
        let dir = dir.unwrap_or_else(|| default_dir(studio));
        if !installed(&e, &dir) {
            return Err(format!("{} is not downloaded in {}", str_or(&e, "name", id), dir.display()));
        }
        let _adding = self.adding.lock().unwrap_or_else(|p| p.into_inner());
        if self.closed() {
            return Err(STOPPING.into());
        }
        let added = register(studio, &e, &dir)?;
        studio.log.push(format!("added {} again from {}", str_or(&e, "name", id), dir.display()));
        Ok(Json::obj([("added", Json::Arr(added.iter().map(Json::str).collect()))]))
    }

    /// The catalog with each model's state, the downloads, and where they go.
    pub fn state(&self, studio: &Studio) -> Json {
        let dir = default_dir(studio);
        let cfg = studio.config();
        let list = self.list.lock().unwrap_or_else(|p| p.into_inner()).clone();
        let elsewhere = remembered_dirs(studio);
        let models: Vec<Json> = all_entries(studio)
            .iter()
            .map(|e| {
                let id = str_or(e, "id", "");
                let mut o = match e {
                    Json::Obj(f) => f.clone(),
                    _ => Vec::new(),
                };
                // (a gated model's page, where its licence is accepted: prefers a part marked `"gated": true`)
                let licence = licence_url_of(e);
                let tags = capability_tags(e);
                o.retain(|(k, _)| k != "parts" && k != "add");
                if let Some(why) = unsupported_on_host(id) {
                    o.push(("unsupported".into(), Json::str(why)));
                }
                if let Some(url) = licence {
                    o.push(("licence_url".into(), Json::str(url)));
                }
                if !tags.is_empty() {
                    o.push(("tags".into(), Json::Arr(tags)));
                }
                let d = list.iter().find(|d| d.id == id);
                // (with no download of it listed, where it is: where downloads go, else a folder they went to before)
                let where_ = d.map(|d| d.dir.clone()).unwrap_or_else(|| {
                    std::iter::once(dir.clone()).chain(elsewhere.iter().cloned()).find(|f| installed(e, f) || partial(e, f)).unwrap_or_else(|| dir.clone())
                });
                let have = installed(e, &where_);
                // (a download finished in this session whose model no longer reads as there, a file deleted since, is
                // shown as what it is now, partly there to resume or discard, not as its finished download)
                let d = d.filter(|d| d.status != "done" || have);
                o.push(("installed".into(), Json::Bool(have)));
                // (a model all of whose parts are done is installed, not partly downloaded: each part's marker is
                // what says a part is done)
                let part_there = d.is_none() && !have && partial(e, &where_);
                o.push(("partial".into(), Json::Bool(part_there)));
                // (being fetched again, or partly there, while the settings have it: its files are theirs, so it is
                // not offered to cancel or discard, which would only be refused; Resume completes it)
                if !have && (d.is_some() || part_there) {
                    o.push(("in_models".into(), Json::Bool(configured_here(studio, e, &where_))));
                }
                if where_ != dir {
                    o.push(("at".into(), Json::str(where_.to_string_lossy())));
                }
                // (a model of that name or filename in the settings already, added from wherever its files are: said, so its card
                // does not only offer to download it)
                o.push(("configured".into(), Json::Bool(!have && configured_entry(&cfg, e))));
                o.push(("download".into(), d.map_or(Json::Null, Download::to_json)));
                Json::Obj(o)
            })
            .collect();
        Json::obj([
            ("dir", Json::str(dir.to_string_lossy())),
            // (said by a host, OAIY Desktop in its Settings: the page shows the folder and where it is changed)
            ("dir_host", Json::Bool(self.dir_hosted())),
            ("free", self.free_cached(&dir).map_or(Json::Null, |v| Json::Int(v as i64))),
            ("token", Json::Bool(self.token(&cfg).is_ok_and(|t| t.is_some()))),
            // (kept by a host, OAIY Desktop in its Settings: the page shows no field for it, and says where it is)
            ("token_host", Json::Bool(self.token_hosted())),
            // (the host has none and this computer's environment does: said on the page, which cannot show or change it)
            ("token_env", Json::Bool(self.token_is_environments())),
            ("groups", {
                let mut groups: Vec<Json> = catalog().get("groups").and_then(Json::as_array).map(|a| a.to_vec()).unwrap_or_default();
                let mut seen: std::collections::HashSet<String> = groups.iter().map(|g| str_or(g, "id", "").to_string()).collect();
                for pg in studio.plugins.catalog_groups() {
                    let id = str_or(&pg, "id", "").to_string();
                    if !id.is_empty() && seen.insert(id) {
                        groups.push(pg);
                    }
                }
                for m in &models {
                    let g = str_or(m, "group", "").to_string();
                    if !g.is_empty() && seen.insert(g.clone()) {
                        let mut chars = g.chars();
                        let label = match chars.next() {
                            Some(c) => format!("{}{}", c.to_ascii_uppercase(), chars.as_str()),
                            None => g.clone(),
                        };
                        groups.push(Json::obj([("id", Json::str(&g)), ("name", Json::str(label)), ("about", Json::str("Plugin-provided models."))]));
                    }
                }
                Json::Arr(groups)
            }),
            ("models", Json::Arr(models)),
        ])
    }

    /// What getting `id` takes, before it is got: each of its files here already (where it goes), on this computer
    /// elsewhere (another model's, another drive's: used where it is; `checked` once its SHA-256 has been read, else
    /// read when it is got), on a computer on the network (OAIY Network: fetched from it), or to download; and the
    /// bytes of each, the folder's free space, and the models it needs that are not here yet. Asks Hugging Face for
    /// the files' list (`token`: as for [`Downloads::start`]).
    pub fn plan_of(&self, studio: &Studio, id: &str, token: Option<String>, dir: Option<PathBuf>) -> Result<Json, String> {
        let e = entry_for(studio, id).ok_or_else(|| format!("no model {id} in the catalog"))?;
        // (the folder the download would go to: the one the page has in its box, saved or not, else where downloads go;
        // as Download takes it, `~` its home folder, refused where it is not a full path)
        let dir = chosen_dir(studio, dir)?;
        let cfg = studio.config();
        let token = self.token_for(&cfg, token.as_deref())?;
        let files = plan(&cfg, &e, &dir, token.as_deref()).map_err(|e| self.in_host_words(e))?;
        let here = existing_files(studio, &cfg, &dir, id, &files);
        // Each file: in place, on this computer elsewhere, on a computer on the network, or to download.
        let mut said: Vec<(&'static str, Option<String>, Option<bool>)> = files
            .iter()
            .map(|f| {
                if in_place(&studio.root, f) {
                    ("here", None, None)
                } else if let Some((from, checked)) = f.size.filter(|s| *s >= library::MIN_BYTES).zip(f.sha256.as_deref()).and_then(|(s, sha)| library::likely(&studio.root, &here, s, sha)) {
                    ("elsewhere", Some(from.to_string_lossy().into_owned()), Some(checked))
                } else {
                    ("download", None, None)
                }
            })
            .collect();
        if let Some(peers) = peer_files() {
            let asked: Vec<(usize, (String, u64))> = files
                .iter()
                .enumerate()
                .filter(|(i, f)| said[*i].0 == "download" && f.size.is_some_and(|s| s >= library::MIN_BYTES))
                .filter_map(|(i, f)| Some((i, (f.sha256.clone()?, f.size?))))
                .collect();
            if !asked.is_empty() {
                let answers = peers.have(&asked.iter().map(|(_, a)| a.clone()).collect::<Vec<_>>());
                for ((i, _), who) in asked.iter().zip(answers) {
                    if let Some(name) = who {
                        said[*i] = ("network", Some(name), None);
                    }
                }
            }
        }
        let (mut at_home, mut elsewhere, mut on_network, mut to_fetch, mut copied) = (0u64, 0u64, 0u64, 0u64, 0u64);
        let listed: Vec<Json> = files
            .iter()
            .zip(&said)
            .map(|(f, (status, from, checked))| {
                let size = f.size.unwrap_or(0);
                let shown = f.dest.strip_prefix(&dir).unwrap_or(&f.dest).to_string_lossy().replace('\\', "/");
                // (a file here put in place by a copy, where no link can be made: it takes its room again)
                let copy = *status == "elsewhere" && from.as_deref().is_some_and(|from| library::needs_copy(Path::new(from), &f.dest));
                match *status {
                    "here" => at_home += size,
                    "elsewhere" => elsewhere += size,
                    "network" => on_network += size.saturating_sub(size_of(&part_path(&f.dest))),
                    _ => to_fetch += size.saturating_sub(size_of(&part_path(&f.dest))),
                }
                if copy {
                    copied += size;
                }
                let mut o = vec![("path", Json::str(&shown)), ("size", f.size.map_or(Json::Null, |s| Json::Int(s as i64))), ("status", Json::str(*status))];
                if let Some(from) = from {
                    o.push(("from", Json::str(from)));
                }
                if let Some(c) = checked {
                    o.push(("checked", Json::Bool(*c)));
                }
                if copy {
                    o.push(("copy", Json::Bool(true)));
                }
                if let Some(sha) = &f.sha256 {
                    o.push(("sha256", Json::str(sha)));
                }
                Json::obj(o)
            })
            .collect();
        let needs: Vec<Json> = strings(e.get("needs")).into_iter().filter(|n| entry_for(studio, n).is_some_and(|x| !installed(&x, &dir))).map(Json::str).collect();
        Ok(Json::obj([
            ("id", Json::str(id)),
            ("name", Json::str(str_or(&e, "name", id))),
            ("gated", Json::Bool(e.get("gated").and_then(Json::as_bool).unwrap_or(false))),
            ("token", Json::Bool(token.is_some())),
            ("dir", Json::str(dir.to_string_lossy())),
            ("free", self.free_cached(&dir).map_or(Json::Null, |v| Json::Int(v as i64))),
            ("here_bytes", Json::Int(at_home as i64)),
            ("elsewhere_bytes", Json::Int(elsewhere as i64)),
            ("network_bytes", Json::Int(on_network as i64)),
            ("download_bytes", Json::Int(to_fetch as i64)),
            ("copy_bytes", Json::Int(copied as i64)),
            // (what it asks of the computer, from the catalog: the GPU memory, and the computer's own where it says)
            ("vram_gb", e.get("vram_gb").cloned().unwrap_or(Json::Null)),
            ("ram_gb", e.get("ram_gb").cloned().unwrap_or(Json::Null)),
            ("needs", Json::Arr(needs)),
            ("files", Json::Arr(listed)),
        ]))
    }


    /// Where this computer keeps each of `files` (SHA-256, bytes) among its model files, for another computer on the
    /// network that wants it: `check` reads a file's SHA-256 where it is not known yet (else a file as large whose
    /// SHA-256 is not known yet is said, `checked` false). `{files: [{sha256, size, path, checked}]}`.
    pub fn find_files(&self, studio: &Studio, files: &[(String, u64)], check: bool) -> Json {
        let cfg = studio.config();
        let here = library::scan(&library::roots(&studio.root, &cfg, &default_dir(studio)));
        let found: Vec<Json> = files
            .iter()
            .map(|(sha, size)| {
                let at = if *size < library::MIN_BYTES {
                    None
                } else if check {
                    library::find(&studio.root, &here, *size, sha, |_| false).map(|p| (p, true))
                } else {
                    library::likely(&studio.root, &here, *size, sha)
                };
                Json::obj([
                    ("sha256", Json::str(sha)),
                    ("size", Json::Int(*size as i64)),
                    ("path", at.as_ref().map_or(Json::Null, |(p, _)| Json::str(p.to_string_lossy()))),
                    ("checked", Json::Bool(at.is_some_and(|(_, c)| c))),
                ])
            })
            .collect();
        Json::obj([("files", Json::Arr(found))])
    }
}

impl Downloads {
    fn ensure_worker(&self, studio: &Arc<Studio>) {
        let mut started = self.worker.lock().unwrap_or_else(|p| p.into_inner());
        if *started {
            return;
        }
        *started = true;
        let studio = studio.clone();
        std::thread::spawn(move || loop {
            let next = {
                let mut list = studio.downloads.list.lock().unwrap_or_else(|p| p.into_inner());
                loop {
                    // (the studio stopping: the worker ends, and lets go of it)
                    if studio.downloads.closed() {
                        return;
                    }
                    if let Some(d) = list.iter().find(|d| d.status == "queued") {
                        break d.id.clone();
                    }
                    list = studio.downloads.wake.wait(list).unwrap_or_else(|p| p.into_inner());
                }
            };
            // (a download that panics, on a file that could not be read, fails alone: the next still run)
            let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| studio.downloads.run(&studio, &next)));
            if ran.is_err() {
                if let Some(mut c) = studio.downloads.child.lock().unwrap_or_else(|p| p.into_inner()).take() {
                    let _ = c.kill();
                }
                studio.downloads.update(&next, |d| {
                    d.status = "failed";
                    d.error = Some("the download stopped on an error of the studio's own: try again".into());
                    d.speed = 0.;
                });
            }
        });
    }

    fn run(&self, studio: &Arc<Studio>, id: &str) {
        let Some(e) = entry_for(studio, id) else { return };
        let name = str_or(&e, "name", id).to_string();
        let dir = self.list.lock().unwrap_or_else(|p| p.into_inner()).iter().find(|d| d.id == id).map(|d| d.dir.clone()).unwrap_or_else(|| default_dir(studio));
        self.update(id, |d| {
            d.status = "downloading";
            d.file = "listing the files".into();
        });
        studio.log.push(format!("downloading {name} into {}", dir.display()));
        let fetched = if self.closed() { Ok(Want::Pause) } else { self.fetch(studio, &e, &dir) };
        // (paused or cancelled, then asked for again before the pause was seen: its turn again, not left paused, nor
        // cancelled once what it had is gone)
        let again = || !self.closed() && self.wanted(id) == Want::Run;
        match fetched {
            Ok(Want::Run) => {
                self.update(id, |d| {
                    d.status = "adding";
                    d.file.clear();
                    d.speed = 0.;
                });
                // (added under the lock a shutdown waits for, and not once it has begun: the settings saved now would
                // be saved over the ones a restore puts back, by a studio that is going)
                let adding = self.adding.lock().unwrap_or_else(|p| p.into_inner());
                if self.closed() {
                    drop(adding);
                    studio.log.push(format!("downloaded {name}; it is added to the models at the next start (Get models, Add again)"));
                    self.update(id, |d| d.status = "paused");
                    return;
                }
                // (a model downloaded and added before, with a file of it fetched again by Resume, is in the settings
                // already: completed there, not added again (register_in))
                let already = configured_here(studio, &e, &dir);
                let registered = register(studio, &e, &dir);
                drop(adding);
                match registered {
                    Ok(added) => {
                        let said = if already && added.is_empty() {
                            "in your models already".to_string()
                        } else if added.is_empty() {
                            "nothing to add".to_string()
                        } else {
                            added.join(", ")
                        };
                        studio.log.push(format!("downloaded {name}: {said}"));
                        self.update(id, |d| {
                            d.status = "done";
                            d.added = added;
                        });
                    }
                    Err(err) => self.update(id, |d| {
                        d.status = "failed";
                        d.error = Some(format!("downloaded, but adding it failed: {err}"));
                    }),
                }
            }
            Ok(Want::Pause) => {
                let resumed = again();
                if !resumed {
                    studio.log.push(format!("paused {name}"));
                }
                self.update(id, |d| {
                    d.status = if resumed { "queued" } else { "paused" };
                    d.speed = 0.;
                });
            }
            Ok(Want::Cancel) => {
                let kept = self.discard(studio, id, &dir);
                studio.log.push(format!("cancelled {name}"));
                let resumed = again();
                if kept && !resumed {
                    // (as `cancel` does for one that was not running: its card reads from its markers, and why is said)
                    studio.log.push(format!("{name}: {KEPT_FOR_ANOTHER}"));
                    self.list.lock().unwrap_or_else(|p| p.into_inner()).retain(|d| d.id != id);
                    return;
                }
                self.update(id, |d| {
                    d.status = if resumed { "queued" } else { "cancelled" };
                    d.speed = 0.;
                    d.done = 0;
                });
            }
            Err(err) => {
                let err = self.in_host_words(err);
                studio.log.push(format!("downloading {name} failed: {err}"));
                self.update(id, |d| {
                    d.status = "failed";
                    d.error = Some(err);
                    d.speed = 0.;
                });
            }
        }
    }

    /// Every file of the entry into `dir`: one this computer has already used where it is, one a computer on the
    /// network has fetched from it, the others downloaded; each checked; stops early when paused or cancelled.
    fn fetch(&self, studio: &Arc<Studio>, e: &Json, dir: &Path) -> Result<Want, String> {
        let id = str_or(e, "id", "");
        if let Some(why) = unsupported_on_host(id) {
            return Err(why.into());
        }
        let gated = e.get("gated").and_then(Json::as_bool).unwrap_or(false);
        let cfg = studio.config();
        let given = self.list.lock().unwrap_or_else(|p| p.into_inner()).iter().find(|d| d.id == id).and_then(|d| d.token.clone());
        let files = plan(&cfg, e, dir, self.token_for(&cfg, given.as_deref())?.as_deref())?;
        self.update(id, |d| d.planned = files.iter().map(|f| f.dest.clone()).collect());
        let total: u64 = files.iter().filter_map(|f| f.size).sum();
        // A manually copied Neutrino file in the destination should get the
        // same verification as weights found elsewhere on the computer.
        if id == neutrino::ID {
            for f in files.iter().filter(|f| f.dest.is_file() && f.size == Some(size_of(&f.dest))) {
                self.update(id, |d| d.file = format!("checking {}", f.dest.display()));
                let hash = library::hash(&studio.root, &f.dest, |_| self.wanted(id) != Want::Run);
                let want = self.wanted(id);
                if want != Want::Run {
                    return Ok(want);
                }
                if hash.is_none() || hash != f.sha256 {
                    return Err(format!("{} did not match the expected SHA-256. Move it aside and try again.", f.dest.display()));
                }
            }
        }
        let have = |f: &Planned| in_place(&studio.root, f);
        let mut done: u64 = files.iter().filter(|f| have(f)).filter_map(|f| f.size).sum();
        let partials: u64 = files.iter().filter(|f| !have(f)).map(|f| size_of(&part_path(&f.dest))).sum();
        // (the model files on this computer, looked through once: a file wanted that is one of them is not fetched,
        // and takes no room again unless it has to be copied)
        self.update(id, |d| d.file = "looking for its files on this computer".into());
        let here = existing_files(studio, &cfg, dir, id, &files);
        let found_here: u64 = files
            .iter()
            .filter(|f| !have(f))
            .filter_map(|f| {
                let (size, sha) = (f.size.filter(|s| *s >= library::MIN_BYTES)?, f.sha256.as_deref()?);
                let (from, _) = library::likely(&studio.root, &here, size, sha)?;
                (!library::needs_copy(&from, &f.dest)).then_some(size)
            })
            .sum();
        if let Some(free) = free_space(dir) {
            let need = total.saturating_sub(done + partials + found_here);
            if free < need + (1 << 30) {
                // (part of it is in this folder already: Try again carries on here, so "choose another folder" could not
                // be followed; Discard is what starts it again somewhere else)
                let way_out = if done + partials > 0 { "make room on that drive, or Discard it to start again in another folder" } else { "choose another folder, or make room" };
                return Err(format!("{} needs {:.1} GB more on that drive and it has {:.1} GB free: {way_out}", str_or(e, "name", id), need as f64 / 1e9, free as f64 / 1e9));
            }
        }
        self.update(id, |d| {
            d.total = total;
            d.done = done;
            d.files_total = files.len();
            d.files_done = files.iter().filter(|f| have(f)).count();
        });
        let stop = || self.wanted(id) != Want::Run;
        for f in &files {
            if have(f) {
                continue;
            }
            let want = self.wanted(id);
            if want != Want::Run {
                return Ok(want);
            }
            let shown = f.dest.strip_prefix(dir).unwrap_or(&f.dest).to_string_lossy().replace('\\', "/");
            // Here already (another model's text encoder or VAE, a copy on another drive): used where it is.
            if let (Some(size), Some(sha)) = (f.size.filter(|s| *s >= library::MIN_BYTES), f.sha256.as_deref()) {
                if here.iter().any(|h| h.size == size) {
                    self.update(id, |d| d.file = format!("checking the copy of {shown} on this computer"));
                    let found = library::find(&studio.root, &here, size, sha, |_| stop());
                    let want = self.wanted(id);
                    if want != Want::Run {
                        return Ok(want);
                    }
                    if let Some(from) = found.filter(|from| *from != f.dest) {
                        let base = done;
                        let mut copying = |n: u64| self.update(id, |d| d.done = base + n);
                        let Some(how) = library::place(&from, &f.dest, &mut copying, &stop)? else { return Ok(self.stopped_as(id)) };
                        let said = match how {
                            library::Placed::Linked => "uses the file at",
                            library::Placed::Pointed => "links to the file at",
                            library::Placed::Copied => "copied the file at",
                        };
                        studio.log.push(format!("{shown}: on this computer already; {said} {}", from.display()));
                        // (known by its SHA-256 where it is now too: not read again)
                        library::remember(&studio.root, &f.dest, sha);
                        library::forget_scan();
                        done += size;
                        self.update(id, |d| {
                            d.done = done;
                            d.files_done += 1;
                            d.reused += size;
                            d.reused_files += 1;
                            d.fetched.push(f.dest.clone());
                        });
                        self.keep_fetched(id, dir);
                        continue;
                    }
                }
            }
            self.update(id, |d| d.file = shown.clone());
            if let Some(parent) = f.dest.parent() {
                std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
            }
            let part = part_path(&f.dest);
            // A partial file larger than the file is not part of it (the file changed since, or another's bytes were
            // added to it): carried on from its end, it is refused every time, so it is begun again.
            if f.size.is_some_and(|s| size_of(&part) > s) {
                studio.log.push(format!("{shown}: the partial file is larger than the file ({} bytes of {}): downloading it again from the start", size_of(&part), f.size.unwrap_or(0)));
                std::fs::remove_file(&part).map_err(|e| format!("{}: {e}", part.display()))?;
            }
            // From a computer on the network that has it (OAIY Network) before Hugging Face: the same bytes, carried on
            // from what the partial file holds, and checked the same way below.
            let mut from_peer = None;
            if let (Some(size), Some(sha), Some(peers)) = (f.size.filter(|s| *s >= library::MIN_BYTES), f.sha256.as_deref(), peer_files()) {
                if size_of(&part) != size {
                    self.update(id, |d| d.file = format!("{shown}, from a computer on the network"));
                    let clock = Mutex::new((size_of(&part), Instant::now()));
                    let progress = |now: u64| {
                        let mut c = clock.lock().unwrap_or_else(|p| p.into_inner());
                        let dt = c.1.elapsed().as_secs_f64();
                        if dt >= 1.0 {
                            let rate = now.saturating_sub(c.0) as f64 / dt;
                            self.update(id, |d| d.speed = if d.speed == 0. { rate } else { d.speed * 0.7 + rate * 0.3 });
                            *c = (now, Instant::now());
                        }
                        self.update(id, |d| d.done = done + now);
                    };
                    match peers.fetch(sha, size, &part, &progress, &stop) {
                        Ok(Some(name)) => from_peer = Some(name),
                        Ok(None) => {}
                        Err(err) => studio.log.push(format!("{shown}: not from the network ({err}); from Hugging Face instead")),
                    }
                    let want = self.wanted(id);
                    if want != Want::Run {
                        return Ok(want);
                    }
                    self.update(id, |d| d.file = shown.clone());
                }
            }
            loop {
                // A partial file that is whole already needs only its name.
                if !f.size.is_some_and(|s| part.is_file() && size_of(&part) == s) {
                    let want = self.curl(&cfg, id, f, &part, done, gated)?;
                    if want != Want::Run {
                        return Ok(want);
                    }
                }
                if let Some(s) = f.size {
                    if !part.is_file() {
                        return Err(format!("{shown}: partial file missing after download; resume the download to try again"));
                    }
                    let got = size_of(&part);
                    if got > s {
                        // (so the next try begins it again, rather than be refused at its end as this one was)
                        let _ = std::fs::remove_file(&part);
                        return Err(format!("{shown}: got {got} bytes where the file has {s}: the partial file was deleted; resume the download to fetch it again"));
                    }
                    if got != s {
                        return Err(format!("{shown}: got {got} bytes of {s}; resume the download to try again"));
                    }
                }
                // Checked whole against the SHA-256 Hugging Face publishes for it.
                let Some(sha) = &f.sha256 else { break };
                self.update(id, |d| d.file = format!("checking {shown}"));
                let read = sha256::file(&part, |_| stop()).map_err(|e| format!("{shown}: {e}"))?;
                let Some(got) = read else { return Ok(self.stopped_as(id)) };
                if got == *sha {
                    break;
                }
                let _ = std::fs::remove_file(&part);
                // (what a computer on the network sent was not the file: from Hugging Face now, in this same run, and
                // not from that computer again)
                if let Some(name) = from_peer.take() {
                    studio.log.push(format!("{shown} from {name} was not the file (its SHA-256 is not the one Hugging Face publishes): from Hugging Face instead"));
                    continue;
                }
                return Err(format!("{shown} did not download whole (its SHA-256 is not the one Hugging Face publishes): it was deleted; resume the download to fetch it again"));
            }
            std::fs::rename(&part, &f.dest).map_err(|e| format!("{}: {e}", f.dest.display()))?;
            if let Some(sha) = &f.sha256 {
                library::remember(&studio.root, &f.dest, sha);
            }
            library::forget_scan();
            done += f.size.unwrap_or_else(|| size_of(&f.dest));
            if let Some(name) = &from_peer {
                studio.log.push(format!("{shown}: from {name}, over OAIY Network"));
            }
            self.update(id, |d| {
                d.done = done;
                d.files_done += 1;
                d.fetched.push(f.dest.clone());
                if let Some(name) = from_peer {
                    d.lan += f.size.unwrap_or(0);
                    if !d.lan_from.contains(&name) {
                        d.lan_from.push(name);
                    }
                }
            });
            self.keep_fetched(id, dir);
        }
        self.write_markers(e, dir, &files.iter().map(|f| f.dest.clone()).collect::<Vec<_>>());
        let _ = std::fs::remove_file(fetched_record(dir, id));
        Ok(Want::Run)
    }

    /// Each part's marker, once every file of entry `e` is in `dir`: the model is here, with every file of it (`files`,
    /// the plan's), and what downloads of it put in place (`placed`: what a Discard takes away; not a file that was here
    /// before, which `files` lists too), so no record of its own any more. What earlier downloads of it placed stays
    /// listed: a Resume that fetched one file again is not the whole of what was put there.
    fn write_markers(&self, e: &Json, dir: &Path, files: &[PathBuf]) {
        let id = str_or(e, "id", "");
        let mut placed = marker_placed(dir, id);
        let this_time = self.list.lock().unwrap_or_else(|p| p.into_inner()).iter().find(|d| d.id == id).map(|d| d.fetched.clone()).unwrap_or_default();
        for f in read_fetched(dir, id).into_iter().chain(this_time) {
            if !placed.contains(&f) {
                placed.push(f);
            }
        }
        let rel = |path: &Path| Json::str(path.strip_prefix(dir).unwrap_or(path).to_string_lossy());
        for p in e.get("parts").and_then(Json::as_array).unwrap_or(&[]) {
            if let Some(m) = marker(dir, p, id) {
                let inside = |path: &Path| m.parent().is_some_and(|folder| path.starts_with(folder));
                let names: Vec<Json> = files.iter().filter(|f| inside(f)).map(|f| rel(f)).collect();
                let mine: Vec<Json> = placed.iter().filter(|path| inside(path)).map(|path| rel(path)).collect();
                let _ = std::fs::write(&m, Json::obj([("id", Json::str(id)), ("files", Json::Arr(names)), ("placed", Json::Arr(mine))]).to_json());
            }
        }
    }

    /// One file with curl into `part`, resuming it; progress as it grows.
    fn curl(&self, cfg: &Json, id: &str, f: &Planned, part: &Path, done_before: u64, gated: bool) -> Result<Want, String> {
        loop {
            // (no curl begun for a studio that is stopping)
            if self.closed() {
                return Ok(Want::Pause);
            }
            let mut c = command(&curl_program(cfg));
            // (a connection that stops sending is given up after a minute below 1 KB/s, and `--retry` tries again,
            // rather than waiting on it for ever)
            c.args(["-sS", "-L", "--fail", "--retry", "3", "--retry-delay", "2", "--connect-timeout", "30", "--speed-limit", "1024", "--speed-time", "60", "-C", "-", "-H", "User-Agent: oaiy-studio", "-o"]).arg(part);
            let given = self.list.lock().unwrap_or_else(|p| p.into_inner()).iter().find(|d| d.id == id).and_then(|d| d.token.clone());
            let token = self.token_for(cfg, given.as_deref())?.filter(|_| f.hub);
            let token_sent = token.is_some();
            let said = token_to_curl(&mut c, token.as_deref());
            c.arg(&f.url).stdout(Stdio::null()).stderr(Stdio::piped());
            let mut child = c.spawn().map_err(|e| format!("could not run curl ({e}): {NO_CURL}"))?;
            feed(&mut child, said);
            *self.stopped.lock().unwrap_or_else(|p| p.into_inner()) = false;
            *self.child.lock().unwrap_or_else(|p| p.into_inner()) = Some(child);
            let (mut last, mut at) = (size_of(part), Instant::now());
            let status = loop {
                std::thread::sleep(Duration::from_millis(400));
                let exited = {
                    let mut guard = self.child.lock().unwrap_or_else(|p| p.into_inner());
                    let c = guard.as_mut().expect("the running curl");
                    c.try_wait().map_err(|e| e.to_string())?
                };
                let now = size_of(part);
                let dt = at.elapsed().as_secs_f64();
                if dt >= 1.0 {
                    let rate = (now.saturating_sub(last)) as f64 / dt;
                    self.update(id, |d| d.speed = if d.speed == 0. { rate } else { d.speed * 0.7 + rate * 0.3 });
                    (last, at) = (now, Instant::now());
                }
                self.update(id, |d| d.done = done_before + now);
                if let Some(status) = exited {
                    break status;
                }
                if self.wanted(id) != Want::Run {
                    self.stop_child();
                }
            };
            let mut child = self.child.lock().unwrap_or_else(|p| p.into_inner()).take().expect("the running curl");
            let mut err = String::new();
            if let Some(mut s) = child.stderr.take() {
                let _ = s.read_to_string(&mut err);
            }
            let want = self.wanted(id);
            if want != Want::Run {
                return Ok(want);
            }
            // (stopped here, a pause, and resumed before it was seen: carried on, not a failure)
            if !status.success() && std::mem::take(&mut *self.stopped.lock().unwrap_or_else(|p| p.into_inner())) {
                continue;
            }
            if !status.success() {
                return Err(curl_error(&err, &f.url, gated, token_sent));
            }
            return Ok(Want::Run);
        }
    }
}

/// Deletes the partial files of `id`'s parts in `dir`, except one of a file another model uses (`used`: two models
/// downloading into one folder, the language model and the picture model that has it as its text encoder).
fn remove_partials(id: &str, dir: &Path, used: &std::collections::HashSet<PathBuf>) {
    fn walk(p: &Path, depth: usize, used: &std::collections::HashSet<PathBuf>) {
        let Ok(rd) = std::fs::read_dir(p) else { return };
        for e in rd.flatten() {
            let q = e.path();
            // (a folder of its own, not a link to one: a linked folder is another's, wherever it leads)
            let Ok(kind) = e.file_type() else { continue };
            if kind.is_dir() {
                if depth > 0 {
                    walk(&q, depth - 1, used);
                }
            } else if kind.is_file() && q.extension().is_some_and(|x| x == "part") && !used.contains(&q.with_extension("")) {
                let _ = std::fs::remove_file(&q);
            }
        }
    }
    if let Some(e) = entry(id) {
        for p in e.get("parts").and_then(Json::as_array).unwrap_or(&[]) {
            if let Ok(folder) = under(dir, str_or(p, "into", "")) {
                walk(&folder, 4, used);
            }
        }
    }
}

/// The folder a download goes to, as the person wrote it (`~` their home folder), else where downloads go; refused
/// where it is not a full path.
fn chosen_dir(studio: &Studio, dir: Option<PathBuf>) -> Result<PathBuf, String> {
    let dir = dir
        .filter(|d| !d.as_os_str().is_empty())
        .map(|d| PathBuf::from(library::expand_home(&d.to_string_lossy())))
        .unwrap_or_else(|| default_dir(studio));
    if !dir.is_absolute() {
        return Err("the folder to save to must be a full path".into());
    }
    Ok(dir)
}

/// Where what download `id` put in place in `dir` is written down until it is done.
fn fetched_record(dir: &Path, id: &str) -> PathBuf {
    dir.join(format!(".oaiy-{id}.fetched.json"))
}

/// What download `id` put in place in `dir`, as its record says (nothing outside `dir` is taken as its).
fn read_fetched(dir: &Path, id: &str) -> Vec<PathBuf> {
    std::fs::read(fetched_record(dir, id))
        .ok()
        .and_then(|b| Json::parse(&b).ok())
        .and_then(|j| j.as_array().map(|a| a.iter().filter_map(Json::as_str).map(PathBuf::from).filter(|p| p.starts_with(dir)).collect()))
        .unwrap_or_default()
}

/// The files and folders the settings' models name (a model, a part of one): a download never removes them.
fn settings_files(studio: &Studio) -> Vec<PathBuf> {
    named_in_settings(studio, None)
}

/// Those the settings name in the section of the catalog's `group` alone (`None`: every section): where a model of
/// that group is the settings' itself, rather than a file another model uses as a part of its own (MOSS Image's text
/// encoder is the Qwen3.5 language model's GGUF; Pixal3D names BiRefNet and Real-ESRGAN). The age check's group,
/// `check`, is `media.faceage`; the picture tools' is `media.picture`'s keys.
fn named_in_settings(studio: &Studio, group: Option<&str>) -> Vec<PathBuf> {
    let cfg = studio.config();
    let wants = |g: &str| group.is_none_or(|want| want == g);
    let mut named = Vec::new();
    let mut collect = |v: &Json| library::paths_named(v, &mut named);
    if wants("llm") {
        if let Some(llm) = cfg.get("llm").and_then(|l| l.get("models")) {
            collect(llm);
        }
    }
    for (name, section) in cfg.get("media").and_then(Json::as_object).unwrap_or(&[]) {
        if let Some(models) = section.get("models").filter(|_| wants(name.as_str())) {
            collect(models);
        }
    }
    // The models sections name by key rather than under `models`: the picture tools and the age check. A Discard of one
    // that read as partly there (a README of it deleted) took away the weights these still name.
    for (section, of, keys) in [("picture", "picture", ["background", "upscaler"]), ("faceage", "check", ["model", "detector"])] {
        if !wants(of) {
            continue;
        }
        for key in keys {
            if let Some(v) = cfg.get("media").and_then(|m| m.get(section)).and_then(|s| s.get(key)) {
                collect(v);
            }
        }
    }
    named.into_iter().map(|n| config::resolve(&studio.root, &n)).filter(|p| p.components().count() > 1).collect()
}

/// Whether the settings have the model `e` itself, downloaded into `dir`: the model of its own section whose own file or
/// folder is its first (`model_naming`); the picture tools and the age check, named by key, as `in_models` finds them.
fn configured_here(studio: &Studio, e: &Json, dir: &Path) -> bool {
    let group = str_or(e, "group", "");
    match group {
        "picture" | "check" => in_models(e, dir, &named_in_settings(studio, Some(group))),
        _ => strings(e.get("add")).first().and_then(|rel| under(dir, rel).ok()).is_some_and(|at| model_naming(&studio.config(), group, &at, &studio.root).is_some()),
    }
}

/// Whether two paths are the same file or folder, or one is in the other: as they are spelled, or as the files they
/// are (a folder the settings spell another way, by case, a link or another drive letter; only paths that are there
/// compare that way). `model_naming` and `register_in` both ask it: when only the first did, Resume found the model
/// in the settings and then added a second of it.
fn same_place(a: &Path, b: &Path) -> bool {
    let overlap = |a: &Path, b: &Path| a.starts_with(b) || b.starts_with(a);
    overlap(a, b) || matches!((std::fs::canonicalize(a), std::fs::canonicalize(b)), (Ok(x), Ok(y)) if overlap(&x, &y))
}

/// The model of the settings' section for `group` that names `path` (it, or a folder it is in, or a file in it): its
/// section, its name, and every file and folder it names. Not for the picture tools and the age check, which are
/// named by key and set again in place, not added as a second.
fn model_naming(cfg: &Json, group: &str, path: &Path, root: &Path) -> Option<(String, String, Vec<PathBuf>)> {
    let resolve = |named: Vec<String>| named.into_iter().map(|n| config::resolve(root, &n)).filter(|p| p.components().count() > 1).collect::<Vec<_>>();
    let paths_of = |m: &Json| {
        let mut named = Vec::new();
        library::paths_named(m, &mut named);
        resolve(named)
    };
    // (the model is the one whose own file or folder it is: not one that borrows a part from its folder, as an LTX-2.5
    // fine-tune added by hand is lent LTX-2.5's text encoder and VAE, which was taken for LTX-2.5 itself)
    // (also as the files they are: a folder the settings spell another way, by case, a link or another drive letter)
    let same = |p: &Path| same_place(p, path);
    let naming = |m: &Json| Some(paths_of(m)).filter(|_| resolve(main_paths(group, m)).iter().any(|p| same(p)));
    match group {
        "picture" | "check" | "" => None,
        "llm" => cfg.get("llm")?.get("models")?.as_array()?.iter().find_map(|m| naming(m).map(|paths| ("llm".to_string(), str_or(m, "name", "").to_string(), paths))),
        section => cfg.get("media")?.get(section)?.get("models")?.as_object()?.iter().find_map(|(name, m)| naming(m).map(|paths| (section.to_string(), name.clone(), paths))),
    }
}

/// A settings model's own file or folder, as against the parts it uses (which may be lent from another model): a
/// language model's `path`; an image model's transformer or checkpoint, or its `base` when it is a whole pipeline with
/// none; a video model's transformer; a speech model's voices; a music, sound or 3D model's `path`.
fn main_paths(section: &str, m: &Json) -> Vec<String> {
    let set = |k: &str| Some(str_or(m, k, "").trim().to_string()).filter(|v| !v.is_empty());
    let any = |keys: &[&str]| keys.iter().filter_map(|k| set(k)).collect::<Vec<_>>();
    match section {
        "image" => {
            let own = any(&["transformer", "safetensors_transformer", "checkpoint"]);
            if own.is_empty() { any(&["base"]) } else { own }
        }
        "video" => any(&["transformer"]),
        "speech" => any(&["design", "base", "breeze"]),
        _ => any(&["path"]),
    }
}

/// Remove `dir` and the folders in it that hold nothing.
fn remove_empty(dir: &Path) {
    if let Ok(rd) = std::fs::read_dir(dir) {
        for e in rd.flatten() {
            if e.file_type().is_ok_and(|t| t.is_dir()) {
                remove_empty(&e.path());
            }
        }
    }
    let _ = std::fs::remove_dir(dir);
}

/// The folders downloads went to besides the one they go to now (`download-dirs.json` beside the settings): what is
/// partly downloaded there is found after a restart.
fn remembered_dirs(studio: &Studio) -> Vec<PathBuf> {
    remembered_dirs_at(&studio.root)
}

fn remember_dir(studio: &Studio, dir: &Path) {
    remember_dir_at(&studio.root, dir)
}

/// [`remembered_dirs`], of the studio whose settings are in `root`.
fn remembered_dirs_at(root: &Path) -> Vec<PathBuf> {
    std::fs::read(root.join(DIRS_FILE))
        .ok()
        .and_then(|b| Json::parse(&b).ok())
        .and_then(|j| j.as_array().map(|a| a.iter().filter_map(Json::as_str).map(PathBuf::from).collect()))
        .unwrap_or_default()
}

/// [`remember_dir`], of the studio whose settings are in `root`: for one that is not running (a host that changes
/// where its downloads go before it starts it writes down where they went until then).
pub(crate) fn remember_dir_at(root: &Path, dir: &Path) {
    let mut dirs = remembered_dirs_at(root);
    dirs.retain(|d| d != dir);
    dirs.insert(0, dir.to_path_buf());
    dirs.truncate(8);
    let _ = std::fs::write(root.join(DIRS_FILE), Json::Arr(dirs.iter().map(|d| Json::str(d.to_string_lossy())).collect()).to_json());
}

/// Whether `a` and `b` name one folder: each made a full path, a closing separator and (on Windows) the letters' case
/// aside. Not through links: two names a link gives one folder are two folders here.
pub fn same_folder(a: &Path, b: &Path) -> bool {
    let said = |p: &Path| {
        let full: PathBuf = std::path::absolute(p).unwrap_or_else(|_| p.to_path_buf()).components().collect();
        let full = full.to_string_lossy().into_owned();
        if cfg!(windows) {
            full.to_lowercase()
        } else {
            full
        }
    };
    said(a) == said(b)
}

const DIRS_FILE: &str = "download-dirs.json";

/// A model-list section in words.
fn section_name(section: &str) -> &str {
    match section {
        "llm" => "chat model",
        "image" => "image model",
        "video" => "video model",
        "speech" => "speech model",
        "music" => "music model",
        "sound" => "sound effects model",
        "model3d" => "3D model",
        other => other,
    }
}

/// Adds what the entry names to the model list, as the Models page's Add does: the first a model, each after it added
/// to that model (a part of it: a GGUF's vision projector, a Qwen Image model's base, text encoder and vision tower).
fn register(studio: &Arc<Studio>, e: &Json, dir: &Path) -> Result<Vec<String>, String> {
    // Plugin-supplied catalog models are discovered dynamically by their plugin from `OAIY_MODELS_DIR`
    // (no core `oaiy-studio` registry entry is required unless core already recognizes the model).
    if !str_or(e, "plugin", "").is_empty() {
        let root = studio.root.clone();
        if let Ok((added, _)) = studio.update_config(|cfg| register_in(cfg, e, dir, &root).map_err(|err| (400, err))) {
            return Ok(added);
        }
        let label = str_or(e, "name", str_or(e, "id", "plugin model"));
        return Ok(vec![format!("{label} (plugin)")]);
    }
    // (on the settings as they are now, under the save's lock: a save beside it neither loses this nor is lost)
    let root = studio.root.clone();
    studio.update_config(|cfg| register_in(cfg, e, dir, &root).map_err(|e| (400, e))).map(|(added, _)| added).map_err(|(_, e)| e)
}

/// `root`: what the settings' relative paths are relative to. A model the settings have already, by its first file
/// (downloaded and added before, then a file of it fetched again by Resume, or its file added by hand while it
/// downloaded), is completed rather than added again: added again, it was a second of it, `<name>-2`, at every repair,
/// and the first left as it was. Each file it adds that the model does not name is attached to that model.
fn register_in(cfg: &mut Json, e: &Json, dir: &Path, root: &Path) -> Result<Vec<String>, String> {
    let mut added = Vec::new();
    let adds = strings(e.get("add"));
    let (mut first, has): (Option<(String, String)>, Vec<PathBuf>) = match adds.first() {
        Some(rel) => match model_naming(cfg, str_or(e, "group", ""), &under(dir, rel)?, root) {
            Some((section, name, paths)) => (Some((section, name)), paths),
            None => (None, Vec::new()),
        },
        None => (None, Vec::new()),
    };
    // (completing a model the settings have, a part is only filled where it has none: one the person set, a text encoder
    // or a vision projector of their own, is not written over with the catalog's)
    let before = first.as_ref().and_then(|(section, name)| model_entry(cfg, section, name).map(|m| (section.clone(), name.clone(), m.clone())));
    for rel in adds {
        let path = under(dir, &rel)?;
        if has.iter().any(|p| same_place(p, &path)) {
            continue;
        }
        // (a model whose file is named for nothing, `model.safetensors`, named as the catalog names it; or for a part of
        // it, "named" in the catalog: Ajax's weights are a file called its base)
        let generic = first.is_none() && path.file_stem().is_some_and(|n| {
            let n = n.to_string_lossy().to_ascii_lowercase();
            e.get("named").and_then(Json::as_bool) == Some(true) || n == "model" || n.starts_with("model-0") || n.starts_with("diffusion_pytorch_model")
        });
        let name = generic.then(|| str_or(e, "id", "").to_string());
        let result = registry::add(cfg, &path, name.as_deref(), first.as_ref().map(|(s, n)| (s.as_str(), n.as_str())));
        if let (Ok((a, _)), None) = (&result, &first) {
            first = Some((a.section.to_string(), a.name.clone()));
        }
        match result {
            Ok((a, _)) => {
                let said = match (a.section, a.name.as_str()) {
                    ("picture", "background") => "background removal".to_string(),
                    ("picture", _) => "upscaling".to_string(),
                    ("faceage", _) => format!("the age check{}", if a.enabled { String::new() } else { format!(" (needs {})", a.missing.join(", ")) }),
                    (section, name) => format!("{} {name}{}", section_name(section), if a.enabled { String::new() } else { format!(" (needs {})", a.missing.join(", ")) }),
                };
                // (a model and its parts said once: the parts were added to it, and it is said as it ends up)
                if let Some(at) = added.iter().position(|s: &String| s.split(" (needs ").next() == said.split(" (needs ").next()) {
                    added[at] = said;
                } else {
                    added.push(said);
                }
            }
            Err(err) => return Err(format!("{}: {err}", path.display())),
        }
    }
    if let Some((section, name, was)) = &before {
        keep_set_parts(cfg, section, name, was);
    }
    Ok(added)
}

/// The model's files and parts as they were (`was`) put back where adding wrote over one that was set: only the empty
/// ones are the download's to fill. Unless it was missing a part it needs, which the download completes, the model is
/// as it was in all else too: switched off, it is not switched on by filling an optional part (a Qwen Image model's
/// vision projector) or by an attach that changed nothing of it.
fn keep_set_parts(cfg: &mut Json, section: &str, name: &str, was: &Json) {
    let (Json::Obj(fields), Some(entry)) = (was, model_entry_mut(cfg, section, name)) else { return };
    let set = |v: &Json| v.as_str().is_some_and(|s| !s.trim().is_empty());
    let completed = needed_part_missing(section, was);
    // (a part that was empty stays the download's to fill; what else was set, `enabled` with it, is put back)
    for (key, value) in fields.iter().filter(|(_, v)| set(v) || (!completed && v.as_str().is_none() && !matches!(v, Json::Null))) {
        if entry.get(key).map(Json::to_json) != Some(value.to_json()) {
            crate::util::set(entry, key, value.clone());
        }
    }
}

/// Whether model `m` of `section` lacks a part it needs to run, as the Models page says (ui.html `missingOf`):
/// `registry::missing_fields` knows the image and video models' parts alone, and took every other section's model for
/// one with parts missing. A language model is never: its parts are its own file and optional ones.
fn needed_part_missing(section: &str, m: &Json) -> bool {
    let empty = |k: &str| str_or(m, k, "").trim().is_empty();
    match section {
        "image" | "video" => !registry::missing_fields(section, m).is_empty(),
        "speech" => empty("design") && empty("base") && empty("breeze"),
        "music" | "sound" => empty("path"),
        "model3d" => empty("path") || empty("dino") || (registry::model3d_needs_naf(m) && empty("naf")),
        _ => false,
    }
}

/// The settings' model `name` of `section` (`llm`: the language models' list, by name; else `media.<section>.models`).
fn model_entry<'a>(cfg: &'a Json, section: &str, name: &str) -> Option<&'a Json> {
    match section {
        "llm" => cfg.get("llm")?.get("models")?.as_array()?.iter().find(|m| str_or(m, "name", "") == name),
        _ => cfg.get("media")?.get(section)?.get("models")?.get(name),
    }
}

fn model_entry_mut<'a>(cfg: &'a mut Json, section: &str, name: &str) -> Option<&'a mut Json> {
    match section {
        "llm" => match registry::obj_mut(cfg, &["llm", "models"])? {
            Json::Arr(models) => models.iter_mut().find(|m| str_or(m, "name", "") == name),
            _ => None,
        },
        _ => registry::obj_mut(cfg, &["media", section, "models", name]),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neutrino_plans_only_the_pinned_host_pair_and_adds_only_the_primary_weights() {
        for (metal, backend, base, draft, sizes) in [
            (false, "cuda", "neutrino-2-server.weights", "neutrino-2-draft-server.weights", [4_795_427_584u64, 136_455_910]),
            (true, "metal", "neutrino-2-mac.weights", "neutrino-2-draft-mac-v4.weights", [4_841_920_896, 137_539_456]),
        ] {
            let mut catalog = Json::parse(CATALOG.as_bytes()).unwrap();
            neutrino::select_files(&mut catalog, metal);
            let models = catalog.get("models").unwrap().as_array().unwrap();
            let e = models.iter().find(|e| str_or(e, "id", "") == neutrino::ID).unwrap();
            assert!(e.get("metal").is_none());
            assert_eq!(str_or(e, "runtime", ""), "fermion");
            assert_eq!(str_or(e, "backend", ""), backend);
            assert_eq!(strings(e.get("add")), [format!("Neutrino-2/{base}")]);
            let unrelated = Json::parse(br#"{"llm":{"models":[{"name":"neutrino-2","path":"other.gguf"}]}}"#).unwrap();
            assert!(!configured_entry(&unrelated, e));
            let files = plan(&Json::Null, e, Path::new("models"), None).unwrap();
            assert_eq!(files.len(), 2);
            for ((f, name), size) in files.iter().zip([base, draft]).zip(sizes) {
                assert_eq!(f.dest, Path::new("models/Neutrino-2").join(name));
                assert_eq!(f.size, Some(size));
                assert_eq!(neutrino::is_model(&f.dest), name == base);
                let (url, file) = f.url.rsplit_once('/').unwrap();
                assert_eq!(file, name);
                assert!(url.starts_with("https://huggingface.co/FermionResearch/Neutrino-2"));
                let rev = url.split_once("/resolve/").unwrap().1;
                assert!(rev.len() == 40 && rev.bytes().all(|b| b.is_ascii_hexdigit()));
                let hash = f.sha256.as_deref().unwrap();
                assert!(hash.len() == 64 && hash.bytes().all(|b| b.is_ascii_hexdigit()));
            }
        }
    }

    /// Offline integration test with existing Fermion weights and a compatible GPU.
    #[test]
    #[ignore]
    fn neutrino_real_weights_are_reused_and_registered_once() {
        let source = PathBuf::from(std::env::var_os("FERMION_MODEL_DIR").expect("folder containing both .weights files"));
        let root = std::env::temp_dir().join(crate::util::random_id("oaiy-fermion"));
        std::fs::create_dir(&root).unwrap();
        let dir = root.join("models");
        let id = neutrino::ID;
        let e = entry(id).unwrap();
        let mut cfg = config::default_json();
        crate::util::set(&mut cfg, "downloads", Json::obj([("curl", Json::str(root.join("no-curl").to_string_lossy()))]));
        let (imported, detected) = registry::add(&mut cfg.clone(), &source, None, None).unwrap();
        assert_eq!((imported.section, imported.name.as_str(), imported.enabled), ("llm", id, true));
        assert_eq!(detected.format, "fermion");
        assert_eq!(detected.architecture.as_deref(), Some("neutrino2"));
        let studio = Arc::new(Studio::for_test(&root, cfg.clone()));
        let d = Downloads::new();
        let preview = d.plan_of(&studio, id, None, Some(dir.clone())).unwrap();
        assert_eq!(preview.get("download_bytes").and_then(Json::as_i64), Some(0));
        let bytes = preview.get("elsewhere_bytes").and_then(Json::as_i64).unwrap();
        assert!(bytes > 4_900_000_000);
        d.list.lock().unwrap().push(Download { status: "downloading", ..Download::new(id, &dir, None) });
        assert_eq!(d.fetch(&studio, e, &dir).unwrap(), Want::Run);
        assert!(installed(e, &dir));
        assert_eq!(d.list.lock().unwrap()[0].reused_files, 2);
        assert_eq!(register_in(&mut cfg, e, &dir, &root).unwrap().len(), 1);
        assert!(register_in(&mut cfg, e, &dir, &root).unwrap().is_empty());
        let model = model_entry(&cfg, "llm", id).unwrap();
        assert_eq!(Path::new(str_or(model, "path", "")), dir.join(&strings(e.get("add"))[0]));
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// Ajax comes as its base, an adapter and a projector: one model of all three, by the catalog's name.
    #[test]
    fn a_model_that_comes_with_its_adapter_is_one_model_by_the_catalogs_name() {
        let root = std::env::temp_dir().join(crate::util::random_id("oaiy-ajax"));
        let dir = root.join("models");
        let e = entry("ajax-9b").unwrap();
        let adds = strings(e.get("add"));
        std::fs::create_dir_all(under(&dir, &adds[0]).unwrap().parent().unwrap()).unwrap();
        let kinds: [&[(&str, &str)]; 3] = [&[("general.architecture", "qwen35")], &[("general.type", "adapter"), ("general.architecture", "qwen35")], &[("general.type", "mmproj"), ("general.architecture", "clip")]];
        for (rel, kv) in adds.iter().zip(kinds) {
            crate::models::detect::tests::gguf(&under(&dir, rel).unwrap(), kv, &["blk.0.attn_q.weight"]);
        }
        let mut cfg = config::default_json();
        assert_eq!(register_in(&mut cfg, e, &dir, &root).unwrap().len(), 1);
        let models = cfg.get("llm").and_then(|l| l.get("models")).and_then(Json::as_array).unwrap();
        assert_eq!(models.len(), 1);
        assert_eq!(str_or(&models[0], "name", ""), "ajax-9b");
        for (key, rel) in ["path", "lora", "vision_projector"].iter().zip(&adds) {
            assert_eq!(Path::new(str_or(&models[0], key, "")), under(&dir, rel).unwrap(), "{key}");
        }
        assert!(register_in(&mut cfg, e, &dir, &root).unwrap().is_empty(), "added once");
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// A model already in the settings under the catalog's name, added from wherever its files are, is said to be so.
    #[test]
    fn a_model_in_the_settings_by_the_catalogs_name_is_said_to_be_there() {
        let cfg = Json::parse(br#"{"llm":{"models":[{"name":"qwen3.5-9b"},{"name":"gemma-4-31b-it-q4-k-m","path":"C:/models/gemma-4-31B-it-GGUF/gemma-4-31B-it-Q4_K_M.gguf"}]},"media":{"image":{"models":{"qwen-image-2.1-turbo":{}}}}}"#).unwrap();
        assert!(configured(&cfg, "llm", "qwen3.5-9b"));
        assert!(configured(&cfg, "image", "qwen-image-2.1-turbo"));
        assert!(!configured(&cfg, "image", "flux-3-image-klein"));
        assert!(!configured(&cfg, "video", "qwen-image-2.1-turbo"), "another kind's model of that name is not it");
        assert!(!configured(&cfg, "llm", ""));
        let gemma31 = entry("gemma-4-31b").expect("gemma-4-31b in catalog");
        assert!(configured_entry(&cfg, gemma31), "GGUF registered with quant suffix matches via filename");
        let gemma26 = entry("gemma-4-26b-a4b").expect("gemma-4-26b-a4b in catalog");
        assert!(!configured_entry(&cfg, gemma26));
    }

    #[test]
    fn zero_byte_catalog_file_is_not_in_place_until_it_exists() {
        let dir = std::env::temp_dir().join(format!("oaiy-studio-dl-zero-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let dest = dir.join("empty.txt");
        let f = Planned { url: String::new(), dest: dest.clone(), size: Some(0), hub: false, sha256: None };
        assert!(!in_place(&dir, &f), "missing file must not match size 0");
        std::fs::write(&dest, b"").unwrap();
        assert!(in_place(&dir, &f), "existing 0-byte file is in place");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn licence_url_prefers_explicitly_gated_part() {
        let pixal = entry("pixal3d").expect("pixal3d in catalog");
        let trellis = entry("trellis2-4b").expect("trellis2-4b in catalog");
        let flux3 = entry("flux-3-image-klein").expect("flux-3-image-klein in catalog");
        assert_eq!(licence_url_of(pixal).as_deref(), Some("https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m"));
        assert_eq!(licence_url_of(trellis).as_deref(), Some("https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m"));
        assert_eq!(licence_url_of(flux3).as_deref(), Some("https://huggingface.co/black-forest-labs/flux-3-image-klein"));
    }

    #[test]
    fn globs_match_within_and_across_folders() {
        assert!(glob("ckpts/**", "ckpts/a/b.safetensors") && glob("ckpts/**", "ckpts/x.json"));
        assert!(glob("**", "a/b/c") && glob("*.gguf", "Qwen3-8B-Q4_K_M.gguf") && !glob("*.gguf", "sub/x.gguf"));
        assert!(glob("**_mv.*", "ckpts/ss_flow_img_dit_1_3B_64_bf16_mv.json") && !glob("**_mv.*", "ckpts/ss_flow_img_dit_1_3B_64_bf16.json"));
        assert!(glob("assets/**", "assets/logo.png") && !glob("assets/**", "model.safetensors"));
        assert!(glob("config.json", "config.json") && !glob("config.json", "sub/config.json"));
    }

    #[test]
    fn the_catalog_reads_and_every_entry_is_complete() {
        let groups: Vec<String> = catalog().get("groups").and_then(Json::as_array).unwrap().iter().map(|g| str_or(g, "id", "").to_string()).collect();
        let ids: Vec<&str> = entries().iter().map(|e| str_or(e, "id", "")).collect();
        assert!(ids.len() >= 10);
        for e in entries() {
            let id = str_or(e, "id", "");
            assert!(groups.contains(&str_or(e, "group", "").to_string()), "{id}: unknown group");
            for k in ["name", "about", "license"] {
                assert!(!str_or(e, k, "").is_empty(), "{id}: no {k}");
            }
            assert!(e.get("size_gb").and_then(Json::as_f64).is_some_and(|s| s > 0.), "{id}: no size");
            let parts = e.get("parts").and_then(Json::as_array).unwrap();
            assert!(!parts.is_empty(), "{id}: no parts");
            for p in parts {
                assert!(!str_or(p, "into", "").is_empty(), "{id}: a part has no folder");
                assert!(!str_or(p, "repo", "").is_empty() || (!str_or(p, "url", "").is_empty() && !str_or(p, "file", "").is_empty()), "{id}: a part names no source");
            }
            assert!(!strings(e.get("add")).is_empty(), "{id}: nothing to add");
            // Whether the Agent can use its tools with a language model: the engine reads tool calls in the
            // Qwen3.5 and GLM formats only, and the setup wizard labels each model by it.
            assert!(e.get("agent_tools").is_none_or(|t| matches!(t, Json::Bool(_))), "{id}: agent_tools is not a boolean");
            // One engine runs every model: an entry no longer says which of two.
            assert!(e.get("engines").is_none(), "{id}: engines (there is one engine)");
            for key in ["ram_gb", "gpu_count"] {
                assert!(e.get(key).is_none_or(|v| v.as_f64().is_some_and(|n| n > 0.)), "{id}: {key} is not a positive number");
            }
            for n in strings(e.get("needs")) {
                assert!(ids.contains(&n.as_str()), "{id} needs {n}, which is not in the catalog");
            }
        }
    }

    #[test]
    fn the_catalog_offers_official_models_and_plain_quantizations_of_them_only() {
        // Not a community fine-tune made to refuse less: an entry names its publisher's model, or a quantization of it.
        for e in entries() {
            let text = format!("{e:?}").to_lowercase();
            for word in ["uncensor", "abliterat", "disinhibit"] {
                assert!(!text.contains(word), "{}: names a {word}ed model", str_or(e, "id", ""));
            }
        }
        // GLM-5.3-Flash is unsloth's 4-bit dynamic GGUF of Z.ai's weights: its six shards and nothing else.
        let glm = entries().iter().find(|e| str_or(e, "id", "") == "glm-5.3-flash").expect("GLM-5.3-Flash is in the catalog");
        let part = &glm.get("parts").and_then(Json::as_array).unwrap()[0];
        assert_eq!(str_or(part, "repo", ""), "unsloth/GLM-5.3-Flash-GGUF");
        let include = strings(part.get("include"));
        for n in 1..=6 {
            assert!(include.iter().any(|g| glob(g, &format!("UD-Q4_K_XL/GLM-5.3-Flash-UD-Q4_K_XL-0000{n}-of-00006.gguf"))));
        }
        for other in ["UD-Q2_K_XL/GLM-5.3-Flash-UD-Q2_K_XL-00001-of-00004.gguf", "mmproj-F16.gguf", "BF16/GLM-5.3-Flash-BF16-00001-of-00010.gguf"] {
            assert!(!include.iter().any(|g| glob(g, other)), "{other} is not downloaded");
        }
        assert_eq!(strings(glm.get("add")), ["GLM-5.3-Flash-GGUF/UD-Q4_K_XL/GLM-5.3-Flash-UD-Q4_K_XL-00001-of-00006.gguf"]);
    }

    #[test]
    fn the_recommended_language_model_can_use_the_agents_tools() {
        // The setup wizard preselects it for the Agent, whose work is tool calls.
        let llms: Vec<&Json> = entries().iter().filter(|e| str_or(e, "group", "") == "llm").collect();
        let recommended: Vec<&&Json> = llms.iter().filter(|e| e.get("recommended").and_then(Json::as_bool) == Some(true)).collect();
        assert_eq!(recommended.len(), 1);
        assert_eq!(recommended[0].get("agent_tools").and_then(Json::as_bool), Some(true), "{}", str_or(recommended[0], "id", ""));
        // And the catalog offers one small enough for a modest GPU that can too.
        assert!(llms.iter().any(|e| e.get("agent_tools").and_then(Json::as_bool) == Some(true) && e.get("vram_gb").and_then(Json::as_f64).is_some_and(|v| v <= 4.)));
    }

    #[test]
    fn paths_stay_under_the_folder() {
        let base = Path::new("/models");
        assert_eq!(under(base, "Pixal3D/ckpts/a.json").unwrap(), base.join("Pixal3D").join("ckpts").join("a.json"));
        assert!(under(base, "../etc/passwd").is_err() && under(base, "C:/x").is_err());
        assert_eq!(percent_encode("a b/c+d.gguf"), "a%20b/c%2Bd.gguf");
    }

    /// A model all of whose parts are done (each part's marker written) is installed and not partly downloaded; one with
    /// a partial file alone is partly downloaded and not installed.
    #[test]
    fn a_model_whose_parts_are_done_is_installed_not_partial() {
        let dir = std::env::temp_dir().join(format!("oaiy-dl-state-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut cfg = crate::config::default_json();
        crate::util::set(crate::models::registry::obj_mut(&mut cfg, &["downloads"]).unwrap(), "dir", Json::str(dir.to_string_lossy()));
        let studio = crate::Studio::for_test(&dir, cfg);
        let of = |id: &str| -> (bool, bool) {
            let state = studio.downloads.state(&studio);
            let m = state.get("models").and_then(Json::as_array).unwrap().iter().find(|m| str_or(m, "id", "") == id).cloned().unwrap();
            (crate::util::bool_or(&m, "installed", false), crate::util::bool_or(&m, "partial", false))
        };
        let folder = dir.join("Qwen3.5-9B-GGUF");
        std::fs::create_dir_all(&folder).unwrap();
        std::fs::write(folder.join("Qwen3.5-9B-Q4_K_M.gguf.part"), b"half").unwrap();
        assert_eq!(of("qwen3.5-9b"), (false, true), "a partial file alone");
        std::fs::remove_file(folder.join("Qwen3.5-9B-Q4_K_M.gguf.part")).unwrap();
        std::fs::write(folder.join("Qwen3.5-9B-Q4_K_M.gguf"), b"whole").unwrap();
        std::fs::write(folder.join(".oaiy-qwen3.5-9b.json"), br#"{"id":"qwen3.5-9b"}"#).unwrap();
        assert_eq!(of("qwen3.5-9b"), (true, false), "every part done");
        // A marker that lists its files, as a finished download writes it: a file deleted since makes the model partly
        // downloaded (the card offers Resume, which fetches what is missing), not downloaded with nothing to repair it.
        std::fs::write(folder.join(".oaiy-qwen3.5-9b.json"), br#"{"id":"qwen3.5-9b","files":["Qwen3.5-9B-GGUF\\Qwen3.5-9B-Q4_K_M.gguf"]}"#).unwrap();
        assert_eq!(of("qwen3.5-9b"), (true, false), "its files in place");
        std::fs::remove_file(folder.join("Qwen3.5-9B-Q4_K_M.gguf")).unwrap();
        assert_eq!(of("qwen3.5-9b"), (false, true), "a file it lists is gone");
        let entry = entry("qwen3.5-9b").unwrap();
        assert!(!installed(entry, &dir) && partial(entry, &dir));
        std::fs::write(folder.join("Qwen3.5-9B-Q4_K_M.gguf"), b"whole").unwrap();
        assert_eq!(of("qwen3.5-9b"), (true, false), "back in place");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A catalog entry's vision projector goes to the entry's own model (its first item), not to a chat model added
    /// before it that has none: Gemma 4's mmproj was Qwen3.5 9B's once.
    #[test]
    fn an_entrys_projector_goes_to_its_own_model() {
        let dir = std::env::temp_dir().join(format!("oaiy-dl-register-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("Other")).unwrap();
        std::fs::create_dir_all(dir.join("Gemma")).unwrap();
        let gguf = |path: &Path, arch: &str| {
            let mut b = b"GGUF".to_vec();
            b.extend(3u32.to_le_bytes());
            b.extend(0u64.to_le_bytes());
            b.extend(1u64.to_le_bytes());
            b.extend(("general.architecture".len() as u64).to_le_bytes());
            b.extend(b"general.architecture");
            b.extend(8u32.to_le_bytes());
            b.extend((arch.len() as u64).to_le_bytes());
            b.extend(arch.as_bytes());
            std::fs::write(path, b).unwrap();
        };
        gguf(&dir.join("Other").join("other-Q4_K_M.gguf"), "qwen35");
        gguf(&dir.join("Gemma").join("gemma-Q4_K_M.gguf"), "gemma4");
        gguf(&dir.join("Gemma").join("mmproj-F16.gguf"), "clip");
        let mut cfg = crate::config::default_json();
        registry::add(&mut cfg, &dir.join("Other").join("other-Q4_K_M.gguf"), None, None).unwrap();
        let studio = Arc::new(crate::Studio::for_test(&dir, cfg));
        let entry = Json::obj([("id", Json::str("gemma")), ("add", Json::Arr(vec![Json::str("Gemma/gemma-Q4_K_M.gguf"), Json::str("Gemma/mmproj-F16.gguf")]))]);
        let said = register(&studio, &entry, &dir).unwrap();
        assert_eq!(said.len(), 1, "the model said once: {said:?}");
        let cfg = studio.config();
        let models = cfg.get("llm").and_then(|l| l.get("models")).and_then(Json::as_array).unwrap();
        let projector = |stem: &str| models.iter().find(|m| str_or(m, "path", "").contains(stem)).map(|m| str_or(m, "vision_projector", "").to_string()).unwrap();
        assert!(projector("gemma-Q4_K_M").ends_with("mmproj-F16.gguf"), "{models:?}");
        assert_eq!(projector("other-Q4_K_M"), "", "{models:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The Hugging Face token reaches curl on its standard input, never on its command line (which any program on the
    /// computer can read).
    #[test]
    fn the_token_is_not_on_curls_command_line() {
        let mut c = Command::new("curl");
        let said = token_to_curl(&mut c, Some("hf_secret")).unwrap();
        let args: Vec<String> = c.get_args().map(|a| a.to_string_lossy().into_owned()).collect();
        assert_eq!(args, ["--config", "-"]);
        assert!(!args.iter().any(|a| a.contains("hf_secret")));
        assert_eq!(said, "header = \"Authorization: Bearer hf_secret\"\n");
        assert!(token_to_curl(&mut Command::new("curl"), None).is_none());
    }

    #[test]
    fn gated_and_missing_files_are_explained() {
        let gated = curl_error("curl: (22) The requested URL returned error: 401", "https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m/resolve/main/model.safetensors", true, false);
        assert!(gated.contains("accept its licence at https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m") && gated.contains("save a Hugging Face access token"), "{gated}");
        // (a token saved, and refused: not told to add one)
        let refused = curl_error("curl: (22) The requested URL returned error: 403", "https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m/resolve/main/model.safetensors", true, true);
        assert!(refused.contains("refused the saved token") && refused.contains("accept its licence at https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m") && !refused.contains("save a Hugging Face access token"), "{refused}");
        assert!(curl_error("curl: (22) The requested URL returned error: 404", "https://huggingface.co/a/b/resolve/main/x", false, false).contains("not found"));
        // (a number in what curl said is not a status: a timeout of 120403 ms is not a refusal)
        let slow = curl_error("curl: (28) Operation timed out after 120403 milliseconds with 0 bytes received", "https://huggingface.co/a/b/resolve/main/x", true, false);
        assert!(slow.contains("stopped sending") && !slow.contains("gated"), "{slow}");
        // (a model that is not gated, refused: its link expired, not a licence to accept)
        let expired = curl_error("curl: (22) The requested URL returned error: 403", "https://cdn-lfs.hf.co/x", false, true);
        assert!(expired.contains("expired") && !expired.contains("gated"), "{expired}");
    }

    /// A file served once per request, from a listener of its own (as Hugging Face's CDN would): how many were asked.
    fn serve(body: Vec<u8>) -> (String, Arc<std::sync::atomic::AtomicUsize>) {
        use std::io::Write;
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/file", listener.local_addr().unwrap());
        let asked = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let counted = asked.clone();
        std::thread::spawn(move || {
            for mut stream in listener.incoming().flatten() {
                counted.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                let mut head = Vec::new();
                let mut byte = [0u8; 1];
                while !head.ends_with(b"\r\n\r\n") && stream.read(&mut byte).is_ok_and(|n| n == 1) {
                    head.push(byte[0]);
                }
                let _ = write!(stream, "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body.len());
                let _ = stream.write_all(&body);
            }
        });
        (url, asked)
    }

    /// A file this computer has already (another model's, another folder's) is used where it is, nothing fetched; one
    /// it has not is downloaded and checked against its SHA-256, and one that does not match is refused and deleted.
    #[test]
    fn nothing_here_already_is_downloaded_again_and_a_download_is_checked() {
        use std::sync::atomic::Ordering;
        let root = std::env::temp_dir().join(format!("oaiy-dl-reuse-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let (dir, kept) = (root.join("models"), root.join("drive/qwen3-vl"));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::create_dir_all(&kept).unwrap();
        let encoder: Vec<u8> = (0..library::MIN_BYTES as usize + 11).map(|i| (i * 7 % 253) as u8).collect();
        std::fs::write(kept.join("encoder.safetensors"), &encoder).unwrap();
        let sha_of = |b: &[u8]| {
            let mut h = sha256::Sha256::new();
            h.update(b);
            h.hex()
        };
        let mut cfg = crate::config::default_json();
        let named = Json::parse(format!(r#"{{"x":{{"text_encoder":"{}"}}}}"#, kept.join("encoder.safetensors").display().to_string().replace('\\', "\\\\")).as_bytes()).unwrap();
        let mut image = cfg.get("media").and_then(|m| m.get("image")).cloned().unwrap_or(Json::obj(Vec::<(&str, Json)>::new()));
        crate::util::set(&mut image, "models", named);
        let mut media = cfg.get("media").cloned().unwrap_or(Json::obj(Vec::<(&str, Json)>::new()));
        crate::util::set(&mut media, "image", image);
        crate::util::set(&mut cfg, "media", media);
        let studio = Arc::new(Studio::for_test(&root, cfg));
        let d = Downloads::new();
        let entry = |id: &str, url: &str, size: usize, sha: &str| {
            Json::parse(format!(r#"{{"id":"{id}","parts":[{{"url":"{url}","file":"text_encoder/model.safetensors","size":{size},"sha256":"{sha}","into":"{id}"}}]}}"#).as_bytes()).unwrap()
        };
        let start = |id: &str| {
            d.list.lock().unwrap().push(Download { status: "downloading", ..Download::new(id, &dir, None) });
        };

        // here already, elsewhere: used where it is, the server never asked
        let (url, asked) = serve(encoder.clone());
        start("one");
        let e = entry("one", &url, encoder.len(), &sha_of(&encoder));
        assert_eq!(d.fetch(&studio, &e, &dir).unwrap(), Want::Run);
        assert_eq!(asked.load(Ordering::SeqCst), 0, "nothing fetched");
        assert_eq!(std::fs::read(dir.join("one/text_encoder/model.safetensors")).unwrap(), encoder);
        let one = d.list.lock().unwrap().iter().find(|x| x.id == "one").cloned().unwrap();
        assert_eq!((one.reused, one.reused_files), (encoder.len() as u64, 1));

        // not here: downloaded, checked, and known by its SHA-256 from then on
        let other: Vec<u8> = encoder.iter().map(|b| b.wrapping_add(1)).collect();
        let (url, asked) = serve(other.clone());
        start("two");
        assert_eq!(d.fetch(&studio, &entry("two", &url, other.len(), &sha_of(&other)), &dir).unwrap(), Want::Run);
        assert_eq!(asked.load(Ordering::SeqCst), 1);
        let got = dir.join("two/text_encoder/model.safetensors");
        assert_eq!(std::fs::read(&got).unwrap(), other);
        assert_eq!(library::known(&studio.root, &got), Some(sha_of(&other)));

        // a download that is not what Hugging Face says it is: refused, and not kept
        let (url, _) = serve(other.clone());
        start("three");
        let err = d.fetch(&studio, &entry("three", &url, other.len(), &"ab".repeat(32)), &dir).unwrap_err();
        assert!(err.contains("did not download whole"), "{err}");
        let three = dir.join("three/text_encoder/model.safetensors");
        assert!(!three.exists() && !part_path(&three).exists());
        let _ = std::fs::remove_dir_all(&root);
    }

    /// A computer on the network that has one file (by its SHA-256): what it sends, and how often it was asked.
    struct OnePeer {
        sha: String,
        body: Vec<u8>,
        sent: std::sync::atomic::AtomicUsize,
    }

    impl PeerFiles for OnePeer {
        fn have(&self, files: &[(String, u64)]) -> Vec<Option<String>> {
            files.iter().map(|(sha, _)| (*sha == self.sha).then(|| "Rig".to_string())).collect()
        }
        fn fetch(&self, sha256: &str, size: u64, part: &Path, progress: &dyn Fn(u64), _stop: &dyn Fn() -> bool) -> Result<Option<String>, String> {
            if sha256 != self.sha {
                return Ok(None);
            }
            self.sent.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            // (carried on from what the partial file holds)
            let from = size_of(part) as usize;
            let mut f = std::fs::OpenOptions::new().create(true).append(true).open(part).map_err(|e| e.to_string())?;
            std::io::Write::write_all(&mut f, &self.body[from..]).map_err(|e| e.to_string())?;
            progress(size);
            Ok(Some("Rig".into()))
        }
    }

    /// A file a computer on the network has is fetched from it, not from Hugging Face, carried on from a partial file,
    /// and checked the same way: one it sends wrong is refused. Others are downloaded as before.
    #[test]
    fn a_file_a_computer_on_the_network_has_comes_from_it() {
        use std::sync::atomic::Ordering;
        let root = std::env::temp_dir().join(format!("oaiy-dl-peer-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let dir = root.join("models");
        std::fs::create_dir_all(&dir).unwrap();
        let weights: Vec<u8> = (0..library::MIN_BYTES as usize + 3).map(|i| (i * 13 % 241) as u8).collect();
        let mut h = sha256::Sha256::new();
        h.update(&weights);
        let sha = h.hex();
        let studio = Arc::new(Studio::for_test(&root, crate::config::default_json()));
        let peer = Arc::new(OnePeer { sha: sha.clone(), body: weights.clone(), sent: Default::default() });
        set_peer_files(Some(peer.clone()));
        let (url, asked) = serve(weights.clone());
        let d = Downloads::new();
        d.list.lock().unwrap().push(Download { status: "downloading", ..Download::new("net", &dir, None) });
        let e = Json::parse(format!(r#"{{"id":"net","parts":[{{"url":"{url}","file":"model.safetensors","size":{},"sha256":"{sha}","into":"net"}}]}}"#, weights.len()).as_bytes()).unwrap();
        // half of it here already, from an earlier try
        std::fs::create_dir_all(dir.join("net")).unwrap();
        std::fs::write(part_path(&dir.join("net/model.safetensors")), &weights[..weights.len() / 2]).unwrap();
        let r = d.fetch(&studio, &e, &dir);
        set_peer_files(None);
        assert_eq!(r.unwrap(), Want::Run);
        assert_eq!((peer.sent.load(Ordering::SeqCst), asked.load(Ordering::SeqCst)), (1, 0), "from the computer on the network, not the internet");
        assert_eq!(std::fs::read(dir.join("net/model.safetensors")).unwrap(), weights);
        let net = d.list.lock().unwrap().iter().find(|x| x.id == "net").cloned().unwrap();
        assert_eq!((net.lan, net.lan_from.clone()), (weights.len() as u64, vec!["Rig".to_string()]));

        // what it sends wrong is refused, and the file fetched from Hugging Face in the same run instead
        let wrong = Arc::new(OnePeer { sha: sha.clone(), body: weights.iter().map(|b| b ^ 1).collect(), sent: Default::default() });
        set_peer_files(Some(wrong.clone()));
        d.list.lock().unwrap().push(Download { status: "downloading", ..Download::new("bad", &dir, None) });
        let bad = Json::parse(format!(r#"{{"id":"bad","parts":[{{"url":"{url}","file":"model.safetensors","size":{},"sha256":"{sha}","into":"bad"}}]}}"#, weights.len()).as_bytes()).unwrap();
        // (the first copy is in the library: moved aside, so this one is fetched)
        std::fs::remove_dir_all(dir.join("net")).unwrap();
        library::forget_scan();
        let r = d.fetch(&studio, &bad, &dir);
        set_peer_files(None);
        assert_eq!(r.unwrap(), Want::Run);
        assert_eq!((wrong.sent.load(Ordering::SeqCst), asked.load(Ordering::SeqCst)), (1, 1), "asked of the computer once, then of the internet");
        assert_eq!(std::fs::read(dir.join("bad/model.safetensors")).unwrap(), weights);
        let bad = d.list.lock().unwrap().iter().find(|x| x.id == "bad").cloned().unwrap();
        assert_eq!(bad.lan, 0, "nothing counted as from the network");
        assert!(studio.log.since(0).to_json().contains("was not the file"));
        let _ = std::fs::remove_dir_all(&root);
    }

    /// Cancelled, a download deletes what it put in place and its partial files: never a file another model uses,
    /// one this computer had before, or the file a link points to.
    #[test]
    fn a_cancelled_download_takes_away_what_it_fetched_and_nothing_else() {
        let root = std::env::temp_dir().join(format!("oaiy-dl-cancel-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let dir = root.join("models");
        let kept = root.join("drive/kept.safetensors");
        std::fs::create_dir_all(kept.parent().unwrap()).unwrap();
        std::fs::write(&kept, b"weights kept elsewhere").unwrap();
        let mine = dir.join("Qwen3.5-9B-GGUF");
        std::fs::create_dir_all(&mine).unwrap();
        let (fetched, linked, before, other_part, own_part) = (mine.join("mine.gguf"), mine.join("linked.gguf"), mine.join("before.gguf"), mine.join("theirs.gguf.part"), mine.join("mine2.gguf.part"));
        std::fs::write(&fetched, b"downloaded").unwrap();
        std::fs::hard_link(&kept, &linked).unwrap();
        std::fs::write(&before, b"was here").unwrap();
        std::fs::write(&other_part, b"half").unwrap();
        std::fs::write(&own_part, b"half").unwrap();
        let d = Downloads::new();
        // this model (its catalog folder `Qwen3.5-9B-GGUF`), and another downloading into the same folder
        let id = "qwen3.5-9b";
        d.list.lock().unwrap().push(Download { status: "paused", fetched: vec![fetched.clone(), linked.clone()], ..Download::new(id, &dir, None) });
        d.list.lock().unwrap().push(Download { status: "downloading", planned: vec![mine.join("theirs.gguf")], ..Download::new("moss-image-sft-q4", &dir, None) });
        let studio = Studio::for_test(&root, crate::config::default_json());
        d.discard(&studio, id, &dir);
        assert!(!fetched.exists() && !linked.exists(), "what it put in place goes");
        assert!(kept.exists(), "the file a link was made to stays");
        assert!(before.exists(), "what was here before stays");
        assert!(other_part.exists(), "another download's partial file stays");
        assert!(!own_part.exists(), "its own partial file goes");
        let _ = std::fs::remove_dir_all(&root);
    }

    /// After a restart (no download of it listed), Discard still takes away what the download put in place, as its
    /// record beside the folder says; never a file the settings' models name (the Qwen3.5-9B GGUF a picture model's
    /// text encoder is); and not while the download is being added to the models.
    #[test]
    fn a_discard_after_a_restart_knows_what_it_fetched_and_keeps_what_the_settings_use() {
        let root = std::env::temp_dir().join(format!("oaiy-dl-restart-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let dir = root.join("models");
        let folder = dir.join("MOSS-Image-GGUF");
        std::fs::create_dir_all(&folder).unwrap();
        let shared = dir.join("Qwen3.5-9B-GGUF/Qwen3.5-9B-Q4_K_M.gguf");
        std::fs::create_dir_all(shared.parent().unwrap()).unwrap();
        let (own, outside) = (folder.join("MOSS-Image-SFT-Q4_K_M.gguf"), root.join("elsewhere.gguf"));
        for f in [&own, &shared, &outside] {
            std::fs::write(f, b"weights").unwrap();
        }
        // the settings name the shared GGUF (the language model): it stays
        let cfg = Json::parse(format!(r#"{{"llm":{{"models":[{{"name":"qwen3.5-9b","path":"{}"}}]}}}}"#, shared.display().to_string().replace('\\', "\\\\")).as_bytes()).unwrap();
        let mut full = crate::config::default_json();
        crate::util::set(&mut full, "llm", cfg.get("llm").cloned().unwrap());
        let studio = Studio::for_test(&root, full);
        // what a download had fetched, written down as it went (a record that names a file outside the folder is
        // not believed)
        let id = "moss-image-sft-q4";
        let d = Downloads::new();
        d.list.lock().unwrap().push(Download { status: "paused", fetched: vec![own.clone(), shared.clone(), outside.clone()], ..Download::new(id, &dir, None) });
        d.keep_fetched(id, &dir);
        assert!(fetched_record(&dir, id).is_file());
        // a restart: nothing listed; Discard reads the record
        let after = Downloads::new();
        after.cancel(&studio, id, Some(dir.clone())).unwrap();
        assert!(!own.exists(), "what it put in place goes");
        assert!(shared.exists(), "a file the settings name stays");
        assert!(outside.exists(), "nothing outside its folder is taken as its");
        assert!(!fetched_record(&dir, id).exists(), "its record goes with it");
        // being added to the models: not discarded
        after.list.lock().unwrap().push(Download { status: "adding", ..Download::new(id, &dir, None) });
        assert!(after.cancel(&studio, id, Some(dir.clone())).is_err());
        // a folder as the person wrote it: `~` their home folder; one that is not a full path refused
        assert!(chosen_dir(&studio, Some(PathBuf::from("models"))).is_err());
        if let Some(home) = std::env::var_os("HOME") {
            assert_eq!(chosen_dir(&studio, Some(PathBuf::from("~/Models"))).unwrap(), PathBuf::from(home).join("Models"));
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    /// A Hugging Face token is letters, digits, `_`, `.` and `-`: anything else (a line break, which would begin an
    /// option of curl's own in its configuration) is refused where it is given, kept or used, and never reaches curl.
    #[test]
    fn a_token_with_other_characters_is_refused_and_never_reaches_curl() {
        assert!(check_token("hf_AbC123.x-y").is_ok() && check_token("").is_ok());
        for bad in ["hf_x\noutput = \"/tmp/x\"", "hf_\"x", "hf x", "hf_x\\", "hf_\rx"] {
            assert!(check_token(bad).is_err(), "{bad:?}");
            assert!(token_for(&Json::Null, Some(bad)).is_err(), "{bad:?}");
            assert!(token_to_curl(&mut Command::new("curl"), Some(bad)).is_none(), "{bad:?}");
        }
        assert_eq!(token_for(&Json::Null, Some(" hf_ok ")).unwrap().as_deref(), Some("hf_ok"));
        let mut cfg = crate::config::default_json();
        crate::util::set(crate::models::registry::obj_mut(&mut cfg, &["downloads"]).unwrap(), "hf_token", Json::str("hf_a\nb"));
        assert!(token_for(&cfg, None).is_err(), "the settings' own, refused where it is used");
        assert!(crate::config::validate(&cfg).unwrap_err().contains("downloads.hf_token"), "and where it is saved");
        crate::util::set(crate::models::registry::obj_mut(&mut cfg, &["downloads"]).unwrap(), "hf_token", Json::str("hf_fine"));
        assert!(crate::config::validate(&cfg).is_ok());
        assert_eq!(token_for(&cfg, None).unwrap().as_deref(), Some("hf_fine"));
        // and on a download asked for with one
        let root = std::env::temp_dir().join(format!("oaiy-dl-token-{}", std::process::id()));
        let studio = Arc::new(Studio::for_test(&root, crate::config::default_json()));
        assert!(studio.downloads.start(&studio, "qwen3.5-9b", None, Some("hf_x\nfoo".into())).unwrap_err().contains("Hugging Face token"));
        assert!(studio.downloads.list.lock().unwrap().is_empty(), "nothing queued");
        let _ = std::fs::remove_dir_all(&root);
    }

    /// In a host that keeps the token (OAIY Desktop, in its Settings), the host's is the one a download goes with,
    /// asked at each use, so one changed there is the next download's; the settings' own is not read; the page learns
    /// that one is set and that a host keeps it, never the token; and a refusal names the host's Settings.
    /// Where a host keeps the token and has none, the environment's (`HF_TOKEN`) still counts, as it did before a
    /// host kept it; the host's comes first; and neither is taken with characters no token has.
    #[test]
    fn where_a_host_keeps_the_token_and_has_none_the_environments_still_counts() {
        let env = |name: &str| (name == "HF_TOKEN").then(|| " hf_made_up_in_the_environment ".to_string());
        let older = |name: &str| (name == "HUGGING_FACE_HUB_TOKEN").then(|| "hf_made_up_older_name".to_string());
        let none = |_: &str| None::<String>;
        assert_eq!(env_token_in(env).unwrap().as_deref(), Some("hf_made_up_in_the_environment"));
        assert_eq!(env_token_in(older).unwrap().as_deref(), Some("hf_made_up_older_name"));
        assert_eq!(env_token_in(none).unwrap(), None);
        // The host's own first, and it is not the environment's.
        assert_eq!(hosted_token(Some(" hf_made_up_hosts ".into()), || env_token_in(env)).unwrap(), (Some("hf_made_up_hosts".into()), false));
        // None in the host (or only spaces): the environment's, and said to be.
        for hosts in [None, Some("   ".to_string())] {
            assert_eq!(hosted_token(hosts, || env_token_in(env)).unwrap(), (Some("hf_made_up_in_the_environment".into()), true));
        }
        // Neither: none, and not the environment's.
        assert_eq!(hosted_token(None, || env_token_in(none)).unwrap(), (None, false));
        // Checked as any other before it reaches curl, wherever it came from.
        assert!(hosted_token(Some("hf_x\noutput = \"/tmp/x\"".into()), || env_token_in(none)).is_err());
        assert!(hosted_token(None, || env_token_in(|_| Some("hf_x\noutput = \"/tmp/x\"".into()))).is_err());
    }

    #[test]
    fn a_host_that_keeps_the_token_is_asked_at_each_use_and_the_settings_own_is_not_read() {
        let root = std::env::temp_dir().join(format!("oaiy-dl-host-token-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let mut cfg = crate::config::default_json();
        crate::util::set(crate::models::registry::obj_mut(&mut cfg, &["downloads"]).unwrap(), "hf_token", Json::str("hf_made_up_engines_own"));
        let studio = Arc::new(Studio::for_test(&root, cfg.clone()));
        let dl = &studio.downloads;
        // On its own: the settings' token, and the page is not told of a host.
        assert_eq!(dl.token(&cfg).unwrap().as_deref(), Some("hf_made_up_engines_own"));
        let state = dl.state(&studio);
        assert_eq!((state.get("token").and_then(Json::as_bool), state.get("token_host").and_then(Json::as_bool)), (Some(true), Some(false)));
        // A host keeps it: what the host says now, each time it is asked.
        let hosts = Arc::new(Mutex::new(None::<String>));
        let asked = Arc::clone(&hosts);
        dl.keep_token_in(Arc::new(move || asked.lock().unwrap().clone()));
        assert_eq!(dl.token(&cfg).unwrap(), None, "the host has none: the settings' own is not used in its place");
        let state = dl.state(&studio);
        assert_eq!((state.get("token").and_then(Json::as_bool), state.get("token_host").and_then(Json::as_bool)), (Some(false), Some(true)));
        *hosts.lock().unwrap() = Some(" hf_made_up_for_a_test ".into());
        assert_eq!(dl.token(&cfg).unwrap().as_deref(), Some("hf_made_up_for_a_test"), "set in the host: used at once, with no restart");
        assert_eq!(dl.token_for(&cfg, None).unwrap().as_deref(), Some("hf_made_up_for_a_test"));
        // A token that came with a download (the host's own, as it was when the download began) does not outlive a
        // change in the host: the host's, as it is now, is the one.
        assert_eq!(dl.token_for(&cfg, Some("hf_made_up_when_it_began")).unwrap().as_deref(), Some("hf_made_up_for_a_test"));
        *hosts.lock().unwrap() = None;
        assert_eq!(dl.token_for(&cfg, Some("hf_made_up_when_it_began")).unwrap(), None, "removed in the host: not sent again by a Try again");
        *hosts.lock().unwrap() = Some("hf_made_up_for_a_test".into());
        let state = dl.state(&studio);
        assert_eq!(state.get("token").and_then(Json::as_bool), Some(true));
        assert!(!state.to_json().contains("hf_made_up"), "the page is told a token is set, never the token");
        *hosts.lock().unwrap() = Some("hf_x\noutput = \"/tmp/x\"".into());
        assert!(dl.token(&cfg).is_err(), "the host's own is checked as any other before it reaches curl");
        *hosts.lock().unwrap() = None;
        assert_eq!(dl.token(&cfg).unwrap(), None, "cleared in the host: gone at once");
        // A refusal for want of a token says where one is set there: the host's Settings, not Get models.
        for refused in [
            curl_error("curl: (22) The requested URL returned error: 401", "https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m/resolve/main/model.safetensors", true, false),
            curl_error("curl: (22) The requested URL returned error: 403", "https://example.com/x", true, false),
            curl_error("curl: (22) The requested URL returned error: 401", "https://huggingface.co/a/b/resolve/main/x", false, false),
        ] {
            assert!(refused.contains("Get models"), "on its own, the studio's own page is where one is saved: {refused}");
            let hosted = dl.in_host_words(refused);
            assert!(hosted.contains("in OAIY's Settings → Storage") && !hosted.contains("Get models"), "{hosted}");
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_host_that_says_where_downloads_go_keeps_the_folder_whatever_a_save_sends() {
        let root = std::env::temp_dir().join(format!("oaiy-dl-host-dir-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let (hosts, mine) = (root.join("hosts-models"), root.join("mine"));
        let named = |dir: &Path| {
            let mut cfg = crate::config::default_json();
            crate::util::set(crate::models::registry::obj_mut(&mut cfg, &["downloads"]).unwrap(), "dir", Json::str(dir.to_string_lossy()));
            cfg
        };
        let studio = Arc::new(Studio::for_test(&root, named(&hosts)));
        assert_eq!(studio.downloads.state(&studio).get("dir_host").and_then(Json::as_bool), Some(false));
        // On its own, the folder is the settings' to change.
        studio.set_config(named(&mine)).unwrap();
        assert_eq!(default_dir(&studio), mine);
        studio.set_config(named(&hosts)).unwrap();
        // A host says where: the page is told, and the folder stays the host's whatever a save of the settings sends,
        // another folder or no downloads settings at all.
        studio.keep_downloads_dir_in_host();
        let state = studio.downloads.state(&studio);
        assert_eq!(state.get("dir_host").and_then(Json::as_bool), Some(true));
        assert_eq!(state.get("dir").and_then(Json::as_str).map(PathBuf::from), Some(hosts.clone()));
        studio.set_config(named(&mine)).unwrap();
        assert_eq!(default_dir(&studio), hosts);
        let mut bare = named(&mine);
        if let Json::Obj(fields) = &mut bare {
            fields.retain(|(k, _)| k != "downloads");
        }
        studio.set_config(bare).unwrap();
        assert_eq!(default_dir(&studio), hosts);
        // One folder written two ways is one folder; another is another.
        let mut again = hosts.clone().into_os_string();
        again.push(std::path::MAIN_SEPARATOR_STR);
        assert!(same_folder(&hosts, Path::new(&again)));
        assert!(!same_folder(&hosts, &mine));
        if cfg!(windows) {
            assert!(same_folder(&hosts, Path::new(&hosts.to_string_lossy().to_uppercase())));
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    /// A file list Hugging Face answers in pages is read whole: each next page its `Link` header names, at the same
    /// site alone.
    #[test]
    fn a_file_list_in_pages_is_read_whole_at_its_own_site_alone() {
        let head = "HTTP/1.1 302 Found\r\nLocation: /x\r\n\r\nHTTP/2 200\r\nlink: <https://huggingface.co/api/models/a/b/tree/main?recursive=true&cursor=Zz>; rel=\"next\"\r\n\r\n[{\"path\":\"a\"}]";
        let (h, body) = split_head(head);
        assert_eq!(body, "[{\"path\":\"a\"}]");
        assert_eq!(next_link(h, "https://huggingface.co").as_deref(), Some("https://huggingface.co/api/models/a/b/tree/main?recursive=true&cursor=Zz"));
        assert_eq!(next_link("Link: </api/x?cursor=1>; rel=next", "https://huggingface.co").as_deref(), Some("https://huggingface.co/api/x?cursor=1"));
        assert_eq!(next_link("Link: <https://huggingface.co.evil.example/x>; rel=\"next\"", "https://huggingface.co"), None, "another site");
        assert_eq!(next_link("Link: <https://huggingface.co/x>; rel=\"prev\"", "https://huggingface.co"), None);
        assert_eq!(next_link("Content-Type: application/json", "https://huggingface.co"), None);
        assert_eq!(origin_of("http://127.0.0.1:5/api/x?y"), "http://127.0.0.1:5");
        // two pages from a server of its own, with curl
        use std::io::Write;
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let next = format!("{base}/api/models/a/b/tree/main?recursive=true&cursor=2");
        std::thread::spawn(move || {
            for mut stream in listener.incoming().flatten().take(2) {
                let mut head = Vec::new();
                let mut byte = [0u8; 1];
                while !head.ends_with(b"\r\n\r\n") && stream.read(&mut byte).is_ok_and(|n| n == 1) {
                    head.push(byte[0]);
                }
                let (link, body) = if String::from_utf8_lossy(&head).contains("cursor=2") {
                    (String::new(), r#"[{"type":"file","path":"two"}]"#)
                } else {
                    (format!("Link: <{next}>; rel=\"next\"\r\n"), r#"[{"type":"file","path":"one"}]"#)
                };
                let _ = write!(stream, "HTTP/1.1 200 OK\r\n{link}Content-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
            }
        });
        let all = hub_list(&crate::config::default_json(), &format!("{base}/api/models/a/b/tree/main?recursive=true"), None, false).unwrap();
        let paths: Vec<&str> = all.iter().map(|f| str_or(f, "path", "")).collect();
        assert_eq!(paths, ["one", "two"]);
    }

    /// A stopped studio's downloads are paused where they are and their curl killed; none is started, resumed or added
    /// to the models after (the settings a restore put back are not saved over).
    #[cfg(unix)]
    #[test]
    fn a_shutdown_pauses_every_download_kills_its_curl_and_starts_none_after() {
        let root = std::env::temp_dir().join(format!("oaiy-dl-shutdown-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let studio = Arc::new(Studio::for_test(&root, crate::config::default_json()));
        let dir = root.join("models");
        let d = &studio.downloads;
        d.list.lock().unwrap().push(Download { status: "queued", ..Download::new("qwen3.5-9b", &dir, None) });
        d.list.lock().unwrap().push(Download { status: "downloading", ..Download::new("moss-image-sft-q4", &dir, None) });
        // a curl that would run on (a long sleep), and the worker's look at it, which takes it once it ends
        *d.child.lock().unwrap() = Some(Command::new("sleep").arg("30").spawn().unwrap());
        let downloads = Arc::clone(&studio);
        let worker = std::thread::spawn(move || loop {
            let mut slot = downloads.downloads.child.lock().unwrap();
            if let Some(Ok(Some(status))) = slot.as_mut().map(|c| c.try_wait()) {
                slot.take();
                return status;
            }
            drop(slot);
            std::thread::sleep(Duration::from_millis(20));
        });
        let started = Instant::now();
        d.shutdown();
        assert!(!worker.join().unwrap().success(), "killed");
        assert!(started.elapsed() < Duration::from_secs(5), "{:?}", started.elapsed());
        assert_eq!(d.list.lock().unwrap().iter().map(|x| x.status).collect::<Vec<_>>(), ["paused", "downloading"]);
        assert_eq!(d.wanted("moss-image-sft-q4"), Want::Pause, "the one under way stops at its next look");
        assert_eq!(d.start(&studio, "qwen3.5-9b", None, None).unwrap_err(), STOPPING);
        // the worker's turn after: nothing fetched, nothing added
        d.run(&studio, "moss-image-sft-q4");
        assert_eq!(d.list.lock().unwrap().iter().find(|x| x.id == "moss-image-sft-q4").map(|x| x.status), Some("paused"));
        let _ = std::fs::remove_dir_all(&root);
    }

    /// A copy or a check stopped by a pause that was undone at once (Pause, then Resume) is not taken for the model
    /// done: it is not added to the models half-made, and has its turn again.
    #[test]
    fn a_step_stopped_by_a_pause_undone_at_once_is_not_the_model_done() {
        let d = Downloads::new();
        assert_eq!(d.stopped_as("x"), Want::Pause, "asked for again: paused, never done");
        d.want.lock().unwrap().insert("x".into(), Want::Cancel);
        assert_eq!(d.stopped_as("x"), Want::Cancel);
    }

    /// A partial file larger than its file is begun again, not carried on from its end (refused there every time).
    #[test]
    fn a_partial_file_larger_than_its_file_is_begun_again() {
        let root = std::env::temp_dir().join(format!("oaiy-dl-larger-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let dir = root.join("models");
        std::fs::create_dir_all(dir.join("big")).unwrap();
        let body: Vec<u8> = (0..4096u32).map(|i| (i % 251) as u8).collect();
        let mut h = sha256::Sha256::new();
        h.update(&body);
        let (url, asked) = serve(body.clone());
        let studio = Arc::new(Studio::for_test(&root, crate::config::default_json()));
        let d = Downloads::new();
        d.list.lock().unwrap().push(Download { status: "downloading", ..Download::new("big", &dir, None) });
        let dest = dir.join("big/model.bin");
        std::fs::write(part_path(&dest), vec![9u8; body.len() + 10]).unwrap();
        let e = Json::parse(format!(r#"{{"id":"big","parts":[{{"url":"{url}","file":"model.bin","size":{},"sha256":"{}","into":"big"}}]}}"#, body.len(), h.hex()).as_bytes()).unwrap();
        assert_eq!(d.fetch(&studio, &e, &dir).unwrap(), Want::Run);
        assert_eq!(std::fs::read(&dest).unwrap(), body);
        assert_eq!(asked.load(std::sync::atomic::Ordering::SeqCst), 1);
        let _ = std::fs::remove_dir_all(&root);
    }

    /// A downloaded model with a file deleted since is partly there, in the session that downloaded it and after a
    /// restart alike: offered Resume and Discard, and a Discard takes away the rest of what it put there, so it does not
    /// read as downloaded again from what was left.
    #[test]
    fn a_downloaded_model_missing_a_file_is_discarded_whole_listed_or_after_a_restart() {
        let root = std::env::temp_dir().join(format!("oaiy-dl-broken-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let dir = root.join("models");
        let folder = dir.join("Qwen3.5-9B-GGUF");
        let mut cfg = crate::config::default_json();
        crate::util::set(crate::models::registry::obj_mut(&mut cfg, &["downloads"]).unwrap(), "dir", Json::str(dir.to_string_lossy()));
        let studio = Studio::for_test(&root, cfg);
        let card = |d: &Downloads| -> (bool, bool, bool) {
            let state = d.state(&studio);
            let m = state.get("models").and_then(Json::as_array).unwrap().iter().find(|m| str_or(m, "id", "") == "qwen3.5-9b").cloned().unwrap();
            (crate::util::bool_or(&m, "installed", false), crate::util::bool_or(&m, "partial", false), m.get("download").is_some_and(|v| !matches!(v, Json::Null)))
        };
        let gguf = folder.join("Qwen3.5-9B-Q4_K_M.gguf");
        let readme = folder.join("README.md");
        let place = || {
            std::fs::create_dir_all(&folder).unwrap();
            std::fs::write(&readme, b"about").unwrap();
            std::fs::write(folder.join(".oaiy-qwen3.5-9b.json"), br#"{"id":"qwen3.5-9b","files":["Qwen3.5-9B-GGUF\\Qwen3.5-9B-Q4_K_M.gguf","Qwen3.5-9B-GGUF/README.md"]}"#).unwrap();
        };

        // In the session that downloaded it: the finished download is not what the card shows once a file is gone.
        place();
        std::fs::write(&gguf, b"weights").unwrap();
        let d = Downloads::new();
        d.list.lock().unwrap().push(Download { status: "done", fetched: vec![gguf.clone(), readme.clone()], ..Download::new("qwen3.5-9b", &dir, None) });
        assert_eq!(card(&d), (true, false, true), "downloaded");
        std::fs::remove_file(&gguf).unwrap();
        assert_eq!(card(&d), (false, true, false), "partly there, to resume or discard");
        d.cancel(&studio, "qwen3.5-9b", None).unwrap();
        assert!(!readme.exists() && !folder.exists(), "what it put there is gone with it");

        // After a restart, nothing listed and no record of what it fetched: its markers say what is its.
        place();
        let d = Downloads::new();
        assert_eq!(card(&d), (false, true, false));
        d.cancel(&studio, "qwen3.5-9b", Some(dir.clone())).unwrap();
        assert!(!readme.exists() && !folder.exists(), "the rest of its files and its folder");
        assert_eq!(card(&d), (false, false, false), "not read as downloaded again from what was left");
        let _ = std::fs::remove_dir_all(&root);
    }

    /// A model the settings use, partly there because a file of it went, is not discarded: its files are the settings'
    /// to keep, and a Discard that kept them but took its markers made it read as downloaded again, the file still
    /// missing and nothing offered to fetch it. It stays partly there, for Resume. The age check's files are named by key
    /// (`media.faceage.model`, `.detector`), not under a `models` list, and count the same; MiVOLO's config.json, which
    /// the settings do not name, is not taken from under the weights they do.
    #[test]
    fn a_partly_there_model_the_settings_use_is_kept_for_resume() {
        let root = std::env::temp_dir().join(format!("oaiy-dl-agecheck-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let dir = root.join("models");
        let (mivolo, yunet) = (dir.join("MiVOLO-v2"), dir.join("YuNet"));
        std::fs::create_dir_all(&mivolo).unwrap();
        std::fs::create_dir_all(&yunet).unwrap();
        let (weights, detector) = (mivolo.join("model.safetensors"), yunet.join("face_detection_yunet_2023mar.onnx"));
        for f in [&weights, &detector, &mivolo.join("config.json"), &yunet.join("LICENSE")] {
            std::fs::write(f, b"x").unwrap();
        }
        let marker = br#"{"id":"age-check","files":["MiVOLO-v2\\README.md","MiVOLO-v2\\config.json","MiVOLO-v2\\model.safetensors","YuNet\\face_detection_yunet_2023mar.onnx","YuNet\\LICENSE"]}"#;
        std::fs::write(mivolo.join(".oaiy-age-check.json"), marker).unwrap();
        std::fs::write(yunet.join(".oaiy-age-check.json"), marker).unwrap();
        let mut cfg = crate::config::default_json();
        crate::util::set(crate::models::registry::obj_mut(&mut cfg, &["downloads"]).unwrap(), "dir", Json::str(dir.to_string_lossy()));
        let faceage = crate::models::registry::obj_mut(&mut cfg, &["media", "faceage"]).unwrap();
        crate::util::set(faceage, "model", Json::str(weights.to_string_lossy()));
        crate::util::set(faceage, "detector", Json::str(detector.to_string_lossy()));
        let studio = Studio::for_test(&root, cfg);
        let e = entry("age-check").unwrap();
        assert!(!installed(e, &dir) && partial(e, &dir), "its README is gone: partly there");
        let refused = Downloads::new().cancel(&studio, "age-check", Some(dir.clone())).unwrap_err();
        assert!(refused.contains("age check uses its files") && refused.contains("Resume"), "{refused}");
        for f in [&weights, &detector, &mivolo.join("config.json"), &yunet.join("LICENSE")] {
            assert!(f.exists(), "{} kept", f.display());
        }
        assert!(!installed(e, &dir) && partial(e, &dir), "still partly there, to resume");

        // A language model the settings name by its file: the same, in words for the Models page.
        let folder = dir.join("Qwen3.5-9B-GGUF");
        std::fs::create_dir_all(&folder).unwrap();
        let gguf = folder.join("Qwen3.5-9B-Q4_K_M.gguf");
        std::fs::write(&gguf, b"weights").unwrap();
        std::fs::write(folder.join(".oaiy-qwen3.5-9b.json"), br#"{"id":"qwen3.5-9b","files":["Qwen3.5-9B-GGUF/Qwen3.5-9B-Q4_K_M.gguf","Qwen3.5-9B-GGUF/README.md"]}"#).unwrap();
        let mut cfg = studio.config();
        let llm = Json::parse(format!(r#"{{"models":[{{"name":"qwen3.5-9b","path":"{}"}}]}}"#, gguf.display().to_string().replace('\\', "\\\\")).as_bytes()).unwrap();
        crate::util::set(&mut cfg, "llm", llm);
        let studio = Studio::for_test(&root, cfg);
        let refused = Downloads::new().cancel(&studio, "qwen3.5-9b", Some(dir.clone())).unwrap_err();
        assert!(refused.contains("in your models") && refused.contains("Resume"), "{refused}");
        assert!(gguf.exists() && folder.join(".oaiy-qwen3.5-9b.json").exists());
        assert!(partial(entry("qwen3.5-9b").unwrap(), &dir) && !installed(entry("qwen3.5-9b").unwrap(), &dir));

        // The card says so, and is offered neither Cancel nor Discard (ui.html), only Resume.
        let state = Downloads::new().state(&studio);
        let card = state.get("models").and_then(Json::as_array).unwrap().iter().find(|m| str_or(m, "id", "") == "qwen3.5-9b").cloned().unwrap();
        assert!(crate::util::bool_or(&card, "partial", false) && crate::util::bool_or(&card, "in_models", false));

        // In the settings is the model itself, in its own section, not a file another model uses as a part: MOSS Image's
        // last file to add is that same Qwen3.5 GGUF, and MOSS Image is not in the settings for it.
        assert!(configured_here(&studio, entry("qwen3.5-9b").unwrap(), &dir));
        assert!(!configured_here(&studio, entry("moss-image-sft-q4").unwrap(), &dir));
        // Nor is the language model when MOSS Image alone names its GGUF (as its text encoder): its Discard goes ahead,
        // keeps the file MOSS Image uses, and says so: what is left would read as the model downloaded whole, so it stays
        // partly there, for Resume.
        let mut cfg = crate::config::default_json();
        crate::util::set(crate::models::registry::obj_mut(&mut cfg, &["downloads"]).unwrap(), "dir", Json::str(dir.to_string_lossy()));
        let moss = Json::parse(format!(r#"{{"moss":{{"architecture":"moss-image","text_encoder":"{}"}}}}"#, gguf.display().to_string().replace('\\', "\\\\")).as_bytes()).unwrap();
        crate::util::set(crate::models::registry::obj_mut(&mut cfg, &["media", "image"]).unwrap(), "models", moss);
        let studio = Studio::for_test(&root, cfg);
        assert!(!configured_here(&studio, entry("qwen3.5-9b").unwrap(), &dir));
        let said = Downloads::new().cancel(&studio, "qwen3.5-9b", Some(dir.clone())).unwrap_err();
        assert!(said.contains("another model in your settings uses its files"), "{said}");
        assert!(gguf.exists(), "the file MOSS Image names stays");
        assert!(partial(entry("qwen3.5-9b").unwrap(), &dir), "partly there, not downloaded");
        let _ = std::fs::remove_dir_all(&root);
    }

    /// A model whose files another model of the settings keeps (Pixal3D names the BiRefNet folder as its matte) is not
    /// read as downloaded whole once discarded: its markers stay, so it reads as partly there, with Resume; and a model
    /// is added again after a Resume unless its section names every file it adds (the age check's detector left empty
    /// is filled).
    #[test]
    fn a_discard_that_keeps_another_models_files_leaves_the_model_partly_there() {
        let root = std::env::temp_dir().join(format!("oaiy-dl-heldby-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let dir = root.join("models");
        let e = entry("birefnet").unwrap();
        let folder = under(&dir, &strings(e.get("add"))[0]).unwrap();
        std::fs::create_dir_all(&folder).unwrap();
        std::fs::write(folder.join("config.json"), b"{}").unwrap();
        let rel = |f: &str| folder.join(f).strip_prefix(&dir).unwrap().to_string_lossy().replace('\\', "/");
        let listed = format!(r#"{{"id":"birefnet","files":["{}","{}"],"placed":["{}","{}"]}}"#, rel("config.json"), rel("model.safetensors"), rel("config.json"), rel("model.safetensors"));
        for part in e.get("parts").and_then(Json::as_array).unwrap() {
            std::fs::write(marker(&dir, part, "birefnet").unwrap(), &listed).unwrap();
        }
        assert!(partial(e, &dir) && !installed(e, &dir), "its weights went: partly there");
        let mut cfg = crate::config::default_json();
        crate::util::set(crate::models::registry::obj_mut(&mut cfg, &["downloads"]).unwrap(), "dir", Json::str(dir.to_string_lossy()));
        let pixal = Json::parse(format!(r#"{{"pixal3d":{{"matte":"{}"}}}}"#, folder.display().to_string().replace('\\', "\\\\")).as_bytes()).unwrap();
        crate::util::set(crate::models::registry::obj_mut(&mut cfg, &["media", "model3d"]).unwrap(), "models", pixal);
        let studio = Studio::for_test(&root, cfg);
        assert!(!configured_here(&studio, e, &dir), "not the picture tool itself");
        // (a download of it listed, failed: its card, once discarded, reads from its markers, as the answer says)
        let d = Downloads::new();
        d.list.lock().unwrap().push(Download { status: "failed", ..Download::new("birefnet", &dir, None) });
        let said = d.cancel(&studio, "birefnet", None).unwrap_err();
        assert!(said.contains("another model in your settings uses its files") && said.contains("Resume"), "{said}");
        let state = d.state(&studio);
        let card = state.get("models").and_then(Json::as_array).unwrap().iter().find(|m| str_or(m, "id", "") == "birefnet").cloned().unwrap();
        assert!(crate::util::bool_or(&card, "partial", false) && card.get("download").is_some_and(|v| matches!(v, Json::Null)), "partly there, to resume");
        assert!(folder.join("config.json").exists(), "what Pixal3D uses stays");
        assert!(partial(e, &dir) && !installed(e, &dir), "and it still reads as partly there, not downloaded");

        // A model whose own first file went is not there, whatever another model keeps beside it: MOSS Image's GGUF
        // deleted, the Qwen3.5 GGUF it fetched kept for the language model the settings have. Its markers go.
        let moss = entry("moss-image-sft-q4").unwrap();
        let adds: Vec<PathBuf> = strings(moss.get("add")).iter().map(|rel| under(&dir, rel).unwrap()).collect();
        let qwen = adds.iter().find(|p| p.to_string_lossy().contains("Qwen3.5-9B")).cloned().unwrap();
        std::fs::create_dir_all(qwen.parent().unwrap()).unwrap();
        std::fs::write(&qwen, b"weights").unwrap();
        let names: Vec<String> = adds.iter().map(|p| format!("\"{}\"", p.strip_prefix(&dir).unwrap().to_string_lossy().replace('\\', "/"))).collect();
        let listed = format!(r#"{{"id":"moss-image-sft-q4","files":[{0}],"placed":[{0}]}}"#, names.join(","));
        for part in moss.get("parts").and_then(Json::as_array).unwrap() {
            let m = marker(&dir, part, "moss-image-sft-q4").unwrap();
            std::fs::create_dir_all(m.parent().unwrap()).unwrap();
            std::fs::write(&m, &listed).unwrap();
        }
        let mut cfg = crate::config::default_json();
        let llm = Json::parse(format!(r#"{{"models":[{{"name":"qwen3.5-9b","path":"{}"}}]}}"#, qwen.display().to_string().replace('\\', "\\\\")).as_bytes()).unwrap();
        crate::util::set(&mut cfg, "llm", llm);
        let studio = Studio::for_test(&root, cfg);
        assert!(partial(moss, &dir));
        Downloads::new().cancel(&studio, "moss-image-sft-q4", Some(dir.clone())).unwrap();
        assert!(qwen.exists(), "the language model's GGUF stays");
        assert!(!partial(moss, &dir) && !installed(moss, &dir), "MOSS Image is gone, not left partly there for good");
        let _ = std::fs::remove_dir_all(&root);
    }

    /// A model the settings have already, by its first file, is completed where it is, not added again as `<name>-2`.
    #[test]
    fn a_model_the_settings_have_is_not_added_a_second_time() {
        let root = std::env::temp_dir().join(format!("oaiy-dl-again-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let dir = root.join("models");
        let e = entry("qwen3.5-9b").unwrap();
        let gguf = under(&dir, &strings(e.get("add"))[0]).unwrap();
        // (named relative to the settings' folder, as the settings may name it)
        let mut cfg = crate::config::default_json();
        let llm = Json::parse(format!(r#"{{"models":[{{"name":"mine","path":"{}"}}]}}"#, gguf.strip_prefix(&root).unwrap().display().to_string().replace('\\', "\\\\")).as_bytes()).unwrap();
        crate::util::set(&mut cfg, "llm", llm);
        assert_eq!(register_in(&mut cfg, e, &dir, &root).unwrap(), Vec::<String>::new(), "nothing to add");
        assert_eq!(cfg.get("llm").and_then(|l| l.get("models")).and_then(Json::as_array).unwrap().len(), 1, "no qwen3.5-9b-2");
        assert_eq!(model_naming(&cfg, "llm", &gguf, &root).map(|(s, n, _)| (s, n)), Some(("llm".to_string(), "mine".to_string())));
        assert!(model_naming(&cfg, "image", &gguf, &root).is_none(), "another section's model is not this one");
        // Named another way (here through `..`; a link, or a drive letter's case, the same): still that model, completed
        // where it is. The card read "in your models" by the file it is, and Resume then added a second by its spelling.
        std::fs::create_dir_all(gguf.parent().unwrap()).unwrap();
        std::fs::write(&gguf, b"weights").unwrap();
        let spelled = root.join("models").join("..").join(gguf.strip_prefix(&root).unwrap());
        let mut cfg = crate::config::default_json();
        let llm = Json::parse(format!(r#"{{"models":[{{"name":"mine","path":"{}"}}]}}"#, spelled.display().to_string().replace('\\', "\\\\")).as_bytes()).unwrap();
        crate::util::set(&mut cfg, "llm", llm);
        assert_eq!(model_naming(&cfg, "llm", &gguf, &root).map(|(_, n, _)| n), Some("mine".to_string()));
        assert_eq!(register_in(&mut cfg, e, &dir, &root).unwrap(), Vec::<String>::new(), "nothing to add, spelled another way");
        assert_eq!(cfg.get("llm").and_then(|l| l.get("models")).and_then(Json::as_array).unwrap().len(), 1, "no qwen3.5-9b-2 by another spelling");
        // A model that borrows a part from the folder (a fine-tune lent LTX-2.5's text encoder) is not the model itself;
        // the one whose transformer is in it is.
        let ltx = root.join("models/LTX-2.5");
        let mut video = Json::parse(format!(r#"{{"media":{{"video":{{"models":{{"tune":{{"transformer":"D:/mine/tune.safetensors","text_encoder":"{}"}}}}}}}}}}"#, ltx.join("text_encoder").display().to_string().replace('\\', "\\\\")).as_bytes()).unwrap();
        assert!(model_naming(&video, "video", &ltx, &root).is_none(), "a borrower is not LTX-2.5");
        crate::util::set(model_entry_mut(&mut video, "video", "tune").unwrap(), "transformer", Json::str(ltx.join("transformer/model.safetensors").to_string_lossy()));
        assert_eq!(model_naming(&video, "video", &ltx, &root).map(|(_, n, _)| n), Some("tune".to_string()), "its own transformer in the folder: it");
        // A folder emptied but for markers and partial files is not the model there.
        let emptied = root.join("models/Emptied/sub");
        std::fs::create_dir_all(&emptied).unwrap();
        std::fs::write(emptied.join(".oaiy-x.json"), b"{}").unwrap();
        std::fs::write(emptied.join("weights.safetensors.part"), b"half").unwrap();
        assert!(!there(&root.join("models/Emptied")));
        std::fs::write(emptied.join("config.json"), b"{}").unwrap();
        assert!(there(&root.join("models/Emptied")));

        // Completed, a part the person set is kept: the catalog's text encoder is not written over their own.
        let mut cfg = Json::parse(br#"{"media":{"image":{"models":{"moss":{"architecture":"moss-image","text_encoder":"D:/mine/encoder-q8.gguf","vae":""}}}}}"#).unwrap();
        let was = model_entry(&cfg, "image", "moss").cloned().unwrap();
        let moss = model_entry_mut(&mut cfg, "image", "moss").unwrap();
        crate::util::set(moss, "text_encoder", Json::str("C:/models/Qwen3.5-9B-GGUF/Qwen3.5-9B-Q4_K_M.gguf"));
        crate::util::set(moss, "vae", Json::str("C:/models/MOSS-Image-SFT-parts/vae/diffusion_pytorch_model.safetensors"));
        keep_set_parts(&mut cfg, "image", "moss", &was);
        let moss = model_entry(&cfg, "image", "moss").unwrap();
        assert_eq!(str_or(moss, "text_encoder", ""), "D:/mine/encoder-q8.gguf", "theirs kept");
        assert!(str_or(moss, "vae", "").ends_with("diffusion_pytorch_model.safetensors"), "the empty one filled");

        // Switched off by the person, and nothing of it filled: it stays off. Completed, it is switched on.
        let mut cfg = Json::parse(br#"{"media":{"image":{"models":{"moss":{"architecture":"moss-image","transformer":"D:/mine/moss.gguf","text_encoder":"D:/mine/encoder-q8.gguf","vae":"D:/mine/vae.safetensors","tokenizer":"D:/mine/tokenizer.json","enabled":false}}}}}"#).unwrap();
        let was = model_entry(&cfg, "image", "moss").cloned().unwrap();
        assert!(crate::models::registry::missing_fields("image", &was).is_empty(), "whole");
        let moss = model_entry_mut(&mut cfg, "image", "moss").unwrap();
        crate::util::set(moss, "text_encoder", Json::str("C:/models/Qwen3.5-9B-GGUF/Qwen3.5-9B-Q4_K_M.gguf"));
        crate::util::set(moss, "enabled", Json::Bool(true));
        keep_set_parts(&mut cfg, "image", "moss", &was);
        assert!(!crate::util::bool_or(model_entry(&cfg, "image", "moss").unwrap(), "enabled", true), "still off");
        let mut cfg = Json::parse(br#"{"media":{"image":{"models":{"moss":{"architecture":"moss-image","transformer":"D:/mine/moss.gguf","text_encoder":"D:/mine/encoder-q8.gguf","vae":"","enabled":false}}}}}"#).unwrap();
        let was = model_entry(&cfg, "image", "moss").cloned().unwrap();
        assert!(!crate::models::registry::missing_fields("image", &was).is_empty(), "missing its VAE");
        let moss = model_entry_mut(&mut cfg, "image", "moss").unwrap();
        crate::util::set(moss, "vae", Json::str("C:/models/MOSS-Image-SFT-parts/vae/diffusion_pytorch_model.safetensors"));
        crate::util::set(moss, "enabled", Json::Bool(true));
        keep_set_parts(&mut cfg, "image", "moss", &was);
        assert!(crate::util::bool_or(model_entry(&cfg, "image", "moss").unwrap(), "enabled", false), "completed: on");
        // Whole, switched off, with an optional part empty: filling that part leaves it off.
        let mut cfg = Json::parse(br#"{"media":{"image":{"models":{"qi":{"base":"D:/qi/base","transformer":"D:/qi/t.gguf","text_encoder":"D:/qi/te.gguf","vae":"D:/qi/vae.safetensors","vision":"","enabled":false}}}}}"#).unwrap();
        let was = model_entry(&cfg, "image", "qi").cloned().unwrap();
        assert!(crate::models::registry::missing_fields("image", &was).is_empty(), "nothing it needs is missing");
        let qi = model_entry_mut(&mut cfg, "image", "qi").unwrap();
        crate::util::set(qi, "vision", Json::str("C:/models/Qwen-Image/mmproj.gguf"));
        crate::util::set(qi, "enabled", Json::Bool(true));
        keep_set_parts(&mut cfg, "image", "qi", &was);
        let qi = model_entry(&cfg, "image", "qi").unwrap();
        assert!(!crate::util::bool_or(qi, "enabled", true) && str_or(qi, "vision", "").ends_with("mmproj.gguf"), "filled, and still off");
        // A speech model is whole with any one of its voices: Qwen3-TTS's VoiceDesign there, switched off, its Base
        // filled by a Resume, stays off.
        let mut cfg = Json::parse(br#"{"media":{"speech":{"models":{"tts":{"design":"D:/tts/VoiceDesign","base":"","enabled":false}}}}}"#).unwrap();
        let was = model_entry(&cfg, "speech", "tts").cloned().unwrap();
        let tts = model_entry_mut(&mut cfg, "speech", "tts").unwrap();
        crate::util::set(tts, "base", Json::str("C:/models/Qwen3-TTS-Base"));
        crate::util::set(tts, "enabled", Json::Bool(true));
        keep_set_parts(&mut cfg, "speech", "tts", &was);
        let tts = model_entry(&cfg, "speech", "tts").unwrap();
        assert!(!crate::util::bool_or(tts, "enabled", true) && str_or(tts, "base", "").ends_with("Qwen3-TTS-Base"), "filled, and still off");
        // A 3D model without its DINO part, completed: on.
        let mut cfg = Json::parse(br#"{"media":{"model3d":{"models":{"p3":{"path":"D:/p3/model","dino":"","naf":"D:/p3/naf","enabled":false}}}}}"#).unwrap();
        let was = model_entry(&cfg, "model3d", "p3").cloned().unwrap();
        let p3 = model_entry_mut(&mut cfg, "model3d", "p3").unwrap();
        crate::util::set(p3, "dino", Json::str("C:/models/dino"));
        crate::util::set(p3, "enabled", Json::Bool(true));
        keep_set_parts(&mut cfg, "model3d", "p3", &was);
        assert!(crate::util::bool_or(model_entry(&cfg, "model3d", "p3").unwrap(), "enabled", false), "completed: on");
        let _ = std::fs::remove_dir_all(&root);
    }

    /// A Discard takes away what downloads of a model put in place, in every session (listed, written down, or in its
    /// markers' `placed`), and not a file of it that was there before it was downloaded (in `files`, not `placed`).
    #[test]
    fn a_discard_takes_what_every_session_put_in_place_and_not_what_was_there_before() {
        let root = std::env::temp_dir().join(format!("oaiy-dl-placed-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let dir = root.join("models");
        let folder = dir.join("Qwen3.5-9B-GGUF");
        std::fs::create_dir_all(&folder).unwrap();
        let (before, readme, notes) = (folder.join("Qwen3.5-9B-Q4_K_M.gguf"), folder.join("README.md"), folder.join("notes.txt"));
        for f in [&before, &readme, &notes] {
            std::fs::write(f, b"x").unwrap();
        }
        // Downloaded whole once (the GGUF was here before), then a file of it went: partly there. Not in the settings.
        std::fs::write(
            folder.join(".oaiy-qwen3.5-9b.json"),
            br#"{"id":"qwen3.5-9b","files":["Qwen3.5-9B-GGUF/Qwen3.5-9B-Q4_K_M.gguf","Qwen3.5-9B-GGUF/README.md","Qwen3.5-9B-GGUF/notes.txt","Qwen3.5-9B-GGUF/gone.bin"],"placed":["Qwen3.5-9B-GGUF/README.md","Qwen3.5-9B-GGUF/notes.txt","Qwen3.5-9B-GGUF/gone.bin"]}"#,
        )
        .unwrap();
        let studio = Studio::for_test(&root, crate::config::default_json());
        // After a restart, resumed: this session fetched notes.txt again and was paused before gone.bin.
        let d = Downloads::new();
        d.list.lock().unwrap().push(Download { status: "paused", fetched: vec![notes.clone()], ..Download::new("qwen3.5-9b", &dir, None) });
        d.keep_fetched("qwen3.5-9b", &dir);
        d.cancel(&studio, "qwen3.5-9b", None).unwrap();
        assert!(!readme.exists() && !notes.exists(), "what any download of it put there goes, not only this session's");
        assert!(before.exists(), "what was here before it was downloaded stays");
        assert!(!folder.join(".oaiy-qwen3.5-9b.json").exists() && !fetched_record(&dir, "qwen3.5-9b").exists());
        let _ = std::fs::remove_dir_all(&root);
    }

    /// The record of what a download fetched is added to, not replaced: one resumed after a restart lists only what the
    /// new session fetched.
    #[test]
    fn what_a_download_fetched_is_written_down_across_sessions() {
        let root = std::env::temp_dir().join(format!("oaiy-dl-record-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let dir = root.join("models");
        std::fs::create_dir_all(&dir).unwrap();
        let (first, second) = (dir.join("m/a.bin"), dir.join("m/b.bin"));
        let d = Downloads::new();
        d.list.lock().unwrap().push(Download { status: "paused", fetched: vec![first.clone()], ..Download::new("m", &dir, None) });
        d.keep_fetched("m", &dir);
        let after = Downloads::new();
        after.list.lock().unwrap().push(Download { status: "downloading", fetched: vec![second.clone()], ..Download::new("m", &dir, None) });
        after.keep_fetched("m", &dir);
        assert_eq!(read_fetched(&dir, "m"), vec![first, second]);
        let _ = std::fs::remove_dir_all(&root);
    }

    /// A finished download's marker lists every file of the model, and apart, the ones it put in place: not one that was
    /// here already. (Its markers as `fetch` writes them at the end, without a download: one more test fetching from a
    /// server of its own, with the free-space and model-folder looks a download makes, was enough load beside it for
    /// `tests::a_full_listener_still_answers_a_probe` to fail four runs in five.)
    #[test]
    fn a_marker_says_what_the_download_put_in_place() {
        let root = std::env::temp_dir().join(format!("oaiy-dl-marker-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let dir = root.join("models");
        std::fs::create_dir_all(dir.join("two")).unwrap();
        let (before, fetched) = (dir.join("two/before.bin"), dir.join("two/fetched.bin"));
        std::fs::write(&before, b"here already").unwrap();
        std::fs::write(&fetched, b"downloaded").unwrap();
        let d = Downloads::new();
        // what this session fetched: the file not here already
        d.list.lock().unwrap().push(Download { status: "downloading", fetched: vec![fetched.clone()], ..Download::new("two", &dir, None) });
        let part = |file: &str| format!(r#"{{"url":"http://127.0.0.1:9/{file}","file":"{file}","into":"two"}}"#);
        let e = Json::parse(format!(r#"{{"id":"two","parts":[{},{}]}}"#, part("before.bin"), part("fetched.bin")).as_bytes()).unwrap();
        d.write_markers(&e, &dir, &[before.clone(), fetched.clone()]);
        let marker = Json::parse(&std::fs::read(dir.join("two/.oaiy-two.json")).unwrap()).unwrap();
        let names = |key: &str| marker.get(key).and_then(Json::as_array).unwrap().iter().filter_map(Json::as_str).map(|s| s.replace('\\', "/")).collect::<Vec<_>>();
        assert_eq!(names("files"), ["two/before.bin", "two/fetched.bin"]);
        assert_eq!(names("placed"), ["two/fetched.bin"]);
        let _ = std::fs::remove_dir_all(&root);
    }

    /// A finished download is not cancelled (its files are a model's: removed under Models), listed or, after a
    /// restart, found whole in its folder; and the partial files a cancel deletes are never ones in a linked folder.
    #[test]
    fn a_finished_download_is_not_cancelled_and_a_linked_folder_is_not_looked_into() {
        let root = std::env::temp_dir().join(format!("oaiy-dl-finished-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let dir = root.join("models");
        let folder = dir.join("Qwen3.5-9B-GGUF");
        std::fs::create_dir_all(&folder).unwrap();
        let gguf = folder.join("Qwen3.5-9B-Q4_K_M.gguf");
        std::fs::write(&gguf, b"weights").unwrap();
        std::fs::write(folder.join(".oaiy-qwen3.5-9b.json"), br#"{"id":"qwen3.5-9b","files":["Qwen3.5-9B-GGUF/Qwen3.5-9B-Q4_K_M.gguf"]}"#).unwrap();
        let studio = Studio::for_test(&root, crate::config::default_json());
        let d = Downloads::new();
        assert!(d.cancel(&studio, "qwen3.5-9b", Some(dir.clone())).unwrap_err().contains("downloaded"), "found whole after a restart");
        d.list.lock().unwrap().push(Download { status: "done", fetched: vec![gguf.clone()], ..Download::new("qwen3.5-9b", &dir, None) });
        assert!(d.cancel(&studio, "qwen3.5-9b", None).is_err(), "listed, done");
        assert!(gguf.exists());
        #[cfg(unix)]
        {
            let outside = root.join("elsewhere");
            std::fs::create_dir_all(&outside).unwrap();
            std::fs::write(outside.join("other.gguf.part"), b"half").unwrap();
            std::os::unix::fs::symlink(&outside, folder.join("linked")).unwrap();
            std::fs::write(folder.join("own.gguf.part"), b"half").unwrap();
            remove_partials("qwen3.5-9b", &dir, &Default::default());
            assert!(!folder.join("own.gguf.part").exists(), "its own goes");
            assert!(outside.join("other.gguf.part").exists(), "a linked folder's stays");
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    /// Across drives, a model that uses another's file is a link to it ([`library::place`]): a cancel of the first
    /// keeps the file the link leads to, wherever the other model's folder is.
    #[cfg(unix)]
    #[test]
    fn a_cancel_keeps_the_file_another_drives_model_links_to() {
        let root = std::env::temp_dir().join(format!("oaiy-dl-across-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let (one, two) = (root.join("one"), root.join("two"));
        // MOSS-Image (its text encoder Qwen3.5-9B's GGUF) part-way in `one`
        let encoder = one.join("Qwen3.5-9B-GGUF/Qwen3.5-9B-Q4_K_M.gguf");
        let own = one.join("MOSS-Image-GGUF/MOSS-Image-SFT-Q4_K_M.gguf");
        for f in [&encoder, &own] {
            std::fs::create_dir_all(f.parent().unwrap()).unwrap();
            std::fs::write(f, b"weights").unwrap();
        }
        // Qwen3.5-9B downloaded in `two` (where downloads go now), a link to that GGUF
        let linked = two.join("Qwen3.5-9B-GGUF/Qwen3.5-9B-Q4_K_M.gguf");
        std::fs::create_dir_all(linked.parent().unwrap()).unwrap();
        std::os::unix::fs::symlink(&encoder, &linked).unwrap();
        std::fs::write(two.join("Qwen3.5-9B-GGUF/.oaiy-qwen3.5-9b.json"), br#"{"id":"qwen3.5-9b","files":["Qwen3.5-9B-GGUF/Qwen3.5-9B-Q4_K_M.gguf"]}"#).unwrap();
        let mut cfg = crate::config::default_json();
        crate::util::set(crate::models::registry::obj_mut(&mut cfg, &["downloads"]).unwrap(), "dir", Json::str(two.to_string_lossy()));
        let studio = Studio::for_test(&root, cfg);
        let d = Downloads::new();
        let id = "moss-image-sft-q4";
        d.list.lock().unwrap().push(Download { status: "paused", fetched: vec![encoder.clone(), own.clone()], ..Download::new(id, &one, None) });
        d.cancel(&studio, id, None).unwrap();
        assert!(!own.exists(), "its own file goes");
        assert!(encoder.exists(), "the file another model's link leads to stays");
        assert_eq!(std::fs::read(&linked).unwrap(), b"weights");
        let _ = std::fs::remove_dir_all(&root);
    }

    /// What getting a few catalog models takes on this computer, from its own settings (read, nothing written or
    /// started): OAIY_TEST_STUDIO_CONFIG=<its oaiy-studio.json> cargo test -p oaiy-studio plans_here -- --ignored --nocapture
    #[test]
    #[ignore]
    fn plans_here() {
        let Ok(path) = std::env::var("OAIY_TEST_STUDIO_CONFIG") else { return };
        let path = PathBuf::from(path);
        let cfg = Json::parse(&std::fs::read(&path).unwrap()).unwrap();
        let studio = Studio::for_test(path.parent().unwrap(), cfg);
        for id in std::env::var("OAIY_TEST_PLANS").unwrap_or_else(|_| "qwen3.5-9b,moss-image-sft-q4,flux-3-image-klein".into()).split(',') {
            let started = Instant::now();
            match studio.downloads.plan_of(&studio, id, None, None) {
                Ok(p) => {
                    let gb = |k: &str| p.get(k).and_then(Json::as_i64).unwrap_or(0) as f64 / 1e9;
                    println!("{id}: {:.2} GB to download, {:.2} GB elsewhere here, {:.2} GB in place ({:.1} s)", gb("download_bytes"), gb("elsewhere_bytes"), gb("here_bytes"), started.elapsed().as_secs_f64());
                    for f in p.get("files").and_then(Json::as_array).unwrap_or(&[]) {
                        println!("  {:<10} {:>8.2} GB  {}  {}", str_or(f, "status", ""), f.get("size").and_then(Json::as_i64).unwrap_or(0) as f64 / 1e9, str_or(f, "path", ""), str_or(f, "from", ""));
                    }
                }
                Err(e) => println!("{id}: {e}"),
            }
        }
    }

    /// A real download of a small model (BiRefNet's config) with curl, into a temp folder.
    /// cargo test --release -p oaiy-studio downloads -- --ignored --nocapture
    #[test]
    #[ignore]
    fn a_small_file_downloads_and_resumes() {
        let dir = std::env::temp_dir().join(format!("oaiy-dl-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let e = Json::parse(br#"{"id":"t","parts":[{"repo":"ZhengPeng7/BiRefNet","include":["config.json","BiRefNet_config.py"],"into":"BiRefNet"}]}"#).unwrap();
        let cfg = crate::config::default_json();
        let files = plan(&cfg, &e, &dir, None).unwrap();
        assert_eq!(files.len(), 2);
        let d = Downloads::new();
        d.list.lock().unwrap().push(Download { status: "downloading", ..Download::new("t", &dir, None) });
        for f in &files {
            std::fs::create_dir_all(f.dest.parent().unwrap()).unwrap();
            // Half a file first, as a pause leaves it; curl carries on from there.
            if let Some(s) = f.size {
                let whole = curl_text(&cfg, &f.url, None, None, false).unwrap();
                assert_eq!(whole.len() as u64, s);
                std::fs::write(part_path(&f.dest), &whole.as_bytes()[..(s / 2) as usize]).unwrap();
            }
            assert_eq!(d.curl(&cfg, "t", f, &part_path(&f.dest), 0, false).unwrap(), Want::Run);
            assert_eq!(Some(size_of(&part_path(&f.dest))), f.size);
        }
        std::fs::remove_dir_all(dir).unwrap();
    }
}
