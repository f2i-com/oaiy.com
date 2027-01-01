//! Searching. The owner's own SearXNG where they have one, Brave's search where they gave its key, and otherwise
//! DuckDuckGo's page for browsers without scripts, which needs neither; where that asks that a person answer it,
//! Wikipedia's articles are searched instead, and said to be only that.
//! What came back is given as it is: the Agent's page reads each of them (`app/src/agent/web.ts`).

use std::time::{Duration, Instant};

use super::net::{self, Asked, Gate, Page};
use super::{Settings, Web};

const BRAVE: &str = "https://api.search.brave.com/res/v1/web/search";
/// How long DuckDuckGo is not asked once it wanted a person.
const LEFT_ALONE: Duration = Duration::from_secs(30 * 60);
const DUCKDUCKGO: &str = "https://html.duckduckgo.com/html/";
/// The most of a results page that is read.
const MOST_BYTES: usize = 1 << 20;

/// How old a result may be: what is asked, as DuckDuckGo's page names it (Brave puts a "p" before; SearXNG has the word).
const PERIODS: [(&str, &str); 4] = [("day", "d"), ("week", "w"), ("month", "m"), ("year", "y")];

/// A search's answer, and who gave it: `duckduckgo` (a page), or `searxng`, `brave` or `wikipedia` (JSON).
pub struct Found {
    pub engine: &'static str,
    pub page: Page,
}

/// The address of a SearXNG the owner gave, checked as far as it can be without asking it.
pub fn searxng_base(text: &str) -> Result<url::Url, String> {
    let base = net::page_url(text)?;
    if base.query().is_some() || base.fragment().is_some() {
        return Err("give SearXNG's own address, such as http://192.168.1.20:8888".into());
    }
    Ok(base)
}

/// The engine `query` is asked of with `settings` (and the owner's key for Brave, `keyed`), and the address.
fn address(query: &str, period: Option<&str>, settings: &Settings, keyed: bool) -> Result<(&'static str, url::Url), String> {
    let period = match period.map(str::trim).filter(|p| !p.is_empty()) {
        None => None,
        Some(p) => Some(PERIODS.iter().find(|(name, _)| *name == p).ok_or("how recent is day, week, month or year")?),
    };
    if settings.searxng.is_empty() && keyed {
        let mut url = url::Url::parse(BRAVE).map_err(|e| e.to_string())?;
        url.query_pairs_mut().append_pair("q", query).append_pair("count", "10");
        if let Some((_, short)) = period {
            url.query_pairs_mut().append_pair("freshness", &format!("p{short}"));
        }
        return Ok(("brave", url));
    }
    if settings.searxng.is_empty() {
        let mut url = url::Url::parse(DUCKDUCKGO).map_err(|e| e.to_string())?;
        url.query_pairs_mut().append_pair("q", query);
        if let Some((_, short)) = period {
            url.query_pairs_mut().append_pair("df", short);
        }
        return Ok(("duckduckgo", url));
    }
    let base = searxng_base(&settings.searxng)?;
    let mut url = url::Url::parse(&format!("{}/search", base.as_str().trim_end_matches('/'))).map_err(|e| e.to_string())?;
    url.query_pairs_mut().append_pair("q", query).append_pair("format", "json");
    if let Some((name, _)) = period {
        url.query_pairs_mut().append_pair("time_range", name);
    }
    Ok(("searxng", url))
}

/// Wikipedia's own search, in the person's language.
fn wikipedia(query: &str, lang: &str) -> Result<url::Url, String> {
    let lang: String = lang.chars().take_while(char::is_ascii_alphabetic).collect::<String>().to_ascii_lowercase();
    let lang = if (2..=3).contains(&lang.len()) { lang } else { "en".into() };
    let mut url = url::Url::parse(&format!("https://{lang}.wikipedia.org/w/api.php")).map_err(|e| e.to_string())?;
    url.query_pairs_mut().append_pair("action", "query").append_pair("list", "search").append_pair("format", "json").append_pair("srlimit", "8").append_pair("srsearch", query);
    Ok(url)
}

/// Whether DuckDuckGo's answer is the check it gives what it takes for no person.
fn wants_a_person(page: &Page) -> bool {
    page.status == 202 || page.body.windows(13).any(|w| w == b"anomaly-modal")
}

pub async fn search(query: &str, period: Option<&str>, web: &Web, gate: &Gate, lang: &str) -> Result<Found, String> {
    let query = query.split_whitespace().collect::<Vec<_>>().join(" ");
    if query.is_empty() {
        return Err("give what to search for (query)".into());
    }
    let query: String = query.chars().take(400).collect();
    let key = web.brave_key();
    let (engine, url) = address(&query, period, &web.settings(), key.is_some())?;
    let asked = Asked { gate, lang, own: engine == "searxng", key: key.as_deref().filter(|_| engine == "brave").map(|k| ("x-subscription-token", k)) };
    // (a search goes out under the Agent's rules too: with the internet off, or only some hosts allowed, none is made of
    // another. The owner's own engine asks the web for it, so it is held to the same)
    gate.check(url.host_str().unwrap_or(""))?;
    let refused = || web.refused.lock().unwrap_or_else(|p| p.into_inner());
    if engine != "duckduckgo" || refused().is_none_or(|at| at.elapsed() > LEFT_ALONE) {
        let page = net::get(url, MOST_BYTES, asked).await?;
        match (engine, page.status) {
            ("searxng", 403) => return Err("your SearXNG does not give its results as JSON: add \"json\" to search.formats in its settings.yml".into()),
            ("brave", 401 | 403 | 422) => return Err("Brave's search did not take the key set in OAIY: check it in Settings, Agent".into()),
            ("brave", 429) => return Err("Brave's search has had as many requests as the key allows for now".into()),
            _ => {}
        }
        if engine != "duckduckgo" || !wants_a_person(&page) {
            return Ok(Found { engine, page });
        }
        *refused() = Some(Instant::now());
    }
    let page = net::get(wikipedia(&query, lang)?, MOST_BYTES, Asked { own: false, key: None, ..asked }).await.map_err(|e| format!("the search engine wants a person to answer it first, and Wikipedia, tried instead, was not reached: {e}"))?;
    Ok(Found { engine: "wikipedia", page })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_search_is_asked_of_duckduckgo_or_of_the_owners_searxng() {
        let none = Settings::default();
        assert_eq!(address("tide times & more", Some("week"), &none, false).unwrap().1.as_str(), "https://html.duckduckgo.com/html/?q=tide+times+%26+more&df=w");
        assert!(address("x", Some("hour"), &none, false).is_err());
        let own = Settings { searxng: "http://192.168.1.20:8888/find".into(), ..Default::default() };
        let (engine, url) = address("tide", Some("month"), &none, true).unwrap();
        assert_eq!((engine, url.as_str()), ("brave", "https://api.search.brave.com/res/v1/web/search?q=tide&count=10&freshness=pm"));
        // (their own engine before a key they gave)
        let (engine, url) = address("tide", Some("day"), &own, true).unwrap();
        assert_eq!((engine, url.as_str()), ("searxng", "http://192.168.1.20:8888/find/search?q=tide&format=json&time_range=day"));
        for bad in ["file:///x", "http://me:pw@host", "http://host/?q=1"] {
            assert!(searxng_base(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn wikipedia_is_searched_in_the_persons_language() {
        assert_eq!(wikipedia("a b", "de-AT,de;q=0.9").unwrap().as_str(), "https://de.wikipedia.org/w/api.php?action=query&list=search&format=json&srlimit=8&srsearch=a+b");
        for odd in ["", "x", "evil.example/", "1"] {
            assert!(wikipedia("a", odd).unwrap().host_str().unwrap().ends_with(".wikipedia.org"), "{odd}");
        }
    }

    #[test]
    fn a_check_for_a_person_is_told_from_results() {
        let page = |status: u16, body: &str| Page { url: String::new(), status, content_type: String::new(), body: body.into(), cut: false };
        assert!(wants_a_person(&page(202, "")) && wants_a_person(&page(200, "<div class=\"anomaly-modal__title\">")));
        assert!(!wants_a_person(&page(200, "<div class=\"result\">")));
    }

    #[tokio::test]
    async fn no_search_is_made_with_the_internet_off_or_of_nothing_and_the_key_is_kept_apart() {
        let dir = std::env::temp_dir().join(format!("oaiy-web-search-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let web = Web::open(&dir);
        let off = Gate { mode: "blocked".into(), ..Default::default() };
        assert!(search("tides", None, &web, &off, "en").await.err().unwrap().contains("off"));
        assert!(search("  ", None, &web, &Gate::default(), "en").await.err().unwrap().contains("query"));
        web.set(Settings::default(), Some(" a-key ")).unwrap();
        assert_eq!(web.brave_key().as_deref(), Some("a-key"));
        assert!(!std::fs::read_to_string(dir.join("web.json")).unwrap().contains("a-key"));
        web.set(Settings { show_browser: true, ..Default::default() }, None).unwrap();
        assert!(web.brave_key().is_some() && Web::open(&dir).settings().show_browser);
        assert!(web.set(Settings { searxng: "file:///x".into(), ..Default::default() }, None).is_err());
        assert!(web.set(Settings::default(), Some("two words")).is_err());
        web.set(Settings::default(), Some("")).unwrap();
        assert!(web.brave_key().is_none());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
