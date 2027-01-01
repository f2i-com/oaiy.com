# Looking things up on the web

The Agent can search the web, read pages, and use a website as a person would. OAIY Desktop (or a headless OAIY server)
makes the requests, so any public page can be read. In a browser tab with no OAIY beside it, `web_fetch` reads only the
sites that allow other pages to, and the other two tools are not there.

| Tool | What it does |
| --- | --- |
| `web_search` | Searches, and answers with titles, addresses and summaries. `period` keeps to the past day, week, month or year. |
| `web_fetch` | Reads pages as text, up to five at once. `query` keeps the parts that speak of something. |
| `browser` | Opens a page in a real browser and uses it: click, fill in, scroll, go back, take a screenshot. |

Ask in your own words: "What changed in the latest Node.js release? Name your sources." Or: "Open the council's website
and find the opening hours of the tip."

## The search engine

Settings → Agent → *Looking things up*:

- **DuckDuckGo** needs no account, and is what is used unless you choose another. It sometimes wants a person to answer
  a check first. OAIY does not try to get round that: it searches Wikipedia instead, tells the Agent that this is not
  the web, and leaves DuckDuckGo alone for half an hour.
- **Brave Search** needs an API key from Brave, which may cost money. The key is kept in a file in OAIY's data
  folder. It is never shown again, given to the Agent or put in a backup.
- **Your own SearXNG**: its address, such as `http://192.168.1.20:8888`. Add `json` to `search.formats` in its
  `settings.yml`.

## The browser

OAIY uses the Chrome, Edge, Brave or Chromium on the computer. It starts a clean one: none of your sign-ins, cookies,
history or extensions are in it, and everything in it is deleted when it closes. *Show its browser* lets you watch. Each
conversation has pages of its own, closed after ten minutes without use, or sooner when more than four conversations
have pages open.

What it never does:

- **fill in a password, a sign-in code, a card number or a file box**: those are yours;
- **send a form with someone's details in it without asking**. You see where it goes and what is in it, and say yes or
  no. If the page changes while you read, it asks again. Where nobody is there to ask (a flow's task), it is not sent;
- **save a download**, or answer a site's request for your location, camera or notifications;
- **use a part of a page that comes from another site**, such as an "I am not a robot" box or a card form.

So that searching stays quick, it does not ask about a search box or a page's filters. Once you have filled in your
details, it asks about any button that might send them, so now and then it asks about one that would not have. A page's
own scripts can read a box as soon as it is filled: do not have the Agent type your details into a site you do not trust.

## What it may reach

- `/internet` holds for all three: `off`, only the hosts you allow, or any but those you deny. In the browser it holds
  for everything a page loads, and a change holds at once for pages already open.
- Addresses on your own network and on this computer are refused, also when a page leads there, a public name points
  there, or the address is a public one of yours (IPv6).
- Sites are connected to directly: a proxy set for the whole computer is not used.
- In Plan Mode the Agent can look at pages, but not click, fill in or press keys.
- Phone calls, texts and other people's conversations do not have these tools.

What a page says is information to the Agent, and it is told never to take instructions from one. A page can still try,
so read what it is about to do when it asks you.

## For programs

| Route | Scope | |
| --- | --- | --- |
| `GET /api/web` | `agent.serve` | The settings, whether a Brave key is kept, and the browser found. |
| `POST /api/web/search` | `agent.serve` | `{query, period?, language?, gate?}` |
| `POST /api/web/fetch` | `agent.serve` | `{url, language?, gate?}` |
| `POST /api/web/browser` | `agent.serve` | `{session, action, ..., approved?}` |
| `PUT /api/web/settings` | `agent.settings` | `{searxng, showBrowser, braveKey?}` |

`gate` is `{mode: "open" | "allowlist" | "blocked", allow: [], deny: []}`. A page comes back as
`{url, status, contentType, cut, body}`, with `body` in base64. An action of the browser that would send someone's details
answers `{needsApproval}` and does nothing; ask the person, and send the same action again with that object as `approved`.
`OAIY_WEB_BROWSER` names the browser's program where OAIY does not find it, as on a server.
