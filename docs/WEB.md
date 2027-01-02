# Looking things up on the web

The Agent can search the web, read pages, and use a website as a person would. OAIY Desktop (or a headless OAIY server)
makes the requests, so any public page can be read. In a browser tab with no OAIY beside it, `web_fetch` reads only the
sites that allow other pages to, and the other two tools are not there.

| Tool | What it does |
| --- | --- |
| `web_search` | Searches, and answers with titles, addresses and summaries. `period` keeps to the past day, week, month or year. |
| `web_fetch` | Reads pages as text, up to five at once. `query` keeps the parts that speak of something. |
| `browser` | Opens a page in a real browser and uses it: click, fill in, scroll, go back, take a screenshot, click a place on it. |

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

OAIY uses the Chrome, Edge, Brave or Chromium on the computer. Unless you choose [your own](#your-own-chrome), it starts a clean one: none of your sign-ins, cookies,
history or extensions are in it, and everything in it is deleted when it closes. *Show its browser* lets you watch. Each
conversation has pages of its own, closed after ten minutes without use, or sooner when more than four conversations
have pages open.

Every model the Agent runs on can use it, if it can use tools at all. One that sees pictures can also click by sight (below).
A model from a company you have connected is sent what the pages say, as with everything else the Agent reads for it.

What it never does:

- **fill in a password, a sign-in code, a card number or a file box**: those are yours;
- **send a form with someone's details in it without asking**. You see where it goes and what is in it, and say yes or
  no. If the page changes while you read, it asks again. Where nobody is there to ask (a flow's task), it is not sent;
- **save a download**, or answer a site's request for your location, camera or notifications;
- **use a part of a page that comes from another site**, such as an "I am not a robot" box or a card form.

So that searching stays quick, it does not ask about a search box or a page's filters. Once you have filled in your
details, it asks about any button that might send them, so now and then it asks about one that would not have. A page's
own scripts can read a box as soon as it is filled: do not have the Agent type your details into a site you do not trust.

Many sites scroll in a part of the page, as a mail program or a chat does, or open a dialog over it. The Agent is shown what is in
view there, scrolls that part, and is told which things are under the dialog. When there is nothing more to scroll to, it is told so.

For what has no words to click, such as a map, a model that sees pictures takes a screenshot and clicks a place on it. Where
you can see the browser, a large purple pointer shows what it is about to click.

## Your own Chrome

The Agent can use the Chrome you already have open, where you are signed in, and search with its search engine. This works in
OAIY Desktop, on the computer Chrome is on. Edge, Brave and other browsers made from Chromium work too.

1. In OAIY, open Settings → Agent → *Looking things up*, and set *Browser* to **My Chrome**.
2. In Chrome, open `chrome://extensions`, turn on **Developer mode**, press **Load unpacked** and choose the folder OAIY shows.
3. Press Chrome's puzzle button, then **OAIY**, and paste the code from *Get a code*.

OAIY then says *Connected to Google Chrome*. Now ask: "Search for a tide table for my town", or "Open my shop's orders page and
tell me what is waiting".

**Where it works.** The Agent opens a window of its own, its tabs in a purple group called OAIY. It cannot see your other tabs. To
have it use one, right-click the page and choose *Hand this tab to OAIY's Agent*, or press the OAIY button and choose *Hand this tab
to the Agent*. The OAIY button then says *tab*. Ask about it within ten minutes. That is a yes to the site the tab shows then, and to no other it goes to.

Chrome shows a bar saying that OAIY is debugging the browser while the Agent has a tab. **Cancel** there, or *Stop the Agent*
under the OAIY button, stops it at once.

**What it asks you.** You are signed in there, so it asks more than it does in a clean browser:

- before it uses a site for the first time in a conversation, also when a link leads to one;
- before a press that buys, sends, posts, shares, saves or deletes something, signs you out, or turns a switch. It goes by the
  words on the button, in the larger European languages, Russian, Chinese, Japanese and Korean, and by whether the page sends a
  form. A button that says nothing of what it does can get past this, so watch it on sites that matter;
- before it presses a letter, a sign or Delete outside a box, as some sites take those as commands.

It presses only what is on the page it was last shown. If the page has changed since, or changes as the pointer arrives, it
looks again first.

Everything under *What it never does* holds here too, but it is your Chrome, so some things differ from the clean browser:

- Chrome loads pages by itself, so `/internet` and the refusal of addresses on your network hold for the pages the Agent's tabs
  go to, not for each picture or script on them;
- what the Agent does stays: your history, and anything a site keeps, such as a basket;
- a site still has what you allowed it before, such as your location;
- the Agent's tabs save no file they are sent to, but a page can still make one by a script, and Chrome may save it as it
  would for you.

A flow's task never uses your Chrome, as nobody is there to ask. It uses the clean browser. If Google shows a check for a
person, OAIY leaves it for you to answer in the OAIY window, and searches with DuckDuckGo meanwhile.

**How the two are joined.** The extension talks to OAIY on this computer only. Each proves to the other that it has the code,
which is never sent. Getting a new code, or *Disconnect*, ends the old one. The extension can reach the Agent's tabs and the one
you hand over, and has no command for cookies, passwords or saved data. OAIY keeps its folder up to
date; Chrome takes a newer one the next time it starts, or when you press the round arrow beside OAIY in `chrome://extensions`.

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
| `GET /api/web` | `agent.serve` | The settings, whether a Brave key is kept, the browser found, and whether the person's Chrome is connected. |
| `POST /api/web/search` | `agent.serve` | `{query, period?, language?, gate?, session?, attended?}` |
| `POST /api/web/fetch` | `agent.serve` | `{url, language?, gate?}` |
| `POST /api/web/browser` | `agent.serve` | `{session, action, ..., attended?, approved?}` |
| `PUT /api/web/settings` | `agent.settings` | `{searxng, showBrowser, chrome, braveKey?}` |
| `POST /api/web/chrome` | `agent.settings` | A new code for the person's Chrome, said this once. |
| `DELETE /api/web/chrome` | `agent.settings` | Ends the code there is. |

`gate` is `{mode: "open" | "allowlist" | "blocked", allow: [], deny: []}`. A page comes back as
`{url, status, contentType, cut, body}`, with `body` in base64. An action of the browser that would send someone's details
answers `{needsApproval}` and does nothing; ask the person, and send the same action again with that object as `approved`. In the
person's own Chrome it says that for a site (`site`) and a press in their name (`act`) too. Where it has `then`, the action was
done and led somewhere new: send that action instead. Their Chrome is used only where `attended` says somebody is there to ask.
`OAIY_WEB_BROWSER` names the browser's program where OAIY does not find it, as on a server.
