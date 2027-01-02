# Handover: Agent, flows, editor, plugins and avatars

22 December 2026. Both branches are integrated in `main` at `b214dfbe`. The test tables below describe the original branch runs. Desktop 0.1.36 predates this merge.

**28 December 2026:** SoftN v0.0.66, ZIPP v0.0.56, fixes for current Claude models, checks on what the phone agent asks for and dependency updates. See [the update](#update-of-28-december-2026) and [draft notes for 0.1.37](#draft-release-notes-for-0137).

**29 December 2026:** SoftN v0.0.67, a Low VRAM voice for calls, calls closer to full duplex, and checks for the web apps the Agent builds. See [the update](#update-of-29-december-2026). Released in 0.1.38.

**30 December 2026:** SoftN v0.0.70 with ZIPP v0.0.58, XDB v0.1.9 and new runtime packs, voices to choose and adjust that can laugh and whisper, TinyASR for lightweight speech, speech engines that update without a new OAIY, and apps with a PHP backend. See [the update](#update-of-30-december-2026). Released in 0.1.38.

**31 December 2026:** 0.1.38 is released with everything below since 28 December. Releases are now signed without an approval click. See [the update](#update-of-31-december-2026).

**1 January 2027:** SoftN v0.0.71, the day a caller names is worked out by OAIY, and the faults a check of the whole of OAIY found. See [the update](#update-of-1-january-2027). Released in 0.1.39.

**Later on 1 January 2027:** OAIY on a Linux server with no screen, with its AI engines and its dashboard, for x86-64 and ARM64. See [the update](#update-after-0139-oaiy-on-a-server). Released in 0.1.40.

**2 January 2027:** the Agent searches the web and uses a browser, models can have tools of their own, Ajax 9B, and SoftN v0.0.72. See [the update](#update-of-2-january-2027). Not released yet.

**Before running saved flows**, review [the changes in saved flows](#saved-flows-that-answer-differently-now). In particular, steps after a loop that used to be skipped can now send messages or write files. Check those steps before running a flow with real data.

| Branch | Starts from | What is on it |
| --- | --- | --- |
| `improve-agent-flows` | `main` at `0e36a6fc` | Fixes and improvements to the Agent, its shell and Python, flows, the flow editor, the studio, plugins and the desktop dashboard |
| `vidu-s3-avatar` | `8bb7de27`, an older point on `main` | The avatar plugin, streamed speech, new GPU kernels, and fixes on top |

The original branches are unchanged. The integrated avatar commits below omit a machine-specific SoftN runtime path.

## At a glance

**New things to try**
- **What starts your flows:** a list at the top of Flows → Run history in the desktop dashboard. Each event that starts a flow can be switched off, removed or added there. The Agent can do the same, and asks first.
- **Trust for imported flows:** a flow from outside says "Imported: restricted" and can be trusted, one at a time.
- **From a failed run to its step:** "Show step" opens the step that failed, with its error.
- **Keyboard shortcuts:** Ctrl+Enter runs a flow, Ctrl+D duplicates, and `?` lists them all.
- **Undo that can be undone:** Revert and `/undo` ask before they remove newer work, and can be put back. `/clear` can be brought back too.
- **Answer from the message box:** a question or plan from the Agent can be answered by typing.
- **Follow and stop flow runs:** the Agent can wait for a run, see why it failed, and stop it.

**The most important fixes**
- The Agent no longer gives up in the middle of long work, on large files or with slow local models. Real loops still end.
- The Agent's shell and Python no longer delete or overwrite files they should leave alone, and git commands no longer lose other work.
- Changing a flow keeps the settings already saved in it. Everything typed or picked in the flow editor is saved.
- Steps after a loop are no longer skipped by mistake, and Folder Input, Condition, Text Chunker and File Write do what their cards say.
- Plugins stay trusted after they run, come back after a crash, and stay off when they are switched off.
- **Security:** a playlist sent as a sound or video could make FFmpeg open other files on the computer. It is now refused, on both branches.

**Read this before a release:** some saved flows will answer differently. They are listed under [Saved flows that answer differently now](#saved-flows-that-answer-differently-now), each with what to do about it.

## Contents

- [The commits](#the-commits)
- [What was tested](#what-was-tested)
- [Decisions for the owner](#decisions-for-the-owner)
- [Integration and release checks](#integration-and-release-checks)
- [1. The Agent: running, tools and saving](#1-the-agent-running-tools-and-saving)
- [2. The Agent's interface](#2-the-agents-interface)
- [3. The Agent's shell and Python sandbox](#3-the-agents-shell-and-python-sandbox)
- [4. Flow engine, steps and command line](#4-flow-engine-steps-and-command-line)
- [5. Flow editor](#5-flow-editor)
- [6. Plugins, studio, desktop host and dashboard](#6-plugins-studio-desktop-host-and-dashboard)
- [7. Avatar plugin, live call booking and speech (branch vidu-s3-avatar)](#7-avatar-plugin-live-call-booking-and-speech-branch-vidu-s3-avatar)

## The commits

**`improve-agent-flows`** (209 files, about 18,950 lines added and 3,590 removed, before this file)

| Commit | What it does |
| --- | --- |
| `5c36fd1e` | The Agent's shell and Python sandbox |
| `60f7066c` | The flow engine, its steps and the `oaiy` command |
| `f2816dd5` | The flow editor |
| `2f6c7cd8` | The studio, the example plugin and the plugin documents |
| `5680a7d4` | The desktop host and the dashboard |
| `8eaa6edc` | The rest of the Agent: running, tools, saving and interface |

**`vidu-s3-avatar`** (116 files, about 55,170 lines added)

| Commit | What it does |
| --- | --- |
| `5ff1c02f` | Booking a time during a live call. The same change is already on `main` as `a4f18148` |
| `bdbdae22` | The avatar plugin and what it needs, exactly as it stood before the fixes |
| `f0095cc2` | The fixes on top |

To review one commit, use `git show <commit>`. To compare the integrated work with the previous desktop release, use `git diff v0.1.36..main`.

## What was tested

All of this ran on Windows, without a graphics card in use.

**`improve-agent-flows`**

| Suite | Result |
| --- | --- |
| Type checks: Agent, flow editor, dashboard, command line | Clean |
| Agent unit tests (`app`, `npm test`) | 1,786 passed, 1 skipped. One of them ran out of its 5 seconds on the busy computer and passed when run again |
| Agent browser tests (`npm run test:e2e`, plus the new interface test in the dark theme and `terminal-ime.mjs`) | All 20 runs passed |
| Flow editor scripts (`platform/ui`, `npm test`) | All 25 passed |
| Flow editor in a browser, on the built site | 303 checks passed; installable editor 71 passed; first run, workspace and service worker passed |
| Command line (`platform/cli`, `npm test`) | All 17 groups passed |
| Dashboard unit tests (`platform/desktop`, `npm test`) | 1,219 passed; shell scripts passed |
| Desktop host in Rust | 3,520 passed, 8 ignored |
| Studio in Rust (`oaiy-studio`) | 276 passed, 6 ignored |
| Server tests (access, start-up, sign-in) | 42 passed, 4 ignored |

After those runs only documents changed: this file and one paragraph of `docs/AGENT_CONTROL.md`.

**`vidu-s3-avatar`**

| Suite | Result |
| --- | --- |
| Studio in Rust | 275 passed, 6 ignored |
| Avatar plugin (`plugins/avatar/src`, with a stand-in worker) | 31 passed |
| Avatar page | All Node tests and 5 browser checks passed |
| Agent type check and unit tests | Clean; 1,447 passed, 1 skipped |

**Outside the original branch tests**
- Real models, graphics cards, phone calls, and the installed OAIY app.
- macOS, Linux, Safari, Firefox and screen readers.
- The avatar worker making a real portrait after the fixes, and existing models with the new GPU kernels.

**Things that can trip up a test run**
- `app/public/webpage/three-host.js` is rewritten by dev, build and test runs. Restore it with `git checkout -- app/public/webpage/three-host.js` before committing.
- In `app/tests/unit/backup.test.ts`, the case with 5,000 adversarial entries can pass its 5-second limit on a busy computer.
- In `crates/oaiy-studio`, `llm::egpu::tests::a_start_at_launch_waits_for_the_provider…` depends on timing. It failed now and then in earlier runs and passed in the last run on each branch.

## Decisions for the owner

**These four matter most**
1. **Desktop release.** Choose when to ship the integrated desktop host and avatar plugin.
2. **Files outside a flow's own folder.** A flow the Agent runs cannot use them today, because the Agent also reads web pages, and those could try to misuse it. Suggested: ask the person each time.
3. **Deleting a flow.** What starts it stays on, and each event then adds a failed run. Suggested: switch it off together with the flow.
4. **Speech and a language model on one graphics card.** By default they take turns, which makes avatar chat slower to speak. `media.llm_policy: coexist` lets them run together, but the card can run out of memory.

**Smaller ones**
- Should the files a Python program wrote be saved when it ends in an error? Today they are not, and the output says so.
- When a flow was changed both in the editor and on the desktop, the editor's version wins and nobody is asked. The same goes for trusting an import. Should it ask?
- May a flow the Agent starts run for more than 10 minutes?
- Should a project stay open when only some of its files cannot be written? Today it closes with a notice, and those last changes are lost.
- Should `apply_patch` refuse a change that fits several places? Today it takes the first and adds a note.
- Should Folder Input run from the editor through the desktop? If not, its "Pick a folder" button could go.
- Should connection points that nothing reads be taken off the cards? That could leave loose wires in saved flows.
- Are triggers for a time of day wanted? There are none.
- Should the shell get `mapfile`, `readarray`, `shopt` and `exec`?
- Should an open avatar session be allowed to hold the graphics card without a limit?

## Update of 2 January 2027

Released in OAIY 0.1.41, with Aokie 0.0.14 offered.

**The Agent looks things up** ([docs/WEB.md](docs/WEB.md))
- `web_search` searches with DuckDuckGo, Brave Search (the owner's key) or the owner's SearXNG. Where DuckDuckGo wants a person to answer a check, Wikipedia is searched instead and the Agent is told so. On this computer that check came at once, so Brave or SearXNG is worth setting up.
- `web_fetch` reads any public page through OAIY Desktop, up to five at once. In a browser tab with no OAIY it is as before.
- `browser` uses a page in the computer's own Chrome, Edge, Brave or Chromium, in a clean profile. It never fills password, card or file boxes, saves no downloads, and asks before it sends a form with someone's details: also where a link, a box or the Enter key does the sending, and again if the page changes while the person reads.
- `/internet` and Plan Mode hold for all three, and private addresses are refused. Calls and texts do not have them.
- Settings → Agent → Looking things up has the search engine and "Show its browser". The code is in `platform/desktop/src-tauri/src/web` and `app/src/agent/web.ts`.
- The Agent can use the person's own Chrome instead ("My Chrome" in the same place): OAIY's extension in it, which they load themselves and join with a code. It works in a window of its own, asks before each new site and before a press that buys, sends or deletes, and searches with Chrome's search engine. The extension is in `platform/desktop/src-tauri/src/web/extension`, written to OAIY's data folder when it is chosen; `web/chrome.rs` is what it joins. Raise its `version` with every change, or a browser that has it loaded keeps the old one.
- A model that sees pictures can click a place on a screenshot, and a large pointer shows where, wherever the browser can be seen.
- The browser is among the few tools every model has in front of it, in a short form. When models had to find it first, Qwen4 35B, asked to use the browser, read the page with `web_fetch` instead and gave a wrong answer.
- Pages that scroll in a part of themselves (mail, chat, most web apps) are read and scrolled there, a dialog is listed before the page under it, and a scroll that moves nothing says so. Before, such a page looked as if it ended at the first screen.
- A tab can be handed to the Agent from the page's own menu (right-click), only while OAIY is connected.
- Tried in the installed Chrome 159 with an empty profile, never in the owner's own: the extension loads, joins, takes a handed tab, and Ajax did nine jobs of nine in it (the handed page, Wikipedia, GitHub's releases, Hacker News, a to-do page, YouTube, a map, an order form, IANA). Google, Brave and DuckDuckGo may ask an empty profile to prove it is a person; that is left alone.
- Four tests start a real browser and are left out of the usual run: `cargo test --lib --no-default-features --features web -- --ignored --test-threads 1 a_page_is_used an_app_that what_a_page_holds the_persons_own`. The last needs Playwright's Chromium: Chrome itself takes an extension only from a person.

**A model's own tools** ([docs/TOOL-SETS.md](docs/TOOL-SETS.md))
- A model trained on other tools than OAIY's is given those, by their own names, and OAIY's tool that does the same runs them. Engines has the choice for each model; an `oaiy-tools.json` beside the weights is read by itself.
- The list for Ajax comes with OAIY. Only the names and arguments of Odysseus's tools are used: its code and texts are under the AGPL and nothing of them is here.

**Ajax 9B** is in Engines → Add a model, at the owner's request. Its LoRA adapter is a GGUF, which the engine now takes for Qwen3.5 models. Measured here on nine small jobs of several steps, each done twice: 16 of 18 right with the adapter and its own tools, 15 of 18 without the adapter, and 14 of 18 with the adapter and OAIY's tools. That is too few runs to tell the three apart for certain. Later, with the fixes below, the job that had failed was right six times out of six, and seven of the other eight; the wrong one was a count in a program it wrote.

**Tauri 2.13, for the two `glib` alerts on GitHub.** OAIY's Linux window was built on glib 0.18, which has a flaw in an iterator that OAIY and its libraries never use (GHSA-wrw7-89jp-8q8g). It is 0.22 now. Windows, the Mac and the headless server have no glib in them. The Rust tests pass on Windows (3,535). The code was type-checked for Linux, for the headless server and for the Mac (there with the few lines of C left out), and was not run on either. So look at the window on both before a release, the tray and the updater with it.

**Building needs a newer Rust now** (`rustup update`; built and tested with 1.101): 1.97 for the desktop app, for Tauri, and 1.94 for the picture, video and speech programs and the avatar plugin. Their tensor library, candle-core 0.11.1, brings the `zip` library past its security advisories. A picture made before and after with the same seed is the same file, byte for byte.

**Ajax and SoftN apps.** Asked for a to-do list, a bill splitter and an expenses list, each app then used by hand or by a script: about half fully worked (16 of 31), in half a minute to two minutes each; the rest looked right and were not. What its runs showed to be OAIY's doing is fixed, for every model:
- The preview is used as a person uses it: a box with no label is called by the words beside it, a list can be "filled", a button the page has hidden is said to be hidden, and the page hears that a field was entered or left. It never did before: Chrome gives no focus to a frame that nobody has clicked in.
- A press that changes nothing on the page is said to have changed nothing (a dark-mode button, which changes its looks, is not), and so is a word that is no key. What was typed in and then shows nowhere is mentioned, and what was typed into an app that saves is looked for when it starts again. Before the run ends, the model is asked once about a button that never did anything and an app that forgets: Ajax had been told four times that Delete changed nothing, and wrote "Delete worked".
- Ajax is sampled at 0.6 while the guide to apps or pages is before it, and at its makers' 1.0 otherwise: `sampling.coding` of a tool set (docs/TOOL-SETS.md).
- Arguments of `use_tool` written beside the name are taken, and so are actions of `softn_interact` written one inside another. `{"fill": {"key": "amount", …}}` was read as a key of the keyboard; it is the field now.
- The check says where a fault inside a function is, and warns of `db.all()` without `await`, of one id on two elements, of `dataset.id` read where no element is given one, of ids looked up that no element has (the sandbox names the line, not the id), of an app that reads `localStorage` and never writes it, and of an app still named or headed after its starter (half of them stood in the list of apps as "Trail log"). Tried on the 42 apps Ajax had made and on OAIY's 20 examples: every warning was a real fault.
- A new app with buttons or fields that the model never used is asked about once, before the run ends. So is an example that was copied and then left.
- A plan written as text: headings are no steps, what stands under "Done" or has a ✓ is done, and details under a step are part of it. "# Complete … it works with:" over a list is what was finished.
- A starter goes straight into the folder named.

**Measured on 18 requests that nothing had been tuned on** (one run each, each app then used by a script and the doubtful ones looked at by hand): 6 of 18 did all that was asked with the code before, and 6 of 18 with the first versions of what follows; only the time differed, 95 and 66 seconds on average, with three and no runs cut off. After the faults those runs showed were put right, the same 18 gave 10 (73 seconds on average, two cut off). That last figure is of requests the fixes were made from, so new ones may do worse. What still goes wrong is Ajax's: a total it did not show, timers of its own, a converter that wants both boxes filled. The starter for timers that was missing then is there now (below).

Three things help a small model make a small app that works, whichever model it is:
- **Three apps that work are there to start from** (`app/starters/kept-list`, `app/starters/calculator` and `app/starters/timer`, installed with `softn_examples`). Keeping, ticking, deleting and adding up by category are in a file the model has no reason to touch. It changes the form, what a row shows and the name, and the result of the copy shows it those three files.
- **OAIY uses a new app itself before the run ends** (`app/src/agent/tryApp.ts`), for every model: it starts it empty, puts three things in, ticks one, starts it again, deletes one and starts it again. What did not come right goes back to the model as what was seen, and the app is tried again once it is changed, three times at most. What still does not work is told to the person. A timer is started, paused and let go on. The app is left empty. It says nothing of an app it could not try: one with a server of its own, or a form that wants something particular.
- **What was asked for is put beside what the page shows**, for a local model: which line shows each thing, and is each number right? It sees the page with three things in it, again with one ticked, and, where a sum for each of something was asked for, again with a name put in a second time. It is asked once, and once more if it changed the app for it. The try-out cannot know that a total for each category was wanted.

Also from these runs:
- Quotes around a path are taken off as a call comes in. `{"install_to": "\"apps/trip\""}` made a folder called `"apps`, which nothing could open.
- A click by a name that a field and a button share is on the button. Of a box "Guess" beside a button "Guess", the box was clicked, for every model, and the game was then said to do nothing.
- A choice or a box that is "filled" is chosen or ticked. `{"fill": "action", "value": "out"}` of an In and an Out wrote over a value nobody sees, and was said to be done.
- The check names a function that is used from another file of the app and not imported, with the import to write, and a name that is imported from a file that gives no such thing. The sandbox only said "list.js:40: money is not defined". Tried on 94 apps of Ajax's and OAIY's 14 examples: no false alarm.
- An error in a function that another file calls is told with the place it is in. The sandbox names the line of the call: of "calculator.js:26 — undefined is not a function (property "slice")" the slice was in app.js, and Ajax went over calculator.js for two minutes. That it names the call is ZIPP's or SoftN's to put right.
- `softn_examples` asked with the new app's name for the example's says which name is which, with the call to make. Ajax made the same call four times, and the run ended with no app.
- The two small starters have `today()` and `daysBetween(from, to)`.
- OAIY's own try of an app says when the form is drawn again below the last one at each press.
- An edit whose text is in the file beside it is told which file that is.
- An edit with its line breaks spelled out (`});\n}"`) is read as it was meant, where that text is in the file and what was written is not. 26 of 282 edits of Ajax's were such, and it sent one of them four times.
- A box that is read-only is said to be, and is not typed in.
- Destructuring a `FormData` (`const { date } = new FormData(form)`) is named by the check: each field is undefined. OAIY's own try says when a page shows "undefined", "NaN" or "[object Object]".
- The two small starters work with a place for the rows, the sums or the answer taken out of the page.
- A `files` list in manifest.json is answered with the shape it should have.
- "Step 1 complete. The app works." as a plan is no open step, nor is "Step 1: Done.", nor anything above a last line "All done.". A line that begins in bold (`**Goal:** …`) was taken for a bullet.

**Changing an app that is there** went worse than making one: of eight requests to change a small app, Ajax had two right with the code before. What follows was tried on sets of eight requests nobody had tuned on, one run each, each app then used by a script. The last set: 2 of 8 with the code before, 6 of 8 with the new, and 4 of 8 when the new was run on it again a few fixes later. The two sets before it: 3 and 1 of 8 before, 4 and 2 after, and 1 on a repeat of the second. Three timers and stopwatches: none before, three after. So it is better, and one run says little: the same request comes right once and not the next time. The first set has not been run again with the final code. Making new apps is where it was, 10 of the 18 requests below: it fell to 8 meanwhile, when the list starter's options stood as comments in its `app.js`. Ajax copied them word for word with each edit and left the example's sums. They are said beside the copy now, and `app.js` is twelve lines.

What is there for it now, for every model (`app/src/agent/changedApp.ts`, `app/src/agent/tryApp.ts`, `app/src/softn/webHabits.ts`):
- The model is told which apps the project has, by name. No example is copied into one of them: its own files are shown in its place. One had been copied over a person's shopping list, and that was then changed.
- OAIY uses a changed app itself, as a new one. What the person has saved in it is set aside first and put back after, and the app is started with entries as they were saved before the change, where "undefined" shows.
- It presses Edit and changes a name, uses a filter and a search box, presses Delete on the first row and on the last, and looks for a box drawn again without its tick, for numbers joined as text ("023 people"), for a sum that stays as it was until the app starts again, and for what was to be kept and is not.
- Where a change gives an app's saved list another name ('habits' became 'chores'), the model is told which name to go back to: the person's list was still there, and the app no longer read it.
- An app broken with the same error three times is put back as it last started, and the change is begun again, once. The person is told. After a second time the run stops, with the app working.
- Words an app showed before and shows nowhere now are named: asked for overtime, Ajax had taken out the tax.
- An edit is taken where its lines differ only in their spacing. A third of Ajax's edits had been refused.
- A script that cannot be read has the line named whose bracket is open. The sandbox names the place where it gave up.
- Of two buttons with one name, the one beside the field that was just filled is pressed. With two Convert buttons the other form's was, which was OAIY's fault, and Ajax looked for it in its app for three minutes.
- Where a page shows "undefined" for entries saved before, the new field is named with what to write (`(row.qty ?? 1)`). Told only that something was missing, Ajax renamed the field.
- It also finds a field the form has and the code never reads, a "Clear all" that raises an error, a click on a box that deletes its entry, and a Delete that a change shows only after something else is pressed.
- A change that makes the app open with another page is told to put the old one back. Ajax had left a person's guest list opening with a `debug.html` of its own, under the name "Debug".
- The file check names a sum of a field that no entry has, and a name a script declares twice. Chrome refuses such a script whole; ZIPP takes the second, so the app worked in OAIY and nowhere else. ZIPP also shows nothing for `document.createTextNode(undefined)`, where Chrome shows "undefined". Both are ZIPP's to put right.
- A line that deletes what is saved each time the app opens is named, and where a run ends with a person's list gone or empty in an app it changed, OAIY puts the list back and says so. Ajax had left `localStorage.removeItem('habits')` at the top of one.
- An app is watched for twenty seconds at most before it is changed again: a timer of ten minutes that worked was watched until the run's time was up.

**A third app to start from, `app/starters/timer`**: a countdown, stages in turn (work and breaks), or a stopwatch with laps. And `kept-list` takes an Edit on each row, a search, a choice of one value, a question before a delete, and buttons for the whole list, each as a line in `app.js`; its sums take a function, and count ([the guide](app/src/softn/web-starters.md)).

Every new warning of the file check was tried on the apps and scripts kept from earlier runs (up to 1,297 files): each one was a real fault.

**A model that stops at a step it announced** ("Let me put it back:") after some work is asked, once each time, to take it. Before, only a run with a plan, or one that had done nothing yet, was.

**What a program of the Agent's deletes is kept until the request is done**, in `/.oaiy/deleted` of the project, and the model is told so. Asked to run a script with its data file away and put it back, Ajax ran `rm -f` on the file and made up new rows.

**The Engines page** has OAIY's current logo, in the sidebar and as its tab's icon, and no tagline. The Agent's page has the logo in its top bar too.

**SoftN v0.0.72.** PHP apps keep accented names in the text handed to them. ZIPP, XDB and the runtime packs are the same. The packs are still refused in OAIY: `apps/formlogic-host/src/web.ts:201` still passes `hostKind: 'formlogic'`.

## Update after 0.1.39: OAIY on a server

Released in 0.1.40. [docs/SERVER.md](docs/SERVER.md) is the guide for the person who runs one.

**New**
- **The AI engines are in the server's download** and start with it: language models, pictures, video, music and speech, on a graphics card through WebGPU or on the processor.
- **The dashboard opens in a browser**, behind the owner's sign-in. A change that needs the password asks for it again.
- **`install.sh`** installs or updates the server as a systemd service and makes the owner login.
- **`oaiyctl models`** lists, downloads and chooses AI models from a terminal, with no browser. **`oaiyctl speech on`** sets up speaking and hearing the same way.
- **ARM64.** A release builds `oaiy-server-<v>-linux-arm64.tar.gz` on an ARM64 runner.
- **MCP tokens.** `--preset mcp` can change things, at once and without asking. `--preset readonly --scope control.read` can only look; it still reads contacts and logs. `auth token create`, `list` and `revoke` now work while the server runs (before, it had to be stopped first).
- **A server and an OAIY Desktop can be open on one computer.** The guide and the installer give SSH ports 10000 above the usual ones, and the dashboard finds the Engines page and the models' address by the same difference. Before, Open Engines opened the desktop's own engines. The engines' page takes a loopback name at another port on a server only, and then always asks for the key.
- **The engines ask other users of the server for a key.** Their settings name programs to run, so another account on the same computer could have run one as OAIY. On Linux the server sees which user made a connection: OAIY's own programs go on as before, and anyone else, a browser over SSH included, needs a key. The dashboard opens Engines with its key, and shows the one for the models' API.

**Changed**
- **Models on the processor are much faster.** Weights are unpacked with AVX2 or AVX-512 where the processor has them, several rows are multiplied at once, the threads stay awake through a step, and the number of threads is found by trying. In one step of a 1B model with 32 threads, 256 ms became 36 ms.
- **A simulated graphics card is not used.** Where the only card is a software one (llvmpipe, Basic Render), the processor does the work. `OAIY_WEBGPU_ADAPTER` still names one on purpose.
- **OAIY takes only its own engines for its own.** An OAIY that starts looks for engines already running. It took any at that port, also another person's or another OAIY's; now they must be run by the same user with the same settings.

**Checked**
- Clean Ubuntu 24.04 with no graphics card: installed, updated over itself, signed in with a browser, a model added, and a question answered.
- The packed download, x86-64 and ARM64: flows, an AI step, the engines' page, the gateway, the dashboard and MCP (`scripts/smoke-server.mjs`).
- ARM64: the packed download ran under emulation. On a real ARM64 processor (Apple M5 Pro, macOS) the tests of the processor's maths pass, and a 4B model answers with no graphics card.
- A real Ubuntu 24.04 server with an NVIDIA A2 (16 GB, 40 W): installed with `install.sh`, a model downloaded with `oaiyctl models get`, and a flow run over MCP. Qwen3.5 9B writes 23 tokens a second and reads a 2,900-token prompt in 8 seconds. SDXL made a 1024 × 1024 picture in 86 seconds. Lightweight speech on its processor speaks and hears about 13 times faster than real time.

**Not done**
- On Windows the engines do not tell users apart: anyone signed in to a Windows server can open their pages.
- No run on a real ARM64 computer with Linux, such as a Raspberry Pi 5.
- A plugin's own screen does not open in the browser dashboard: the page's rules stop scripts written into it. The dashboard says so.
- The Agent and the flow editor are not in the server's dashboard.
- Two GPU kernels need more workgroup memory than the software graphics card has, so their tests fail on a computer with no real card.

## Update of 1 January 2027

Released in 0.1.39.

**SoftN v0.0.71.** App links open in Safari's engine, and apps that say they work offline do. ZIPP, XDB and the runtime packs are the same as in v0.0.70. **The runtime packs are still refused in OAIY** (see 30 December): the hosted runtime of v0.0.71 still passes on `hostKind: 'formlogic'`.

**The receptionist books the day the caller meant** ([how it works](docs/CALLS.md))
- Small models get dates wrong by a day, so a call's model now passes on the caller's words ("Wednesday", "the sixth") and OAIY works out the date (`daySaid` in `app/src/call-slot-candidates.ts`). Aokie checks it again with its own reading, since Aokie 0.0.12.
- Also read: "Tuesday of next week", "two weeks from Tuesday", "a week tomorrow", "the first Monday in February", "the fifth of next month", "this afternoon", "Wed", and "13/1" where only one reading fits.
- "Next week", "the weekend" and "in March" are looked at as the days they are. Words that fit no one day ("a Friday in February", "3/4") are asked about. They used to be read as the coming Friday, or as today onwards.
- "My Monday appointment", said on a Monday, is today's or next week's, whichever they have.
- A model that says "let me check" and then looks nothing up is reminded to, so that the caller is not left in silence (`watchCheck` in `app/src/sessions.ts`). Aloud, MiniCPM-o looked it up by itself in every trial, so the reminder has not been seen at work on a spoken call.

**An app's check says when its backend has not answered yet.** `softn_check` waited 8 seconds for it and then called the app good, on a page that was still empty. `softn_interact` says it of an action too.

**Phone calls held by a model that speaks itself** ([how it works](docs/CALLS.md#a-model-that-talks-to-the-caller-itself))
- A ringing phone no longer has the Agent's model loaded in the place of the one about to hold the call.
- A caller who speaks over the goodbye keeps the call. The next cough no longer cuts the model off.
- When the model leaves a call, its goodbye is still said and the phone hangs up. Otherwise the Agent goes on from whatever nothing has come of yet: words, a tool's result, or a promised check.
- Words said before the model was on the line are passed on to it. Tags such as `[laugh]` are not read out.
- A page reloaded in the middle of a call leaves the answering to the model. A tool the model calls while no page is open is still not run.
- A call that was given up before it began no longer has chats refused as "on a call".

**The graphics card, shared**
- A change of settings that needs the language model to restart waits for the reply or the call in progress, and then loads the model that was in use. Engines says so, and **Restart** does it at once.
- A picture or video waits for a live call to end, however long it lasts, and its stage says so.
- **Start** during such a job takes effect after it. **Stop** stays stopped. The model comes back after a plugin that had paused it.
- Not covered: tinygrad's server on a Mac's eGPU still stops under a reply when its settings change, a plugin that asks for `pause_llm` still stops the model during a live call, and a call made of separate requests (speech plus a chat model) can meet the restart between two turns.

**Apps that use OAIY's models** ([the contract](docs/ORCHESTRATION.md))
- A model may take as long as the question allows. Every answer was cut off after two minutes.
- While one question waits out a phone call, questions with another model to go to are asked there. An engine busy with a picture says so at once (`X-OAIY-Wait`, [STUDIO.md](docs/STUDIO.md)).
- The answer of the model an eGPU's owner chose to stand in for it is taken, and named. It was refused as the wrong model.
- Plain calls go on past 5,000 in a session. Every refusal is JSON with a code, and every code is in the contract.
- The page keeps following a tried run when one look at it fails, and says why the speech engines could not be read.

None of these three groups has been tried on a real phone call or on a Mac's eGPU.

**Libraries:** tokio 1.53.3, zbus 5.19.2, zvariant 5.15.2 and, in the relay's test fixture, curve25519-dalek 4.1.4, for published advisories. `npm audit` finds nothing. `cargo audit` is left with `zip` 8.6.0 through `candle-core`, which only reads model files with it.

**In Aokie's `main`, not released yet:** it reads the same days as OAIY, and starts its radio again when the Bluetooth dongle was not there as it began (it went on waiting until the plugin was restarted by hand).

## Update of 31 December 2026

Released in 0.1.38.

**Releases are signed automatically** ([how it works](docs/RELEASING.md#the-release-environment))
- The owner asked for it. GitHub waited for three approval clicks for each release: the installers, the Mac image and the Mac update. Each now starts by itself once its builds and tests have passed.
- The keys are still given only to release tags (the updater key) and to `main` (the Apple certificate). Pushing a version tag is therefore the decision to sign and publish.
- This is safe while the owner is the only one who can push. Before anyone else gets write access, add the owner as a required reviewer again, in both environments.

**A picture brings back the model it stopped.** Making a picture on the language model's card stops that model first. The default model was loaded afterwards, so the one that answers the phone was gone. The one that was stopped now comes back, unless another was chosen meanwhile. Tried on an RTX 5090: a picture in 20 seconds, and MiniCPM-o loaded again 22 seconds later.

**A picture model with a missing file says which file**, and what to do about it.

## Update of 30 December 2026

Released in 0.1.38.

**SoftN v0.0.70, ZIPP v0.0.58 and XDB v0.1.9**
- The preview, the Agent's engine, both flow engines, their notices, and the Agent's guide and reference come from these releases. The runtime packs are .NET 0.0.6, Flash 0.0.8, Android 0.0.7, Office 0.0.2 and BI 0.0.2; iOS stays at 0.0.3.
- Now works in web apps: the window's own handlers and `<body onload>`, `navigator.clipboard.writeText()` after a click, popovers, `crypto.subtle`, and sizes from the first line of a script. Dates and money are the same as Chrome's in all 630 comparisons made, in 30 languages and regions.
- `softn_check` no longer warns of any of these, and the Agent's guide says how they work. `webapps.mjs` holds them to it. It still names `confirm()` and `prompt()`, and a Vue template without its compiler.
- What testing v0.0.69 found is fixed in v0.0.70: a `ResizeObserver` is no longer told of a move, a failure in an async `load` handler (or from `queueMicrotask`, `forEach` or a promise kept in a variable) is in the check, and a `<dialog>` just opened has its size in the next frame.

**For the next SoftN version**, one small thing: an element that was on the page from the start, and that the app makes larger or smaller, gives its old size the first time it is asked (`offsetWidth` in `requestAnimationFrame`). It is right a frame later and from then on. Chrome gives the new size at once. The Agent's guide says to take the size from a `ResizeObserver`.

**The runtime packs are refused in OAIY.** Every app that runs a .NET, Flash, Android, iOS, Office or BI program shows `Commercial licence required for "personal-noncommercial" on host "formlogic"`. SoftN's licence check allows personal use on the hosts `softn` and `oaiy`, and OAIY says it is `oaiy` (`app/src/preview/preview.ts`). But the hosted runtime passes on `hostKind: 'formlogic'` whatever it is told (`apps/formlogic-host/src/web.ts`, since `c514343a`). The fix belongs in SoftN, so nothing in OAIY works around it. Of SoftN's 22 example apps in OAIY's preview, the 4 that use no pack are fine, 15 are refused, and 3 open with the program inside them refused.

**Plain web pages have the person's clock and languages.** The preview of a page that is not a SoftN app ran in UTC and wrote dates and money as US English, and `navigator.language` was missing. It now uses SoftN's own code for this (`app/public/webpage/page-locale.js`, made by `npm run softn:page-locale`, to be run again after a SoftN update). `webpage.mjs` compares it with Chrome in four time zones. One difference is left: `String(date)` ends with the zone's name (`Australia/Sydney`), where Chrome writes `Australian Eastern Daylight Time`.

**A desktop on another port has a working dashboard.** With `serverPort` set in `desktop-config.json`, OAIY listened there, but its dashboard went on asking 17972 and said "OAIY isn't answering". The window is now told the port before its page runs (`dashboard_launch_script` in `lib.rs`, read by `nativeLaunch.ts`). Checked by starting a build on 17974 and reading its window. The Agent, Flows and Engines pages always had the right port.

**Voices for the Low VRAM engines** ([how it works](platform/desktop/docs/lightweight-voice.md#choose-and-adjust-the-voice))
- Services → OAIY Voice and Hours & Services → How the phone sounds have tts.computer's 13 voices to hear and choose from, in place of Serena alone. Serena is still the default and sounds as before.
- The chosen voice has sliders for pitch, speed, expression, size, fullness, brightness and pauses, and can be kept under a name of its own. The engine's other settings were measured to leave its neural voices as they are, so they are not offered.
- Calls use it from the next one, plugins that speak from their next line, and a paired computer's lightweight engine speaks in it too, once OAIY there is updated.
- With both ends of every slider, a speech recogniser understood the voices about as well as without (at most 8 of 91 words wrong, 1 to 5 as they come). The WebGPU path was tested on Windows' software graphics device, not on a graphics card, and no real phone call was made.

**Laughs, sighs and ways to speak** ([how it works](platform/desktop/docs/lightweight-voice.md#laughs-sighs-and-ways-to-speak))
- The Low VRAM voices make tts.computer's voice effects: 53 sounds, 25 ways to speak, pauses and songs, written in the text as `[laugh]` or `[whisper] …`. The Agent is told of them on calls, and they work in greetings. The voice's card plays each one.
- An engine that cannot make them (Standard, or an older paired computer) is given the text without them, so none is read aloud.
- Whispers are harder to understand (11 to 22 of 66 words misheard by a recogniser, against 1 to 5), so the Agent is told not to whisper details. Songs play, but how good they sound was not judged.
- A laugh does not confuse the rest of the call: a "yeah" said over `Would Tuesday suit you? [chuckle]` still counts as the answer, and a known caller greeted with `[excited] Hi!` hears one hello, not two.

**A long reply is no longer cut off on a call.** Aokie holds 30 seconds of sound it has not played yet and stops a reply at more. OAIY sent each reply as fast as the engine made it, which for the Low VRAM voices is many times faster than speech, so a reply of over half a minute could be cut. OAIY now stays at most 25 seconds ahead (`MOST_AHEAD` in `voice/call.rs`).

**Apps with a backend: React, PHP and SQLite in one container** ([guide](app/src/softn/web-starters.md))
- New starter **React + PHP** (`app/starters/react-php`), in New SoftN app and for the Agent: React screens in TSX, a PHP API and an SQLite database, with no build step.
- The Agent's guide has PHP, TypeScript and Rust beside JavaScript and Python, and how to give an app you have a backend. `fullstack-sqlite.mjs` runs each sample as the guide shows it.
- `softn_check` waits for the backend's first answers and reports what failed there, with its line. A page's "Unexpected token in JSON" used to hide the cause. It also takes JSX, which it refused.
- `softn_interact`: a form the browser would not send says which field and why. Keys reach the app when the person is typing elsewhere, and Enter sends a form once; it did nothing, or sent it twice.
- The check names what a JavaScript, TypeScript or Python backend cannot do here (it is one file, with no imports of its own files, and some Python modules are missing), and the guide says how PHP and Rust split theirs into files.
- The Agent's SQL tools now prepare an app's database as the app does when it opens: its schema, then its first rows, then its migrations. Before, `sqlite_execute` could leave an app that no longer opened, because its first rows were added a second time.
- The Agent's key presses do what a keyboard's do: Enter and Space press the button in focus, and a game hears its keys after its Start button has gone.
- The editor colours PHP, SQL and Rust.

**For SoftN and XDB,** found while building these. OAIY's guide or check covers each, and `webapps.mjs` or `fullstack-sqlite.mjs` fails when one is fixed, so that its workaround can go:
- A `<select>` in JSX shows its last option at first, whatever its `value` says. The built-in React (`guest-react-vendor.ts`) sets the value before the options are there, and puts them in last to first. The built-in Preact (`guest-vendors.ts`) ignores `value` too.
- XDB's SQLite has no clock: `CURRENT_TIMESTAMP` and `datetime('now')` always give 2026-01-01 00:00:00.
- A Rust backend's database error says `Database(<sqlx_db_error>)`, not what was wrong.
- A form sent as `FormData` does not reach PHP's `$_POST` or `$_FILES`. JSON does, and so does a file sent as the request's body.
- A PHP backend is not asked for a path that ends like a file (`/api/export.csv`): the app gets a 404. JavaScript and Rust backends are asked.
- A JavaScript, TypeScript or Python backend is a single file: it cannot import another file of the app.
- ZIPP's Python: `datetime.now()`, `date.today()` and `astimezone()` are always UTC (`lib/datetime.py`), while `time.localtime()` goes by the engine's `Date`. With a clock given to it the two would disagree.

**Adding a model by a pasted path.** Engines → Models → Add a model refused a path in quotes, which is what Windows' "Copy as path" gives, as a name Windows does not allow. It now takes the path with or without them. A Neutrino-2 folder is also recognised by the folder above its `weights` folder.

**Flows run on local time** (the owner's decision, 30 December). Code in a flow had the engine's clock, UTC: before 10 or 11 in the morning in Sydney "today" was yesterday.
- It now has the time of the computer it runs on. So do the conditions of the desktop's triggers and tools, and the JavaScript and the shell the Agent runs.
- A flow can be set to another zone: **Time zone…** in its menu in Flows, `timeZone` in its document, `timeZone` in the Agent's `flow_write`, or `oaiy run --time-zone` for one run. The setting goes with the flow to the desktop, into exports and into packages. A flow run by another one, with no zone of its own, goes by the first one's.
- A zone the computer does not know stops the run and is named. It is never run at another time in silence.
- **This changes what saved flows answer** where their code reads the hour or the day. One that worked round UTC by adding hours is now that many hours out: take the hours out, or set the flow to UTC.
- `oaiy script` still gives an outside program UTC, as its contract says; `--local-time` changes that.
- **Python is still in UTC**, in the Agent's scripts: ZIPP's own `datetime.now()` reads no other clock, so this needs a change in ZIPP. The Agent is told.
- How: SoftN's clock for apps (`guest-clock.ts`), put at the front of the program by `platform/ui/vendor/oaiy-core/src/flow-clock.ts`. It adds about 4 ms to a run. `npm run test:flow-clock` holds it against Node's in ten zones, around the days clocks change too.

**MiniCPM-o 5.5: a model that hears callers and speaks itself** ([how it works](docs/MINICPMO.md))
- An optional model for calls. The caller's sound goes to it and its own voice comes back, both streamed a second at a time, with no speech recognition or text-to-speech in between. Chosen in Hours & Services → How the phone sounds → **Who talks to callers**.
- The Agent page gives it the same instructions and tools as the Agent has on a call, and runs the tools it calls. OAIY Voice takes the call over if the model is not loaded, is slow or stops. OAIY loads the model at every start.
- A desk that books on the call stays with the Agent, because its lines are checked before they are said.
- Engines → Get models has it (23.6 GB). It needs a 32 GB card for calls. Programs can use it at `/v1/omni/sessions`.
- **Tested with the real model on an RTX 5090**, through the desktop's own call code: whole made-up calls to a front desk, in real time. It greeted the caller, checked the calendar, asked, requested the appointment for the right day, said goodbye once and hung up. It waited for a caller who stopped in the middle of a sentence, stopped for one who interrupted, and kept to "never quote a price for hedges". Another speech recogniser heard its words in its voice.
- A second of a call takes it 0.08 s to hear and about 0.2 s to speak. The greeting begins a second after it takes the call. It holds about 24 GB of the card.
- What those calls changed for every model: in December, January's free days are said with their year, and a tool given a date that has passed answers with the coming one (it had asked about 5 January of the year that was ending).
- **Eight voices, each at five pitches**, chosen and heard under Who talks to callers. The model's own is one; the other seven were designed from written descriptions, so no real person's voice is in them. The desktop has them (`voice/speaker_voices.rs`, 5 MB of files) and sends the chosen one with each conversation. Changing voice takes the model about 3 seconds, done when it is chosen; a call that comes in the middle waits for it.
- **The first real phone call (30 December) held to its end, but its booking was refused five times.** The caller asked for "next week, Wednesday the sixth of January", on a Wednesday. Three causes, each fixed:
  - Aokie read any plain "Wednesday" as the coming one, so today, whatever else was said. Fixed in Aokie (`realtime_appointment.rs` and `calendar.rs` in the aokie.com repo), with this call as its test. It also reads times written in words ("one PM") now, which it had checked against nothing. **It is in Aokie 0.0.11**, released on 30 December.
  - The record it checks was written by the small speech recogniser ("weds th generate the sixth"). The model that hears the caller now writes it down itself, in about 0.3 s beside the call. On 38 test clips the two made about as many mistakes in all, but the model had every day and time right. A call was the same, sound for sound, with the writing and without.
  - The receptionist asked again after every refusal. It now asks once, then tells the caller it could not put the request through, and shows you what they wanted.
- **Not tested:** a real phone call with these fixes, and any other card.

**TinyASR hears callers in lightweight speech, or STT.computer: your choice** ([how it works](platform/desktop/docs/lightweight-voice.md#choose-who-hears-callers))
- Services → OAIY Voice → **Speech recognition**. TinyASR is the default. STT.computer is asked where TinyASR hears nothing, for the short words it misses.
- Measured on the same clips: 7.6% of words wrong with a little noise and 13.0% with a lot, against 7.3% and 13.0% for STT.computer 1.4.0. One-word answers: 120 of 130 right, against 114. So it is no more accurate on sentences. What it gains is the text: capitals, punctuation, `1 PM`, `the 6th of January`, and phone numbers in digits.
- STT.computer's new Large model (1.4.0) was tried too and did worse on these clips (8.5% and 16.3%). They are American readers and synthetic callers. Its own release measures it best on Australian calls, which these clips say nothing about.
- An installation from before has none of TinyASR. The card offers the download (36 MB), and STT.computer hears until then.
- MiniCPM-o does not use either: it hears callers and writes down what they say itself.

**Speech engines update without a new OAIY** ([how it works](platform/desktop/docs/lightweight-voice.md#update-the-speech-engines-without-a-new-oaiy))
- **Versions**, on the same card, asks the repositories of STT.computer, TTS.computer and TinyASR when you press **Check for updates**, and takes a newer version with one press. **Go back to …** undoes it.
- Only WebAssembly modules and their data are taken, never scripts. Each is checked against the digest its repository publishes and tried in a spoken exchange before it is used. Nothing changes during a call.
- STT.computer 1.4.0 was taken this way for real, from 1.3.0, before it became the version OAIY ships.
- For a release of STT or TTS to be offered, it needs the same file names as now (`stt-small-webgpu.wasm`, `tts.wasm`, `neural-speech.ttsn`) and a `vX.Y.Z` tag. If its `webgpu.mjs` differs from OAIY's, the GPU keeps to the version OAIY ships.
- In the code: `voice-engines.mjs` and `voice-updates.mjs` in the desktop's `resources/scripts`, `voice/speech_engines.rs`, and `SpeechEngines.tsx`.
- **Not tested:** a real phone call with TinyASR.

**Apps that have AI agents of their own** ([how it works](docs/ORCHESTRATION.md))
- An app asks OAIY for decisions from several agents, shows them pictures, and has pictures made or changed. It can be a SoftN app, a web page such as FormLogic's, or a program. It says what each agent's work is and what must stay on this computer. It never names a model or sees a key.
- **OAIY chooses the model for every question.** The owner keeps an order of models for each kind of work, and a question goes to the first that can take it. One that is off, taken by a call, or too dear for what the app has left is passed over. The order can change while apps run.
- The owner lets each app in once, in OAIY's window, with a spending limit, a time, and whether a company's models may be asked at all. One agent can be fixed to one model.
- **There are six kinds of work, each with an order of its own:** everyday, quick, careful, and looking at pictures for questions; making and changing for pictures. OAIY's own picture models do it here or on a paired computer, and OpenAI, OpenRouter, Google AI Studio or an OpenAI-compatible server by their API. A company's picture model has a price for each picture.
- **Jobs queue.** An engine does one job at a time, in turn. An app sees how many are before each of its jobs and can take one back. Those that wait are gone on with after OAIY was closed. One that may have been paid for is not sent twice.
- **Connections → Orchestration** is the page for it: the jobs under way and waiting, the orders and prices, and the apps with who did each job. **Try it** does any of the six kinds of work, with up to four models at once and up to eight jobs.
- **An order can hold** OAIY's engine, the engine of a paired computer with OAIY, and external APIs such as OpenAI and Anthropic. An API's key is entered where the model is added. An example for connecting an app is in the docs, not on the page.
- **The owner's own computers share the work.** While the first model in an order is answering, the next question goes to the next free one that is OAIY's engine here, a paired computer's, or a server of the owner's that costs nothing. A company's model never takes a question for that reason. **Share it out**, under each order, turns it off.
- **SoftN apps hosted on softn.com can use it too**, on a computer where OAIY runs. Tried on the live site in Chrome with a classic app and a Container v2 app. They need a `permission.json` ([which](docs/ORCHESTRATION.md#a-softn-app-on-softncom)); the starter has it.
- OAIY keeps each agent's history apart, gives back only an action the app allowed, answers a repeated question from its record, and holds the most a call could cost before sending it. A question that may have been charged for is never sent to a second model. A finished run can be played again with every model off.
- To try it: New SoftN app → **Rock Paper Scissors**. The Agent can build such apps, and its guide says how.
- The client is one file, `platform/protocol/clients/javascript/oaiy-agents.js`. The core is `platform/desktop/src-tauri/src/orchestrate/`.
- **Tested on two real computers** on 31 December: a stand-in model on a PC and MiniCPM-V 4.7 35B on a Mac mini's eGPU. Two questions asked together were answered side by side. One question on its own went to the first in the order.
- **Pictures were tested there too,** asked for from the PC. MiniCPM-V said what a picture shows in 1.8 seconds. FLUX.3 Klein made three pictures one after another, 1024 by 1024, in 19 seconds, and changed one in 9. An app asked for four, OAIY was closed after the first and opened again, and the app got the other three in order.
- Pictures are made with the model chosen in that computer's Engines, and never another. Where its files are missing, the page says so.
- An eGPU that keeps its language model loaded makes no pictures, and OAIY says so. Untick **Keep it loaded** in Engines to allow it.
- **Not tested:** a real company's model, for questions or for pictures. The ways the companies are asked for pictures are from their documentation.
- **Not built:** what the brief has for FormLogic's servers (managed workers, credits, separate customers, a person's own computer answering for a server). It needs work on FormLogic's side, and can use the same operations.

**MiniCPM-o no longer takes "next Tuesday" for a day in October.** On a real call it did, on 30 December: the date was in its note, but the caller's saved notes after it were full of bookings from October.
- A call's note now ends with the coming days by name, each with its date. Text messages have the same list. MiniCPM-o also gets the date as the first thing it reads.
- A saved note that names a day says when it was saved.
- The same call was played to the real model: with the old prompt it asked for 6 October 2026, as it did for the caller. Putting the date first did not change that. With the list, it asked for 5 January 2027.

**A PC and a Mac used together** ([how it works](docs/NETWORK.md))
- Tried from Windows with a Mac mini on this version: pairing, chat, streaming, tool calls, a picture flow run on the Mac's eGPU, and the Mac's OAIY Voice speaking and hearing for the PC.
- A computer found on the network is paired at whichever of its addresses answers. Before, only the first was tried.
- A flow run asked of a paired computer with a misspelt field is refused. Before, `inputs` for `input` ran the flow on its own example.

**The eGPU on a Mac starts Docker by itself when it has to** ([how it works](docs/TINYGPU.md))
- A new engine has kernels the eGPU plugin does not carry yet, and NVIDIA's compiler for them runs in Docker. With Docker closed, the model did not load. Now Docker Desktop is started, with no window. This is in version 0.2.2 of the plugin.
- When the language model is set to stay loaded, a picture asked of the eGPU is refused. The message now names the setting to change (**Keep it loaded**, in Engines).
- Checked on an RTX 4090: MiniCPM-V 4.7 35B, pictures by FLUX.3 Klein and MOSS-Image, and an edit. The larger models of that Mac are on a drive that was not connected.

**An engine started for a request no longer holds that request's connection** (Windows). A copy of the connection went to every program started while it was open, so the client's never ended until the engine did.

**Two of the desktop's tests** (`services/registry.rs`) failed now and then on a busy computer, because they allowed 2 seconds. They now allow 20.

**Not tested:** what the update of 29 December names.

## Update of 29 December 2026

Released in 0.1.38.

**SoftN v0.0.67, ZIPP v0.0.57 and XDB v0.1.8**
- The Agent's runtime, guide and examples come from this release. Web apps can print, and their mail and phone links reach OAIY's link bar.

**Low VRAM voice** ([how it works](platform/desktop/docs/lightweight-voice.md))
- Services → OAIY Voice names the two lightweight engines as the Low VRAM option: about 17 MB of models, on WebGPU or on the CPU alone. Aokie's calls use them as they use Standard.
- They run STT 1.3.0 and TTS 1.9.1. An existing installation keeps working offline with the files it has; **Reinstall** fetches the new ones.
- In CPU mode, short words are recognised faster (612 test clips: 928 to 263 ms at the 90th percentile). A long reply starts with its first sentence, and work nobody waits for any more is dropped.

**Calls closer to full duplex, with every engine** ([taking turns](docs/CALLS.md#taking-turns))
- The caller's words are heard while they still say them. "Stop" or "wait" stops the reply at once; "yeah, sure" is talked over.
- A quick "no", "yes" or "stop" is heard. Anything with under 200 ms of voice used to be thrown away as a noise.
- What the caller says over the AI goes on a pad. The AI reads it with their next words, or answers it when they say nothing more.
- When speech recognition fails twice, the AI asks the caller to say it again instead of leaving them waiting.

**Apps the Agent builds** (`app/src/softn/webHabits.ts`, `app/tests/e2e/webapps.mjs`)
- A Copy button in an app works in the preview. It could not before: the preview did not pass the browser's permission on.
- `softn_check` names code that SoftN's web runtime quietly ignores or refuses, with what to write instead. The guide lists the same. Where the code leaves a doubt it says nothing, as a wrong warning would have the Agent change code that works.
- It also says when a page shows nothing. That used to read as "rendered without reported errors".
- The Agent can fill SoftN's `<Field>` inputs, choose in its `<Select>`, and tell icon buttons apart by their names. A choice that was not made (no value given, a disabled option) is said to be that.
- In the preview of a plain web page, copying is refused as a browser refuses it. It used to throw an internal error.

**The Agent's start-up**
- When the page starts slowly, it no longer moves the cursor to the message box if the person has clicked or typed somewhere else meanwhile.

**What SoftN v0.0.67 could not do** was listed here. SoftN v0.0.68 fixed nearly all of it: see [30 December](#update-of-30-december-2026).

**Not tested:** a real phone call, the WebGPU mode of the lightweight engines on a graphics card, and the installed app.

## Update of 28 December 2026

From `main` at `bb7554c7`, made on the branch `softn-0066`.

**SoftN v0.0.66 and ZIPP v0.0.56**
- The hosted runtime, the Agent's engine, both flow engines and their notices are updated. The Agent's SoftN guide and reference are generated from the same SoftN release.
- SoftN apps can hold the mouse and read gamepads. OAIY's preview now allows both for a SoftN app (`allow-pointer-lock` and `gamepad` in `app/src/preview/preview.ts`, the matching sandbox in `platform/desktop/src-tauri/src/embed.rs`). SoftN gives the mouse only after a click in the app, and Escape takes it back. Web page and 3D previews are unchanged.
- SoftN renamed its "Vanilla JS" starter to "JavaScript".

**Claude models**
- AI steps in flows failed on Claude 4.7 and later: every step sent a temperature, which those models refuse. It is now left out for them, in the editor and in the desktop's gateway. If another service refuses the temperature, the step asks once more without it.
- With no limit set, a Claude answer may use 16,000 tokens (4,096 before in a flow, 1,024 through the gateway). Current models think first, and that counts.
- The Agent plans for a million tokens on Claude 4.6 and later (5 and later for Haiku) and 200,000 on older ones. A long conversation is therefore shortened later, and each request in it can cost more. A lower context size can be set for each provider.

**Phone calls** (`app/src/call-tool-validation.ts`, `app/src/call-slot-candidates.ts`, `checkCallTool` in `app/src/sessions.ts`)
- The Agent's five phone tools (booking request, business lookup, reaching the owner, taking a message, ending the call) are checked before the desktop hears of them.
- What is certainly wrong is refused: a day that does not exist or has passed, a missing name, the same key twice, a model's control text in a goodbye or a message.
- What the call contradicts goes back to the caller once: another day or time than they said, a phone number they did not give, a call back they declined, a goodbye while they ask to wait. When they have answered, the same request goes on.
- What cannot be judged is let through: other languages, other wording, a page reloaded in the middle of a call. The phone still checks that the caller agreed to a slot, and the desktop that they asked for a person.
- "Tomorrow" is counted from the day the call began, also past midnight.
- A goodbye the phone refused no longer silences the rest of the call.
- The calendar tools say when a date is not a real one. The free times tool used to answer for today instead.
- This began as unfinished work in another checkout. Its first version refused 26 of 27 ordinary conversations tried on it ("Can I speak to Lance please?", "Cheers mate"), because it looked for set English phrases. Those conversations are now tests.

**Dependencies**
- `npm audit` reports nothing in `app`, `web`, `platform/ui`, `platform/cli` and `platform/desktop`. `cheerio` is gone from the flow editor: nothing used it.
- `url` and `cookie` are updated in both desktop lock files.
- Left alone: `zip` 8.6 comes with `candle-core`, which does not use its unpacking code. `zbus` and `curve25519-dalek` wait for the packages that bring them in.

**Also fixed**
- A closed Result card in a browser tab showed the address of a picture on the person's own network, and not why it was not loaded. It now says so.
- On Linux and a Mac, a File Input given a folder's path passed the path on as if it were the text. It now fails and says that it is a folder, as on Windows.
- 28 browser tests in `web/` had fallen behind the wording of the pages, and some stopped before checking that a visitor's tab sends nothing to their computer. They run again, and it does not.

**Not tested:** real Claude requests, real phone calls, the GPU engines, the installed app and an installed Mac or Linux build.

## Draft release notes for 0.1.37

- **Run Neutrino-2 on your computer.** Find it under Engines → Get models. It needs an NVIDIA card with at least 8 GB, or a Mac with Apple silicon.
- **Use current Claude models in flows.** AI steps no longer fail on Claude 4.7 and later, and the Agent uses their full context window.
- **Make games with sound, mouse look and gamepads.** The Agent now builds with SoftN v0.0.66 and ZIPP v0.0.56, and the preview allows both.
- **See and change what starts your flows.** Flows → Run history lists each trigger, with a switch.
- **Find what went wrong.** "Show step" opens the step that failed, and an imported flow stays restricted until you trust it.
- **Long Agent work holds together.** It finishes more of what it starts, and Revert and `/undo` ask before removing newer work.
- **Fewer mix-ups on phone calls.** Before a booking or message goes through, the Agent checks the day, time and phone number against what the caller said, and asks if they differ.
- **Plugins stay trusted**, restart after a crash and stay off when you turn them off.

**Check your saved flows before running them.** Steps after a loop that used to be skipped now run, including steps that send a message or write a file. Folder Input, Condition, Text Chunker and File Write now follow their saved settings. [What changed, step by step](https://github.com/f2i-com/oaiy.com/blob/v0.1.37/HANDOVER.md#saved-flows-that-answer-differently-now).

The avatar plugin is a separate ZIP that no release has built yet, so it is left out here.

## Integration and release checks

- Integrated `improve-agent-flows` first. The merge kept its Agent and main entry point, the avatar streaming tests, phone readback and the lightweight voice routing.
- The follow-up fixes preserve edits arriving during a project switch, consume each shell confirmation once and protect files with the same name during a multi-file move or copy.
- The editor preserves an explicit key when applying service defaults. Loop Start and Properties now share the same mode detection. Desktop trigger controls handle IDs such as `constructor`.
- The WebGPU layer normalisation kernels use separate workgroup storage for sums and variances.
- Check the assembled site with `node tests/workspace.mjs https://oaiy.com` from `platform/ui`. Worker URLs share one isolation policy across browsers so WebKit can start Python even when Chromium has primed the CDN. Private windows that block project storage now explain how to reopen a project safely.
- Run `scripts/build-avatar-plugin.ps1` on Windows after changing the worker, kernels or UI. Set `SOFTN_RUNTIME_DIR` when the runtime is outside the sibling checkout.
- Include [saved flow compatibility notes](#saved-flows-that-answer-differently-now) with the next desktop release.

## 1. The Agent: running, tools and saving

This is the Agent's own code in `app/src`: the loop that talks to a model and runs its tools, the tools themselves, the link to OAIY Desktop, and how a project is kept in the browser's storage. Long work, large files and slow local servers no longer end a run early, while real loops still end. The Agent can follow and stop flow runs, changes to flows keep what the person had set, and undoing or clearing can be taken back or asks first. How the chat, cards and panes look is in the interface section.

### New

**Flow runs** (`app/src/desktop/flowBuilder.ts`, `app/src/desktop/bridge.ts`)
- `flow_run_status` says how a run stands, with what it returned or why it failed. With `waitSeconds` it waits for the run to end, at most 600 seconds.
- `flow_run_stop` stops a run by its id: one still queued never starts, one that is going is asked to stop. Stopping a run that something else started needs **Let the Agent change OAIY** to be on.
- `flow_runs` lists the latest runs of all flows, whoever started them, with the reason one failed. It takes `flow`, `failed` and `limit` (20 by default, at most 100).
- Only a project's conversation and "Set up OAIY" are given `flow_write` and `flow_runs`. The Front desk's own agent and a flow's tasks no longer have `flow_write`, and their `flow_run_status` and `flow_run_stop` reach only runs this app started.
- `Desktop` has new methods for this: `followRun`, `flowRun`, `flowRuns` and `agentMayChange`. `cancelRun` now returns whether the run could be stopped.

**What an undo compares** (`app/src/agent/deliverables.ts`)
- Each checkpoint of a turn now also keeps the files as the turn left them (`afterBytes`). `changedSince` finds what was changed after the turn, and `reversed` turns a checkpoint around so that an undo can itself be undone. What the person sees of this, clearing and bringing back, and the mark on the Agent tab are in the interface section.

**Tools and checks**
- `glob` takes a `path`, the folder to look in, and says how many results past 1,000 it did not show (`app/src/agent/tools.ts`).
- `app/package.json` runs the new browser test `tests/e2e/agent-ui.mjs` as part of `npm run test:e2e`.

### Changed

**Waiting for the model** (`app/src/agent/agent.ts`, `app/src/agent/protocol.ts`, `app/src/agent/providers/aiProvider.ts`, `app/src/agent/providers/stream.ts`)
- A local server may take up to 10 minutes to begin a reply, because it loads the model and reads the prompt first. After 30 seconds the chat says that the model is still loading or reading. Once the reply has begun, the limit is 120 seconds of silence, as it always is for cloud APIs. The same wait applies to summaries and to reading a prompt ahead of time. If a local server never begins, the message says how long was waited and suggests checking the server or a smaller model.
- A connection lost in the middle of a run is tried again after about 1, 5 and 15 seconds. Each wait is said in the chat and ends at once on Stop. A run's first request, and phone and text conversations, still get one quick retry, so a server that is not running is reported straight away. Sub-agents wait from their first request on.

**What ends a run** (`app/src/agent/agent.ts`, `app/src/agent/repeatGuard.ts`)
- The same app errors three times in a row still stop a run, and the model is now told one step before. A step that adds a file, or a part of one with `append_file`, no longer counts toward the three; 30 steps in all with the same errors stop the run.
- A repeated call counts as a loop only when its result repeats too, so clicking Next through a wizard is not one. Nothing but the same four or fewer calls is warned about after 40 in a row and stopped after 60, whatever the calls return.
- Ten steps in a row that fail the same way apart from their numbers (`chapter-1.md`, `chapter-2.md`, and so on) stop the run.
- Waiting with `flow_run_status` for a run that is still going is not counted as the same step again.

**Guides and tools a model is given** (`app/src/agent/agent.ts`)
- Words that pages and apps share with videos (animation, timeline, caption, sketch, movie, commercial) load the video guide only when no page or app is asked for or already in the project.
- A request for plain, single or standalone HTML, or for a page with no framework, gets the web page guide without the app guide, unless it names SoftN, React, Vue, SQLite or full-stack, or the project already has an app. The app guide now says that a plain page needs no manifest.
- With local models, `find_tools` finds the app, page and screenshot tools before any guide is read, and names the guide to read first. Up to six other matching tools are listed beside them, so they do not push the rest out.
- Several pictures asked for in one reply bring the guide's text once, not once for each.
- A sub-agent gets the page, app and editing tools once its own work needs them. Sub-agents with a window under 16,000 tokens still get no editing tools, and reviewers still only look.
- The `code_run` description says how Python now opens large project files.

**Writing flows** (`app/src/desktop/flowBuilder.ts`, `app/scripts/flow-nodes.mjs`, `app/src/agent/flowNodes.json`)
- `flow_write` fills in the settings left out of a new node with the defaults `flow_nodes` shows, and its reply lists them. A list wired into a loop makes the loop go over the list, and input counts are raised to match the inputs that are wired. A template's inputs past the ones already named get names too.
- A new node that runs on a service gets OAIY's own (`engine:image`, `engine:llm`, `voice:transcribe` and so on) unless it is given its own service, address, provider or model.
- `flow_write` writes nothing while **Let the Agent change OAIY** is off, or when that switch cannot be read. A desktop too old to have the switch is still written to.
- `flow_nodes` shows the handles the editor draws, and says when a setting only applies with another one.
- The node list is generated again from the editor's definitions (53 node types). It now holds each node's service and `showIf` conditions, and no longer lists `extend_videos`.
- The inputs of flows used as tools are described as a run from the Agent can use them: a file's text or a data URL, and folders, audio and video among the flow's own files (`app/src/desktop/flowTools.ts`).

**Asking the person** (`app/src/desktop/mcp.ts`, `app/src/commands.ts`)
- `trigger_set` asks before it makes or changes what starts a flow by itself. A call that only switches a trigger off (just `id` and `enabled: false`) does not ask.
- The help text in `app/src/commands.ts` says that `/clear` removes the messages. How questions, plans, calls and clearing look and behave is in the interface section.

**Documentation**
- `app/README.md` describes the waits, the limits that end a run, undo and clear, questions and plans, touch screens, and more of the shell's syntax.

### Fixed

**Replies** (`app/src/agent/agent.ts`, `app/src/agent/protocol.ts`, `app/src/agent/providers/stream.ts`)
- An empty reply ended the run in silence. The model is now asked for its answer (not twice in a row, and at most twice a run), and the chat says so if there is still none. Empty text blocks are no longer sent back to Anthropic, which refuses them.
- When a model declines, its words are shown as the reply. If it gives none, or the provider's content filter stopped the reply, a notice says so. Tool calls inside a declined reply are not run.
- A written reply cut off at the output limit with work still open is asked to carry on in smaller parts.
- Ordinary answers such as "Let's say you have..." were taken for a promise to start work, which cost another request. `announcesWork` now reads only the sentences that open and close a reply, and the second one for a promise to make something.
- A model stopped for repeating itself gets two retries instead of one, and is told to use a loop if the repetition was wanted.
- Three different missing files whose names differ only by a number were counted as one repeated failure.

**Context** (`app/src/agent/instructions.ts`, `app/src/agent/agent.ts`)
- The project's rules (`AGENTS.md`, `OAIY.md` or `CLAUDE.md`, a folder's own too) were lost when a conversation was summarized. They are now given again with each summary, as they are at that moment, in at most a tenth of the prompt room. What does not fit is cut, or named to be read. Phone conversations are not given them.
- With local models, a guide counted as read after a summary had taken its text away, and for a sub-agent that had never been sent it. It now counts only while its text is in view.

**`apply_patch`** (`app/src/agent/patch.ts`)
- Lines a patch does not change keep the file's own spaces, quotes and line endings. They used to be rewritten the way the model had sent them.
- Added lines take the file's indentation when the patch was sent with another, and the result says so. If the right depth cannot be told, nothing is changed and the error shows the file's lines.
- The line numbers in `@@ -12,3 +12,4 @@` are no longer searched for as text. A hunk that only adds lines and gives nothing but numbers is refused.
- A hunk that fits several places is applied at the first, with a note naming the places. It is refused if it fits them only when indentation, quotes or dashes are ignored.

**Search** (`app/src/agent/tools.ts`)
- `grep` names files that were not searched, and why, instead of answering only "no matches".
- `search_file` matches `^` and `$` at each line, as `grep` does.

**Flows** (`app/src/desktop/flowBuilder.ts`, `app/src/desktop/flowTools.ts`, `app/src/desktop/bridge.ts`)
- The Agent could not change many flows saved by the editor, because the editor's handle names were refused. Both spellings are accepted, and only problems that a change adds are refused.
- Changing a flow keeps the settings of its existing nodes that the change does not mention. The reply names what was kept, and what is missing or wired past an input count.
- If the stored flow cannot be read, `flow_write` changes nothing. It used to overwrite the flow and lose its description, tags, sharing and layout.
- A run still queued when the wait ends is taken back, and the Agent is told it did not run. For a run still going, the Agent is told its id and not to start the flow again.

**Flow tasks** (`app/src/sessions.ts`, `app/src/main.ts`)
- When a flow that gave the Agent a task is stopped or stops waiting, the Agent's work on that task stops (`Sessions.endTask`). A task that has not begun never does; other tasks go on.
- With several pages open, a task is done only by the page the desktop names for it.

**Saving** (`app/src/vfs/projects.ts`, `app/src/main.ts`)
- One storage error used to end all saving for the open project. What could not be written is now kept, said in a notice and tried again. A file that could not be written is also tried once more after files were removed, because a full disk may have room by then.
- When the folder that holds a project's files cannot be opened, closing the project is refused and says so ("stays open"). Asked to close again with no new change, it closes without the last changes, unless the browser's storage cannot be opened at all.
- When only some files cannot be written, the project still closes. The notice names the file, or how many there are, and says that this may not be tried again.
- When switching projects, the next one is opened before the current one is closed. If it cannot be opened, the person stays in a project that still saves.
- Renaming a file only by upper and lower case could delete it on storage that ignores case. For such a rename the old name is now removed first and the file written after it. Any other renamed file is written under its new name before the old one is removed.
- If the conversation cannot be saved while leaving a project, the project opens again and keeps saving. If the project was deleted in another tab, that is only reported.

**Messages from the desktop** (`app/src/modules.ts`)
- The desktop's module warnings are read in their present form, objects with a `message`, as well as the older plain text. The objects would have been dropped.

### Tests

- New unit tests in `app/tests/unit`: `projectSaving`, `patch`, `searchTools`, `deliverables` and `flowNodes`. `flowNodes.test.ts` fails when `flowNodes.json` does not match the node definitions, and checks that the example flows are accepted.
- Extended: `agent`, `flowBuilder`, `flowTools`, `loopBreak`, `providerErrors`, `instructions`, `sessions`, `mcp`, `review`, `context` and `serverFailure`.
- `tests/fixtures/control-tools.json` holds the desktop's three trigger tools (`triggers_list`, `trigger_set`, `trigger_delete`), 61 tools in all.
- `tests/unit/fakeProvider.ts` answers HTTP 400 when its script runs out. An exception thrown there now looks like a lost connection, which a run waits for.
- `tests/e2e/agent-ui.mjs` is new and `tests/e2e/oaiy-models.mjs` was adjusted too; both are described in the interface section.

### Known limits

- A flow the Agent starts is given 10 minutes, so the desktop still ends a longer one. `flow_run_status` can follow longer runs that something else started.
- Runs the Agent starts with `flow_run` or a flow's tool cannot read files outside the flow's own.
- If Stop is pressed while the request that starts a flow is still on its way, the page does not know the run's id yet and cannot cancel it.
- A local server that accepts a request and never answers takes about 20 minutes to fail: 10 minutes, one retry, and 10 more.
- Calls that return something new each time are stopped only after 60 in a row. More than four different calls taken in turn, with changing results, are ended only by the run's limit of 200 steps.
- If single files cannot be written while a project closes, their last changes are lost; only the notice says so.
- Undo reaches the last ten turns that changed files since the project was opened. Its other limits are in the interface section.
- `apply_patch` still changes the first place when a hunk matches several, leaving trailing spaces aside; the note is the only warning. Where the matched lines have no indentation, added lines keep the indentation they were sent with, even spaces in a file that uses tabs.
- The rules that choose guides and recognise a promise to start work match English words only.
- After a node definition changes, run `npm run flow-nodes` in `app` and commit `flowNodes.json`.
- Storage failures are tested on an in-memory stand-in for the browser's storage, not on a full disk or a storage that ignores case.

## 2. The Agent's interface

This is the Agent page as a person uses it: the conversation, the message box, the cards the agent waits on, undo, and the layout on a desktop, a narrow window and a phone (`app/src/ui`, `app/src/styles.css`, and the wiring in `app/src/main.ts`). It no longer takes the keyboard from someone who is typing, it asks before it throws away their work, and most of what it removes can be brought back. Questions and plans can be answered from the message box, and the page says when the agent wants attention.

### New

**Undoing a turn** (`app/src/main.ts`: `revertTurn`, `swapTurn`; `changedSince` and `reversed` in `app/src/agent/deliverables.ts`; `app/src/ui/chat/deliverablesCard.ts`)
- **Revert** on a changes card and `/undo` now do the same thing. If nothing written since would be lost, the revert happens at once.
- If a file of that turn was changed afterwards, or the person typed in it or attached it while the agent worked, a dialog ("Revert over newer changes?") names up to six of the files and asks first. Before, those changes were removed without a word.
- A revert that did not have to ask offers **Put the changes back**, and putting back offers **Undo that**. Neither writes over a file edited in the meantime: it says "Nothing was changed" and names the file.
- A turn that was put back counts again for `/undo`, `/undo <id>` and `/undo list`, in time order. Each undone turn keeps its own offer.

**Starting a conversation again** (`app/src/main.ts`: `clearOwn`, `bringBack`, `clearThread`)
- `/clear`, `/new` and `/reset` in a project's conversation clear it at once and offer **Bring it back**. What was said since stays, after the messages that return, and Plan Mode stays on if it was turned on meanwhile.
- The offer is still there after more was said, or after another conversation or project was shown.
- The **Clear** button asks first and then removes the messages for good, and only those of the conversation it was asked about, even if another is on screen by then. `/clear` in a phone conversation now asks first too, because those messages cannot come back.

**Answering from the message box** (`app/src/ui/chat/composer.ts`, `app/src/ui/chat/questionCard.ts`)
- While the agent waits on one question, what is typed in the message box is the answer, added to anything already chosen or written on the card. While it waits on a plan, it is a request for changes and never an approval: approval is given only on the card.
- With several questions on a card, or with files attached, the message is queued, and its note says it is read once the card has been answered.
- The placeholder, the hint beside Send and the button's own label say which of these will happen.
- Slash commands are still read as commands while a card waits. An answer that only starts with a slash, such as a path, is taken as an answer (`isCommand` holds the list of commands).
- An answer typed for a card is not what **Try again** sends.

**Being told when to look** (`app/src/ui/attention.ts`; `wantLook` and `renderAttention` in `app/src/main.ts`)
- When the agent finishes, reports a problem or needs an answer while its pane is not on screen (another pane on a narrow window, or another browser tab in front), the Agent tab gets a dot, the page's title starts with "●", and a screen reader is told. The most pressing reason wins: an answer needed, then a problem, then finished.
- The mark goes when the person looks. A run they stopped themselves sets none.

**Editing a sent message** (`app/src/ui/chat.ts`, `app/src/ui/chat/composer.ts`)
- **Edit and resend** no longer overwrites a half-written message. That message is set aside, with **Put it back** above the box, and is kept with its conversation's draft.

**Links to project files** (`app/src/ui/markdown.ts`)
- A link in a reply that names a file of the project is now a button that opens it. A link that is neither a project file nor `http(s)` (`javascript:`, `file:`, a drive path, `..`, a missing file) stays as plain text. A line number (`:12`) or an `#anchor` after the path, and `%20` for a space, are understood.

### Changed

**Calls** (`app/src/main.ts`)
- A call that rings while the person is typing, previewing a page or answering a dialog is announced in the conversation with **Show the call**. Before, only a draft in the message box was respected, so keys typed in the editor or terminal could land in the caller's message box.
- On an idle page the call still shows itself, but the focus stays where it was. The same is true when the phone goes off.

**Touch screens** (`keySends` and `touchScreen` in `app/src/ui/chat/composer.ts`)
- Enter starts a new line and the button sends. Ctrl+Enter and Cmd+Enter send on any screen. The hint no longer says "Enter to send" there.
- Opening a conversation no longer brings up the on-screen keyboard.

**The context meter** (`app/src/ui/chat.ts`)
- Context use is shown once, on the meter at the top, which is now labelled "Context". The second display under the message box is gone; that strip keeps the reading and writing speeds, and a **Compact context** button once the context is half full, except while the agent works.

**Changing project** (`app/src/main.ts`)
- The next project is opened before the current one is closed, so one that cannot be read leaves the person where they were.
- If the folder of the current project's files, or the browser's storage, cannot be opened, that project stays open, says why, and the project menu shows it again. When only single files cannot be written, it closes with a notice. The saving itself is described in the Agent section (`app/src/vfs/projects.ts`).

**Wording**
- The phone and desktop chips start with a capital ("Phone: connected", "Desktop: paired").
- The Plan Mode banner, several placeholders and the plan card's field are shorter, so they fit a narrow pane.
- The command popup is taller, and it and `/help` say that `/clear` removes the messages (`app/src/ui/chat/mentions.ts`, `app/src/commands.ts`).
- The terminal's box says "Type a command, then press Enter" instead of repeating the suggestion buttons above it (`app/src/ui/terminal.ts`).
- The flow run and trigger tools (`flow_runs`, `flow_run_status`, `flow_run_stop`, `triggers_list`, `trigger_set`, `trigger_delete`) have plain names in the conversation (`app/src/ui/chat/tools.ts`).

**For developers**
- `mountQuestionCard` and `mountPlanReviewCard` return a `PromptCard` (`result`, `asks`, `answer`) instead of a bare promise. `ChatPane.askUser` and `ChatPane.reviewPlan` are gone; `waitForPerson` in `app/src/main.ts` mounts both cards.
- `EditorPane.onTyped` (`app/src/ui/editor.ts`) reports each file saved from the person's typing. Revert uses it to tell their words from the agent's.

### Fixed

**The keyboard focus** (`app/src/ui/chat/questionCard.ts`, `app/src/ui/chat.ts`)
- A question card no longer takes the focus when it appears. It used to focus its first option, so the keys of someone typing elsewhere went to the card.

**The conversation** (`app/src/ui/chat.ts`, unless another file is named)
- The changes card, with a working Revert, is still there after another conversation was shown. It used to disappear.
- Words the agent wrote before a tool call, a note or a card now get their Copy button and are read out once. Before, they had neither.
- Stopping the agent while a card waits says "Stopped before you answered." or "Stopped: the plan was not approved." It used to say the question was skipped or the plan was being revised (`app/src/ui/chat/questionCard.ts`).
- A message that begins with an unknown command, such as a path, goes back in the box instead of being lost.
- `/undo` and `/clear` typed while a finished run is still saving wait for it instead of being refused. If another conversation is on screen by then, `/clear` does nothing (`app/src/main.ts`).
- Plan Mode notes read as sentences when a conversation is shown again, not as the marker written for the model (`app/src/ui/chat/transcript.ts`).
- An opened summary shows only the summary, without the project's rules that now travel with it.
- **Fix with agent** in the preview, pressed while the agent is busy, brings up the Agent pane, where the reason is given (`app/src/main.ts`).
- Renaming a project updates the page's title (`app/src/main.ts`).

**Markdown** (`app/src/ui/markdown.ts`)
- A block opened with four backticks stays one block when it contains three-backtick code, and code inside a list item is drawn without the list's own indentation.
- Headings with five or six hashes, `~~struck out~~` words and bold around inline code are drawn.
- Very long runs of opening brackets, or of spaces under a table row, no longer hold up the page.

**Screen readers** (`app/src/ui/chat/questionCard.ts`, `app/src/ui/chat.ts`)
- Each question names its choices and its text field, the plan's field is named by the plan's title, and a card is read out when it comes, together with the reply before it.
- Notes in a saved conversation are not read out again each time it is shown.

**Layout and contrast** (`app/src/styles.css`)
- On a touch screen, the conversation list shows the time and unread count beside the remove button, not hidden behind it.
- Stop stays red under the pointer. It used to take Send's colour.
- White text on unread counts and on pointed-at main buttons is readable in the dark theme. Avatar initials, the Live tag, the plus and minus signs in a diff and the "Recommended" label on a question have more contrast; the light theme's initials were too pale to read.
- In narrow panes: the context meter stays on one line, command descriptions wrap in the popup, a long note puts its button underneath, the empty Preview's buttons keep their height, the project keeps its name during a call, and the status dot stands in front of the phone and internet icons.
- On touch screens, the Exit and Put it back buttons are 34 px high.
- The text field on an answered card is dimmed, and a plan that starts with a heading has no gap above it.

### Tests

- `app/tests/e2e/agent-ui.mjs` is a new browser script that drives the page in Chrome with a scripted model and a fake desktop, at desktop size and as an emulated phone. It covers calls while typing, revert and put back, clearing and bringing back, cards answered from the message box, and the mark on the Agent tab. It is part of `npm run test:e2e`; `ONLY`, `SHOTS` and `THEME` narrow it, take pictures or use the dark theme.
- New unit tests: `attention.test.ts`, `composer.test.ts` (which also keeps `isCommand` equal to the commands `main.ts` handles), `questionCard.test.ts`, `deliverables.test.ts` and `contrast.test.mjs` (4.5 to 1 for white on the accent fills and for accent text on a panel, both themes).
- `projectSaving.test.ts` covers, among other things, what the person is told when a project cannot be saved or closed.
- `markdown.test.ts`, `transcript.test.ts` and `terminal.test.ts` were extended or adjusted. `app/tests/e2e/oaiy-models.mjs` waits for the page to be ready in two places and ignores unrelated polling.

### Known limits

- **Bring it back** and **Put the changes back** live in memory only, so reloading the page loses them. Only the last cleared conversation can come back.
- Bringing a conversation back does not restore its undo points, so turns from before a `/clear` can no longer be reverted.
- Undo points (the last 10 turns) and the changes cards end when another project is opened. Only the **Bring it back** and **Put the changes back** offers, and turns already put back, carry over.
- Starting a new request drops the pending **Put the changes back** offers the next time the conversation is redrawn.
- A revert that had to ask first cannot be put back.
- Only typing in the editor and attached files count as the person's own work during a run. Files written from the terminal, and the unpacked folder of a `.softn` attached during a run, are treated as the agent's, and a revert removes them without asking.
- If the message box is focused but empty when a call rings, the call shows itself, and the next keys go to the call's conversation.
- The mark on the Agent tab follows the pane, not the conversation: while a phone conversation is on screen in the Agent pane, no mark is set for the project's own.
- `/compact` typed while a finished run is still saving is refused as if the agent were working.
- `_underscored_` italics are left as written, so that file names are not changed.
- The new browser script uses Chrome only. It does not cover a real call, a real phone, a screen reader or another browser, and most of the layout changes have no automatic check.

## 3. The Agent's shell and Python sandbox

The Agent runs shell commands and Python programs in a sandbox (`app/src/sandbox`) that works on the project's own files. The shell now follows bash, git and the GNU tools in which files a command changes and what it answers. Some differences remain; the main ones are under "Known limits". Python programs no longer overwrite or delete project files they were not given. A flag or form the shell does not have is, in most commands, an error that names `code_run`; before, it was passed over and gave a wrong answer.

### New

**Shell language** (`app/src/sandbox/guest/shell.js`)
- `set -u`, `-f`, `-C`, `-E` and `-o pipefail` work, also combined as `set -euo pipefail`. `trap '...' ERR` and `PIPESTATUS` work too.
- `[[ ... ]]` is parsed as its own syntax, with `&&`, `||`, `!`, parentheses, `<`, `>`, `=~` with `BASH_REMATCH`, and quoted patterns.
- `${...}` has case changes (`${x^^}`, `${x,,}`), negative offsets, patterns in `${x/pat/new}`, slices such as `${@:2}`, changes to every item of an array (`${arr[@]%.js}`) and nested defaults. `$'...'` strings are read.
- `sh` and `bash` take `-e`, `-u`, `-o pipefail`, `-s` and `-n FILE`, which checks a script's syntax without running it. A `#!/bin/bash -e` first line is followed.
- `declare -i`, `declare -g`, `read -d`, `read -a`, `read -n`, `printf -v`, `printf %q` and `test -v` work.

**Text and file commands** (`shell.js` and `app/src/sandbox/guest/shell-tools.js`)
- `awk` (also `gawk`, and now `mawk`) reads its whole program with a parser and then runs it, in `shell-tools.js`. It has functions, arrays, ranges, `getline`, `printf`, output to files and commands, `-v`, `-f`, `NR==FNR` and exit codes. The old one, in `shell.js`, translated a common subset of awk by replacing text.
- `sort` takes several `-k` keys, each with its own letters (`-k2,2nr -k1,1`), and has `-V`, `-s`, `-c` and `-C`. `-g` reads numbers such as `1e2`.
- `sed` has `-i.bak` and `--in-place=.old` backups, `-z`, `-s`, `0,/re/` ranges, `P`, and `\U`, `\L`, `\u`, `\l`, `\E` in replacements.
- `find` has a working `-prune`, plus `-quit`, `-depth`, `-true`, `-false` and `-exec ... {} +` with several batches.
- Common flags were added to `cat`, `head`, `tail`, `wc`, `uniq`, `cut`, `tr`, `nl`, `seq`, `paste`, `join`, `split`, `xargs`, `stat`, `du`, `realpath`, `rmdir`, `cp`, `mv`, `base64` and `date`. `paste - -` puts lines of its input side by side, and `split` goes on naming pieces after the 676th.
- `diff -N` treats a missing file as empty. `diff` and `cmp` compare binary files.

**Git** (`shell-tools.js`)
- `git reset --keep`, `git checkout --ours` and `--theirs`, `git remote get-url` and `set-url`, `git status -uall` and `-uno`, `git clean -e`, `git commit --dry-run`, `-i` and `-F -`, and `git stash` with paths, `--keep-index` and `--index`.
- `.gitignore` files in subfolders are followed, not only the one at the top.

**Archives** (`app/src/sandbox/archive.ts`)
- `tar --exclude`, `tar --strip-components=N`, `zip -x`, and `tar` reading from or writing to a pipe. An empty folder named on the command line is packed too; it was left out before.

**File search and patterns** (`app/src/sandbox/host.ts`, types in `app/src/sandbox/protocol.ts`)
- File patterns understand `{ts,tsx}` (nested too), `[ab]`, `[!a]` and ranges. An unclosed bracket or brace stands for itself, and `app/[id]/page.tsx` still finds a folder of that exact name.
- A search takes several include, exclude and exclude-folder patterns. It also returns `skipped`, the text files it was asked to search and did not, because they are over 4 MiB or are not UTF-8.

### Changed

- **Unsupported flags are errors.** Commands such as `grep`, `sort`, `cat`, `cut`, `tr`, `xargs`, `curl`, `tar` and `zip` stop with exit code 2 and usually say to use `code_run`. `split -n` is no longer offered. `touch -d` and `date -d` are errors, because the shell cannot set a file's time or work out another date. `node --check`, `-r` and `--import` are errors too; they used to run the file as if the flag were not there.
- **Exit codes follow the GNU tools more closely.** `grep` exits 2 when a file it was given cannot be read, even if another file matched. `[ x -eq 1 ]` is an error. A name that is not in the archive makes `tar` exit 2 and `unzip` exit 11.
- **A `${...}` the shell cannot read**, such as `${user.name}`, is a "bad substitution" error that ends the line. It gave empty text before.
- **`rm -i`, `cp -i` and `mv -i`** take their answer from piped input. With none, the file is kept.
- **`sed` reads several files as one**, so line numbers run on and `$` is the last line of the last file, unless `-s` or `-i` is given.
- **`sh -c 'commands' NAME ARG`** sets `$0` and `$1` as bash does. A nested `sh` no longer sees the caller's arrays, and functions it defines no longer reach the caller.
- **`wc`** prints one number for one file with no padding in front, so `wc -l file | cut -d' ' -f1` gives the number.
- **Python sees the whole project.** Up to 1,500 files, each up to 2 MiB and 16 MiB in all, are handed over at the start. The other files appear in listings with their size and are read when the program opens them (`app/src/sandbox/pystd/runtime.js`). If the page cannot supply one, opening it is an `OSError`. With `files` set on `code_run`, only the files it names are handed over and listed.

### Fixed

**Files deleted or overwritten by mistake.**
- `find ... -o ... -delete` deletes only what its own branch matched. It used to delete the files of the other branch too, ignored `-prune`, and removed folders with everything in them.
- `rm` refuses `.` and `..`, and `rm -rf */` takes folders only; it used to take files as well. `find -mtime +0` no longer counts today's files.
- `mv file out/` and `cp file out/` fail when there is no folder `out`. They used to make a file called `out`, and the next one replaced it. `mv` refuses to move a folder over a folder of the same name that has something in it, and `cp -u`, `-T`, `-i` and `--parents` now do what they say.
- `sed -i` checks its script before it changes a file. A path with unescaped slashes, as in `s/a/b/c/`, or a missing group is an error; before, the rest of the path was read as another command, which could replace or delete every line. Text after `a`, `i` and `c` keeps its semicolons, and its indentation after `a\`.
- `local dir=$1` and `export X=$y` keep a value with spaces in one piece, so `rm -rf "$dir"` no longer hits another folder.
- `unzip` leaves a file that is already there unless `-o` is given, and `gunzip` unless `-f` is. `zip` adds to an existing archive instead of replacing it, and an archive no longer packs itself. `tar -C DIR` with no such folder is an error; it used to make the folder. An archive to be named `.bz2`, `.xz` or `.zst` is refused, because only gzip is available.
- `curl -f` and `wget` do not save an error page over a file. `wget` without `-O` saves as `name.1` when the name is taken, and `-nc` leaves the file alone.

**Git losing or committing other work.**
- `git checkout NAME` no longer treats a folder of branches (`keep` when there is a branch `keep/x`) as an empty branch. That emptied the project.
- `git checkout COMMIT PATH` leaves files the commit does not have. `git rm` refuses staged or changed files without `-f` or `--cached`. `git mv` checks that its destination folder exists.
- `git commit FILE` commits only that file and leaves other staged files staged. A merge that needs a commit, a cherry-pick and a revert refuse when something else is staged. `git commit -a FILE` is an error, as in git. A message such as `#12 fix` is kept.
- `git stash pop` refuses, and keeps the stash, when a new file is in the way. It used to drop the stash and lose that file.
- `git clean` stays inside the folder it runs in, and leaves nested repositories and the shell's own folder alone. `git reset` with an unknown name is an error, and so is a branch or tag name git would not accept.
- Flags that ask about each change (`git add -p` and the like), `git stash -p`, `git reset --merge` and `git log --since`, `-S` and `-G` are errors instead of being ignored.
- `git show COMMIT:FILE` and `git cat-file` give binary files back unchanged.

**Conditions, loops and redirects.**
- `set -e` no longer ends the script inside an `if` or `while` condition, on the left of `&&` or `||`, or after `!`. `x=$(cmd)` gives the exit code of `cmd`.
- A redirect that cannot be made fails only its own command, which does not run; the error suggests `mkdir -p`. An error later in a line no longer hides what was printed before it.
- `2>&1 > file`, `>&3`, `>&-` and `> a > b` behave as in bash. `echo x >&3` used to make a file called `3`.
- Commands that share an input read on from each other, as in `{ read a; read b; } < file`. `while read -r l || [ -n "$l" ]` ends.
- `( )`, `$( )` and scripts keep their options, variables, arrays, folder and traps to themselves. `return` in a sourced file ends that file, not its caller.
- `local` restores the outer variable, `IFS` is used when words are split, and empty CSV fields survive `IFS=, read`.
- Shell arithmetic is 64-bit; it was wrong past 2^53 and for shifts over 31. The side of `&&`, `||` or `? :` that is not taken is not evaluated.
- `${x:-${a}}` no longer hangs, and a pattern of plain stars on a long name no longer hangs the shell or the page's search.

**Text, search and downloads.**
- `grep` uses every `-e`, `-f`, `--include`, `--exclude` and `--exclude-dir` it is given, and names the text files it did not search.
- `diff` reports a missing newline at the end of a file, and `patch` handles it. `patch` does not write over an existing file when the patch would create it, and when a patch names both `f.orig` and `f` it changes the one that is there.
- `curl` sends every `-d` as one body, and `wget` sends every `--header`. Forms, logins and a second URL are errors instead of being dropped.

**Python programs** (`runtime.js` and `host.ts`)
- A program run from a subfolder saves what it changes. Before, files it changed there were deleted and files it made were not saved.
- Appending to a file over 2 MiB adds to it. It used to start an empty file and save that over the original. If a program still writes over a file it was never given, the file is kept, the output names it, and the exit code is 1.
- Deleting then rewriting a file, reading a file that is still open for writing, `shutil.rmtree`, `shutil.move` of a folder, and empty files all work.
- `os.walk` does not enter folders removed from its list and takes `topdown`. File times are the real ones; they were always the present moment. Folders that a program makes or removes are saved. `os.mkdir` without a parent folder is an error.
- Python starts in a project with more than 255 `.py` files. It used to fail with a limit on modules.

### Tests

- `app/tests/unit/guestShell.test.ts` is a table of command lines with the expected output, exit code and files afterwards. Every line runs on Node and, where `public/zipp` is installed, on Zipp, the engine the app uses. `curl` and `wget` run against a stand-in network.
- `app/tests/unit/guestShell.ts` is its helper: the shell over an in-memory project, without a Worker or a page.
- `app/tests/unit/sandboxHost.test.ts` covers file patterns, search, downloads and Python's files. Its Python runs also need `public/zipp`.
- Both suites answer the sandbox's page calls in the test process, so the browser Worker itself is not covered by them.

### Known limits

- When a Python program ends in an error or a non-zero `sys.exit`, the files it wrote are not saved. The output now says so; real Python would keep them.
- The `files` setting of `code_run` decides what Python lists, not what it may read. A program can still open any other project file by its name, except those in `.oaiy`.
- Python does not list `node_modules`, `dist`, `build` and similar folders, though it can open a file in them by name.
- What a Python program writes under `.oaiy` is dropped without a message.
- A file that changes in the project while a Python program runs is overwritten if the program writes it too.
- At most 250 modules are handed to Python, those nearest the script first, and a module beside a script in a subfolder counts twice. The rest can be opened but not imported.
- The shell has no `mapfile`, `readarray`, `shopt` or `exec`. Each says "command not found", and the script goes on unless `set -e` is on.
- `trap` runs only for `EXIT` and `ERR`. Other names are accepted and never run.
- Some commands still pass over a flag they do not know, among them `ls`, `tree`, `rm`, `mkdir`, `sed`, `diff`, `column`, `fold` and `fmt`.
- `sed` has the commands `s`, `y`, `a`, `i`, `c`, `d`, `p`, `P`, `q`, `n`, `N` and `=`, so no branches, hold space, `D`, `r` or `w`. `awk` has no `strftime`, `FPAT`, `FIELDWIDTHS`, `RT` or `-i inplace`, and `tar` compresses with gzip only. Each of these is an error, not a wrong answer. `find -regex` takes JavaScript syntax.
- Differences from bash that remain: a function defined inside `( )` stays defined, a variable set in a part of a pipeline keeps its value, an unset name under `set -u` inside `( )` ends the whole line, and a nested `sh` still sees its caller's functions. `set -n` inside a script is an error; use `bash -n FILE`.
- `grep --include='*.{js,ts}'` matches both endings even when it is quoted, which real `grep` does not do.
- `git status --ignored` does not list ignored files.
- A search pattern with `{...}` or `[...]` between many stars can still be slow on a very long name.
- The comment at the top of `host.ts` says the guest scripts are shared with another runner. That runner has to accept the new request fields before it takes this shell: lists for `glob` and `exclude_dir`, `exclude`, `ok_only`, and the archive fields `exclude` and `strip`.

## 4. Flow engine, steps and command line

This is the part that runs a flow: the vendored engine (`platform/ui/vendor/oaiy-core`), the steps it runs (`platform/ui/src/bundled-modules`) and the `oaiy` command (`platform/cli`), whose engine the Desktop also uses for its runs. Loops, branches and the file steps now do what their cards show, a setting left out does what the step's definition says, and a File Input can be given a file's path. Some saved flows answer differently as a result; they are listed under their own heading below.

### New

- **File Input reads a file by its path.** Given the full path of a file (a Windows drive or network share path, or one that starts with `/`) as its value, it reads that file. A png, jpg, jpeg, gif, webp, bmp or svg becomes a data URL. Anything that is not text (a recording, a video, a PDF) is passed on by its path, for the step that takes one. The path may have spaces or quotes round it. Main files: `givenPath` and `readGiven` in `platform/ui/src/bundled-modules/core-filesystem/runtime.ts`, `platform/ui/src/bundled-modules/core-input/compiler.ts`, and `readGivenFile` in `platform/cli/src/node-host/core.ts`.
- **A run with outside input never reads a path it is given.** A run marked `OAIY_FS_CONFINE=1` refuses it, even inside its own folders and even with `OAIY_FS_ALLOW_ABSOLUTE=1`. The browser's engine reads none: a value that is plainly a file's path fails there with a message, and any other value stays text. A File Input inside a subflow keeps the text it was handed. The engine also asks a package for the `filesystem:read` permission, but a `.oaiy` package run with the `oaiy` command is marked as above, so it is refused in any case.
- **Text Chunker has an Auto type and an Items per Batch setting.** Auto takes the rows of a `.csv` or `.tsv` File Input, the lines of a `.log` File Input, the items of a JSON list (one JSON object is one item), and anything else as plain text. Items per Batch (`batchSize`, default 1) groups CSV rows, lines or JSON items. A batch of CSV rows is `{rows, text, index, count}` with the header, if there is one, first in `text`; one of lines is `{lines, text, index, count}`, and one of JSON items is `{items, index, count}`. Chunk Size counts characters; a JSON list with more items than that is still batched by it when Items per Batch is 1. Files: `compiler.ts`, `nodes/text_chunker.json` and `ui/TextChunkerNode.tsx` in `core-filesystem`. The card says what the run will do with the step wired to it.
- **File Write has an Auto type, and it is the default.** It writes text as text and a data URL as the file it holds. Files: `fileContent` in `core-filesystem/runtime.ts`, `nodes/file_write.json`, `ui/FileWriteNode.tsx`.
- **Loop End draws a `stop` input** once a stop condition is set, so the condition can read a value other than the result (`core-flow-control/ui/LoopEndNode.tsx`).

### Changed

**Defaults.**
- Folder Input starts with every file (`*`) and Max Files 1000. It was pictures only and 100 (`core-input/nodes/input_folder.json`, `core-input/ui/InputFolderNode.tsx`, `platform/ui/src/utils/NodeDefaults.ts`).
- Several definitions listed a default the engine did not use. The definition now states what already ran: Memory's key is `default`, Image Save's quality 90, Video Save's file name `output_video`, Browser Extract's text length unlimited (0), Music Gen 8 steps and no "female vocal", and Text to Speech's external service `http://127.0.0.1:8765/tts` with no API key, which answers with a file's path in `audio_path`. The Text to Speech definition named a cloud service's address, key and body. Files: `core-utility/nodes/memory.json`, `core-image/nodes/image_save.json`, `core-video/nodes/video_save.json`, `core-browser/nodes/browser_extract.json`, `core-audio/nodes/music_gen.json`, `core-audio/nodes/text_to_speech.json`.
- Loop Start's Iterations setting stops at 1000, which is the most the engine ever ran. It said 10000 (`core-flow-control/nodes/loop_start.json`).

**Inputs and outputs in the definitions.**
- Definitions now list the connection points the cards draw. The Agent and the editor's quick connect read the definitions, and did not know these: `count` and `loop` on Loop Start, `loop` and `stop` on Loop End, `input` on Condition, `input_0` and `output` on Subflow, `input2` to `input8` and `output` on Logic Block, `history` on AI LLM, `image_0` on Video Gen.
- Where a name changed, the old one is kept and marked "(older flows)", so saved wires still work.
- Files: `condition.json`, `loop_start.json`, `loop_end.json` and `subflow.json` in `core-flow-control/nodes`, plus `core-utility/nodes/logic_block.json`, `core-ai/nodes/ai_llm.json` and `core-video/nodes/video_gen.json`.

**Steps.**
- Ask the Agent uses both the Task setting and what is wired to Task: the input goes where `{{input}}` stands, else under the text. When the wait runs out, its error says the task is ended and to ask again (`taskText` in `core-agent/runtime.ts`; help text in `core-agent/nodes/ask_agent.json`; `core-agent/compiler.ts` has a comment change only).
- Extend Videos is no longer offered. No build could run it, and a flow holding it is refused by name before anything runs, as before. Its definition (`core-video/nodes/extend_videos.json`) is deleted and its name is out of `core-video/module.json` and a comment in `platform/ui/src/bundled-web-modules.ts`.

**Command line.**
- `oaiy worker` runs and `.oaiy` package runs are always marked as having outside input. `OAIY_FS_ALLOW_ABSOLUTE=1` still frees the paths written in the flow itself (`platform/cli/src/cli.ts`).
- A confined run refused a file now says which folders it may use and to copy the file there or run the flow with the `oaiy` command. The home folder is shown as `~`, because the message can reach an outside caller (`confineAbsolute` in `platform/cli/src/node-host/context.ts`).
- A text, file or video input with no label is listed, and can be given a value, under its kind's name (`Input`, `File` or `Video`), unless another input of the flow has that name or id. An audio or folder input with no label is still reached only by its node id. A label with a space at either end is matched with or without it. `oaiy inputs` and the "matches no input" warning follow the same rule (`inputLabel` in `core-input/compiler.ts`, `platform/cli/src/flow-io.ts`).
- `platform/cli/README.md` describes File Input paths and both settings.

**For whoever changes the engine.**
- A step's compiler is now also given `sources` (the nodes wired to each input), `steps` (every node of the flow) and `isSubflow` (`vendor/oaiy-core/src/module-types.ts`, `compiler.ts`, `runtime.ts`). `platform/ui/vendor/README.md` lists these changes to the vendored copy, for a later re-sync.
- The Agent has its own generated copy of the definitions (`app/src/agent/flowNodes.json`). After changing a definition, run `npm run flow-nodes` in `app`; `app/tests/unit/flowNodes.test.ts` fails until then.

### Fixed

**Loops** (`platform/ui/vendor/oaiy-core/src/compiler.ts`).
- Steps after a loop run whenever the loop ran. They were skipped when the last item took the other branch of a Condition inside the loop, and the run still said completed.
- Where two branches meet at Loop End's result or `stop`, or at Loop Start's list or count, the branch that ran gives the value. Only the first wire was read, so the other branch gave null.
- A loop with a list wired in and no mode set goes over the list. It counted to 3 and never read the list. The card now shows this too (`LoopStartNode.tsx`).
- A For Each loop accepts a list wired to no named input.
- A loop's history is no longer written to the Memory named `history`. It overwrote a person's own Memory of that name, and results past Memory's 1 MB limit failed the flow.
- In `{{history}}`, a picture or recording held as a data URL appears as its kind and length, for example `data:image/png;base64,(1000022 characters)`, not its bytes.
- The refusal of a loop inside a loop says what to do: put the inner loop in a flow of its own and run it with a Subflow step.

**Template and Condition.**
- Template places may have spaces (`{{ input }}`), and each is filled once. A value that itself contained `{{input2}}` used to be filled in again (`core-utility/compiler.ts`).
- `{{item}}` gets quotes only where it is a JSON value. In ordinary text it came out as `Write about "apple"`.
- A Template on the branch that was taken gives its text even when the tested value is empty. It gave nothing.
- A Template whose text was never set passes its input through. One whose text the person emptied still gives an empty text.
- `{{ history }}` with spaces also works in AI LLM prompts (`core-ai/compiler.ts`).
- A Condition with no operator saved tests equals, as its card says. It tested contains (`core-flow-control/compiler.ts`).

**Files.**
- Folder Input applies its patterns, Recursive and Max Files. The command line's host ignored all three and listed sub-folders among the files. It now gives files only, in natural order (page 9 before page 10), nearest folders first, with `nameWithoutExt`, `ext`, `size` and `modifiedAt`. Patterns ignore capitals, take `*` and `?`, and are separated by commas; one with a `/` is matched from the listed folder, and a leading `**/` stands for any folder. The log says when nothing matched or Max Files was reached (`listFolder` in `node-host/core.ts`).
- File Write set to Base64 writes plain text as text. The text was decoded as if it were base64 and became unreadable bytes (`base64Of` in `node-host/core.ts`).
- File Write saves a list or an object as JSON, not as `[object Object]`.
- Text Chunker does not take text for a CSV table because it has commas and line breaks; a letter lost its first line to be the header. Tab-separated rows are split at tabs, lines are also split at Windows line ends, and an empty list gives no chunks.

**Pictures.**
- Image Generation with no Service and no Endpoint fails and says what to pick. It finished with a made-up `mock://` address as its picture (`core-image/runtime.ts`).

### Saved flows that answer differently now

- **Text Chunker with no Content Type set** no longer guesses CSV. CSV text that arrives any other way than from a File Input's saved `.csv` or `.tsv` file comes out as text chunks. Set Content Type to CSV Rows. If a `.csv` or `.log` File Input should stay plain text, set Raw Text.
- **Folder Input** now obeys what it has saved. The editor used to save `*.png, *.jpg, *.jpeg` and 100, so a flow that reads other files finds none and logs a warning. Set Include Patterns to `*` (or the endings wanted), and check Max Files. Sub-folders are no longer items in the list; turn Recursive on to get the files in them.
- **A Condition with no operator saved** tests equals. Set the operator to contains if that is what the flow relied on.
- **A loop with a list wired in and no mode saved** runs once for each item. Set Loop Mode to Count to keep counting.
- **Steps after a loop that were skipped in silence now run**, including steps that send or write something. If skipping was wanted, put a Condition after Loop End.
- **Loops whose branches meet at Loop End** return a value for every item where some were null. Check any step that filtered out the nulls.
- **A Memory named `history`** no longer holds a loop's history. Use `{{history}}` in a Template or AI LLM step inside the loop, or Loop End's results after it.
- **Ask the Agent** sends the wired input as well when the Task text has no `{{input}}`. Unplug the input if the agent should not see it.
- **Templates** can read differently: `{{item}}` has no quotes in plain text, `{{ name }}` with spaces is filled, places inside a filled-in value stay as they are, a Template with no text gives its input, and one on a taken branch gives its text for an empty value. Write quotes round `{{item}}` where they are wanted.
- **File Write** with no type saved now writes a data URL as the file it holds. Set Text to keep the address itself. Steps saved as Base64 and given plain text now produce readable text.
- **A File Input given a path** passes on the file's content, not the path. If it is wired to File Read's Path, File Read gives nothing or fails: remove the File Read, or use a Text Input for the path. In a confined run, a value that is plainly a file's path now fails the run: send the text itself, or a data URL.
- **Image Generation with no service** stops the flow. Pick a Service (OAIY's engine is `engine:image`) or give an Endpoint.
- **A text, file or video input with no label** takes a value sent as `Input`, `File` or `Video`. Give it a label of its own if a caller already sends that name for something else.

### Tests

- `platform/cli/test/flow-nodes.ts` has many new cases that run whole flows for most of the above: loops, branches, history, input names, file steps, Text Chunker, Template and pictures.
- `platform/cli/test/node-defaults.ts` is new. It compiles every step with no settings and with its defaults written out, and requires the same script (Logic Block is run both ways instead).
- `platform/cli/test/node-host-hardening.test.ts` covers folder listing, base64 writing and the refusal wording. `platform/cli/test/node-services.mjs` checks that a queued run given a path reads nothing, with `OAIY_FS_ALLOW_ABSOLUTE` on and off.
- `platform/cli/test/build-engine-tests.mjs` gives the engine tests a temporary data folder. They used to write to the real `~/.oaiy`.
- `platform/ui/tests/node-contracts.mjs` fails when a card draws a connection point its definition does not list, or when a step is offered that nothing compiles. `node-fixes.mjs` and `in-oaiy.mjs` have new cases for the Loop Start card, File Input in the browser and Ask the Agent's wording.
- Run them with `npm test` in `platform/cli` and in `platform/ui`. `node-services.mjs` needs a built CLI (`npm run build`) first.

### Known limits

- A File Input given one line that looks like a full path but is not a file (`/api/v1/users.json`, for example) fails the run. It cannot be told from a mistyped path.
- Text files in UTF-16 are still read as UTF-8.
- When a confined run is refused a path given to a File Input, the message still suggests the Flows page. The page's own engine reads no file by its path either: there the file has to be picked. `oaiy run` does read it.
- `OAIY_FS_ALLOW_ABSOLUTE=1` still lets an outside value name any folder, video or audio file through Folder, Video and Audio Input. Only File Input refuses it.
- Folder Input does not follow links to other folders, and does not work with Run in the editor (see "Flow editor").
- In a File Write set to Base64, a single word whose length is a multiple of four is still decoded, because it is valid base64. Base64 shorter than 64 characters that is unpadded or URL-safe is written as text.
- A loop inside a loop is still refused; it needs a Subflow.
- Some cards draw connection points nothing reads: `headers` and `apiKey` on AI LLM, `apiKey` and `body` on Image Gen, `info` on File Read. They are listed as exceptions in `node-contracts.mjs`.
- The unused `extendVideos` function is still in `core-video/runtime.ts`.

## 5. Flow editor

The editor (`platform/ui`) is where flows are drawn, run and shared with OAIY Desktop. What a person types or picks on the canvas is now what is saved, or they are told that it could not be. A failed run leads to the step that failed, an imported flow says that it is restricted and can be trusted, and the main actions have keys, menu entries and touch buttons.

### New

**Imported flows and trust.**
- A flow that came from outside (a project file, a flow file or a shared link) shows an "Imported: restricted" mark beside its name (`platform/ui/src/components/chrome/RestrictedChip.tsx`, `platform/ui/src/lib/restricted.ts`). Such flows were already run without code or saved keys, but nothing said so and there was no way to lift it.
- Clicking the mark asks "Trust “name”?" and says what trust allows: running its code, using saved keys, and reaching files and services on this computer. In OAIY's window it adds that the flow is then kept in OAIY too, where the Agent can run it. The answers are "Trust this flow" and "Keep it restricted" (`platform/ui/src/hooks/useTrustFlow.ts`).
- Trust clears `untrusted` on that one flow only (`platform/ui/src/components/OAIYApp.tsx`). A flow that uses a restricted one, directly or through other flows, stays restricted, and its mark opens the flow that has to be trusted.
- A flow that belongs to a package is never offered trust here. A project marked as a whole (one imported by an earlier version) shows the mark without a button, and its tooltip explains how to export the project and bring its flows in again.
- The messages after an import now say that what came in runs restricted until it is trusted (`platform/ui/src/components/ImportMenu.tsx`, `platform/ui/src/hooks/usePackageManager.ts`).

**From a failed run to its step.**
- The message of a failed run has a "Show step" button when the step is on the open canvas, and "Show log" otherwise. "Show step" returns to the canvas, selects the step, brings it into view and opens its Properties (`platform/ui/src/lib/runFailure.ts`, `platform/ui/src/hooks/useWorkflowExecution.ts`, `platform/ui/src/components/OAIYBuilder.tsx`).
- Properties shows "The last run failed here" with the error, and a "Show log" button when the log is closed. It stays until the next run starts or the log is cleared; for a restricted flow's refusal, also until the flow is trusted (`platform/ui/src/components/panels/PropertiesPanel.tsx`).
- The last error line in the log has the same "Show step" link (`platform/ui/src/components/panels/LogConsole.tsx`).
- When a restricted flow is refused something, the message says so in plain words, for example that it "may not run code until you trust it", and its button is "Trust this flow…" or opens the flow that has to be trusted. In a project marked as a whole the button is "Show log". It used to show the runtime's own text with an internal package name.
- Steps are named in these messages by their label, or by the name of their kind when they have none (`platform/ui/src/lib/stepName.ts`).

**Keys, menus and touch.**
- Ctrl+Enter (⌘Enter on a Mac) runs the flow, also from a text field or a code editor on the canvas. In a macro it opens Run macro. In the "Run this flow" dialog it starts the run (`platform/ui/src/components/ui/RunWorkflowModal.tsx`). It does nothing while a run is going or waiting, or when the flow is empty.
- Ctrl+D duplicates the selected steps when the focus is on the canvas. With nothing selected it says to select a step.
- The right-click menu has Duplicate and Delete, beside Copy and Paste. For a connection only Delete can be used (`platform/ui/src/components/OAIYBuilder/CanvasContextMenu.tsx`).
- Properties has Duplicate and Delete buttons for a single step, so a step can be deleted on a touch screen. Before, only a selection of several steps had them. A step whose plugin is missing has them too.
- Help is a menu with "Welcome guide…" and "Keyboard shortcuts…" (`platform/ui/src/components/HelpMenu.tsx`). It was a button that opened the guide and listed some keys in its tooltip.
- The "Keyboard shortcuts" dialog also opens with `?` (`platform/ui/src/components/ui/ShortcutsDialog.tsx`). Its list is `shortcutGroups` in `platform/ui/src/lib/shortcuts.ts`, written for the computer it runs on:

| Group | Windows and Linux | Mac | What it does |
| --- | --- | --- | --- |
| Flow | Ctrl+Enter | ⌘Enter | Run the flow, from a text field too |
| Flow | Ctrl+S | ⌘S | Save now (changes are saved by themselves a moment later) |
| Flow | Ctrl+N | ⌘N | New flow |
| Flow | Ctrl+B | ⌘B | Show or hide the flows |
| Flow | ? | ? | This list |
| Nodes | Ctrl+Z | ⌘Z | Undo |
| Nodes | Ctrl+Shift+Z | ⇧⌘Z | Redo |
| Nodes | Ctrl+A | ⌘A | Select all |
| Nodes | Ctrl+C | ⌘C | Copy |
| Nodes | Ctrl+V | ⌘V | Paste |
| Nodes | Ctrl+D | ⌘D | Duplicate |
| Nodes | Ctrl+G | ⌘G | Group |
| Nodes | Delete | Delete | Delete what is selected |
| Mouse | Drag the canvas | Drag the canvas | Move around |
| Mouse | Wheel | Wheel | Zoom |
| Mouse | Ctrl click | ⌘ click | Select one more node |
| Mouse | Ctrl drag | ⇧ drag | Select with a box |
| Mouse | Right-click | Right-click | A menu for the node, or for the canvas |
| Mouse | Escape | Escape | While dragging a node in: add nothing |

### Changed

- **What is saved** is now decided in one place, `platform/ui/src/utils/savedGraph.ts`: `savedGraphOf` makes the saved flow from the canvas, and `savedGraphKey` tells whether it differs from the last save. They replace separate rules in `platform/ui/src/hooks/useWorkflow.ts` and `platform/ui/src/hooks/useProject.ts`.
- **Project defaults** shown in a step that has no provider of its own are noted on the step (`_inheritedDefaults`) and are not saved with it. Once the person changes one of those fields, all of them are saved, so a chosen model keeps the provider it was chosen for.
- **Macro inputs and outputs** are read from the macro's nodes in one place, `platform/ui/src/utils/macroPorts.ts` (`macroMetadataOf`, `withMacroPorts`, `withFlowGraph`).
- **Copy and Duplicate** are separate. Duplicate keeps everything except a run's results and does not touch the clipboard. Copy goes into browser storage, so it leaves out pictures, clips, keys and passwords (`platform/ui/src/hooks/useClipboard.ts`; `isSecretField` in `platform/ui/src/utils/ProjectIO.ts` decides what is a key).
- **The saved mark** in the header is a tick only when the flow is saved. It shows dots while saving and a warning when the flow is not saved (`savedMark` in `platform/ui/src/lib/savedLabel.ts`, `platform/ui/src/components/chrome/ShellChrome.tsx`). "Saving…" had a tick before.
- **The header on a phone** (700 px wide or less) is one row: the menu button, the project name over the flow name, and the icon buttons. If the buttons would leave the names less than 104 px, they move to a second row. The restricted mark becomes a shield icon there. In OAIY's window the header keeps its one row at every width, and the mark shortens to "Restricted" and then to the shield (`platform/ui/src/index.css`).
- **Folder Input** says in Properties and in the run dialog that it does not work with Run in the editor, and which runs can use it (`editorRunNotice` in `platform/ui/src/lib/nodeAvailability.ts`). The run dialog no longer offers Browse for a folder, because a page is told only the folder's name.
- **Warning dialogs** now start on Cancel, as delete dialogs already did, so an Enter still held down does not answer yes. They are the questions about trusting a flow, starting a new project and installing a package over the usual size limits (`platform/ui/src/components/ui/ConfirmDialog.tsx`, `platform/ui/src/hooks/useConfirmDialog.tsx`).
- **Selecting a group** shows what a group is and that deleting it deletes the steps in it. Properties used to treat it as an unknown node.
- **Shortcut labels** come from `shortcut` in `platform/ui/src/lib/keys.ts`, which can now be asked for either platform. The tooltips of Run, Run macro and Duplicate name their keys.

### Fixed

**Saving.**
- Another model, address, provider or key constant picked in a step is saved. The check for changes ignored those fields, so the header said "Saved" while the choice was lost.
- Long text and large ComfyUI workflows are saved, up to `KEPT_CHARS` (4,194,304 characters) for each field. Text over 64 KB was taken for a run's result and dropped without a word. A larger text or file now gives a warning that names the step and stays until it is closed.
- Opening or folding a card is saved. Before, it was saved only together with another change.
- An image step saved with only a model keeps that model when the flow opens, instead of getting the project's default one.
- Code typed on the canvas keeps its spaces. The canvas took each space as its "hold Space to pan" key (`platform/ui/src/services/monacoSetup.ts`).
- When browser storage is full, the steps last copied are dropped to make room and the project is saved; there is then nothing to paste (`dropClipboard`, `platform/ui/src/hooks/useProject.ts`).

**Importing.**
- Importing a project draws the imported flow, also when its first flow has the same id as the open one. The old flow stayed on the canvas and overwrote the imported one at the next edit.

**Flows shared with OAIY Desktop** (`platform/ui/src/hooks/useDesktopFlows.ts`).
- A flow changed on the desktop is no longer overwritten by the editor's older copy. The editor sent that copy back just after the change had come in. A flow deleted on the desktop is no longer sent back either.
- An imported flow that is trusted is sent to the desktop and replaces the desktop's own flow with the same id. The desktop's copy could come in over the work done on the import.
- The record of what the editor and the desktop last agreed on is a short digest for each flow. It held each flow's full text a second time and used up browser storage. Records from earlier versions are converted when read.

**Macros.**
- Inputs and outputs added, renamed or removed in a macro now show in the palette and in the steps that use the macro in other flows, including when the macro was changed on the desktop. An input added later could not be wired or asked for.
- When an input or output is replaced by one with the same name, its connection moves to the new one, unless that input already has a connection of its own. If there is none, the old one stays as "name (removed)" while a connection is on it. Such a connection used to be invisible and still saved.
- A macro counts as modified when a step in it has another model or address. Moving steps or folding cards does not count.
- A built-in macro with saved changes takes its inputs and outputs from its nodes, not from the older saved list. (The editor ships no built-in macros at present.)

**Working on the canvas.**
- Copied steps keep Max tokens and long text. Fields with "token" in their name were taken for keys, and long text was left out.
- Undo works at once after a delete, a duplicate or a menu action. The keyboard focus had gone with the deleted step or the closed menu, and it now goes to the canvas.
- Right-clicking a step or a connection selects it first. In a text field or code editor the browser's own menu opens, with its Copy and Paste.
- A step or macro dragged from the palette is added only when it is let go on the canvas (`dropsOnCanvas` in `platform/ui/src/lib/canvasTarget.ts`), and Escape cancels the drag (`platform/ui/src/components/panels/NodePalette.tsx`). Dropping it back on the palette used to add it out of sight.
- Tidy moves a group as one card and leaves the steps in it where they are. They were laid out on their own and ended up outside the box (`applyAutoLayout` in `platform/ui/src/utils/WorkflowIO.ts`).
- A dialog opened from a menu gives the focus back to the menu's button when it closes (`platform/ui/src/components/ui/Menu.tsx`).

### Tests

- `platform/ui/tests/flow-editor-hooks.mjs` is new. It runs the editor's real hooks in Node with simulated storage and a simulated desktop, and covers saving, imports, macros, Tidy, copy and duplicate, desktop sync and trust. It is the script `test:flow-editor-hooks` in `platform/ui/package.json` and part of `npm test`.
- `platform/ui/tests/flow-editor-review.mjs` also checks palette drops, right clicks in text, the wording and button of a failed run (against the runtime's real refusal), the saved mark, the list of keys and the Folder Input notice.
- `platform/ui/tests/e2e.mjs` has a new section, "working on the canvas". In a browser it goes through trust, Ctrl+Enter, delete and undo, duplicate, the menus, dragging from the palette, the shortcuts dialog, typing code, "Show step" and the phone header at 390 px. It runs with `npm run test:e2e`, not with `npm test`.
- `platform/ui/tests/pwa-e2e.mjs` expects three sidebar buttons, waits for the fonts, and allows the page's own cache to appear late. `platform/ui/tests/workspace.mjs` blocks requests to the local ports that OAIY uses.

### Known limits

- Folder Input still cannot run from the editor; only the notice was added. It works when the `oaiy` command runs the flow, or, for a folder among the flow's own files, when the Agent or a trigger runs it. The card still has its "Pick a folder" button, and the full path has to be typed.
- A text or file over the limit works until the person leaves the flow, and then it is gone. Several large fields can still fill the browser's storage; the header then says "Not saved: storage full".
- Copy and paste does not carry pictures, clips, or keys typed into a step. Duplicate does.
- A failure inside a macro or a subflow offers only "Show log"; there is no way from it to the step.
- When a flow was changed both in the editor and on the desktop since they last agreed, the editor's version is kept and nobody is asked. The same goes for a trusted import: it replaces the desktop's flow with that id even if the desktop's is newer, and the trust question does not say so.
- A picture held by a step whose plugin is not installed is left out of the saved flow without a message, because it cannot be told from a run's result.
- The plain wording of a refusal depends on the runtime's error text (`REFUSED` in `platform/ui/src/lib/runFailure.ts`). A test fails if that text changes.
- The list of shortcuts is kept by hand beside the code that answers the keys. Backspace also deletes and Ctrl+Y also redoes, and neither is listed. Ctrl+S, Ctrl+N, Ctrl+B and `?` do nothing while a text field has the focus.

## 6. Plugins, studio, desktop host and dashboard

This part covers the two programs that run plugins, the studio's gateway, the desktop's flow runner, and the desktop's dashboard. The desktop host is in `platform/desktop/src-tauri/src/plugins`; the standalone studio's host is in `crates/oaiy-studio/src/plugins`. The studio's gateway and media API serve both, because the desktop runs the studio inside itself. The dashboard now shows what starts flows by themselves and lets the person change it, the Agent has tools for the same, and both hosts recover better from plugins that crash or start slowly.

### New

**The "What starts your flows" list (desktop dashboard, `platform/desktop/src/FlowTriggers.tsx`, placed by `RunsPanel.tsx`, styles in `styles.css`).** A trigger is a stored link from an event to a flow. The list is at the top of Flows → Run history, above the runs.
- Each trigger is one sentence, such as "When a call ends, run Call summary". The tooltip gives the event's real name and its plugin. An event with no wording of its own is quoted by name. A condition is shown under it as "Only if ...".
- A row says when a trigger cannot do its job: its flow was deleted (while it is on, each event then only adds a failed run), its plugin is switched off, or no plugin here reports the event.
- A trigger with mode `manual` reads "A button runs ..." and has only Remove, because no event starts it.
- The switch reads the trigger again first and sends the whole trigger back with only `enabled` changed, so a change the Agent made meanwhile is kept and a removed trigger is not made again. If saving fails, the switch goes back and the reason is shown.
- Remove asks first. The flow stays and can still be run.
- Add opens a form with two menus. "When" lists the installed plugins' declared events, grouped by plugin, and the four ends of a flow (`flow.succeeded`, `flow.failed`, `flow.timed_out`, `flow.cancelled`). "Run" lists the stored flows without the editor's macros. An event and flow pair that already exists is refused.
- The form takes only an event and a flow, so a trigger made there runs on every such event with no inputs. It says to ask the Agent for a condition or inputs. A "when a flow ends" trigger means any flow on this computer. A switched-off plugin is marked "(switched off)" in the menu, and two flows with the same name are told apart by their ids.
- The list is read every 10 seconds while the window is visible. More than six triggers fold to the first five, with "Show all". There are loading, empty and "could not be read" states, the last with Try again.
- Routes: `GET /api/bridge/triggers` (scope `flows.read`), `POST /api/bridge/triggers` (add, or replace whole) and `DELETE /api/bridge/triggers/:id` (both `flows.write`). They existed before; the client functions `bridge.triggers`, `saveTrigger` and `deleteTrigger` in `platform/desktop/src/api.ts` are new. Flow names come from `GET /api/bridge/flows` and events from `GET /api/plugins`.

**Agent tools for the same triggers (`platform/desktop/src-tauri/src/control/tools.rs`, exported through `control/mod.rs`).**
- `triggers_list` returns each trigger (`id`, `event`, `flowId`, `enabled`, `condition`, `inputs`, and `flowMissing` or `manual` where that applies) and the events a trigger can use, marking those of a plugin that is off with `pluginOff`.
- `trigger_set` makes a trigger from `event` and `flowId`, or changes only the given fields of the one named by `id`. It can also set `condition` (a JavaScript expression) and `inputs` (`$event.data.<field>` or plain text), which the page's form cannot.
- `trigger_set` refuses an event nothing raises, a flow that does not exist, an input that reads nothing from the event, and a second trigger for the same event and flow unless a new `id` is given for it. It also refuses to turn a trigger into a copy of another. A condition that does not parse is refused while the trigger is on; a switched-off trigger is saved with a warning. It says so when an input name is not one of the flow's, or when the trigger's flow is gone.
- `trigger_delete` removes a trigger and carries `destructiveHint`.
- The two change tools obey the switch in Settings → Agent and are logged. `setupFlow.ts` gives them words in "What the Agent changed". `docs/AGENT_CONTROL.md` lists them and now counts 61 tools.

**Automatic restarts in the standalone studio (`crates/oaiy-studio/src/plugins/mod.rs`, watch thread in `lib.rs`).**
- A plugin that ends by itself is started again after 1, 4 and 16 seconds, then left as `exited` until Restart is pressed. A minute of running gives the three tries back. Before, it was never restarted.

**A second lane for flow runs (desktop, `platform/desktop/src-tauri/src/bridge/worker.rs`).**
- Runs the Agent is waiting on (callers `oaiy-app`, `oaiy-agent` and `oaiy-paired-agent`) can use an extra lane beside the main one. Before, they waited behind whatever was running, and a flow with an "Ask the Agent" step could block the flow the Agent needed to answer it.
- Two flows can therefore run at the same time, but the same flow never runs twice at once. `Ledger::next_for_worker` in `bridge/ledger.rs` replaces `claimable_by_worker`.

**What OAIY could not use of a plugin (desktop, `PluginsPanel.tsx`).**
- Warnings about one plugin are on its card under a closed "For the plugin's author". A warning about several plugins, such as two that both provide the phone, is shown openly above the list.

### Changed

**Plugins, both hosts.**
- Every plugin is started with `PYTHONDONTWRITEBYTECODE=1` and `PYTHONIOENCODING=utf-8`. Python used to write `__pycache__` into the plugin's folder, which made the desktop treat a trusted plugin as changed and refuse it.
- A plugin is asked to give up graphics memory only when a language model is about to load on the GPU it shares with media work or a media job starts, not at every chat message. It is not asked if its `gpu.devicePolicy` is `coexist` or while it is at a request other than `GET` or `HEAD`. The Unload GPU button always asks, and a refusal now includes the plugin's own reason (`crates/oaiy-studio/src/api/gateway.rs`, `plugins/mod.rs`).

**Plugins, desktop host.**
- A plugin gets the person's own folders (`USERPROFILE`, `APPDATA`, `LOCALAPPDATA` and similar on Windows) and GPU choices such as `CUDA_VISIBLE_DEVICES` and `WGPU_BACKEND`, so Python finds packages installed for that user. `HUGGING_FACE_HUB_TOKEN` joins the secrets never passed on to plugins or flow programs (`plugins/runner.rs`).
- A plugin OAIY starts itself that cannot be launched or misses its handshake is tried again after 1, 4 and 16 seconds, and its card says so. One that was refused (switched off, not trusted, bad manifest) is not, nor is one the person started by hand (`plugins/host.rs`).
- Crashes are looked for every second, apart from the 10-second health checks. A plugin used to come back 10 to 20 seconds after a crash.
- The Trust question lists in plain words what the plugin will be able to do, including its own models, gateway addresses, use of the gateway's key and graphics memory (`PluginRunNote.tsx`). The setup wizard uses the same words (`describeCapabilities` in `setupFlow.ts`).
- The dashboard waits up to 60 seconds for a plugin to start or be trusted. It used to call that a failure after 15 seconds (`api.ts`).

**Standalone studio's Plugins page (`crates/oaiy-studio/src/admin/ui.html`).**
- It follows the plugins while it is open, sorts them by name and shows how many run. After an install it says whether the plugin is running, turned off or did not start, and why; it used to say "live now" every time.

**Tasks a flow gives the Agent (desktop, `platform/desktop/src-tauri/src/agent_tasks.rs`).**
- A task ends at once when the request waiting for it is dropped. Once that request's own wait has run out, it ends after two minutes in which nobody asks after it. The page doing it is told with an `agent.task.ended` event.
- A task is given to one Agent page only, named in the event's `holder`, so a reload cannot do it twice. If that page closes or reloads, the flow is told at once that part of the work may be done. If the page vanishes without a word, the flow is told after three minutes.

**Answers other programs may read.**
- `GET /api/modules`: each entry in `warnings` is now `{message, pluginId?}` instead of text (`modules/mod.rs`).
- `/v1/discovery` no longer includes a plugin's `error`, which can quote its log and local paths (`crates/oaiy-studio/src/api/discovery.rs`).

**Documents.**
- `docs/PLUGINS.md` now covers restarts in both hosts, the environment a plugin gets, that its own folder is read-only, how its answers are passed on and when it is asked for graphics memory. `docs/STUDIO.md` has a new Plugins section.
- `docs/AGENT_CONTROL.md` also describes the Agent app's own flow tools. `platform/TESTING.md` describes two checks on flow nodes: every handle a card draws is in the node's definition, and settings left out act as their defaults.

### Fixed

**The studio's media API and server, in both hosts.**
- A playlist sent as a sound, a voice sample or a video could make FFmpeg open files and network shares named inside it. Data that is empty, or that begins as text or a playlist, is now refused before it is written to disk (`sound_or_video` in `crates/oaiy-studio/src/media/mod.rs`, also used in `media/speech.rs`).
- A client past the 128-connection limit can now read the "too many connections" answer; often the connection was reset first (`crates/oaiy-studio/src/lib.rs`).

**Plugin answers through the gateway, both hosts (`gateway.rs`, with a helper shared from `api/peers.rs`).**
- `Range` and `If-Range` are passed to the plugin, and its `Content-Range`, `Accept-Ranges`, `ETag`, `Last-Modified` and `X-Sample-Rate` come back, so a video can seek. Lengths are kept, and files over 64 MiB arrive whole; they used to arrive empty.
- `HEAD` works on a route that lists `HEAD` in its `methods`.

**Standalone studio host.**
- A plugin that is restarted, updated or removed and still runs 3 seconds after it was asked to stop is ended together with everything it started. Only its launcher script was ended before, which left the plugin itself holding its folder and graphics memory.
- Installs, removals and restarts are made one at a time, and closing the studio also ends a plugin that is still starting.
- If an update cannot be installed, the old version is started again instead of vanishing from the list.
- A plugin that does not start, or ends by itself, shows the last three lines it wrote. A log line that is not UTF-8 no longer ends its log.
- Restart with an unreadable `manifest.json` shows the reason instead of "restarting" for ever.

**Desktop host (`plugins/host.rs`, `bridge/routes.rs`, `plugins/install.rs`, `update/gui.rs`).**
- A plugin that is stopped, switched off or removed just as a restart is due stays down, and so does one switched off while a start waits for an earlier stop. A Start pressed after a start that was stopped now really starts the plugin; it used to answer that it had, and nothing ran.
- A plugin updated while it is starting or waiting for a restart is started again afterwards. The same holds when an update of OAIY itself cannot be installed.
- On Windows, an update or removal is tried again for up to 2 seconds while a program the plugin started still holds the folder. It used to fail, and a failed removal could leave the folder and the plugin's data behind.

**Triggers and runs (desktop).**
- A trigger whose condition the engine refuses can be switched off, or saved switched off with a warning. Switching it on is still refused (`upsert_trigger` in `bridge/routes.rs`).
- A second open Agent page no longer writes a warning to the log every 10 seconds; a refusal is logged once, and again only if the reason or the holder changes (`bridge/leases.rs`).
- Run history says "When a flow ran out of time" and "When a flow was cancelled" instead of the bare event names (`RunParts.tsx`), and its subtitle mentions what starts flows (`App.tsx`). The note on events that started nothing points to the new list instead of an editor setting that does not exist (`DeadLetters.tsx`).

**Example plugin (`examples/plugins/template-llm`: `plugin.py`, `README.md`).**
- `"stream": true` works on `/v1/completions`, message content sent in parts is read as text, and a bad body gets a 400. An unknown request on stdin gets an error answer, and a line that is not a JSON object no longer ends the program. The README has a new part, "Making It Yours": write nothing into the plugin's own folder, and write logs to stderr.

### Tests

- Studio: restarts, giving up after three, ending helper programs, failed updates, log text, relayed answers, graphics memory and refused playlists. `the_example_plugin_works_through_the_gateway` installs the example as a ZIP and uses it; it is skipped without Python. A test in `admin/mod.rs` checks the Plugins page's text.
- Desktop, Rust: the stop, start and restart races, plugin folders and environment, updates, Agent tasks, leases, the two run lanes and the trigger tools (`control/tests.rs`).
- Dashboard: `FlowTriggers.test.tsx` is new; there are additions for runs, unmatched events, plugin warnings, the Trust question, request times and plain wording. One test reads `HOST_CAPABILITIES` from `manifest.rs` and fails if a name has no words.

### Known limits

- Deleting a flow does not touch its triggers. They stay on, and each event adds a failed run until the trigger is switched off or removed. The page and the tools say so.
- There is no trigger for a time of day.
- There is only one extra lane. If a flow asks the Agent, the Agent runs a second flow that asks it too, and that one needs a third, the third waits until a time limit ends one of them. So does a flow that ends up needing itself.
- The Agent app asks the person before `trigger_set`, unless the call only switches a trigger off (just `id` and `enabled: false`). Another client that uses the tools directly asks nobody.
- The standalone studio never asks `plugin.health`, so it does not notice a plugin that hangs without ending. It also does not retry a plugin that never came up; Restart does.
- If a launcher script has already ended, helper programs it left running are not ended by the studio.
- A plugin that is only serving a `GET`, such as a live stream, may be asked for its graphics memory in the middle.
- The playlist check goes by how the data begins. A real recording cut so that it begins with one of the refused text characters is refused. Files named by a path on this computer are not checked.
- A Python plugin started with `-I` or `-E` ignores the setting that stops `__pycache__`; it must pass `-B` itself.
- Nothing marks a plugin as being removed, so a Start pressed while Remove waits for the plugin to stop can still try to launch it.
- Several of the new plugin tests run on Windows only, and the retry for a folder in use does nothing on other systems.

## 7. Avatar plugin, live call booking and speech (branch vidu-s3-avatar)

This branch holds three commits on top of `8bb7de27`: booking a time while the caller is on the phone (`5ff1c02f`), the Avatar plugin with the GPU and speech work it needs (`b1f80119`), and fixes to how the plugin and streamed speech share the GPU (`1fed66ce`). It is separate from `main` and has not been joined with it. The booking commit's `app/` changes are already in `main`; what to watch when joining is at the end of this section.

### Booking on a live call

**What it does (`app/src/liveBooking.ts`, base class `LiveBookingCall`).**
- On a desk set up for it, the call checks the business's schedule, offers the time, waits for a clear yes and books, all in the same call.
- A desk is chosen only by one exact line in the phone's own brief: `[FormLogic Dog Walking v1: <uuid>]` or `[FormLogic Appointments v1: <uuid>]`. A missing, repeated, mixed or malformed line selects nothing, and the caller's words are never read for it.
- Checking goes through the phone's `lookup_business_data` tool and booking through `request_appointment`. An answer counts only if it repeats the same date, time and length.
- A booking is sent only for the slot that was just checked and offered, and only when everything the caller said since is a plain yes. A question, a changed time or a yes to something else is a new check or a repeat of the offer.
- The result is spoken by the service in fixed words with weekday, date, time and minutes. The model does not word it, and there is no second model call before the caller hears it.
- If the answer to a booking is lost or does not match, the caller is told to check with the team, and nothing is sent again on that call. After a successful booking a second one is refused.
- A model sentence that suggests a time is free or booked is replaced by the checked offer, the true status or a question. If the model talks about a time without having checked it, `missedCheck` asks for the time. The appointment desk may start the check itself, only when the caller's last words are one complete request for tomorrow (service, day and clock time). It never books by itself.
- Text with passwords, PINs, access codes, card details or runs of four or more digits is not accepted as a name, detail or note.

**The two desks.**
- `app/src/dogWalk.ts` has `check_dog_walk` and `book_dog_walk`: walks of 30, 45 or 60 minutes. The caller must have said their own name, the dog's name and the suburb.
- `app/src/appointment.ts` has `check_appointment` and `book_appointment`. The service and its length (10 to 240 minutes) come only from `[Appointment service: <name> | <minutes>]` in the brief.
- An optional `[Appointment resource: room|hire | ...]` line, with its matching `[Appointment app: <uuid>]`, books one named room, or one hire item for one day with the time as its pickup window.
- Appointment notes are sent only when they quote the caller directly, up to 500 characters. The desk does not promise stock, delivery or payment.

**In the Agent and on the call.**
- `app/src/agent/agent.ts` has a new option, `callService`. While it is present the Agent has only that service's tools, flows in front of tools are off, text before a tool call is dropped, and tool names the model wrapped in quotes are corrected.
- `app/src/sessions.ts` keeps the booking per call. A new call no longer inherits the previous call's brief. `end_call` waits until a pending result has been spoken. If a check takes longer than 2 seconds, a booking call says "One moment, please."
- A desk whose brief leaves bookings to staff no longer gets the desktop's calendar tools. A sentence that claims a time is free or booked is replaced by "The team will need to confirm that time."
- A brief that forbids appointments now stops `request_appointment` and the reminder to use it. Talk about an order with a pickup time no longer prompts the Agent to book an appointment.
- Within one caller turn, a longer sentence or a thank-you is said once, even when a tool ran in between, and the history keeps what was spoken. On booking calls, and on desks whose brief leaves bookings to staff, "9 June" is spoken as "the ninth of June".
- `app/src/main.ts` reserves the four new tool names so that a flow or plugin tool cannot take them. `app/src/ui/chat/tools.ts` gives them labels and summaries in the chat.

**Phone numbers read back on calls (`platform/desktop/src-tauri/src/voice/engines.rs`, in commit `b1f80119`).**
- A number after words such as "callback number" or "call you back on" is spoken digit by digit in short groups. The voice model could read it as a quantity and drop digits. Only the text sent to the voice changes (8 to 15 digits, a leading plus is kept).

### The avatar plugin

**What it is.** A schemaVersion 5 plugin, id `avatar`, version 2.2.0, that makes a talking portrait from one picture with LongCat Avatar or Vidu-S3 and plays it in a browser. Creating an avatar needs the GPU. Playing a saved one does not.
- `plugins/avatar/manifest.json` declares the routes, the `avatar` inference kind, a GPU lease of 8 GB and the connector commands `avatar.status`, `avatar.packs` and `avatar.unload`.
- `plugins/avatar/catalog.json` adds six download cards under Get models → Avatars, from 18.7 GB (`longcat-video-avatar-q4_k_m`, which has a low-memory mode for 8 GB cards) to 60.5 GB. `vidu-s3-avatar-mini-int4` (24.8 GB) is the recommended one.
- Guides: `docs/AVATAR.md` (API, settings, checks) and `plugins/avatar/README.md` (build and install). `docs/PLUGINS.md` and `docs/README.md` point to them. `docs/CLIENT_CPU_AVATAR_MODEL_RESEARCH.md` is background on playing avatars on a browser's CPU.

**Building it.**
- Run `scripts/build-avatar-plugin.ps1` on Windows. It fetches Google's face landmark model and checks its SHA-256, builds both programs with `--locked --release`, copies the page into `plugins/avatar/ui/` and writes `dist/avatar-v2.2.0-windows-x86_64.zip`. The ZIP also holds the plugin's Rust source.
- Options: `-InstallTo <folder>` copies the result into a plugins folder, `-ZipOut <file>` names the ZIP and `-NoZip` skips it. `CARGO_TARGET_DIR` is honoured.
- Install the ZIP with Plugins → Install plugin (.zip) in Studio, and turn off an older `vidu-s3-avatar` plugin first. Its saved packs and settings are reused.
- Not in git (`.gitignore`): `oaiy-avatar-plugin.exe`, `oaiy-avatar-worker.exe`, `plugins/avatar/ui/`, `dist/`, `face_landmarks_detector.tflite` and the model weights. Without the landmark file the worker still builds, with a warning, and picks mouth shapes from picture and sound only.
- The TTS.computer v1.6.0 voice files are in git under `examples/avatar-studio/tts/`. `.gitattributes` keeps them byte for byte.
- FFmpeg is needed for MP4 and WebM and for sound that is not WAV.
- The Rust code is its own workspace, `plugins/avatar/src/` (`Cargo.toml`, `Cargo.lock`), and is not part of the root build. It takes the `tts` crate from its git tag v1.6.0.

**The two programs.**
- `plugins/avatar/src/oaiy-avatar-plugin` (`Cargo.toml`) is the part OAIY starts. `main.rs` speaks JSON-RPC and serves HTTP on a loopback port with a token, `api.rs` holds the routes, `detect.rs` finds models and settings, `engine.rs` runs sessions, packs, clips and the GPU lease, `pack.rs` reads packs and matches mouths to sound, and `util.rs` has helpers.
- `plugins/avatar/src/oaiy-avatar-worker` (`Cargo.toml`, `build.rs`, `main.rs`, `lib.rs`) runs the models on WebGPU, in a process of its own.
- LongCat is in `src/longcat_avatar/` (`mod.rs`, `dit.rs`, `gguf_io.rs`, `scheduler.rs`, `text.rs`, `vae.rs`, `whisper.rs`): 25 frames a second, 448x256 by default. It reads Q4_K_M GGUF, INT8 and BF16 weights.
- Vidu-S3 is in `src/vidu_s3/` (`mod.rs`, `backbone.rs`, `dac.rs`, `pack.rs`, `refiner.rs`, `t5gemma.rs`, `vae.rs`, `wav2vec.rs`, `weights.rs`): 24 frames a second, 480x288 by default, up to three reference pictures and an optional 2x refiner.
- `clip.rs` writes MP4 clips, `frame_matching.rs` and `landmarks/mod.rs` choose the frame for each mouth shape, and `micro_model.rs` makes the small `.avm` file. `landmarks/LICENSE-APACHE` and `landmarks/THIRD_PARTY.md` carry the landmark model's licence.

**Packs and live sessions.**
- A pack (`.avpack`, format `OAIYAVP4`) holds idle movement and frames for eleven mouth shapes in up to four head poses by default, with a transparent background unless turned off. The cut-out comes from `/v1/images/background_removal` when that is set up, otherwise from the worker.
- A session plays in one of three modes: `smart_idle` (the default: idle loops are made first, then the GPU works only during speech), `live` (the GPU makes every frame) and `avatar_pack` (no GPU).
- Pictures are 160 to 1280 pixels a side, rounded to 16. Clips are 0.5 to 300 seconds.

**Settings.** In `plugin-data/avatar/config.json`: `models_dir`, `default_model`, `device`, `packs_dir`, `jpeg_quality` (90), `render_mode` (`smart_idle`), `idle_timeout_secs` (300, how long an unused session lives) and `worker_idle_unload_secs` (300; `0` keeps the worker loaded). The older `media.avatar` section of the studio's settings is still read. `OAIY_LONGCAT_LOW_VRAM` and `OAIY_LONGCAT_VRAM_BUDGET_MB` control LongCat's low-memory mode.

**Routes, all under `/v1/avatars` and behind the gateway key.**
- `GET /v1/avatars` returns the status, sessions and packs. `GET /models` lists the generators, and `POST /unload` gives the GPU back.
- Packs: `GET` and `POST /packs` (`?async=1` answers with a job, which goes on when the page is closed), `GET /packs/jobs`, `GET` and `DELETE /packs/jobs/{id}`, `POST /packs/import` (up to 64 MB), `DELETE /packs/{id}`, and `GET /packs/{id}/bundle`, `/embed-bundle`, `/micro-model`, `/thumbnail` and `/visemes`.
- Sessions: `GET` and `POST /sessions`, `GET` and `DELETE /sessions/{id}`, then `/stream`, `/snapshot`, `/speak`, `/chat`, `/mode`, `/prompt`, `/references` and `/interrupt` under a session.
- Clips: `GET` and `POST /generations` (a `POST` to `/v1/avatars` itself does the same), `GET /generations/{id}` and `/generations/{id}/content`.
- `GET /v1/avatars/ui/` is the page and `/ui/avatar-studio.softn` the same page as a SoftN app. These two need no key.

**Speech and streaming.**
- `/speak` takes text or sound. Plain text is spoken by TTS.computer on the CPU. `tts_engine: "qwen3_tts"`, or a gateway voice field, uses the gateway's `/v1/audio/speech` instead.
- `/chat` streams a reply from the gateway's language model and speaks it sentence by sentence. `/interrupt`, or closing the request, stops it.
- Sound moves in half-second pieces of 48 kHz stereo, with up to 120 seconds waiting. `/stream` gives `mp4` (the default), `webm`, `sse` or `mjpeg`. With `format=sse&client_pack=1` only sound and frame numbers are sent, and the browser draws from the pack it already has.
- The studio's `/v1/audio/speech` now streams `response_format: "pcm"` at speed 1.0 with Qwen3-TTS as it is spoken (24 kHz mono, `crates/oaiy-studio/src/api/gateway.rs`). Hanging up cancels the line. Other formats, speeds and models use the queued job as before.
- The stream comes from a worker that stays loaded, `oaiy-media --serve-tts` (`crates/oaiy-media/src/main.rs`, `src/tts/realtime.rs`, `src/tts/webgpu/mod.rs`). It speaks saved and described voices, and clones a recording sent as `voice_audio`, with its words in `voice_ref_text` if they are known. The studio holds it as `Studio.tts_stream` (`crates/oaiy-studio/src/lib.rs`) and starts it again once if it has died.
- `crates/oaiy-media/src/common/webgpu_weights.rs` makes its helpers public for the avatar worker. In `crates/oaiy-studio/src/models/`, `detect.rs` has comment changes and `registry.rs` a small tidy-up, with no change in behaviour. Video jobs that report loading and chunks now move the progress bar (`crates/oaiy-studio/src/media/mod.rs`).

**The page (`examples/avatar-studio/`).**
- `index.html`, `app.js`, `style.css` and `transport.js` (calls to OAIY) make up Avatar Studio: upload or generate a portrait, create an avatar, talk to it, chat through it and export it.
- `pack-player.js` draws packs, `avatar-micro-player.js` draws `.avm` files and animates a plain photo without the GPU, `speech-motion.js` and `speech-blink.js` smooth the mouth and add blinks, `audio-player.js` plays streamed sound, and `tts-engine.js` speaks in the browser with the files in `tts/` (`tts.js`, `tts.wasm`, `overlays/neural.ttsn`, `overlays/male.ttso`, `overlays/female.ttso`, `LICENSE`).
- `embed/oaiy-avatar-embed.js` is an `<oaiy-avatar>` element for any website, with a sample page in `embed/index.html`. The Embed tab exports a ZIP that needs neither OAIY nor a GPU.
- `manifest.json`, `permission.json` and `icon.svg` make it a SoftN app. `serve-softn.mjs` runs it in the SoftN container for development. `README.md` covers all of this.

**GPU kernels (`crates/ggml-rs/src/chain.rs`, `crates/ggml-rs-wgpu`).**
- New operations: attention over packed half-precision queries and keys, matrix products on input packed in advance, combined normalise, modulate and gate steps, a combined query, key and value step, batched 3x3 convolutions, causal 3x3x3 convolutions, strided 1-D convolutions, and video upsampling. On a card without cooperative-matrix support the avatar worker uses slower operations. The code is in `src/chain/` (`attention.rs`, `conv.rs`, `device.rs`, `matmul.rs`, `ops.rs`), `src/chain/kernels/` (`attention.rs`, `attention_coop.rs`, `basic.rs`, `image.rs`, `media.rs`) and `src/quant/shaders/coop.rs`.
- `with_pin_overflow` (`src/lib.rs`, `src/quant/stream.rs`) keeps weights past the set budget in pinned host memory and copies them to the card as they are needed. LongCat's low-memory mode uses it, with a budget of 3,250 MB unless `OAIY_LONGCAT_VRAM_BUDGET_MB` says otherwise.
- **These also run in models OAIY already had**: a new Q4_0 matrix kernel, a new layer-norm kernel and a new kernel for full attention with 128-wide heads (all three only on cards with 32-lane subgroups), a faster SwiGLU step, and a changed work order in grouped attention. `OAIY_Q4_0_SG=0` turns off the matrix kernel and `OAIY_ATTENTION_FULL64=0` the attention kernel. The others have no switch.

### Fixes on top

**Giving the GPU back (`plugins/avatar/src/oaiy-avatar-plugin/src/engine.rs`, `api.rs`, `main.rs`).**
- The GPU is free again after a pack, whether it worked or not (unless the request sets `unload_gpu_after_bake` to `false`), after a clip, and when a model does not load or the worker dies. Otherwise an unused worker is ended after 300 seconds. Before, it kept the GPU.
- When OAIY asks the plugin to let go and it cannot, it says why within about 0.3 seconds. When it can, the worker gets up to 3 seconds to close. `POST /unload` answers 409 while a pack, clip or live session needs the GPU.
- Stopping the plugin ends the worker, even in the middle of making a pack.
- A clip closes the loaded worker first, so the model is not on the card twice, and is refused with 409 while a live session runs. Two sessions started together leave one.
- Long speech waits for room in the 120-second queue. Before, pieces were lost.

**Streamed speech and the rest of the GPU (`crates/oaiy-studio/src/media/mod.rs`, `media/speech.rs`).**
- A streamed line takes a turn on the media GPU (`Media::speech_turn`). It streams only when no media job, chat, language model or pinned picture model has that GPU. Otherwise the queued job speaks it.
- Chats and media jobs wait for a line that is being made, and a waiting chat goes before the next line. The GPU is free once the line is made, not once it has been heard.
- The speech worker is let go when a language model or job starts there, when OAIY is asked to free memory, and after `media.keep_minutes` (2 unless set) without a line. Starting it lets the kept picture worker and plugins that can unload go first.
- Speech with a `device` of its own, under `media.speech` or on the speech model, does not take turns when that GPU is another one than `media.device`.
- `media.llm_policy` is an existing setting that now also decides whether speech takes turns with the language model. `auto` does so only when the model is on the same GPU, `pause_llm` always, and `coexist` never; a pinned language model is never paused either. With `coexist`, speech streams beside the model, at the risk of running out of GPU memory. Media jobs and speech take turns under all three.
- The avatar plugin reads the same setting when it asks for the GPU, and asks OAIY to pause the language model or to let it run beside the avatar.
- Stopping the studio waits at most 3 seconds for a line, then ends the worker.
- A speech model that does not load now answers 503 instead of 400, and its worker is not kept.

**Streamed speech follows the same rules as speech to a file.**
- Voice, language, seed, input length and `max_seconds` are handled the same way, and an unknown voice is an error. A voice made again under the same name is used at once (`crates/oaiy-media/src/tts/realtime.rs`).
- `voice_audio` together with wav or mp3 output is refused with an explanation. Before, it was spoken in another voice.

**What a caller may send.**
- `portrait`, `references` and `audio` must be in the request itself. A caller can no longer name a file on the computer; only requests OAIY marks as its own may.
- A playlist or text sent as a sound or video is refused (`sound_or_video` in `media/mod.rs`), because FFmpeg would open the files and network shares it names.
- The development ports 1420 and 4830 are not allowed to call the gateway by default (`crates/oaiy-studio/src/config.rs`). `serve-softn.mjs` prints the address to add to `gateway.cors_origins`.
- A route in the settings file whose target this version does not know, such as one from a later version, is taken out of the file and the rest is kept. The whole file used to be refused. Each route taken out is named on the error output, with the targets that are allowed.

**Making and deleting avatars in the page (`examples/avatar-studio/pack-actions.js`, `app.js`).**
- A lost connection no longer ends the making of an avatar. The page shows "Reconnecting to OAIY…" and tries for 30 seconds, and a reloaded page finds the avatar still being made.
- Cancel (`DELETE /packs/jobs/{id}`) stops it and saves nothing; a job that has already ended answers 409. The bar shows the stage and the time so far instead of a made-up percentage.
- Deleting an avatar takes two presses: "Delete?" stays for 4 seconds, and a double click or a held Enter does not count.

### Tests

- `app/tests/unit/appointment.test.ts` and `dogWalk.test.ts` are new, and `calls.test.ts` covers the live desks, request-only desks, orders and spoken dates.
- `crates/oaiy-studio` tests streamed speech against a stand-in worker script: turns with chats, jobs and language models, slow listeners, stopping and refused playlists. It also has new settings tests. `crates/oaiy-media` tests a remade voice.
- `crates/ggml-rs-wgpu/src/chain/tests/` compares the new kernels with reference results (`q4_0_coop_sg_fused_x16_and_batched_vae_ops_match_reference`, `vidu_fused_dit_and_causal_conv3d_match_reference`).
- `platform/desktop/src-tauri/src/plugin_engines.rs` has a new test that the manifest loads, adds only avatar models and leaves only the page open. `voice/engines.rs` tests the phone numbers.
- The plugin has `lifecycle_tests.rs`, which uses `examples/stub-avatar-worker.rs` in place of the worker. Run the whole `cargo test --manifest-path plugins/avatar/src/Cargo.toml --workspace --locked`: naming a single test does not build the stand-in.
- The page has four Node tests (`node --test examples/avatar-studio/tests/*.test.mjs`), `browser_packs.py` (Playwright and a stand-in gateway) and `browser_smoke.py` (needs a built studio and the ZIP).

### Known limits

- The new tests of the plugin and of streamed speech use stand-ins. None of them loads an avatar model or Qwen3-TTS.
- The kernels listed under "GPU kernels" also change how existing models run. Check those models' output and speed after joining this branch.
- The build script is for Windows. On other systems the README gives commands for the worker only.
- The programs and `plugins/avatar/ui/` are not in git. After any change to the source or the page, run the build script again so that they match.
- Creating a pack ends a live session that uses the GPU. A clip is refused instead.
- When speech shares a GPU with the language model under `auto` or `pause_llm`, each avatar chat sentence is a queued job that pauses the model, so speech starts later. Use another GPU or `coexist` to avoid it.
- A voice cloned from a recording works only as `pcm` at speed 1.0 and only while the GPU is free. While the GPU is in use the answer is 503.
- A route with a mistyped target is also taken out of the settings file, and its address then answers 404. Only the error output says so.
- A live session with a page or stream still connected never times out, and it refuses when OAIY asks for the GPU. One left without a viewer ends after `idle_timeout_secs`, and the worker is unloaded `worker_idle_unload_secs` after that, so with the defaults the GPU can be held for about ten minutes.
- A settings file already saved by a development build of this branch (`origins_version` 7) keeps ports 1420 and 4830 in `gateway.cors_origins` until they are removed by hand.
- Packs made before keep their old frames. Make them again to get the better mouth matching.
- `docs/SPEECH.md` and `docs/STUDIO.md` do not describe streamed speech yet.

**Original merge notes.** The common base is `8bb7de27`.
- `platform/desktop/src-tauri/src/voice/engines.rs` differs on both sides. This branch adds only `speech_input`, its use in `prepare` and `speak`, and one test. `main` adds the Lightweight voice: a worker that reports `x-oaiy-voice-backend: cpu` or a local lightweight engine is asked for the preset voice "Serena", `call_voice_info` reports the call's voice, a lightweight service that does not start is given up after 30 seconds, or at once when it has exited, and there are two tests. Keep both.
- The other files that this branch and `main` both changed since then are `app/src/agent/agent.ts`, `app/src/appointment.ts`, `app/src/dogWalk.ts`, `app/src/liveBooking.ts`, `app/src/main.ts`, `app/src/sessions.ts`, `app/src/ui/chat/tools.ts`, and the tests `appointment.test.ts`, `calls.test.ts` and `dogWalk.test.ts` in `app/tests/unit/`. All are identical in `main` at `0e36a6fc` except `app/src/main.ts`, where `main` has more; take `main`'s copy. Git joins the two without a conflict; the result has not been built.
- The branch `improve-agent-flows` holds everything in `main` and also changed `crates/oaiy-studio/src/api/gateway.rs`, `lib.rs`, `media/mod.rs`, `media/speech.rs` and `docs/PLUGINS.md`. At `8eaa6edc` git reports conflicts in `app/src/agent/agent.ts`, `app/src/main.ts` and `media/speech.rs`. Take that branch's side in the first two; in `speech.rs` keep this branch's tests. `sound_or_video` is in both.
