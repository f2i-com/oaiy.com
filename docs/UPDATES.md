# Updates

How OAIY Desktop finds a newer release, gets it, checks it and installs it, and what it
never does. For how a release is made, see [RELEASING.md](RELEASING.md).

## The policy

**Notify, download when asked, install when idle and only when the owner presses the
button.** In order:

1. OAIY **looks** for a newer release: a little after it starts (90 seconds), then once a
   day, when Settings or the tray asks ("Check for updates"), and never more than once every
   30 seconds however it is asked. The daily look can be switched off in Settings; a check
   asked for by hand works either way. It is one small request to
   `github.com/f2i-com/oaiy.com/releases/latest/download/latest.json`, which says which
   version is current. The request OAIY makes itself carries no identifier of this computer
   or its owner (only a user agent that names OAIY). The updater plugin makes its own request for
   the feed when a newer version is found, and its own for the installer, and those carry the
   plugin's user agent, not OAIY's (nothing else is added). Like any request they show GitHub the
   computer's network address.
2. If there is a newer version, OAIY **says so**: a banner on the Overview (dismissible until
   the version after that one) and Settings → About and updates, with its notes.
3. **Download** is a button. OAIY fetches the installer and checks its signature (below). A
   download that does not verify is thrown away and never becomes installable.
4. **Restart to update** is a button, and it is off while anything is in the way (below). It
   names each reason beside it. Pressed, OAIY saves the Agent's work, stops what it runs,
   hands the installer the verified bytes, and opens again by itself.

Nothing installs by itself, at any hour. A restart takes a minute or so (the model and the
voice load again), and OAIY answers no call or text meanwhile: the decision to press the
button, and when, is the owner's. A download waits in memory until then; restarting OAIY
first forgets it and it is downloaded again. A check meanwhile keeps it while it can still be
installed: a newer release that has no entry for this platform yet (a Mac's comes a little after
the release, below) leaves the download ready, and the note beside it says the newer one is coming.

## What can update itself

| Install | Updates from inside OAIY? |
|---|---|
| Windows, the NSIS `setup.exe` (per user, `%LOCALAPPDATA%\OAIY`) | Yes. Installed passively (a progress bar, no prompts, no administrator rights), and OAIY opens again with the arguments it had (a start in the tray stays in the tray). |
| Linux, the AppImage | Yes. The AppImage file is replaced and OAIY restarts. |
| Windows, the MSI (machine-wide) | **No: a manual download.** The MSI is another kind of install of the same product; the update is the NSIS installer, and running it over an MSI install would leave two. Settings says so and links the releases page. |
| Linux, `.deb` or `.rpm` | No: a manual download, for the same reason (the feed carries the AppImage). |
| macOS (Apple silicon), the app from the release's disk image, in Applications or another folder of the Mac's own disk | Yes, from the first release after 0.1.8 on (below). The app is replaced where it is and OAIY restarts. |
| macOS, the app in a folder this Mac user cannot change (Applications, for a user who is not an administrator), or an app that belongs to another user | No: Settings says so, before anything is downloaded or stopped, and names the disk image instead (Finder asks for the administrator's password there, while OAIY keeps running). The updater could replace it only by asking macOS for an administrator's password with OAIY already stopped, its calls down for as long as the dialog is open, and then, as root, removing the old app before it moves the new one in. |
| macOS, the app still in its disk image, on another disk, or opened where it was downloaded | No, until it is dragged to Applications and opened from there: the update is put in place through the Mac's own disk, and the other two are read-only. Settings says which. |
| macOS, an app moved since it was opened, or at a path with a quote, a backslash or a control character in it | No. A moved app: quit OAIY and open it again (the updater replaces the app at the path it was opened from). Such a path: rename OAIY, or move it to a folder whose path has none of those characters (the updater writes the path into a script that those characters break; `/Applications/OAIY's.app` is in Applications already, and only needs its name changed). |
| A build of one's own (a version with a suffix: `0.1.9-mac.3`, built on top of 0.1.9) | Only to a release newer than the one it was built on (0.1.10, not 0.1.9): a release is always `N.N.N`, so a suffix means the code after that release, and 0.1.9 would put older code in its place. Settings says so ("This is a local build of 0.1.9"). The same on every platform. The Mac build names a test build after the newest release, and refuses one named after any other ([RELEASING.md](RELEASING.md#a-macs-image)). |
| A development build (`tauri dev`, `cargo run`) | No: there is no installed copy to replace. |
| An Intel Mac | No release is built. The status says so as `noRelease: true` (beside the reason in words), and Settings, which goes by it, neither calls the copy up to date nor offers the releases page. |
| The headless `oaiy-server` | No: it **only reports** that a newer release exists (see below). |

**The first release that carries the updater has to be installed by hand, by everyone.** Only a
copy that already contains the updater can update itself, and no copy from before it does: the
0.0.x releases and every earlier build have no way to look for, let alone install, a newer OAIY.
So 0.1.0, the first release with the updater in it, is a download from the releases page for
everyone (the setup.exe on Windows, the AppImage on Linux; an install of 0.0.x has to be
uninstalled first, see [RELEASING.md](RELEASING.md#installing-a-release)), and only from the copy
of 0.1.0 on is an update offered. No release can change that: there is no code in an older copy
to change.

**The same holds on a Mac, from a later release.** OAIY 0.1.8 and every earlier copy for a Mac
cannot update itself (they say "There is no release of OAIY for this kind of computer"), whatever
a feed says. The first release after 0.1.8 is installed from its disk image by hand, over the
app (drag it to Applications and replace it; the data stays), and from that copy on a Mac is
offered its updates like the others.

**A Mac's update comes a little after the release.** The release's own workflow writes the feed
before the Mac's image exists; the image is made and notarised afterwards, and the Mac update
workflow then packs the app out of it, signs it and adds the Mac to the feed
([RELEASING.md](RELEASING.md#a-macs-update)). Until it has, a Mac that checks finds the newer
version and is told that its update for a Mac is not out yet, with the releases page beside it
for the disk image; a check later finds the update.

Only what OAIY itself ships is updated: with the app, the engines its installer carries
(`resources/engines`: `oaiy-llm-server-webgpu`, `oaiy-media` and, after 0.1.7, `oaiy-voice`).
A build of one's own put beside the program is not, plugins are installed from a folder or an
archive, and models are downloaded on use; an update of the desktop leaves all of them, and OAIY's data
(its data folder, `%APPDATA%\com.oaiy.app` by default, and the Agent's projects and chats in
the window's own storage), where they are.

## What blocks an install

Each of these keeps "Restart to update" off, by itself, and is shown in words next to it:

- **A live phone call**, from two sources, both asked afresh when the button is pressed:
  - *OAIY's own line*: a call that reaches OAIY's realtime stream (what the call hub counts).
  - *The phone plugins*: OAIY asks EVERY running plugin that provides the phone module (the
    plugins' own claims say which; nothing in this check knows a plugin by name), whether or not
    OAIY's phone module is on and whether or not the plugin is the one OAIY chose (a second
    plugin that claims the phone, or one turned off in Plugins that still runs, can hold a call
    the others know nothing of). It asks by a read-only connector command (`call.switchboard`,
    else `call.current`) whether a call is ringing, on the line, waiting or on hold. That is what
    sees a call a plugin runs through its own speech pipeline, screens or holds, which never
    reaches OAIY's own line. Each plugin has 3 seconds to answer. Any call blocks. **A phone
    plugin that is running and does not answer, answers with an error, or answers something OAIY
    cannot read blocks the install** ("can't tell whether a call is live"), and so does one
    that declares neither command or is still starting, one whose process is alive though the
    registry marks it stopped or turned off (an update stops what has a process, so it is not
    taken for gone), one whose connector another plugin also declares (a request reaches only
    one of them, so the other cannot be asked), and one that names the phone module but lacks a
    command OAIY needs of a provider (OAIY has switched the module off for it and has no
    connector to ask it through, but it may still hold a call: the message says which command is
    missing); stopping that plugin (Connections, Plugins, Stop: the message says it) lets it
    through, as does a plugin that is not running at all. **A phone plugin that is running with no
    radio attached, or paused because consent has not been given, is such a case, and this is kept as
    designed**: it answers `call.switchboard` (the command OAIY asks first) with an error, since
    the command needs the radio (`call.current` would answer "no call" with `radio.paused` under
    consent, but errors with no dongle, and OAIY does not fall back to it once the first has
    failed), so the install waits until the plugin is stopped, or the radio is back.
  - Not checked: a call the phone plugin does not report through those commands, and a call
    on a phone or line OAIY has no plugin for. OAIY cannot wait for what it cannot see.
- **A task the Agent is working on for a flow** (one given to it and not yet answered).
- **A model or file download** (queued or running, OAIY's or the engines'); a paused one
  resumes after the update.
- **The engines making media** (a picture, video, song or 3D model). The engines are asked at
  their control pages, and a studio that is running and does not answer within 2 seconds, or
  answers something OAIY cannot read, is not taken for idle: the install waits ("can't tell
  whether the engines are busy"), because a studio too busy to answer is the one whose work a
  restart would throw away. Nothing listening at all (the studio is not running) is nothing to
  wait for. The decision to install asks afresh, not from the answer kept for the status.
- **Something installing**: a service, Python, Node or a plugin.
- **The data folder being moved.**
- **OAIY having started less than two minutes ago**, or not yet knowing what it is doing.

The reasons above other than the last are one decision (`update::blockers::work_blockers`), and a
backup or a restore asks the same one, from the same sources: whatever keeps "Restart to update" off
keeps "Create backup" and "Restart to finish restoring" off (see [BACKUP.md](BACKUP.md)). Only the
last is the update's own. A restore that was prepared in Settings, Backup and restore is applied by whichever
restart comes first, the one that installs an update included ([BACKUP.md](BACKUP.md#restoring)).

The blockers are looked at when the button is pressed, and again right before anything is
stopped (saving the Agent's work takes a few seconds, and a call may have begun). The
second look asks every source afresh, the phone plugins included: what the status showed a few
seconds ago is never the answer to "is it safe now". And the calls are looked at a third time,
from their sources alone (OAIY's own line and the phone plugins, asked afresh), right before
the plugins are stopped: the stops before it (the engines, the script host) take seconds, the
plugins are what holds the phone, and stopping them is what would end a call. If a call has
begun by then, or a phone plugin can no longer say, what was stopped is started again and
the update is back to "ready" with its download, nothing installed.

What is left after that look is not an instant but a few seconds: stopping the plugins is
graceful. OAIY tells each plugin to shut down and waits for it to exit, up to 5 seconds
(`SHUTDOWN_GRACE`) each and one after another, before it kills one that has not, and the plugin
keeps running meanwhile. **A call that begins in that window is not looked for again**: a
plugin can still ring, or accept a call it was asked for a moment before (a dial that was
accepted just before the look may not yet show as a call in what the plugin reports), and the shutdown
then ends it. Closing that window needs the plugin's help, a command that makes it refuse new
calls (and say when the last one has ended) before OAIY stops it; that is a follow-up for the
phone plugin (see "Not yet").

What OAIY cannot see, it cannot wait for: a conversation the person is having in the Agent
page right now is not a task the desktop knows about. "Restart to update" asks the Agent to
save, and ends its turn, as quitting does.

## The install, in order

1. The update and the blockers (nothing is touched if either is wrong). On a Mac this is also
   where the disk is looked at: the app must still be where it was opened, and this Mac user must
   be able to move it and to change the folder it is in. Anything else is refused here, with
   OAIY still running as it was (the status has said it since the last time it was read).
2. The Agent page is asked to save its work (it saves its projects and chat, and reports back
   to the local API); it has five seconds, and the install goes on if it does not answer.
3. The blockers again.
4. Everything OAIY runs is stopped, in the order quitting stops it (the same code: quitting
   and updating share one list): the engines OAIY started, the script host, the plugins, the
   services. The services that were running are written down so the OAIY that opens after
   the update starts them again. Right before the plugins, the calls are looked at once more
   (above); the phone plugins are not moved to the end of the list because that list is
   quitting's too, and its order is the one that lets a phone plugin shut down cleanly before
   anything slow runs.
5. On Windows, what those stops ended is waited for until it has exited, 30 seconds at most in
   all: a service whose process was still there when its stop stopped waiting for it (a quarter of
   a second, so the services are not held up), the media engine's jobs, and an age check a site
   sent, which runs the media engine on its own for up to two minutes (no new one starts once the
   engines are stopped). A process still exiting holds its program's file, and on Windows the
   installer cannot write over it ("Error opening file for writing
   …\resources\engines\oaiy-voice.exe": the voice server, letting go of its speech models on the
   GPU, took longer than that quarter of a second). Past the bound the update goes on, and the log
   says what was still there. A Mac and Linux do not wait: the update replaces the app whole, and
   a program still exiting is in nobody's way. Quitting does not wait: nothing writes over what it
   stopped. A stop ends a service's process only while it is still OAIY's: one that already ended
   (an install kept for its logs, a service that crashed) has given its number back to the system,
   which may have handed it to another program.
   The Windows installer waits too, before it writes any file (`windows/hooks.nsh` beside
   `tauri.conf.json`, the `NSIS_HOOK_PREINSTALL` of Tauri's installer): during an update it tries
   each program in `resources\engines` for writing every half second, 30 seconds at most. It ends
   nothing. A program still in use after that is somebody else's: a server started from OAIY's own
   folder (`oaiy-server.exe`, for an app under development, say), or the engines it runs. Its file
   is renamed to `oaiy-server.exe.in-use-1`, which Windows allows while it runs, and the new one
   takes its place; the running server goes on as it was until it is started again. The installer
   used to stop there with half of its files written. The next install, update or removal deletes
   the old file once nothing uses it. `platform/desktop/scripts/check-installer-hooks.mjs` tries
   all of this with running programs, in the release's Windows job too. It is the new release's
   installer that has the hook, so it also covers an update from an older release.
6. The installer takes the verified bytes. On Windows that starts the installer and ends
   this process; the installer replaces OAIY and opens it again (the old tray icon may stay
   on screen until the mouse passes over it: OAIY does not remove it before the installer is
   started, so that a failed start leaves OAIY as it was). On Linux the AppImage is replaced
   and OAIY restarts through its normal exit. On a Mac the archive is unpacked into the Mac's
   temporary folder, the app is moved aside, the new one is moved into its place and the old one
   removed, and OAIY restarts through its normal exit, starting the program the new app names.
   (Should macOS still refuse the move for a reason step 1 could not see, a protection of its
   own, say, the updater plugin asks for an administrator's password at this point; step 1 is
   there so that this is not the usual way.) The updater plugin is built without its `zip`
   feature: what it adds (a zipped Windows installer, an AppImage packed in a `.tar.gz`) is no
   format a release publishes or OAIY accepts (`update::target`); a Mac's `.app.tar.gz` is
   unpacked whatever the feature says. Without it, `zip` 4.6.1 and its advisories
   (RUSTSEC-2026-0367, -0368, -0369) are gone from the desktop's `Cargo.lock`; the same change
   took `quinn-udp` from 0.5.15 to 0.5.16 for RUSTSEC-2026-0538 (a receive loop that could spin
   after a truncated datagram), and with it the `windows-sys` versions a few crates resolve to.

If a part will not stop, or the installer cannot be STARTED, everything that was stopped is
started again (last stopped, first started) and the update is shown as **failed**, with the
reason in words. OAIY is then running as before. That is all "put back" means. When the hand-off
failed before it changed anything on disk (the Windows installer could not be started; on a
Mac or Linux, the app or the AppImage is the same file it was, by its inode), the download is
kept: the update is back to **ready** with the reason beside it, and "Restart to update" tries
again without fetching it again. A Mac's reason is one sentence in the words of the app
("macOS did not let OAIY replace /Applications/OAIY.app with the new version …, so it is as it
was."), since a Mac has no installer. On Windows the
hand-off starts the installer and the process ends at once, so OAIY never learns how the installer
went: an installer that starts and then fails, or a version that installs and does not work, is
NOT undone (there is no rollback yet: see "Not yet"). Put back is also what follows a panic (an internal error) anywhere
in the sequence: a guard starts again what was stopped, including the part that was in the middle of
stopping, and fails the update, so OAIY is never left half stopped with the update stuck on
"installing". If something could not be started again, the message says which and to quit
OAIY from its tray icon and open it again.

The desktop process is never put in a job object that kills its children when it ends:
the installer it starts would inherit that and be killed with it.

## Trust: what is checked

- **The signature.** Each installer an update can install is signed by the release workflow
  with the updater key (minisign, made by the Tauri CLI). The matching public key is inside
  every OAIY (`plugins.updater.pubkey` in `tauri.conf.json`). The updater plugin checks the
  download against it, and OAIY checks the same bytes again (`update::verify`) before it
  keeps them: only bytes that pass become a `VerifiedPackage`, which is the only thing the
  install step accepts. A signature that does not match, a signature of another key, a
  changed byte, or a signature that is not a signature: the download is discarded and shown
  as failed.
- **What the signature was made for.** A signature proves that the key signed those bytes. It
  does not say which release they belong to, and the version in the feed is only text: a feed
  that announced 9.9.9 with the address and the genuine signature of an OLD installer would
  install an old OAIY as if it were an update. What ties the bytes to a release is the name of
  the file the signature was made for. The Tauri CLI writes it into the signature
  (`file:OAIY_0.1.0_x64-setup.exe`) and the key's signature covers it, so it cannot be edited.
  OAIY refuses the download unless that name (1) ends the way this platform's installer does,
  `-setup.exe` on Windows, `.AppImage` on Linux and `.app.tar.gz` on a Mac, and (2) has the announced version as one
  whole part of it: the parts are what the underscores of the bundler's names separate, so
  `0.1.0` is not found in `10.1.0`, `0.1.05` or `0.1.0-rc.1`. Nothing else of the name is
  looked at, on either platform: not the product name, not the architecture (the AppImage's
  name has changed between Tauri versions, and neither adds to what stops a downgrade). The
  release job signs the installers under the bundler's names (`OAIY_<v>_x64-setup.exe`,
  `OAIY_<v>_amd64.AppImage`) and makes the same check from each `.sig` before it publishes. The
  Mac update workflow signs the Mac's under `OAIY_<v>_aarch64.app.tar.gz`, not the bundler's name
  for such an archive (`OAIY.app.tar.gz`, which has no version), and makes the same check.
- **The address.** The installer must be this project's release asset on `github.com`, over
  https, under the tag `v<version>` (or `<version>`), and named EXACTLY as the release job
  names this platform's installer: `oaiy-desktop-<version>-windows-x64-setup.exe` on Windows,
  `oaiy-desktop-<version>-linux-x86_64.AppImage` on Linux, `oaiy-desktop-<version>-macos-arm64.app.tar.gz`
  on a Mac, with `<version>` the one the feed announced. No other file of the release is taken, and not the other platform's: a Linux
  entry that pointed at the Windows setup would otherwise pass every other check and be written
  over the AppImage. That keeps a feed from sending OAIY elsewhere; it is not what ties the
  bytes to their version (a release can hold any file under any name), which the signature
  does (above).
- **What the file is.** The bytes must start the way this platform's installer does: `MZ` for
  the Windows setup, `\x7fELF` for the AppImage, gzip's `\x1f\x8b` for the Mac's packed app. The
  updater on Windows runs whatever it is given, the one on Linux writes it over the AppImage
  without looking, and the Mac's unpacks it in the app's place, so a file of the wrong kind is not
  a failed update but a program that will not start, put where the working one was. The kind is checked when the download is verified, and again right before the
  installer is handed the bytes, together with the version and the platform (`update::verify`,
  `check_for_hand_off`).
- **On a Mac, what macOS checks.** The packed app is the app out of the release's notarised disk
  image, with its notarisation ticket stapled to it. Before it is signed, the Mac update workflow
  unpacks it the way the updater does and has Gatekeeper accept the result as notarised by Apple
  (the archive carries no extended attributes or `._` files, which would break the app's sealed
  signature). An update OAIY downloads itself is not marked as downloaded from the internet, so
  macOS does not ask before the new version opens.
- **The feed.** At most 256 KiB, counted as it arrives; https only, redirects too (GitHub
  sends the request through two); every field checked; a version that is lower or equal is
  never an update, and neither is one that is not a version. A running version with a suffix
  (`0.1.9-mac.3`, a build of one's own) is held to the release it was built on: only a release
  above 0.1.9 is newer than it (`update::version`, which the plugin is given as its comparator
  too). A platform the feed has nothing for is "no update for this platform", not an error.
- **The updater plugin's own reads.** The plugin reads the feed a second time, and downloads the
  installer, with a client of its own. It follows redirects by the same rule as OAIY's own read
  (only to https, at most five: OAIY gives the plugin's client that policy). What it cannot be
  given is the byte cap: the plugin offers no way to cap the size of the feed it reads, so that
  read is bounded in time (20 seconds) and not in size, while OAIY's own read counts every byte
  of the feed; the installer is capped at 1 GiB as it arrives, and its signature is checked
  whatever the feed says. (A development build reading a stub feed over http is not held to the
  https rule, as OAIY's own read is not.)
- **Who may ask.** Installing, downloading and checking are commands of the dashboard's own
  window (its webview is labelled `main`), and nothing else. The Agent, the flow editor and
  the engines' page are webviews of the same window and are refused; a web page is not a
  webview of OAIY at all. None of the three takes an address, a path or a version, and no
  webview is granted the updater plugin's own commands. `POST /api/update/check` is a
  privileged route (OAIY's own window or the token) and only ever reads the feed OAIY was built
  with. The feed's address cannot be changed by a request or a setting. A debug build (never a
  release build) reads one from the environment variable `OAIY_UPDATE_FEED`, for testing
  against a local stub.

What the installers are **not** is signed for Windows: they carry no Authenticode
certificate, so SmartScreen warns on a first download (RELEASING.md). That is separate from
the update signature above, which OAIY checks and Windows does not.

## The headless server

`oaiy-server` never downloads or replaces itself: it runs as an unprivileged user under a
hardened unit and has nothing to replace itself with. It **reports** a newer release:

```sh
curl -s -H "Authorization: Bearer $OAIY_SERVER_TOKEN" http://127.0.0.1:17972/api/update/status   # system.read: the token has it (see below)
curl -s -X POST -H "Authorization: Bearer $OAIY_SERVER_TOKEN" http://127.0.0.1:17972/api/update/check
```

The status says `currentVersion`, `latestVersion`, `notes`, when it last looked, and
`canAutoUpdate: false` with the reason. The server looks only when asked (there is no daily
check); the check is limited to one in 30 seconds.

The status is **open, like `/api/health`, on a server built without the web login. On the web build (which is what the
release ships) it is a read of the scope `system.read`**, as it is on the desktop: the status says in words whether a call
is live (the blockers of "Restart to update"), which is not for a stranger. `OAIY_SERVER_TOKEN` has that scope, so the
commands above work with the token; a caller with no credential gets `401 auth_required`, and `401 setup_required` until an
owner has been made with `oaiy-server auth init`. What else the token can and cannot reach on the web build is in
[the desktop guide](../platform/desktop/README.md#a-token-only-install-on-the-web-build).

To upgrade one, by hand, keeping each version in a directory of its own so that going back
is one command (the archive has `resources/` beside the server, and needs them there):

```sh
new=0.2.0
cd /tmp
curl -fLO https://github.com/f2i-com/oaiy.com/releases/download/v$new/oaiy-server-$new-linux-x86_64.tar.gz
curl -fLO https://github.com/f2i-com/oaiy.com/releases/download/v$new/SHA256SUMS.txt
grep " oaiy-server-$new-linux-x86_64.tar.gz\$" SHA256SUMS.txt | sha256sum -c -
sudo mkdir /opt/oaiy-server/$new
sudo tar -C /opt/oaiy-server/$new -xzf oaiy-server-$new-linux-x86_64.tar.gz
sudo ln -sfn /opt/oaiy-server/$new /opt/oaiy-server/current
sudo systemctl restart oaiy-server
curl -s http://127.0.0.1:17972/api/health                    # "version" is the new one
```

The first time, point the unit at the link instead of `/usr/local/bin`
(`sudo systemctl edit oaiy-server`, then `ExecStart=` and `ExecStartPre=` to clear them, followed by
`ExecStart=/opt/oaiy-server/current/oaiy-server` and `ExecStartPre=/opt/oaiy-server/current/oaiy-server check`;
also symlink `/usr/local/bin/oaiy-server` to `/opt/oaiy-server/current/oaiy-server` or set
`OAIYCTL_SERVER=/opt/oaiy-server/current/oaiy-server` so `oaiyctl` runs the same binary). To go back:
`sudo ln -sfn /opt/oaiy-server/<the old version> /opt/oaiy-server/current && sudo systemctl restart oaiy-server`.
`SHA256SUMS.txt` is the release's own list; `latest.json` and the `.sig` files are in it too.
The data (`/var/lib/oaiy`) is not in the version directory and is untouched. Restarting stops
the server's services and plugins (SIGTERM stops them cleanly); do it when nothing is running
that should not be interrupted.

A Windows headless install (`oaiy-server-<v>-windows-x64.zip`) is upgraded the same way:
stop it, unzip the new one into a new folder beside the old, start that.

## The key and its custody

Every update is signed with one minisign key. Its **public** half is in `tauri.conf.json`
and in every installed OAIY. Its **private** half and password are in these places and no
others: the two secrets of the `release` GitHub environment (`TAURI_SIGNING_PRIVATE_KEY`,
`TAURI_SIGNING_PRIVATE_KEY_PASSWORD`); an offline copy in the owner's password manager; and,
until the owner deletes them, the two files on the machine that made the key
(`C:\Users\<you>\.oaiy-signing`, outside every repository, with a README). Not in a repository,
not in an artifact, not in a log. The environment's secrets are read by two jobs, each called `sign`, on a tag, in a
protected environment (RELEASING.md): release.yml's, which only signs the two installers, and mac-update.yml's, which
only signs the Mac's packed app. The builds are given none. A
release without the secrets fails in that job, and a release whose signatures do not verify
against the public key in `tauri.conf.json` (the secrets belong to another key) stops before it
is published.
[RELEASING.md](RELEASING.md#the-updater-key) says how the secrets are set.

**If the private key is lost**, no one can sign an update that installed copies accept, and
they cannot be told to trust another key: they trust only the key they carry. The way out is
a new key: make a keypair (`npx tauri signer generate`), put the new public key in
`tauri.conf.json`, set the two secrets to the new private key and password, and release a
new version. **Installed copies cannot verify that release, so people install it by hand**
from the releases page (the installer runs over the old install and keeps their data); from
then on the copies update themselves again. If the old key is still held, a "bridge" release
signed with it, carrying the new public key, moves installed copies over without anyone
doing anything: publish that first, then a release signed with the new key.

**If the key leaks**, do the same at once: whoever holds it can sign code every installed
OAIY would accept. Rotate it, and tell people to install the new release by hand.

## Not yet

- **An idle but paused phone plugin holds an update back.** Aokie should answer
  `call.switchboard` with an empty view when consent pauses it (as `call.current` already does),
  so an idle paused plugin does not hold an update back. Stopping a plugin is not disabling it:
  it autostarts again after the relaunch (only a plugin turned off in Plugins does not), so stop
  it for the update and it is running again afterwards.
- **A refusal of new calls before the plugins stop.** The last look for a call is followed by the
  plugins' graceful shutdown, up to 5 seconds for each plugin, one after another (above), and a call
  that begins in that time is not looked for again. It needs a command of the phone plugin's
  own that makes it refuse new calls, and answers when the last one has ended; OAIY would send it
  after the last look and stop the plugin when it says it is idle. Follow-up for the phone plugin
  (Aokie), and then for OAIY to use it.
- **A stop that never returns.** Each thing OAIY stops has its own limits (the engines' shutdown,
  the services' kill timeouts), but a part that hangs inside its stop for ever would hang the
  update with it: the sequence does not put a time limit of its own on a part, because giving
  up on one that is still running and starting the others again would race it. If it ever
  happens, quit OAIY from its tray icon.
- **Rollback.** An install that could not START is put back (above), but an installer that starts
  and then fails, and a version that installs and does not work, are not: the previous installer is
  not kept, and on Windows OAIY does not even see how the installer went. The design: keep the last
  installer under `<data>/updates`, mark the first launch after an update, and offer
  "Reinstall the previous version" when that launch does not come up healthy.
- **A quiet-hours window** to install in. The owner presses the button; nothing picks a time.
- **`requireSignedVersion`** (the updater plugin can insist that a signature carries a
  `version:` field of its own): the Tauri CLI in this repository (2.11) writes none, only
  `timestamp:` and `file:`, so it is off: turned on, every release would be refused. The
  version is tied to the signature by the name of the file it was made for (see "What the
  signature was made for"). OAIY already refuses a signature whose `version:` field, if it has
  one, is not the announced version. Should a later CLI write the field, check a built
  signature for it, then turn this on.
- **A beta channel**, **Authenticode signing**, **an Intel Mac**, updates of the engines and of
  plugins.
- **A Mac update from the release's own workflow.** The Mac's entry is added to the feed after the
  release is published, by a run of its own (above). Building the Mac's image in `release.yml`
  would make one feed at once, but needs the environment `mac-signing` to take runs on tags.
