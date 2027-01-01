import { useEffect, useRef, useState } from 'react';
import { Bot, Cpu, ExternalLink, Loader2, RotateCw, TriangleAlert, Workflow } from 'lucide-react';
import { engines, isTauri, tauriInvoke, type EnginesStatus } from './api';
import { CopyButton } from './RunParts';
import { SERVER_PAGE } from './serverPage';

const NAME = { agent: 'The Agent', flows: 'The flow editor', engines: 'Engines' } as const;
type Page = keyof typeof NAME;

/** The engines of a server have a page of their own, at an address only the server itself answers: reached over SSH. */
export function ServerEngines() {
  const [now, setNow] = useState<EnginesStatus | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  /** Opened, and the browser would not open a new tab: the address to press. */
  const [address, setAddress] = useState<string | null>(null);
  const failed = (e: unknown) => setProblem(e instanceof Error ? e.message : String(e));
  useEffect(() => void engines.status().then(setNow, failed), []);
  const port = (url: string | null | undefined, usual: number) => Number(url && new URL(url).port) || usual;
  const [page, api] = [port(now?.uiUrl, 7860), port(now?.gatewayUrl, 8080)];
  const ssh = window.location.hostname === 'dash.oaiy.localhost';
  const server = ssh ? '<server>' : window.location.hostname;
  // (the dashboard came through SSH at a port so much above the server's, as the computer it is open on may have an OAIY
  // of its own at the usual ones: the other two are looked for as much above theirs)
  const shift = ssh && now?.apiPort ? Number(window.location.port || 80) - now.apiPort : 0;
  const here = (p: number) => (p + shift > 0 && p + shift < 65536 ? p + shift : p);
  const local = (url: string, p: number) => { const u = new URL(url); u.port = String(here(p)); return u.href.replace(/\/$/, ''); };
  const open = async () => {
    setProblem(null);
    try {
      const url = local((await engines.open()).url, page);
      const tab = window.open(url, '_blank');
      if (tab) tab.opener = null;
      setAddress(tab ? null : url);
    } catch (e) {
      failed(e);
    }
  };
  const modelsAt = now?.gatewayUrl ? `${local(now.gatewayUrl, api)}/v1` : '';
  if (now && !now.running) return <p>The AI engines are not running. The server’s log says why.</p>;
  return (
    <>
      <h2>Engines has a page of its own</h2>
      <p>It opens through SSH. Keep this running on your own computer first:</p>
      <pre><code>ssh -L {here(page)}:127.0.0.1:{page} -L {here(api)}:127.0.0.1:{api} {server}</code></pre>
      {address ? (
        <a className="btn btn-primary" href={address} target="_blank" rel="noopener noreferrer">Open Engines <ExternalLink size={14} aria-hidden /></a>
      ) : (
        <button type="button" className="btn btn-primary" onClick={() => void open()}>Open Engines <ExternalLink size={14} aria-hidden /></button>
      )}
      {problem && <p role="alert">{problem}</p>}
      {now?.gatewayKey && (
        <>
          <h3>Use the models in other programs</h3>
          <p>They work with any program that takes an OpenAI address and key.</p>
          <p>Address <code>{modelsAt}</code> <CopyButton value={modelsAt} label="Copy the address" /></p>
          <p>Key <CopyButton value={now.gatewayKey} label="Copy the key" text="Copy" /></p>
        </>
      )}
    </>
  );
}

/** A dashboard opened in a browser has no native child webviews. Keep the
 * hosted workspace separate from this server and its local data. */
function BrowserPage({ page }: { page: Page }) {
  const Icon = { agent: Bot, flows: Workflow, engines: Cpu }[page];
  const label = { agent: 'Agent', flows: 'Flows', engines: 'Engines' }[page];
  return (
    <div className="embedded-note">
      <Icon size={24} aria-hidden />
      {page === 'engines' && SERVER_PAGE ? (
        <ServerEngines />
      ) : page === 'engines' ? (
        <>
          <h2>Manage engines in OAIY Desktop</h2>
          <p>Open Engines in the desktop app on the computer that runs your models.</p>
        </>
      ) : (
        <>
          <h2>Use {label} on the web</h2>
          <p>The web workspace on oaiy.com is separate from this server. It keeps your work in this browser.</p>
          <a className="btn btn-primary" href={`https://oaiy.com/workspace.html#${page}`} target="_blank" rel="noopener noreferrer">
            Open {label} on oaiy.com <ExternalLink size={14} aria-hidden />
          </a>
        </>
      )}
    </div>
  );
}

/** How often the box is looked at for having moved without a change of size. */
const MOVED_CHECK_MS = 300;

/** A box's place, to a tenth of a pixel, as one string to compare. */
function where(r: DOMRect): string {
  return [r.left, r.top, r.width, r.height].map((n) => n.toFixed(1)).join(' ');
}

/**
 * The page that should show now, and how to lay it again; null while none should (another page of the dashboard's
 * own, or a call ringing). The desktop answers its commands in no set order: a show asked just before the page was
 * left (the first one makes the webview, which takes a while) can be answered after the hide that followed it, and
 * leave the editor over Run history, or one page over the other that was asked for since. A show answered while it is
 * no longer wanted puts that right.
 */
let wanted: { page: string; place: () => void } | null = null;

/**
 * A page OAIY shows beside the sidebar that is not the dashboard's own: the
 * agent (the app), the flow editor or the engines. It is a webview of its own,
 * laid by the Rust side over this element's box (it has to be a top-level page
 * to be cross-origin isolated), so this only measures where that box is and
 * says so whenever it moves or changes size. A section's tab strip sits above
 * the box, so the webview never covers it. Under it, while it opens, the box
 * says it is opening.
 */
export default function EmbeddedPage({ page, covered = false }: { page: Page; covered?: boolean }) {
  const box = useRef<HTMLDivElement>(null);
  const [problem, setProblem] = useState<string | null>(null);

  useEffect(() => {
    setProblem(null);
  }, [page]);

  useEffect(() => {
    const el = box.current;
    if (!el || !isTauri()) return;
    // (something the webview would cover is showing, a call ringing: taken away until it is gone)
    if (covered) {
      wanted = null;
      void tauriInvoke('hide_embedded').catch(() => {});
      return;
    }
    let frame = 0;
    let told = '';
    const place = () => {
      cancelAnimationFrame(frame);
      frame = requestAnimationFrame(() => {
        const r = el.getBoundingClientRect();
        told = where(r);
        // `seen` is for the desktop's log: what this page saw as it measured.
        const seen = { width: window.innerWidth, height: window.innerHeight, scrollX: window.scrollX, scrollY: window.scrollY, ratio: window.devicePixelRatio };
        tauriInvoke('show_embedded', { page, x: r.left, y: r.top, width: r.width, height: r.height, seen }).then(
          () => {
            // (answered after this page was left: hidden again, or the page wanted now laid again over it)
            if (wanted === mine) setProblem(null);
            else if (wanted) wanted.place();
            else void tauriInvoke('hide_embedded').catch(() => {});
          },
          (e: unknown) => {
            if (wanted === mine) setProblem(e instanceof Error ? e.message : String(e));
          },
        );
      });
    };
    const mine = { page, place: () => { told = ''; place(); } };
    wanted = mine;
    place();
    const watch = new ResizeObserver(place);
    watch.observe(el);
    window.addEventListener('resize', place);
    // A box that moves without changing size (what is above it grew while the page could not shrink, or the page
    // was scrolled under it) is told by neither of those, and the webview would stay where the box was, over
    // what is now there. So where the box is gets looked at now and then, and said again when it is not where
    // the webview was laid.
    const moved = window.setInterval(() => {
      if (told && where(el.getBoundingClientRect()) !== told) place();
    }, MOVED_CHECK_MS);
    return () => {
      cancelAnimationFrame(frame);
      watch.disconnect();
      window.clearInterval(moved);
      window.removeEventListener('resize', place);
      if (wanted === mine) wanted = null;
      void tauriInvoke('hide_embedded').catch(() => {});
    };
  }, [page, covered]);

  return (
    <div ref={box} className="embedded-page" aria-label={NAME[page]}>
      {covered ? null : !isTauri() ? (
        <BrowserPage page={page} />
      ) : problem ? (
        <div className="embedded-note" role="alert">
          <TriangleAlert size={24} aria-hidden />
          <h2>Couldn’t open {NAME[page].replace(/^The /, 'the ')}</h2>
          <p>{problem}</p>
          <button type="button" className="btn" onClick={() => {
            if (wanted?.page !== page) return;
            setProblem(null);
            wanted.place();
          }}>
            <RotateCw size={14} /> Try again
          </button>
        </div>
      ) : (
        <p className="embedded-opening" aria-hidden>
          <Loader2 size={15} className="spin" /> Opening {NAME[page].replace(/^The /, 'the ')}…
        </p>
      )}
    </div>
  );
}
