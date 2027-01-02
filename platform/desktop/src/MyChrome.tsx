import { useEffect, useRef, useState } from 'react';
import { Check, Loader2, TriangleAlert } from 'lucide-react';
import { agentWeb, type AgentWeb } from './api';
import { CopyButton } from './RunParts';
import { errorText } from './SetupParts';
import './myChrome.css';

/** How often it is looked whether Chrome has joined, while the steps are on the screen. */
const LOOK_EVERY = 2500;

/**
 * The person's own Chrome for the Agent: whether it is connected, or how to connect it. Loading the extension and pasting
 * the code are theirs to do, in Chrome. The code is shown once, as it is made.
 */
export function MyChrome({ chrome, onChange }: { chrome: NonNullable<AgentWeb['chrome']>; onChange: (web: AgentWeb) => void }) {
  const [code, setCode] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const told = useRef(onChange);
  told.current = onChange;
  const { joined } = chrome;

  useEffect(() => {
    let here = true;
    const timer = window.setInterval(() => {
      agentWeb.get().then((w) => here && w && told.current(w)).catch(() => undefined);
    }, joined ? LOOK_EVERY * 4 : LOOK_EVERY);
    return () => {
      here = false;
      window.clearInterval(timer);
    };
  }, [joined]);
  useEffect(() => {
    if (joined) setCode('');
  }, [joined]);

  const act = async (what: () => Promise<void>) => {
    setBusy(true);
    setError(null);
    try {
      await what();
    } catch (e) {
      setError(errorText(e));
    } finally {
      setBusy(false);
    }
  };
  const newCode = () => act(async () => setCode((await agentWeb.chromeCode()).code));
  const disconnect = () => act(async () => onChange(await agentWeb.forgetChrome()));

  return (
    <div className="my-chrome">
      {joined ? (
        <p className="my-chrome-state">
          <span className="setup-ok">
            <Check size={13} /> Connected to {joined}
          </span>
          <button type="button" className="btn-tiny" disabled={busy} onClick={() => void disconnect()}>
            Disconnect
          </button>
        </p>
      ) : (
        <>
          {chrome.code && !code && <p className="form-hint">Chrome is not connected now. Open it, or set it up again:</p>}
          <ol>
            <li>
              In Chrome, open <code>chrome://extensions</code>
              <CopyButton value="chrome://extensions" label="Copy the address" /> and turn on <strong>Developer mode</strong>.
            </li>
            <li>
              Press <strong>Load unpacked</strong> and choose this folder:
              <span className="my-chrome-value">
                <code>{chrome.folder}</code>
                <CopyButton value={chrome.folder} label="Copy the folder" />
              </span>
            </li>
            <li>
              Press Chrome’s puzzle button, then <strong>OAIY</strong>, and paste this code:
              {code ? (
                <span className="my-chrome-value">
                  <code>{code}</code>
                  <CopyButton value={code} label="Copy the code" text="Copy" />
                </span>
              ) : (
                <button type="button" className="btn-tiny" disabled={busy} onClick={() => void newCode()}>
                  {busy && <Loader2 size={12} className="spin" aria-hidden />} Get a code
                </button>
              )}
            </li>
          </ol>
          {code && (
            <p className="form-hint" role="status">
              <Loader2 size={12} className="spin" aria-hidden /> Waiting for Chrome…
            </p>
          )}
        </>
      )}
      {error && (
        <p className="card-warn" role="alert">
          <TriangleAlert size={12} /> {error}
        </p>
      )}
    </div>
  );
}
