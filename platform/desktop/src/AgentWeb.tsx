import { useEffect, useState } from 'react';
import { Check, Loader2, TriangleAlert } from 'lucide-react';
import { agentWeb, type AgentWeb } from './api';
import { errorText } from './SetupParts';

type Engine = 'duckduckgo' | 'brave' | 'searxng';

const engineOf = (w: AgentWeb): Engine => (w.settings.searxng ? 'searxng' : w.braveKey ? 'brave' : 'duckduckgo');

const ABOUT: Record<Engine, string> = {
  duckduckgo: 'Needs no account. It may ask for a person to answer it; the Agent then searches Wikipedia only, and says so.',
  brave: 'Needs an API key from Brave (brave.com/search/api), which may cost money. The key stays on this computer.',
  searxng: 'A search engine you run yourself. Its settings.yml needs "json" under search.formats.',
};

/**
 * Settings → Agent: how the Agent looks things up on the web: the search engine, and whether its browser is seen at work.
 * Not shown on a desktop that does not open the web for it.
 */
export function AgentWebSection() {
  const [web, setWeb] = useState<AgentWeb | null>(null);
  const [engine, setEngine] = useState<Engine>('duckduckgo');
  const [address, setAddress] = useState('');
  const [key, setKey] = useState('');
  const [saving, setSaving] = useState(false);
  const [saved, setSaved] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const show = (w: AgentWeb) => {
    setWeb(w);
    setEngine(engineOf(w));
    setAddress(w.settings.searxng);
    setKey('');
  };
  useEffect(() => {
    let here = true;
    agentWeb.get().then((w) => here && w && show(w)).catch(() => undefined);
    return () => {
      here = false;
    };
  }, []);
  if (!web) return null;

  const save = async (next: Parameters<typeof agentWeb.set>[0]) => {
    setSaving(true);
    setSaved(false);
    setError(null);
    try {
      show(await agentWeb.set(next));
      setSaved(true);
    } catch (e) {
      setError(`Not saved: ${errorText(e)}`);
    } finally {
      setSaving(false);
    }
  };
  const showBrowser = web.settings.showBrowser;
  const choose = (next: Engine) => {
    setEngine(next);
    setSaved(false);
    setError(null);
    // (the others are saved with their address or key)
    if (next === 'duckduckgo' && engineOf(web) !== 'duckduckgo') void save({ searxng: '', showBrowser, braveKey: '' });
  };

  return (
    <section className="model-section">
      <div className="section-title-row">
        <h3 className="section-title">Looking things up</h3>
        {saving && <Loader2 size={14} className="spin" aria-label="Saving" />}
        {saved && !saving && (
          <span className="setup-ok">
            <Check size={13} /> Saved
          </span>
        )}
      </div>
      <p className="form-hint">
        The Agent can search the web and read pages.{' '}
        {web.browser
          ? `It can also use a website in ${web.browser.name}, in a clean window with none of your sign-ins, and asks you before it sends a form with someone’s details.`
          : 'To use websites it needs Chrome, Edge, Brave or Chromium on this computer.'}
      </p>
      <label className="form-row">
        <span>Search with</span>
        <select value={engine} disabled={saving} onChange={(e) => choose(e.target.value as Engine)}>
          <option value="duckduckgo">DuckDuckGo</option>
          <option value="brave">Brave Search</option>
          <option value="searxng">My own SearXNG</option>
        </select>
      </label>
      <p className="form-hint">{ABOUT[engine]}</p>
      {engine !== 'duckduckgo' && (
        <form
          className="form-row"
          onSubmit={(e) => {
            e.preventDefault();
            void save(engine === 'brave' ? { searxng: '', showBrowser, ...(key.trim() ? { braveKey: key.trim() } : {}) } : { searxng: address.trim(), showBrowser });
          }}
        >
          <label className="form-row">
            <span>{engine === 'brave' ? 'API key' : 'Address'}</span>
            {engine === 'brave' ? (
              <input type="password" autoComplete="off" value={key} placeholder={web.braveKey ? 'Kept. Type a new one to change it' : ''} disabled={saving} onChange={(e) => setKey(e.target.value)} />
            ) : (
              <input type="url" value={address} placeholder="http://192.168.1.20:8888" disabled={saving} onChange={(e) => setAddress(e.target.value)} />
            )}
          </label>
          <button type="submit" className="btn-tiny" disabled={saving || (engine === 'brave' ? !key.trim() && !(web.braveKey && web.settings.searxng) : !address.trim() || address.trim() === web.settings.searxng)}>
            Save
          </button>
        </form>
      )}
      {web.browser && web.canShow && (
        <label className="agent-switch-row">
          <span className="agent-switch-text">
            <strong>Show its browser</strong>
            <small>Watch the window while the Agent uses a website.</small>
          </span>
          <span className="agent-switch-control">
            <input type="checkbox" role="switch" className="switch" aria-label="Show its browser" checked={showBrowser} disabled={saving} onChange={(e) => void save({ searxng: web.settings.searxng, showBrowser: e.target.checked })} />
          </span>
        </label>
      )}
      {error && (
        <p className="card-warn" role="alert">
          <TriangleAlert size={12} /> {error}
        </p>
      )}
    </section>
  );
}
