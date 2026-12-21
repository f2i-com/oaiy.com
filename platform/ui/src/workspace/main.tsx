import { useEffect, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { ArrowUpRight, Bot, ExternalLink, MonitorDown, Moon, PanelLeft, Sun, Workflow } from 'lucide-react';
import { ThemeProvider, useTheme } from '../contexts/ThemeContext';
import '../styles/fonts';
import '../index.css';
import './workspace.css';

const tools = {
  agent: { name: 'Agent', icon: Bot, src: '/agent/' },
  flows: { name: 'Flows', icon: Workflow, src: '/app.html' },
};
type View = keyof typeof tools;
const views: View[] = ['agent', 'flows'];
const currentView = (): View => location.hash === '#flows' ? 'flows' : 'agent';

function Tool({ view, active }: { view: View; active: boolean }) {
  const { src, name } = tools[view];
  const [status, setStatus] = useState<'loading' | 'ready' | 'failed'>('loading');
  const standalone = view === 'agent' && !window.crossOriginIsolated;
  return (
    <section className="web-view" aria-label={name} inert={!active} aria-hidden={!active}>
      {standalone || status === 'failed' ? (
        <div className="web-fallback" role="status">
          <h2>Open {name} in its own tab</h2>
          <p>{standalone ? 'This browser needs a separate page for the Agent’s code sandbox.' : 'The workspace couldn’t load this tool. Check your connection or try the standalone page.'}</p>
          <a className="btn btn-primary" href={src} target="_blank" rel="noopener">Open {name} <ArrowUpRight size={16} /></a>
        </div>
      ) : (
        <>
          {status === 'loading' && <p className="web-fallback" role="status">Opening {name}…</p>}
          <iframe data-oaiy-workspace="" title={`OAIY ${name}`} src={src}
            allow="cross-origin-isolated 'self'"
            onLoad={event => {
              const page = event.currentTarget.contentDocument;
              setStatus(page?.getElementById(view === 'agent' ? 'app' : 'root') ? 'ready' : 'failed');
            }} />
        </>
      )}
    </section>
  );
}

// Each editor keeps its own document, shortcuts, project state and scoped service
// worker. Load a tool only on first use and keep its viewport intact while hidden.
function Workspace() {
  const [active, setActive] = useState(currentView);
  const [opened, setOpened] = useState<View[]>([active]);
  const [collapsed, setCollapsed] = useState(false);
  const { resolvedTheme, setTheme } = useTheme();
  const nextTheme = resolvedTheme === 'light' ? 'dark' : 'light';
  useEffect(() => {
    const changeView = () => {
      const next = currentView();
      setOpened(previous => previous.includes(next) ? previous : [...previous, next]);
      setActive(next);
    };
    window.addEventListener('hashchange', changeView);
    return () => window.removeEventListener('hashchange', changeView);
  }, []);
  const { name, src } = tools[active];
  useEffect(() => { document.title = `${name} · OAIY`; }, [name]);
  return (
    <div className={`web-shell${collapsed ? ' folded' : ''}`}>
      <aside>
        <a className="web-brand" href="/" title="OAIY home" aria-label="OAIY home">
          <img alt="" src="/favicon.svg" width="36" height="36" />
          <span>OAIY<small>Orchestrate AI Yourself</small></span>
        </a>
        <nav aria-label="Workspace">
          <small>Work</small>
          {views.map(view => {
            const { name, icon: Icon } = tools[view];
            return <a key={view} href={`#${view}`} title={name} aria-label={name}
              aria-current={active === view ? 'page' : undefined}>
              <Icon size={18} /><span>{name}</span>
            </a>;
          })}
        </nav>
        <a className="web-desktop" href="/desktop.html" target="_blank" rel="noopener"
          title="Get OAIY Desktop" aria-label="Get OAIY Desktop">
          <MonitorDown size={18} /><span>Get Desktop</span><ArrowUpRight size={14} />
        </a>
      </aside>
      <main>
        <header>
          <button className="web-fold" type="button" title={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
            aria-label={collapsed ? 'Expand sidebar' : 'Collapse sidebar'} onClick={() => setCollapsed(!collapsed)}>
            <PanelLeft size={17} />
          </button>
          <h1>{name}</h1>
          <a href={src} target="_blank" rel="noopener" title={`Open ${name} in its own tab`}
            aria-label={`Open ${name} in its own tab`}><ExternalLink size={16} /></a>
          <button type="button" title={`Switch to ${nextTheme} mode`} aria-label={`Switch to ${nextTheme} mode`}
            onClick={() => setTheme(nextTheme)}>
            {nextTheme === 'dark' ? <Moon size={18} /> : <Sun size={18} />}
          </button>
        </header>
        <div className="web-tools">
          {opened.map(view => <Tool key={view} view={view} active={view === active} />)}
        </div>
      </main>
    </div>
  );
}

createRoot(document.getElementById('root')!).render(<ThemeProvider><Workspace /></ThemeProvider>);
