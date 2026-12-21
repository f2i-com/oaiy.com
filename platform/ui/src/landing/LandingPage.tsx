import { useRef, useState } from 'react';
import { ArrowRight, ArrowUpRight, Bot, CalendarDays, Expand, MonitorDown, Phone, Workflow, X } from 'lucide-react';
import SiteNav, { REPO_URL } from './SiteNav';
import Signal from './Signal';
import VoicePreview from './VoicePreview';
import DownloadDesktop from '../components/DownloadDesktop';
import { SCREENSHOTS, type Screenshot } from './screenshots';
import { privacyCopy } from './privacy';
import { backendBaseUrl } from '../lib/sharingPrefs';

const AGENT = 'workspace.html#agent';
const FLOWS = 'workspace.html#flows';

export default function LandingPage() {
  return (
    <div className="oaiy-site min-h-screen w-full">
      <SiteNav page="overview" />
      <main id="main-content">
        <section id="top" className="oaiy-hero">
          <div className="site-width home-intro">
            <div className="home-copy">
              <p className="oaiy-kicker">Orchestrate AI Yourself</p>
              <h1 className="lp-h1">Build with Agent.<br /><em>Run with Flows.</em></h1>
              <p className="lp-lede">Write code, preview apps and turn repeatable tasks into visual workflows. Bring your own model and work right in your browser.</p>
              <div className="home-actions">
                <a href={AGENT} className="btn btn-primary btn-lg"><Bot size={19} /> Open Agent <ArrowRight size={16} /></a>
                <a href={FLOWS} className="btn btn-secondary btn-lg"><Workflow size={19} /> Open Flows</a>
              </div>
              <p className="home-note">Open source <span>·</span> No OAIY account required</p>
            </div>
            <Signal />
          </div>
        </section>
        <Tour />
        <VoicePreview />
        <HowItWorks />
        <Compare />
        <Privacy />
        <Desktop />
      </main>
      <Footer />
    </div>
  );
}

const examples = [
  { name: 'Agent', icon: Bot, shot: SCREENSHOTS.agent, href: AGENT, action: 'Open Agent',
    title: 'From a question to working code',
    text: 'Ask Agent to compare temperatures across five cities. Follow the Python script, inspect the terminal output and check the report against your data.' },
  { name: 'Flows', icon: Workflow, shot: SCREENSHOTS.flows, href: FLOWS, action: 'Open Flows',
    title: 'One workflow for every photo',
    text: 'Connect steps to remove a background, upscale the result and write a caption. Run the same flow on the next photo.' },
  { name: 'Receptionist', icon: Phone, shot: SCREENSHOTS.call, href: '#voice', action: 'Hear a greeting',
    title: 'Take a booking over the phone',
    text: 'With OAIY Desktop, Aokie and a paired phone, the receptionist can check opening hours and suggest a time while the caller is on the line.' },
  { name: 'Calendar', icon: CalendarDays, shot: SCREENSHOTS.calendar, href: 'desktop.html#capabilities', action: 'Explore Desktop',
    title: 'Review the week before you confirm',
    text: 'See appointment requests alongside your schedule in OAIY Desktop. Confirm or decline a booking and keep the details with the contact.' },
];

function Shot({ shot }: { shot: Screenshot }) {
  return <img src={shot.src} width={shot.width} height={shot.height} alt={shot.alt} className="oaiy-shot" decoding="async" />;
}

function Tour() {
  const [index, setIndex] = useState(0);
  const example = examples[index];
  const zoom = useRef<HTMLDialogElement>(null);
  return (
    <section id="capabilities" className="site-width home-tour" aria-label="OAIY Desktop tour">
      <div className="tour-top">
        <div className="tour-choices" role="group" aria-label="Choose a desktop example">
          {examples.map(({ name, icon: Icon }, i) => (
            <button key={name} type="button" aria-pressed={index === i} onClick={() => setIndex(i)}>
              <Icon size={17} />{name}
            </button>
          ))}
        </div>
        <span className="tour-label">OAIY Desktop</span>
        <button className="tour-zoom" type="button" onClick={() => zoom.current?.showModal()} aria-label="Enlarge preview">
          <Expand size={16} />
        </button>
      </div>
      <div className="tour-caption" aria-live="polite">
        <div><h2>{example.title}</h2><p>{example.text}</p></div>
        <a href={example.href}>{example.action} <ArrowUpRight size={16} /></a>
      </div>
      <button type="button" className="tour-image" aria-label={`Enlarge OAIY Desktop preview. ${example.shot.alt}`} onClick={() => zoom.current?.showModal()}>
        {examples.map(({ shot }, i) => <span key={shot.src} hidden={i !== index}><Shot shot={shot} /></span>)}
      </button>
      <dialog className="tour-modal" aria-label={`OAIY Desktop · ${example.name}`} ref={zoom}
        onClick={e => { if (e.target === e.currentTarget) zoom.current?.close(); }}>
        <button type="button" aria-label="Close preview" onClick={() => zoom.current?.close()}><X size={22} /></button>
        <Shot shot={example.shot} />
      </dialog>
    </section>
  );
}

function HowItWorks() {
  return (
    <Section id="how" title="Start in your browser" sub="OAIY is an AI agent and flow builder. Switch between the two without closing your project.">
      <ol className="home-steps">
        <li><h3>Open a project</h3><p>In <a href={AGENT}>Agent</a>, start with the welcome project or import your own files. Use the editor and terminal to try code in the sandbox.</p></li>
        <li><h3>Choose your model</h3><p>Add a provider in the tool’s settings. Connect a local model or use your own API key. A self-hosted server needs to allow browser requests from this site.</p></li>
        <li><h3>Build a reusable flow</h3><p>Open <a href={FLOWS}>Flows</a> to connect inputs, models and outputs on a canvas. Try the sample flow without a key, then change a step and run it again.</p></li>
      </ol>
      <div className="oaiy-workbench">
        <div className="oaiy-graph-scroll" role="region" aria-label="Example image review flow" tabIndex={0}><HeroGraph /></div>
      </div>
      <p className="lp-note mt-4">In this example, a vision model checks a generated image. If the check fails, the flow tries again.</p>
    </Section>
  );
}

/**
 * HeroGraph — the "image review loop", drawn with the app's real nodes, and run.
 *
 * Generate an image, have the vision model review it, branch on the verdict.
 * True goes to Output; False feeds straight back into image_gen's Prompt
 * handle, so the graph regenerates. On load it does exactly that, once: every
 * node carries a status light and the wires carry the data, on one shared
 * 6.4-second timeline written as CSS keyframes (see `lp-run-*` in index.css).
 * Under prefers-reduced-motion the timeline collapses to its final frame — a
 * completed run — so nothing is lost, it simply arrives finished.
 *
 * Every id, label and port comes from the bundled-module definitions, so what
 * the page shows is what the palette gives you:
 *
 *   image_gen   Image Gen   Prompt: string      ⇒  Image: image
 *   ai_llm      AI LLM      Prompt/Image/Video  ⇒  Response: string
 *   condition   Condition   Value: any          ⇒  True / False
 *   output      Output      Result: any
 *
 * Accents follow each module's own colour, so a node here is the colour it
 * will be on the canvas.
 */
function HeroGraph() {
  const W = 168;
  const H = 74;
  const Y = 34;
  const cy = Y + H / 2; // the row's handle height
  const xs = [56, 264, 472, 680];

  const nodes = [
    { x: xs[0], id: 'image_gen', label: 'Image Gen', port: 'Image · image', icon: 'image', accent: 'var(--signal-magenta)', run: 'lp-run-a' },
    { x: xs[1], id: 'ai_llm', label: 'AI LLM', port: 'Response · string', icon: 'brain', accent: 'var(--accent-primary)', run: 'lp-run-b' },
    { x: xs[2], id: 'condition', label: 'Condition', port: 'True / False', icon: 'branch', accent: 'var(--signal-cyan)', run: 'lp-run-c' },
    { x: xs[3], id: 'output', label: 'Output', port: 'Result · any', icon: 'check', accent: 'var(--signal-green)', run: 'lp-run-d' },
  ] as const;

  const trueY = cy - 12;
  const falseY = cy + 12;
  const condRight = xs[2] + W;
  const loopBottom = 206;

  return (
    <div className="lp-window">
      <div className="lp-window-bar">
        <span className="lp-window-file">image-review-loop.oaiy</span>
        <span className="lp-run-chip" aria-hidden="true">
          <span className="lp-run-dot" />
          <span className="lp-run-label lp-run-label-running">Running</span>
          <span className="lp-run-label lp-run-label-done">Done · passed on the second try</span>
        </span>
      </div>

      <div className="lp-canvas bg-dotgrid">
        <svg
          viewBox="0 0 904 236"
          className="lp-canvas-svg"
          role="img"
          aria-label="An example OAIY flow, shown running: an Image Gen node feeds an AI LLM node that reviews the image, and a Condition node either sends the result to Output or loops back to regenerate the image. The first pass fails the review and regenerates; the second pass passes."
        >
          <defs>
            <marker id="lp-arrow" viewBox="0 0 8 8" refX="6" refY="4" markerWidth="5" markerHeight="5" orient="auto">
              <path d="M0 1l5 3-5 3z" fill="rgb(var(--color-text-tertiary))" />
            </marker>
            <marker id="lp-arrow-ok" viewBox="0 0 8 8" refX="6" refY="4" markerWidth="5" markerHeight="5" orient="auto">
              <path d="M0 1l5 3-5 3z" fill="rgb(var(--signal-green))" />
            </marker>
            <marker id="lp-arrow-loop" viewBox="0 0 8 8" refX="6" refY="4" markerWidth="5" markerHeight="5" orient="auto">
              <path d="M0 1l5 3-5 3z" fill="rgb(var(--signal-amber))" />
            </marker>
          </defs>

          {/* forward wires */}
          <path className="lp-wire lp-wire-1" d={`M${xs[0] + W} ${cy} L${xs[1] - 8} ${cy}`} markerEnd="url(#lp-arrow)" />
          <path className="lp-wire lp-wire-2" d={`M${xs[1] + W} ${cy} L${xs[2] - 8} ${cy}`} markerEnd="url(#lp-arrow)" />

          {/* Condition · True → Output */}
          <g className="lp-wire-true">
            <path
              d={`M${condRight} ${trueY} C${condRight + 18} ${trueY} ${condRight + 6} ${cy} ${condRight + 24} ${cy} L${xs[3] - 8} ${cy}`}
              fill="none"
              stroke="rgb(var(--signal-green))"
              strokeWidth="2"
              markerEnd="url(#lp-arrow-ok)"
            />
            <text x={condRight + 20} y={trueY - 9} textAnchor="middle" className="lp-wire-label" fill="rgb(var(--signal-green))">
              True
            </text>
          </g>

          {/* Condition · False → back into image_gen's Prompt handle. */}
          <g className="lp-wire-false">
            <path
              d={`M${condRight} ${falseY} H${condRight + 12} Q${condRight + 28} ${falseY} ${condRight + 28} ${falseY + 16} V${loopBottom - 16} Q${condRight + 28} ${loopBottom} ${condRight + 12} ${loopBottom} H${xs[0] - 16} Q${xs[0] - 32} ${loopBottom} ${xs[0] - 32} ${loopBottom - 16} V${cy + 16} Q${xs[0] - 32} ${cy} ${xs[0] - 16} ${cy} H${xs[0] - 9}`}
              fill="none"
              stroke="rgb(var(--signal-amber))"
              strokeWidth="2"
              strokeDasharray="7 6"
              markerEnd="url(#lp-arrow-loop)"
              className="lp-edge-flow"
            />
            <text x={(xs[0] + condRight) / 2} y={loopBottom + 20} textAnchor="middle" className="lp-wire-label" fill="rgb(var(--signal-amber))">
              False · regenerate
            </text>
          </g>

          {nodes.map((n) => (
            <GraphNode key={n.id} {...n} y={Y} w={W} h={H} outputs={n.id === 'condition' ? 2 : 1} />
          ))}
        </svg>
      </div>
    </div>
  );
}

function GraphNode({
  x, y, w, h, accent, label, id, port, icon, outputs, run,
}: {
  x: number;
  y: number;
  w: number;
  h: number;
  accent: string;
  label: string;
  /** The real node id from the module definition — shown as the node's kicker. */
  id: string;
  /** The output port + its type, as the palette declares it. */
  port: string;
  icon: 'image' | 'brain' | 'branch' | 'check';
  /** Condition has two right-edge handles; everything else has one. */
  outputs: 1 | 2;
  /** Which lane of the shared run timeline this node plays. */
  run: string;
}) {
  const hasOutput = id !== 'output';
  return (
    <g>
      <rect
        className={`lp-graph-card lp-card ${run}`}
        x={x}
        y={y}
        width={w}
        height={h}
        rx={14}
        fill="rgb(var(--color-bg-tertiary))"
      />
      <rect x={x + 13} y={y + 13} width={30} height={30} rx={9} fill={`rgb(${accent} / 0.16)`} />
      <g
        transform={`translate(${x + 21.5} ${y + 21.5})`}
        stroke={`rgb(${accent})`}
        strokeWidth="1.5"
        fill="none"
        strokeLinecap="round"
        strokeLinejoin="round"
      >
        <NodeGlyph icon={icon} />
      </g>
      <text x={x + 53} y={y + 23} fontSize="9" fill={`rgb(${accent})`} style={{ fontFamily: 'var(--font-mono)', letterSpacing: '0.1em' }}>
        {id.toUpperCase()}
      </text>
      <text x={x + 53} y={y + 40} fontSize="16" fontWeight="620" fill="rgb(var(--color-text-primary))" style={{ fontFamily: 'var(--font-body)', letterSpacing: '-0.01em' }}>
        {label}
      </text>
      <text x={x + 14} y={y + h - 12} fontSize="10" fill="rgb(var(--color-text-tertiary))" style={{ fontFamily: 'var(--font-mono)', letterSpacing: '0.02em' }}>
        {port}
      </text>

      {/* status light — the same idle / running / done the canvas shows */}
      <circle className={`lp-status ${run}`} cx={x + w - 16} cy={y + 16} r={4.5} />

      {/* typed handles — left in, right out, matching the canvas */}
      <circle cx={x} cy={y + h / 2} r={5.5} fill="rgb(var(--color-bg-canvas))" stroke={`rgb(${accent})`} strokeWidth="2.4" />
      {hasOutput && outputs === 1 && (
        <circle cx={x + w} cy={y + h / 2} r={5.5} fill="rgb(var(--color-bg-canvas))" stroke={`rgb(${accent})`} strokeWidth="2.4" />
      )}
      {hasOutput && outputs === 2 && (
        <>
          <circle cx={x + w} cy={y + h / 2 - 12} r={5.5} fill="rgb(var(--color-bg-canvas))" stroke="rgb(var(--signal-green))" strokeWidth="2.4" />
          <circle cx={x + w} cy={y + h / 2 + 12} r={5.5} fill="rgb(var(--color-bg-canvas))" stroke="rgb(var(--signal-amber))" strokeWidth="2.4" />
        </>
      )}
    </g>
  );
}

/** Glyphs mirroring each module's declared lucide icon, on a 13x13 box. */
function NodeGlyph({ icon }: { icon: 'image' | 'brain' | 'branch' | 'check' }) {
  switch (icon) {
    case 'image':
      return (
        <>
          <rect x="0" y="0.5" width="13" height="12" rx="2.5" />
          <circle cx="3.8" cy="4.2" r="1.3" />
          <path d="M0.5 10l3.8-3.3 3.3 2.7 2.1-1.6 2.8 2.7" />
        </>
      );
    case 'brain':
      return (
        <>
          <path d="M6.5 1.6a2.3 2.3 0 00-4.2 1.4 2.2 2.2 0 00-.7 3.5 2.2 2.2 0 001.9 3.4 2.3 2.3 0 003 0.7z" />
          <path d="M6.5 1.6a2.3 2.3 0 014.2 1.4 2.2 2.2 0 01.7 3.5 2.2 2.2 0 01-1.9 3.4 2.3 2.3 0 01-3 0.7z" />
        </>
      );
    case 'branch':
      return (
        <>
          <path d="M2.4 2.6v7.8" />
          <circle cx="2.4" cy="1.2" r="1.3" />
          <circle cx="2.4" cy="11.8" r="1.3" />
          <circle cx="10.6" cy="3.5" r="1.3" />
          <path d="M10.6 4.8v1.1a3 3 0 01-3 3H2.4" />
        </>
      );
    case 'check':
      return (
        <>
          <circle cx="6.5" cy="6.5" r="6" />
          <path d="M3.8 6.7l2.1 2.1 4-4.2" />
        </>
      );
  }
}

const COMPARISON = [
  { what: 'Agent', browser: 'Projects, code, terminal and live preview', desktop: 'The same tools plus access to desktop services' },
  { what: 'Flows', browser: 'Build and run flows in this browser', desktop: 'Run history, command line and Agent tools' },
  { what: 'AI providers', browser: 'Local or cloud endpoints that accept browser requests', desktop: 'Local engines and external providers' },
  { what: 'Local models', browser: 'Connect to a running model server', desktop: 'Download and run language, image, video and speech models' },
  { what: 'Phone and calendar', browser: 'Requires Desktop', desktop: 'Receptionist with Aokie, a USB Bluetooth adapter and a paired phone' },
  { what: 'Storage', browser: 'This browser profile on this device', desktop: 'Desktop app data on your computer' },
];

function Compare() {
  return (
    <Section
      id="compare"
      title="Web or desktop?"
      sub="Agent and Flows work in both. Desktop adds local engines and tools that need access to your computer."
      tone="var(--signal-cyan)"
    >
      <div className="lp-compare-wrap">
        <table className="lp-compare">
          <caption className="sr-only">What works in the browser and what needs OAIY Desktop</caption>
          <thead>
            <tr>
              <th scope="col"><span className="sr-only">Feature</span></th>
              <th scope="col">In your browser</th>
              <th scope="col">With OAIY Desktop</th>
            </tr>
          </thead>
          <tbody>
            {COMPARISON.map((row) => (
              <tr key={row.what}>
                <th scope="row">{row.what}</th>
                <td data-label="In your browser">{row.browser}</td>
                <td data-label="With OAIY Desktop">{row.desktop}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="lp-note mt-5">
        Browser and desktop projects have separate storage. Export a copy before clearing site data or moving to another device.
      </p>
    </Section>
  );
}

/* ------------------------------------------------------------------ */
/* Privacy                                                             */
/* ------------------------------------------------------------------ */

function Privacy() {
  // What is said depends on the build: with a sharing service (VITE_API_BASE) a shared flow does reach it.
  const { sub, points } = privacyCopy(backendBaseUrl() !== '');
  return (
    <Section
      id="privacy"
      title="Built to keep your data yours"
      sub={sub}
      tone="var(--signal-green)"
    >
      <ul className="lp-checks">
        {points.map((p) => (
          <li key={p.title}>
            <span className="lp-check" aria-hidden="true"><CheckIcon /></span>
            <div>
              <h3>{p.title}</h3>
              <p>{p.body}</p>
            </div>
          </li>
        ))}
      </ul>
    </Section>
  );
}

/* ------------------------------------------------------------------ */
/* OAIY Desktop                                                        */
/* ------------------------------------------------------------------ */

function Desktop() {
  return (
    <Section id="why" title="Run models on your own computer" sub="OAIY Desktop brings Agent and Flows together with local engines, services and connections.">
      <div id="desktop" className="home-desktop">
        <MonitorDown size={30} />
        <h3>OAIY Desktop</h3>
        <p>For Windows, Linux and Macs with Apple silicon. The Linux packages are newer and less tested than the Windows installers.</p>
        <DownloadDesktop variant="primary" />
        <p>The installer includes the engines. Download models as you need them. WebGPU supports a graphics card of any make, and language models can also run on the CPU.</p>
        <p>Connect FormLogic or take calls with the <a href="https://aokie.com/">separate Aokie plugin</a> and a phone connected over Bluetooth. Windows has the most hardware testing. Apple silicon and Linux builds are in beta.</p>
        <a className="home-link" href="desktop.html">Installation and features <ArrowRight size={16} /></a>
      </div>
    </Section>
  );
}

function Footer() {
  return (
    <footer className="home-footer">
      <div className="site-width">
        <a href="/" aria-label="OAIY home" className="lp-wordmark">OAIY</a>
        <nav aria-label="Footer">
          <a href={AGENT}>Agent</a>
          <a href={FLOWS}>Flows</a>
          <a href="desktop.html">Desktop</a>
          <a href="#privacy">Privacy</a>
          <a href={REPO_URL} target="_blank" rel="noopener noreferrer">GitHub</a>
        </nav>
        <span>© 2026 OAIY</span>
      </div>
    </footer>
  );
}

function Section({
  id, title, sub, tone, children,
}: {
  id: string;
  title: string;
  sub?: string;
  tone?: string;
  children: React.ReactNode;
}) {
  return (
    <section id={id} className="lp-section scroll-mt-20" style={{ ['--tone' as string]: tone ?? 'var(--accent-primary)' }}>
      <div className="mx-auto grid max-w-6xl gap-10 px-5 sm:px-8 lg:grid-cols-[minmax(0,17rem)_minmax(0,1fr)] lg:gap-16">
        <div className="lp-rail">
          <h2 className="lp-h2">{title}</h2>
          {sub && <p className="lp-rail-sub">{sub}</p>}
        </div>
        <div className="min-w-0">{children}</div>
      </div>
    </section>
  );
}

/* ------------------------------------------------------------------ */
/* Icons                                                               */
/* ------------------------------------------------------------------ */

function CheckIcon() {
  return (
    <svg className="h-3.5 w-3.5" fill="none" stroke="currentColor" viewBox="0 0 24 24" aria-hidden="true">
      <path strokeLinecap="round" strokeLinejoin="round" strokeWidth="2.5" d="M5 13l4 4L19 7" />
    </svg>
  );
}
