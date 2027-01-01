import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, type KeyboardEvent } from 'react';
import {
  Archive,
  BookUser,
  Bot,
  CalendarDays,
  ChevronDown,
  Clock3,
  Cpu,
  ExternalLink,
  FolderOpen,
  HardDrive,
  History,
  Inbox,
  LayoutDashboard,
  ListChecks,
  LogOut,
  Menu,
  Moon,
  Package,
  PhoneForwarded,
  Plug,
  Puzzle,
  RotateCw,
  Server,
  Settings2,
  ShieldCheck,
  Sparkles,
  Sun,
  Waypoints,
  Workflow,
  X,
  type LucideIcon,
  Network,
} from 'lucide-react';
import { API_BASE, DESKTOP_LAUNCH, NOT_ANSWERING, network as networkApi, openExternal, openFlowInEditor, phone as phoneApi } from './api';
import { moduleOn, useModules } from './useModules';
import { arrangeSections, buildSections, newBadge, pluginPageOf, sectionOf as findSection, type Group, type NavSection } from './sections';
import { useWaitingRequests } from './calendarRequests';
import { applyTheme, initialTheme, THEME_LABEL, type ThemeMode } from './theme';
import ServicesPanel from './ServicesPanel';
import NetworkPanel from './NetworkPanel';
import EngineWorkersPanel from './EngineWorkersPanel';
import FlowWorkersPanel from './FlowWorkersPanel';
import NetworkPairingPrompt from './NetworkPairingPrompt';
import ModelsPanel from './ModelsPanel';
import PythonPanel from './PythonPanel';
import PluginsPanel from './PluginsPanel';
import AiProvidersPanel from './AiProvidersPanel';
import OverviewPanel from './OverviewPanel';
import RunsPanel from './RunsPanel';
import CalendarPanel from './CalendarPanel';
import HoursPanel from './HoursPanel';
import ContactsPanel from './ContactsPanel';
import MessagesPanel from './MessagesPanel';
import RingDialog from './RingDialog';
import { forgetUnsaved, hasUnsaved, whenLeaving } from './unsavedChanges';
import { useToastIfAny, useToastSlot } from './Toasts';
import TransfersPanel from './TransfersPanel';
import { useUnreadMessages } from './unreadMessages';
import PluginScreenPage from './PluginScreenPage';
import ConnectionsPanel from './ConnectionsPanel';
import WindowKeyBanner from './WindowKeyBanner';
import { windowFetch } from './windowKey';
import { SERVER_PAGE, signOut } from './serverPage';
import PairingPrompt from './PairingPrompt';
import OrchestrationPanel from './OrchestrationPanel';
import OrchestrationPrompt from './OrchestrationPrompt';
import SettingsPanel, { BackupSettings, StorageSettings } from './SettingsPanel';
import EmbeddedPage from './EmbeddedPage';
import SetupPage from './SetupPage';
import AgentSettingsPanel from './AgentSettingsPanel';
import { onNavigate } from './navigate';
import { SetupHeading } from './SetupParts';
import { carryGuideDismissal, guideDismissed, onOpenSetup, openSetup, useSetupState } from './useSetupState';

/**
 * OAIY Desktop: a sidebar of a few sections, and a workspace of topbar / page.
 * A section with more than one page shows them as tabs under the topbar (on the
 * topbar's own line where the section holds a page in a webview: the Agent,
 * Flows, Engines); every page keeps its own view id, so anything that opens a
 * page by id (the Overview, a plugin screen's `navigate`) still lands on it.
 *
 * The HTTP API uses the native launch endpoint; the health poll below drives the
 * state at the foot of the sidebar ("Running" / "Not answering"). If the Rust
 * side isn't up, everything degrades to "not answering" without crashing.
 */

interface HealthResponse {
  status: string;
  /** Stable machine identity (`oaiy-desktop`). */
  product?: string;
  /** Bridge Protocol the sidecar speaks, e.g. `oaiy-bridge/1`. */
  protocol?: string;
  version: string;
}

type BuiltinView =
  | 'agent'
  | 'flows'
  /** The appointments, and the requests waiting to be confirmed. */
  | 'calendar'
  /** Hours & Services: the business the receptionist speaks for. */
  | 'hours'
  /** The people who ring and text: their names, the person's notes, what the receptionist remembered. */
  | 'contacts'
  /** What callers left when the receptionist could not put them through to you. */
  | 'messages'
  /** Whether the receptionist may try to reach you for a caller who asks, and how. */
  | 'transfers'
  | 'engines'
  | 'overview'
  | 'services'
  /** OAIY Network: other OAIY computers on the LAN, paired, and their GPUs and models. */
  | 'network'
  /** Engines → Other computers: the paired workers' models, and which is this computer's default of its kind. */
  | 'engine-workers'
  /** Flows → On other computers: the flows the paired workers share, run there from here. */
  | 'flow-workers'
  | 'plugins'
  | 'runs'
  | 'models'
  | 'python'
  | 'providers'
  | 'connections'
  /** Connections → Orchestration: which model does which work, and the apps that ask them. */
  | 'orchestration'
  /** Settings → General: setup, and About and updates. */
  | 'settings'
  /** Settings → Backup: backing up, restoring, and moving to a new computer. */
  | 'backup'
  /** Settings → Storage: where OAIY keeps its data and models, and the Hugging Face token. */
  | 'storage'
  /** Settings → Agent: what it may change, its model, what it changed. */
  | 'agent-settings'
  /** The setup wizard: first run, or one plugin's own. */
  | 'setup';

/** A plugin-contributed screen, addressed as `plugin:<pluginId>:<navId>`. */
type View = BuiltinView | `plugin:${string}:${string}`;

/** The pages shown in webviews of their own, laid over the page by the desktop. */
const EMBEDDED = new Set<View>(['agent', 'flows', 'engines']);

interface Section {
  id: string;
  label: string;
  icon: LucideIcon;
  group: Group;
  /** Its pages, the first the one it opens on. More than one shows as tabs. */
  tabs: BuiltinView[];
}

/** The sidebar: home, what you work in, and what this machine is set up with. Settings sits at the bottom. */
const SECTIONS: Section[] = [
  { id: 'overview', label: 'Overview', icon: LayoutDashboard, group: 'Home', tabs: ['overview'] },
  { id: 'agent', label: 'Agent', icon: Bot, group: 'Work', tabs: ['agent'] },
  { id: 'flows', label: 'Flows', icon: Workflow, group: 'Work', tabs: ['flows', 'runs', 'flow-workers'] },
  { id: 'calendar', label: 'Calendar', icon: CalendarDays, group: 'Work', tabs: ['calendar', 'hours'] },
  { id: 'contacts', label: 'Contacts', icon: BookUser, group: 'Work', tabs: ['contacts'] },
  { id: 'messages', label: 'Messages', icon: Inbox, group: 'Work', tabs: ['messages'] },
  { id: 'transfers', label: 'Transfers', icon: PhoneForwarded, group: 'Work', tabs: ['transfers'] },
  { id: 'engines', label: 'Engines', icon: Cpu, group: 'Setup', tabs: ['engines', 'engine-workers', 'models'] },
  { id: 'services', label: 'Services', icon: Server, group: 'Setup', tabs: ['services', 'python'] },
  { id: 'network', label: 'Networking', icon: Network, group: 'Setup', tabs: ['network'] },
  { id: 'connections', label: 'Connections', icon: Plug, group: 'Setup', tabs: ['connections', 'orchestration', 'providers', 'plugins'] },
];
const SETTINGS: Section = { id: 'settings', label: 'Settings', icon: Settings2, group: 'Setup', tabs: ['settings', 'backup', 'storage', 'agent-settings'] };

/**
 * The sections that are there only while a module is (a plugin provides it),
 * by the module: they go under that plugin's own section as a sub-menu when it
 * has one (the Calendar and Contacts under the AI Receptionist), and stay where
 * they are when it has none (sections.ts `arrangeSections`). Contacts are the
 * phone's: the people who ring and text.
 */
const MODULE_SECTIONS: Record<string, string> = { calendar: 'calendar', contacts: 'phone', messages: 'phone', transfers: 'phone' };
/** Their pages' order in the sub-menu, after the plugin's own (Phone): Calendar, Contacts, Messages, Hours & Services, Transfers. */
const SUB_MENU_ORDER = ['calendar', 'contacts', 'messages', 'hours', 'transfers'] as const;
/** The pages of those sections, by module: off with it. */
const MODULE_VIEWS: Partial<Record<BuiltinView, string>> = { calendar: 'calendar', hours: 'calendar', contacts: 'phone', messages: 'phone', transfers: 'phone' };

/** Each page: its tab's name and icon, and the line under the topbar's title. */
const PAGE: Record<BuiltinView, { tab: string; icon: LucideIcon; copy: string }> = {
  overview: {
    tab: 'Overview',
    icon: LayoutDashboard,
    copy: 'Check your model, local services and anything that needs your attention.',
  },
  agent: {
    tab: 'Agent',
    icon: Bot,
    copy: 'Chat with the Agent, work on projects and use tools from your flows.',
  },
  flows: { tab: 'Editor', icon: Workflow, copy: 'Build and run flows, then share them with the Agent as tools.' },
  runs: { tab: 'Run history', icon: History, copy: 'See what starts your flows, review past runs and find out why one failed.' },
  calendar: {
    tab: 'Calendar',
    icon: CalendarDays,
    copy: 'Review booking requests and manage appointments.',
  },
  hours: {
    tab: 'Hours & Services',
    icon: Clock3,
    copy: 'Set your business hours, services and booking rules for the receptionist.',
  },
  contacts: {
    tab: 'Contacts',
    icon: BookUser,
    copy: 'Manage callers, your notes and details the receptionist remembers.',
  },
  messages: {
    tab: 'Messages',
    icon: Inbox,
    copy: 'Read messages callers left with the receptionist.',
  },
  transfers: {
    tab: 'Transfers',
    icon: PhoneForwarded,
    copy: 'Choose when the receptionist rings you and when it takes a message.',
  },
  engines: {
    // (beside the section's name on the one-line header: "Engines · This computer · Other computers", not "Engines · Engines")
    tab: 'This computer',
    icon: Cpu,
    copy: 'Run local models for chat, images, video, audio and 3D. Find their API endpoints here.',
  },
  'flow-workers': {
    tab: 'On other computers',
    icon: Network,
    copy: 'Run shared flows on other OAIY computers using their models and GPUs.',
  },
  'engine-workers': {
    tab: 'Other computers',
    icon: Network,
    copy: 'Browse models on paired computers and choose which to use by default.',
  },
  // (what is on disk and what is downloading; getting a model is the Engines page's own Get models, the one place)
  models: { tab: 'Model files', icon: Package, copy: 'Manage local model files and track downloads.' },
  services: { tab: 'Services', icon: Server, copy: 'Start, stop and install the local AI services this computer offers OAIY.' },
  python: { tab: 'Python', icon: HardDrive, copy: 'Install the bundled Python runtime and manage virtual environments.' },
  network: { tab: 'Networking', icon: Network, copy: 'Pair computers on your network to share models, GPUs and flows.' },
  connections: { tab: 'Connections', icon: ShieldCheck, copy: 'Manage which apps and accounts can run flows and use plugins.' },
  orchestration: { tab: 'Orchestration', icon: Waypoints, copy: 'Choose which model answers your apps, see which one did and connect new apps.' },
  providers: { tab: 'AI providers', icon: Sparkles, copy: 'Connect your flows to local models and cloud providers.' },
  plugins: { tab: 'Plugins', icon: Puzzle, copy: 'Install and manage plugins that add connectors and events to your flows.' },
  settings: { tab: 'General', icon: Settings2, copy: 'Run setup, check for updates and find your local API address.' },
  backup: { tab: 'Backup', icon: Archive, copy: 'Create or restore an encrypted backup, or move OAIY to another computer.' },
  storage: { tab: 'Storage', icon: FolderOpen, copy: 'Choose data and model folders and manage your Hugging Face token.' },
  'agent-settings': { tab: 'Agent', icon: Bot, copy: 'Choose the Agent’s model and permissions, and review its changes.' },
  setup: { tab: 'Setup', icon: ListChecks, copy: 'Choose your AI and what the Agent may do. You can resume setup at any time.' },
};

/** A built-in page's tab name and icon (a plugin page's come from its contribution). */
const pageTab = (view: string) => PAGE[view as BuiltinView] ?? { tab: view, icon: Puzzle };

/** Plugin screens already opened here: their "New" badge is no longer news. */
const SEEN_KEY = 'oaiy.pluginNavSeen';
function readSeen(): Set<string> {
  try {
    const raw = window.localStorage.getItem(SEEN_KEY);
    const list: unknown = raw ? JSON.parse(raw) : [];
    return new Set(Array.isArray(list) ? list.filter((v): v is string => typeof v === 'string') : []);
  } catch {
    return new Set();
  }
}
function writeSeen(seen: Set<string>) {
  try {
    window.localStorage.setItem(SEEN_KEY, JSON.stringify([...seen]));
  } catch {
    /* storage can be unavailable; the badge just shows again next time */
  }
}

/** The sub-menus this viewer closed or opened (open unless said otherwise), by section id. */
const EXPANDED_KEY = 'oaiy.navExpanded';
function readExpanded(): Record<string, boolean> {
  try {
    const raw = window.localStorage.getItem(EXPANDED_KEY);
    const got: unknown = raw ? JSON.parse(raw) : {};
    if (!got || typeof got !== 'object' || Array.isArray(got)) return {};
    return Object.fromEntries(Object.entries(got).filter((e): e is [string, boolean] => typeof e[1] === 'boolean'));
  } catch {
    return {};
  }
}
function writeExpanded(expanded: Record<string, boolean>) {
  try {
    window.localStorage.setItem(EXPANDED_KEY, JSON.stringify(expanded));
  } catch {
    /* storage can be unavailable; the sub-menus just open again next time */
  }
}

/**
 * The sidebar's keys: up and down (and Home and End) move between its
 * entries; right opens a sub-menu, or steps into it; left closes it, or steps
 * back out to its parent.
 */
function onSidebarKey(e: KeyboardEvent<HTMLElement>, setOpen: (id: string, open: boolean) => void, isOpen: (id: string) => boolean) {
  const nav = e.currentTarget;
  const items = [...nav.querySelectorAll<HTMLButtonElement>('button[data-nav]')].filter((b) => b.getClientRects().length > 0);
  const here = document.activeElement as HTMLButtonElement | null;
  const i = here ? items.indexOf(here) : -1;
  if (i < 0) return;
  const focus = (b?: HTMLElement | null) => {
    if (!b) return;
    e.preventDefault();
    b.focus();
  };
  const parent = here?.dataset.parent;
  const childOf = here?.dataset.childOf;
  switch (e.key) {
    case 'ArrowDown':
      return focus(items[(i + 1) % items.length]);
    case 'ArrowUp':
      return focus(items[(i - 1 + items.length) % items.length]);
    case 'Home':
      return focus(items[0]);
    case 'End':
      return focus(items[items.length - 1]);
    case 'ArrowRight': {
      if (!parent) return;
      e.preventDefault();
      const first = nav.querySelector<HTMLButtonElement>(`button[data-child-of="${parent}"]`);
      // The narrow sidebar (icons only) has no chevron, and a sub-menu's pages are the header's tabs there: right
      // opens the section (its first page, if none of them is open) and steps onto the open page's tab.
      const narrow = !here?.parentElement?.querySelector('.nav-toggle')?.getClientRects().length;
      if (narrow && first && first.getClientRects().length === 0) {
        setOpen(parent, true);
        if (!here?.classList.contains('active')) first.click();
        requestAnimationFrame(() => requestAnimationFrame(() => document.querySelector<HTMLElement>('.topbar [role="tab"][aria-selected="true"]')?.focus()));
        return;
      }
      if (!isOpen(parent)) setOpen(parent, true);
      else requestAnimationFrame(() => first?.focus());
      return;
    }
    case 'ArrowLeft':
      if (parent && isOpen(parent)) {
        e.preventDefault();
        setOpen(parent, false);
      } else if (childOf) focus(nav.querySelector<HTMLButtonElement>(`button[data-parent="${childOf}"]`));
      return;
  }
}

/** The sidebar is icons alone at this width and under (sidebar.css): a section's sub-menu folds into the header's tabs. */
const NARROW_SIDEBAR = '(max-width: 1240px)';

/** Whether the window matches a media query, kept up to date. False where the question cannot be asked. */
function useMedia(query: string): boolean {
  const ask = () => (typeof window !== 'undefined' && typeof window.matchMedia === 'function' ? window.matchMedia(query) : null);
  const [matches, setMatches] = useState(() => ask()?.matches ?? false);
  useEffect(() => {
    const media = ask();
    if (!media) return;
    const changed = () => setMatches(media.matches);
    changed();
    media.addEventListener('change', changed);
    return () => media.removeEventListener('change', changed);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [query]);
  return matches;
}

/**
 * A section's pages as tabs, beside the page's name on the header's one line (its own, then any a plugin adds): the
 * dashboard's segmented control, keyboard-driven with the arrow keys. Each tab is named for a screen reader and by
 * its tooltip too, as a tab can be its icon alone where the line is short. `count` is what waits on a page (requests
 * to confirm, new messages); `folded` marks the tabs of a section whose sub-menu the narrow sidebar folded away.
 */
function SectionTabs({
  section,
  view,
  onSelect,
  count,
  folded = false,
}: {
  section: NavSection;
  view: View;
  onSelect: (v: View) => void;
  count?: (view: string) => { n: number; words: string } | null;
  folded?: boolean;
}) {
  const list = useRef<HTMLDivElement>(null);
  // Returning to a section restores its last page, which can be beyond the
  // visible end of the tabs. Keep it in view on resize and after a font swap.
  useLayoutEffect(() => {
    const strip = list.current;
    const selected = strip?.querySelector<HTMLButtonElement>('[aria-selected="true"]');
    if (!strip || !selected) return;
    // Wait for the actual page change. Leaving a form may have been cancelled.
    if (strip.contains(document.activeElement)) selected.focus({ preventScroll: true });
    const reveal = () => {
      if (strip.scrollWidth > strip.clientWidth) selected.scrollIntoView({ block: 'nearest', inline: 'nearest' });
    };
    reveal();
    if (typeof ResizeObserver === 'undefined') return;
    const observer = new ResizeObserver(reveal);
    observer.observe(strip);
    observer.observe(selected);
    return () => observer.disconnect();
  }, [view]);
  const views = section.tabs.map((t) => t.view);
  const onKey = (e: KeyboardEvent<HTMLDivElement>) => {
    const i = views.indexOf(view);
    if (i < 0) return;
    let nextIdx = -1;
    if (e.key === 'ArrowRight') nextIdx = (i + 1) % views.length;
    else if (e.key === 'ArrowLeft') nextIdx = (i - 1 + views.length) % views.length;
    else if (e.key === 'Home') nextIdx = 0;
    else if (e.key === 'End') nextIdx = views.length - 1;
    if (nextIdx < 0) return;
    e.preventDefault();
    const next = views[nextIdx];
    onSelect(next as View);
  };
  return (
    <div className="section-tabs">
      <div ref={list} className={folded ? 'seg-tabs is-folded' : 'seg-tabs'} role="tablist" aria-label={`${section.label} pages`} onKeyDown={onKey}>
        {section.tabs.map((t) => {
          const Icon = t.icon;
          const on = t.view === view;
          const waiting = count?.(t.view) ?? null;
          return (
            <button
              type="button"
              role="tab"
              id={`tab-${t.view}`}
              key={t.view}
              aria-selected={on}
              aria-controls="workspace-page"
              tabIndex={on ? 0 : -1}
              className={on ? 'active' : undefined}
              aria-label={waiting ? `${t.label}, ${waiting.words}` : t.label}
              title={t.page ? `${t.label}, from the ${t.page.pluginName} plugin` : waiting ? `${t.label}: ${waiting.words}` : t.label}
              onClick={() => onSelect(t.view as View)}
            >
              <Icon size={14} />
              <span>{t.label}</span>
              {waiting && <em className="tab-count">{waiting.n}</em>}
            </button>
          );
        })}
      </div>
    </div>
  );
}

export default function App() {
  const isolated = DESKTOP_LAUNCH.isolated;
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);
  const toast = useToastIfAny();
  const [view, setViewNow] = useState<View>(isolated ? 'plugins' : 'overview');
  const [menuOpen, setMenuOpen] = useState(false);
  const menu = useRef<HTMLDialogElement>(null);
  // Another page: asked first where the page open has changes not saved yet (a form's), which would go with it.
  const shownView = useRef(view);
  shownView.current = view;
  const setView = useCallback((next: View | ((current: View) => View)) => {
    const to = typeof next === 'function' ? next(shownView.current) : next;
    setMenuOpen(false);
    if (to === shownView.current) setViewNow(to);
    else whenLeaving(() => setViewNow(to));
  }, []);
  /** The phone and the calendar are there while a plugin provides them (Aokie, the AI Receptionist). `null` until known. */
  const modules = useModules();
  const phoneOn = !isolated && moduleOn(modules, 'phone');
  const calendarOn = !isolated && moduleOn(modules, 'calendar');
  /**
   * The sidebar: the built-in sections, with the pages installed plugins add
   * (`/api/modules` contributions: a tab in a built-in section, a section of a
   * plugin's own, or a page of its own at the end of Work). A turned-off
   * plugin, and a module that is off, add nothing (the desktop leaves them out).
   */
  const sections = useMemo(
    () => arrangeSections(buildSections([...SECTIONS, SETTINGS], modules?.contributions?.sections, pageTab), modules, MODULE_SECTIONS, SUB_MENU_ORDER),
    [modules],
  );
  /** The phone's own page, a plugin's (Aokie's, "Phone" under "AI Receptionist"), and where it is in words: where the
   *  phone's greeting is set (Hours & Services points to it). */
  const phonePage = useMemo(() => {
    for (const s of sections) {
      const t = s.tabs.find((x) => x.page?.module === 'phone');
      if (t) return { view: t.view, where: s.label.trim() === t.label.trim() ? t.label : `${s.label} → ${t.label}` };
    }
    return null;
  }, [sections]);
  /** The requests waiting to be confirmed: the Calendar's count in the sidebar. */
  const waiting = useWaitingRequests(calendarOn === true);
  /** The messages callers left that nobody has looked at: the Messages page's count. */
  const unread = useUnreadMessages(phoneOn === true);
  const countOf = (v: string) => (v === 'calendar' ? (waiting?.length ?? 0) : v === 'messages' ? unread : 0);
  /** What waits on a page, in words: on its line in the sidebar, and on its tab. */
  const countWords = (n: number, v = 'calendar') => (v === 'messages' ? `${n} new message${n === 1 ? '' : 's'}` : `${n} request${n === 1 ? '' : 's'} waiting`);
  const tabCount = (v: string) => {
    const n = countOf(v);
    return n > 0 ? { n, words: countWords(n, v) } : null;
  };
  const narrowSidebar = useMedia(NARROW_SIDEBAR);
  useEffect(() => {
    const dialog = menu.current;
    if (!dialog) return;
    if (menuOpen && narrowSidebar) {
      if (!dialog.open) dialog.showModal();
    } else {
      if (dialog.open) dialog.close();
      if (menuOpen) setMenuOpen(false);
    }
  }, [menuOpen, narrowSidebar]);
  const toastSlot = useToastSlot();
  // A page change can take away what held the keyboard (the wizard's "Continue later" goes with the wizard), which
  // leaves it on nothing. It is put on the page that opened, so the next Tab is that page's first control.
  useEffect(() => {
    const frame = requestAnimationFrame(() => {
      const held = document.activeElement;
      if (!held || held === document.body) document.getElementById('main')?.focus({ preventScroll: true });
    });
    return () => cancelAnimationFrame(frame);
  }, [view]);
  const [expanded, setExpanded] = useState<Record<string, boolean>>(readExpanded);
  const isOpen = useCallback((id: string) => expanded[id] !== false, [expanded]);
  const setOpen = useCallback((id: string, open: boolean) => {
    setExpanded((prev) => {
      if ((prev[id] !== false) === open) return prev;
      const next = { ...prev, [id]: open };
      writeExpanded(next);
      return next;
    });
  }, []);
  /** Views already opened this session — they skip the entrance animation. */
  const visited = useRef<Set<string>>(new Set()).current;
  /** The tab each section was last on, so the sidebar brings you back to it. */
  const lastTab = useRef<Record<string, string>>({}).current;
  const [seen, setSeen] = useState<Set<string>>(readSeen);
  const [theme, setThemeState] = useState<ThemeMode>(initialTheme);
  /** The setup page: a plugin's own wizard (its id), or the first-run wizard (null); and where it goes back to. */
  const [setupPlugin, setSetupPlugin] = useState<string | null>(null);
  /** The step it opens at (the Agent asked for one), and a count of opens so each opens afresh. */
  const [setupStep, setSetupStep] = useState<string | null>(null);
  const [setupOpens, setSetupOpens] = useState(0);
  const [setupReturn, setSetupReturn] = useState<View>('overview');
  /** The heading the setup page's wizard gave (the top bar names it), for the wizard open now (its key). */
  const setupKey = `${setupPlugin ?? 'first-run'}:${setupOpens}`;
  const [setupHeading, setSetupHeading] = useState<{ key: string; title: string; subtitle?: string } | null>(null);
  const putSetupHeading = useCallback((h: { title: string; subtitle?: string }) => setSetupHeading({ key: setupKey, ...h }), [setupKey]);
  const shownSetupHeading = setupHeading?.key === setupKey ? setupHeading : null;
  /** The contact the Agent asked to show (its key), until Contacts has opened it. */
  const [contactToOpen, setContactToOpen] = useState<string | null>(null);
  const viewRef = useRef<View>(view);
  viewRef.current = view;
  const setupState = useSetupState();

  // Anything may open setup (the Overview's card, a plugin card, an install, Settings, the Agent).
  useEffect(
    () =>
      onOpenSetup((target) => {
        // (asked before anything changes: a person who stays has nothing of the wizard's set aside for next time; on
        // Setup already, the wizard opens afresh, which is leaving what it holds too)
        whenLeaving(() => {
          setSetupPlugin(target.plugin ?? null);
          setSetupStep(target.step ?? null);
          setSetupOpens((n) => n + 1);
          if (viewRef.current !== 'setup') setSetupReturn(viewRef.current);
          setView('setup');
        });
      }),
    [],
  );

  // The desktop may ask for a page (the Agent's plugin_setup_open and ui_open): a setup step, a plugin's page, or one of ours
  // (Contacts with one person's contact open).
  useEffect(
    () =>
      onNavigate((target) => {
        if (target.kind === 'setup') return openSetup({ plugin: target.pluginId, step: target.stepId });
        const go = () => {
          if (target.contact) setContactToOpen(target.contact);
          setView(target.view as View);
        };
        if (target.view === viewRef.current) go();
        else whenLeaving(go);
      }),
    [],
  );

  // First run: the wizard opens by itself once, when the desktop says setup is
  // not finished, and only while the window is still on the Overview. A desktop
  // already in use was recorded as finished by the desktop; someone who
  // dismissed the old setup guide is carried over here, once.
  const autoOpened = useRef(false);
  useEffect(() => {
    if (isolated) return;
    if (!setupState || autoOpened.current) return;
    autoOpened.current = true;
    void (async () => {
      const carried = await carryGuideDismissal(setupState);
      if (carried || guideDismissed() || setupState.firstRun.finished) return;
      setSetupPlugin(null);
      setSetupReturn('overview');
      setView((v) => (v === 'overview' ? 'setup' : v));
    })();
  }, [isolated, setupState]);

  const setTheme = useCallback((next: ThemeMode) => {
    setThemeState(next);
    applyTheme(next);
  }, []);

  useEffect(() => {
    let id: number | undefined;
    const tick = async () => {
      try {
        const resp = await windowFetch(`${API_BASE}/api/health`);
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        const body: HealthResponse = await resp.json();
        // A 200 from this port is NOT proof it's OUR server. Sibling apps built
        // from the same template expose an identically-shaped /api/health, so if
        // one of them owns the port first our bind fails and every *other* call
        // 401s against a stranger — while a version-only check reads as healthy.
        // Verify the identity, and name the squatter so the cause is obvious.
        if (body?.product !== 'oaiy-desktop') {
          throw new Error(
            `port ${new URL(API_BASE).port} is owned by "${body?.product ?? 'an unknown app'}", not OAIY`,
          );
        }
        setHealth(body);
        setHealthError(null);
      } catch (e) {
        // (nothing answered: said as the pages say it, not as the browser's "Failed to fetch")
        setHealthError(e instanceof TypeError ? NOT_ANSWERING : e instanceof Error ? e.message : String(e));
        setHealth(null);
      }
    };
    // Tray-resident: run the interval only while the window is visible, so a
    // hidden window costs zero timer wake-ups (not just early-returning ticks).
    const start = () => {
      if (id !== undefined) return;
      tick();
      id = window.setInterval(tick, 3000);
    };
    const stop = () => {
      if (id !== undefined) {
        window.clearInterval(id);
        id = undefined;
      }
    };
    const onVis = () => (document.hidden ? stop() : start());
    if (!document.hidden) start();
    document.addEventListener('visibilitychange', onVis);
    // Second, reliable start trigger: the Rust tray-reveal calls set_focus() right
    // after show(), and some webview backends don't emit visibilitychange on a
    // programmatic show — without this the badge can stick on "checking…" on the
    // launch-to-tray-then-Open path. start() is idempotent, so this can't double-run.
    window.addEventListener('focus', start);
    return () => {
      stop();
      document.removeEventListener('visibilitychange', onVis);
      window.removeEventListener('focus', start);
    };
  }, []);

  // OAIY Network: primaries asking to pair with this worker, counted on the Networking entry and asked wherever the
  // person is (NetworkPairingPrompt). Asked every few seconds while the window is shown; nothing while it is off.
  const [netWaiting, setNetWaiting] = useState(0);
  useEffect(() => {
    if (isolated) return;
    let cancelled = false;
    const look = async () => {
      if (document.hidden) return;
      try {
        const s = await networkApi.status();
        if (!cancelled) setNetWaiting(s.lends ? s.waiting : 0);
      } catch {
        /* starting, or an older desktop: no requests to show */
      }
    };
    void look();
    const id = window.setInterval(look, 4000);
    return () => {
      cancelled = true;
      window.clearInterval(id);
    };
  }, [isolated]);

  // A call ringing for the owner (RingDialog showing): a page in a webview is taken away meanwhile, as it would cover it.
  const [ringShowing, setRingShowing] = useState(false);
  const onRingShowing = useCallback((showing: boolean) => {
    setRingShowing(showing);
    if (showing) setMenuOpen(false);
  }, []);

  // The top bar's Refresh on a plugin's screen: each press loads the screen again, as opening it afresh does (a
  // message the screen still shows goes with it).
  const [pluginReloads, setPluginReloads] = useState(0);

  // A call going on now: the Agent's nav entry says so (the Agent page shows the call itself).
  // Asked only while there is a phone.
  const [onCall, setOnCall] = useState(false);
  useEffect(() => {
    if (phoneOn !== true) {
      setOnCall(false);
      return;
    }
    let cancelled = false;
    const look = async () => {
      // (the window hidden in the tray: nothing to show the badge on, asked again when it is shown)
      if (document.hidden) return;
      try {
        const calls = await phoneApi.calls();
        if (!cancelled) setOnCall(calls.length > 0);
      } catch {
        if (!cancelled) setOnCall(false);
      }
    };
    look();
    const id = window.setInterval(look, 2000);
    const shown = () => {
      if (!document.hidden) void look();
    };
    document.addEventListener('visibilitychange', shown);
    return () => {
      cancelled = true;
      window.clearInterval(id);
      document.removeEventListener('visibilitychange', shown);
    };
  }, [phoneOn]);

  // The calendar's pages are there while a plugin provides it: on one when it goes, go to Overview.
  useEffect(() => {
    const module = MODULE_VIEWS[view as BuiltinView];
    if (module && moduleOn(modules, module) === false) {
      // (the page is gone, not left by the person: no question that could keep them on a dead page; what it held is
      // said lost)
      const lost = hasUnsaved();
      forgetUnsaved();
      setViewNow('overview');
      if (lost) toast?.push({ kind: 'info', title: 'Plugin disabled', body: `The page closed before your changes to ${lost} could be saved.` });
    }
  }, [view, modules]); // eslint-disable-line react-hooks/exhaustive-deps

  // A plugin screen the user is on can disappear (plugin removed or turned
  // off, or its module went off): fall back to Overview rather than rendering
  // a dead page. Not before the desktop has said (`modules === null`), so a
  // plugin screen is never left on a guess.
  useEffect(() => {
    if (!view.startsWith('plugin:') || modules === null) return;
    if (pluginPageOf(sections, view)) return;
    // (gone, not left by the person, as above: asking whether to leave could keep them on a page that is not there)
    const lost = hasUnsaved();
    forgetUnsaved();
    setViewNow('overview');
    if (lost) toast?.push({ kind: 'info', title: 'Plugin removed or disabled', body: `The page closed before your changes to ${lost} could be saved.` });
  }, [view, modules, sections]); // eslint-disable-line react-hooks/exhaustive-deps

  // Mark AFTER render: the first open of a view still animates, a return does not.
  // A plugin screen once opened loses its "New" badge.
  useEffect(() => {
    visited.add(view);
    const section = findSection(sections, view);
    if (section && section.tabs.length > 1) lastTab[section.id] = view;
    if (view.startsWith('plugin:')) {
      const key = view.slice('plugin:'.length);
      setSeen((prev) => {
        if (prev.has(key)) return prev;
        const next = new Set(prev).add(key);
        writeSeen(next);
        return next;
      });
    }
  }, [view, visited, lastTab, sections]);

  const openSection = (s: NavSection) => {
    const last = lastTab[s.id];
    setView((last && s.tabs.some((t) => t.view === last) ? last : s.tabs[0].view) as View);
  };

  // Opening a page of a closed sub-menu (from the Overview, a plugin, the
  // Agent) opens the sub-menu, so the page shows where it is.
  const subOf = findSection(sections, view);
  const revealId = subOf?.sub ? subOf.id : null;
  useEffect(() => {
    if (revealId) setOpen(revealId, true);
    // Only on arriving at a page: a sub-menu closed while on one of its pages stays closed.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [view, revealId]);

  // One derived state drives the sidebar's "Running" / "Not answering". (A page that cannot read what it shows says
  // so itself, once, with its own "Try again": the top bar does not say it a second time.)
  const link: 'up' | 'down' | 'pending' = health ? 'up' : healthError ? 'down' : 'pending';
  const section = findSection(sections, view);
  // A plugin screen has no PAGE entry: its line comes from the page the plugin
  // contributed (a tab in a built-in section keeps that section's heading).
  const pluginView = view.startsWith('plugin:') ? view.split(':') : null;
  const activePluginPage = pluginView ? pluginPageOf(sections, view) : null;
  // A section with a sub-menu (the AI Receptionist): its pages are lines of the sidebar while the sidebar has
  // words. Where the sidebar is icons alone the sub-menu folds away, and its pages are the header's tabs instead, as
  // every other section's pages are: one icon in the sidebar a section, at every width.
  const folded = !!section?.sub && narrowSidebar;
  // A page's header: its name, the section's tabs beside the name, and (on a page of the dashboard's own) one line
  // under them on what the page is for. A page in a sub-menu has its own name as the title; once the sub-menu has
  // folded into tabs, the section is the title (its tabs name the pages). (`kicker`, the group, is no longer drawn:
  // the sidebar's labels say it.)
  const subTab = section?.sub && !folded ? section.tabs.find((t) => t.view === view) : undefined;
  const header = subTab
    ? {
        kicker: section!.label,
        title: subTab.label,
        copy: subTab.page ? `From the ${subTab.page.pluginName} plugin.` : PAGE[view as BuiltinView]?.copy ?? '',
      }
    : pluginView
    ? {
        kicker: section?.group ?? 'Work',
        title: section?.label ?? activePluginPage?.label ?? 'Plugin screen',
        copy: `From the ${activePluginPage?.pluginName ?? pluginView[1]} plugin.`,
      }
    : view === 'setup'
      ? {
          // One heading: the wizard's own ("Set up OAIY", a plugin's), which it gives here; no kicker over it.
          kicker: '',
          title: shownSetupHeading?.title ?? (setupPlugin ? 'Set up a plugin' : 'Set up OAIY'),
          copy:
            shownSetupHeading?.subtitle ??
            (setupPlugin ? 'Review permissions and set up the devices this plugin needs.' : PAGE.setup.copy),
        }
      : {
        kicker: section?.group ?? 'Home',
        title: section?.label ?? PAGE[view as BuiltinView].tab,
        copy: PAGE[view as BuiltinView].copy,
      };
  // A section's pages are tabs beside its name; a sub-menu's are in the sidebar instead, until it folds away.
  const tabbed = section && section.tabs.length > 1 && (!section.sub || folded) ? section : null;
  // Keep unavailable panels from mounting effects that contact live integrations.
  // Native HTTP and IPC enforce the same boundary independently of this UI.
  const isolatedUnavailable = isolated && view !== 'plugins' && !pluginView;
  const embedded = !isolated && EMBEDDED.has(view);
  // A section that holds a page in a webview (the Agent, Flows, Engines) is a whole application in the window: its
  // header is the one line alone (the name, the tabs, the buttons), so the page gets the height, on every page of
  // the section, so its tabs stay where they are from one to the next. What the page is for is the name's tooltip.
  const compact = !isolated && view !== 'setup' && !!section && section.tabs.some((t) => EMBEDDED.has(t.view as View));
  const visibleSections = sections.filter((s) => s.id !== SETTINGS.id);

  // A notice (a toast) never moves the page. Over a page of the dashboard's own it is drawn at the page's top right,
  // under the header, over the content. A page in a webview is laid over everything under the header, so there a
  // notice is one line in the header's own row, in the place given below (`top-notices`, between the tabs and the
  // buttons). The box the webview follows (EmbeddedPage) is the same with or without a notice.

  const navButton = (s: NavSection, idPrefix = '') => {
    const Icon = s.icon;
    const active = section?.id === s.id;
    const calling = s.id === 'agent' && onCall;
    const badge = newBadge(s, seen);
    if (s.sub) return navSub(s, calling, idPrefix);
    // What waits on this page: the Calendar's requests and the new messages (a page of its own when no plugin's
    // section holds it), and the computers asking to pair with this one. A count, which stays in the narrow sidebar.
    const count = s.id === 'network' ? netWaiting : s.tabs.reduce((n, t) => n + countOf(t.view), 0);
    const counted =
      count === 0
        ? null
        : s.id === 'network'
          ? `${count} computer${count === 1 ? '' : 's'} asking to pair`
          : s.tabs.some((t) => t.view === 'messages')
            ? `${count} new message${count === 1 ? '' : 's'}`
            : `${count} request${count === 1 ? '' : 's'} waiting`;
    const onCallId = `${idPrefix}nav-on-call`;
    return (
      <button
        type="button"
        key={s.id}
        data-nav=""
        className={`${active ? 'active' : ''}${calling ? ' on-call' : ''}`}
        aria-current={active ? 'page' : undefined}
        /* Below 1240px the label <span> is display:none and the icon is
           aria-hidden, which would leave the button with no accessible name at
           all — so name it explicitly. The name stays the section's even on a
           call (scripts find the Agent by it); the call is said in its description. */
        aria-label={counted ? `${s.label}, ${counted}` : s.label}
        aria-describedby={calling ? onCallId : undefined}
        title={
          calling
            ? 'Agent: on a call now. Open it to see the call.'
            : counted
              ? `${s.label}: ${counted}`
              : s.pluginName
                ? `${s.label}, from the ${s.pluginName} plugin`
                : s.label
        }
        onClick={() => openSection(s)}
      >
        <Icon size={18} />
        <span>{s.label}</span>
        {calling && (
          <em className="nav-badge on-call" id={onCallId}>
            On call
          </em>
        )}
        {badge && count === 0 && <em className="nav-badge">{badge}</em>}
        {count > 0 && <em className="nav-count">{count}</em>}
      </button>
    );
  };

  /**
   * A section with a sub-menu: its entry opens the page last open in it (the
   * first at first) and opens the sub-menu; the chevron opens and closes the
   * sub-menu alone, remembered for this viewer. Its pages are links of their
   * own, indented under it. In the narrow sidebar (icons only) its pages show
   * while one of them is open.
   */
  const navSub = (s: NavSection, calling: boolean, idPrefix = '') => {
    const Icon = s.icon;
    const inside = section?.id === s.id;
    const open = isOpen(s.id);
    const badge = newBadge(s, seen);
    const count = s.tabs.reduce((n, t) => n + countOf(t.view), 0);
    const countText = countWords;
    // The parent's count adds the requests and the new messages: said as what waits for the owner.
    const parentText = (n: number) => (s.tabs.some((t) => t.view === 'messages') && s.tabs.some((t) => t.view === 'calendar') ? `${n} waiting for you` : countText(n, s.tabs.find((t) => countOf(t.view) > 0)?.view));
    const subId = `${idPrefix}nav-sub-${s.id}`;
    const onCallId = `${idPrefix}nav-on-call`;
    return (
      <div key={s.id} className={`nav-sub${open ? ' is-expanded' : ''}${inside ? ' has-active' : ''}`}>
        <div className="nav-sub-head">
          <button
            type="button"
            data-nav=""
            data-parent={s.id}
            className={`nav-parent${inside ? ' active' : ''}${calling ? ' on-call' : ''}`}
            aria-current={inside && (!open || (narrowSidebar && !idPrefix)) ? 'page' : undefined}
            aria-label={s.label}
            aria-describedby={calling ? onCallId : undefined}
            title={s.pluginName ? `${s.label}, from the ${s.pluginName} plugin` : s.label}
            onClick={() => {
              setOpen(s.id, true);
              if (!inside) openSection(s);
            }}
          >
            <Icon size={18} />
            <span>{s.label}</span>
            {calling && (
              <em className="nav-badge on-call" id={onCallId}>
                On call
              </em>
            )}
            {/* The page's own "New" shows on the page while the sub-menu is open, here while it is
                closed; requests waiting come first (both would crowd the name out). */}
            {badge && count === 0 && <em className="nav-badge nav-badge-parent">{badge}</em>}
            {count > 0 && (
              <em className="nav-count nav-count-parent" title={parentText(count)}>
                {count}
              </em>
            )}
          </button>
          <button
            type="button"
            className="nav-toggle"
            aria-expanded={open}
            aria-controls={subId}
            aria-label={open ? `Close the ${s.label} menu` : `Open the ${s.label} menu`}
            title={open ? 'Close this menu' : 'Open this menu'}
            onClick={() => setOpen(s.id, !open)}
          >
            <ChevronDown size={15} />
          </button>
        </div>
        <div className="nav-children" id={subId} role="group" aria-label={s.label}>
          {s.tabs.map((t) => {
            const TabIcon = t.icon;
            const on = t.view === view;
            const n = countOf(t.view);
            const tabBadge = t.page?.badge && !seen.has(`${t.page.pluginId}:${t.page.navId}`) ? t.page.badge : null;
            return (
              <button
                type="button"
                key={t.view}
                data-nav=""
                data-child-of={s.id}
                className={`nav-child${on ? ' active' : ''}`}
                aria-current={on ? 'page' : undefined}
                aria-label={n ? `${t.label}, ${countText(n, t.view)}` : t.label}
                title={t.page ? `${t.label}, from the ${t.page.pluginName} plugin` : n ? `${t.label}: ${countText(n, t.view)}` : t.label}
                onClick={() => setView(t.view as View)}
              >
                <TabIcon size={16} />
                <span>{t.label}</span>
                {tabBadge && <em className="nav-badge">{tabBadge}</em>}
                {n > 0 && <em className="nav-count">{n}</em>}
              </button>
            );
          })}
        </div>
      </div>
    );
  };

  const renderSidebar = (idPrefix = '') => (
      <>
        <div className="brand">
          <strong>OAIY</strong>
          <span>Orchestrate AI Yourself</span>
        </div>

        <nav aria-label="Primary" onKeyDown={(e) => onSidebarKey(e, setOpen, isOpen)}>
          {visibleSections.map((s, i) => {
            const prev = visibleSections[i - 1];
            const heading = s.group !== 'Home' && prev?.group !== s.group && (
              <span key={`group-${s.group}`} className="nav-group" aria-hidden>
                {s.group}
              </span>
            );
            // A plugin's own sections are already at the end of their group
            // (sections.ts), after the built-ins, so a plugin extends the app
            // without displacing them.
            return [heading, navButton(s, idPrefix)];
          })}
        </nav>

        {/* Whether OAIY is answering: a dot and a word or two, where the eye rests least. It opens Services, as the
            bar at the foot of every page did. (In the narrow sidebar the dot alone: its name says the rest.) */}
        <button
          type="button"
          className={`api-status is-${link}`}
          aria-label={link === 'up' ? 'OAIY is running. Open Services.' : link === 'down' ? 'OAIY is not answering. Open Services.' : 'OAIY is starting. Open Services.'}
          title={link === 'up' ? `OAIY ${health?.version ?? ''} is running on this computer`.replace('  ', ' ') : link === 'down' ? (healthError ?? 'OAIY is not answering') : 'Asking OAIY…'}
          onClick={() => setView('services')}
        >
          <i aria-hidden />
          <span>{link === 'up' ? 'Running' : link === 'down' ? 'Not answering' : 'Starting…'}</span>
        </button>

        <button
          className={section?.id === SETTINGS.id ? 'settings active' : 'settings'}
          type="button"
          aria-current={section?.id === SETTINGS.id ? 'page' : undefined}
          aria-label="Settings"
          title="Settings"
          onClick={() => {
            // Settings may have a plugin's tabs after its own: back to the one last open.
            const settings = sections.find((s) => s.id === SETTINGS.id);
            if (settings) openSection(settings);
            else setView('settings');
          }}
        >
          <Settings2 size={18} />
          <span>Settings</span>
        </button>
        {SERVER_PAGE && (
          <button type="button" className="settings" aria-label="Sign out" title="Sign out"
            onClick={() => void signOut().catch((e: unknown) => toast?.push({ kind: 'error', title: 'You are still signed in', body: e instanceof Error ? e.message : String(e) }))}>
            <LogOut size={18} />
            <span>Sign out</span>
          </button>
        )}
      </>
  );

  return (
    <div className="app-shell">
      <a className="skip" href="#main">Skip to dashboard</a>
      <RingDialog on={phoneOn === true} onShowing={onRingShowing} />
      <div className="sidebar-rail" aria-hidden={menuOpen || undefined} inert={menuOpen}>
        <aside className="sidebar">{renderSidebar()}</aside>
      </div>
      <dialog ref={menu} id="workspace-navigation" className="workspace-nav-dialog" aria-label="Workspace navigation"
        onCancel={() => setMenuOpen(false)} onClose={() => setMenuOpen(false)}
        onClick={event => { if (event.target === event.currentTarget) setMenuOpen(false); }}>
        {menuOpen && <div className="sidebar">
          <button className="icon-button nav-dismiss" type="button" aria-label="Close navigation" onClick={() => setMenuOpen(false)}><X size={18} /></button>
          {renderSidebar('drawer-')}
        </div>}
      </dialog>

      <main id="main" className={compact ? 'workspace is-compact' : 'workspace'} tabIndex={-1}>
        <header className={compact ? 'topbar is-compact' : 'topbar'}>
          {/* One header on every page. Its first row is the same everywhere, 48px: the page's name at one size and
              in one place, the section's tabs beside it, and the buttons at the right, so the name never jumps or
              changes size as a person goes down the sidebar. A page of the dashboard's own has one more row under
              it, a line on what the page is for; a section with a page in a webview has the first row alone (the
              line is the name's tooltip, and its description for a screen reader), as a short window and a phone
              have. No group word over the name: the sidebar's own labels say it. */}
          <div className="top-row">
            <div className="top-heading">
              <button className="icon-button nav-launch" type="button" aria-label="Open workspace navigation" aria-haspopup="dialog"
                aria-controls="workspace-navigation" aria-expanded={menuOpen} onClick={() => setMenuOpen(true)}><Menu size={19} /></button>
              <h1 id="workspace-title" title={header.copy || undefined} aria-description={compact ? header.copy || undefined : undefined}>
                {header.title}
              </h1>
              {tabbed && <SectionTabs section={tabbed} view={view} onSelect={(v) => setView(v)} count={tabCount} folded={folded} />}
            </div>
            {/* Where a notice is drawn while a page in a webview is open (Toasts.tsx): in this row, beside the
                buttons, as the webview covers everything under the header. */}
            {embedded && <div className="top-notices" ref={toastSlot} />}

            <div className="top-actions">
            {pluginView && (
              <button
                type="button"
                className="button secondary top-refresh"
                aria-label="Refresh this plugin's screen"
                title="Load this plugin's screen again, as opening it afresh does (a message it still shows is cleared)"
                onClick={() => setPluginReloads((n) => n + 1)}
              >
                <RotateCw size={13} /> <span>Refresh</span>
              </button>
            )}
            {/* One button showing the theme you would switch TO, matching the
                web app. The label is an action rather than a state, so
                aria-pressed is gone: this does something, it does not report
                whether it is on. */}
            <button
              type="button"
              className="icon-button"
              aria-label={theme === 'dark' ? `Switch to the ${THEME_LABEL.light.toLowerCase()}` : `Switch to the ${THEME_LABEL.dark.toLowerCase()}`}
              title={theme === 'dark' ? THEME_LABEL.light : THEME_LABEL.dark}
              onClick={() => setTheme(theme === 'dark' ? 'light' : 'dark')}
            >
              {theme === 'dark' ? <Sun size={16} /> : <Moon size={16} />}
            </button>
            <button
              className="button secondary top-site"
              type="button"
              aria-label="Open oaiy.com in your browser"
              title="Open oaiy.com in your browser"
              onClick={() => openExternal('https://oaiy.com')}
            >
              <span>oaiy.com</span> <ExternalLink size={13} />
            </button>
            </div>
          </div>
          {!compact && header.copy && <p className="top-copy">{header.copy}</p>}
        </header>

        <section
          id="workspace-page"
          className={`view view-${view}`}
          role={tabbed ? 'tabpanel' : undefined}
          aria-labelledby={tabbed ? `tab-${view}` : 'workspace-title'}
        >
          {/* OAIY's API is refusing this window (it could not be given its key): said here once, on every page. */}
          <WindowKeyBanner />
          {isolated && (
            <div className="banner banner-pending" role="status">
              <span><strong>Isolated local qualification.</strong> Only plugins and their screens are available. AI, accounts, engines, flows and setup are unavailable.</span>
            </div>
          )}
          {/* Asked wherever the person is, above a page in a webview too (which is laid below them), and kept
              across pages rather than asked again at each. */}
          {!isolated && (
            <div className="view-prompts">
              {/* (not on the page that lists the same requests under "Waiting for you", as Networking's are not on
                  Networking: each request asked once) */}
              {view !== 'connections' && <PairingPrompt />}
              {/* (on Connections too, whose list has only the apps already let in) */}
              <OrchestrationPrompt />
              {view !== 'network' && <NetworkPairingPrompt waiting={netWaiting} onOpen={() => setView('network')} />}
            </div>
          )}
          {/* A page in a webview of its own: the desktop lays it over this box (and takes it away while a call rings,
              whose dialog it would cover). Distinct key prefix from the sibling `.content-page` so React never hits
              a duplicate-key collision and duplicates EmbeddedPage nodes across re-renders. */}
          {embedded && <EmbeddedPage key={`embedded-${view}`} page={view as 'agent' | 'flows' | 'engines'} covered={ringShowing || menuOpen} />}
          {/* Keyed so React remounts the scroller on a view change — otherwise
              the next view opens at the previous one's scroll offset. `revisit`
              suppresses the entrance animation the second time you open a panel,
              so navigation feels instant instead of replaying a staggered reveal
              on every switch. `page-fill`: a plugin screen fills the page down
              to the dock and scrolls on its own. */}
          <div
            hidden={embedded}
            className={`content-page${visited.has(view) ? ' revisit' : ''}${pluginView || view === 'setup' ? ' page-fill' : ''}`}
            key={`content-${view}`}
          >
            {isolatedUnavailable ? (
              <div className="panel">
                <p>This page is unavailable during isolated local qualification.</p>
                <button type="button" className="btn btn-primary" onClick={() => setView('plugins')}>Open Plugins</button>
              </div>
            ) : <>
            {view === 'overview' && (
              <OverviewPanel
                onNavigate={(v) => setView(v)}
                onOpenPluginScreen={(pluginId, navId) => setView(`plugin:${pluginId}:${navId}`)}
              />
            )}
            {pluginView && (
              <PluginScreenPage pluginId={pluginView[1]} navId={pluginView[2]} reload={pluginReloads} onNavigate={(v) => setView(v)} />
            )}
            {view === 'services' && <ServicesPanel />}
            {view === 'network' && <NetworkPanel onNavigate={(v) => setView(v)} />}
            {view === 'engine-workers' && <EngineWorkersPanel onOpenNetworking={() => setView('network')} />}
            {view === 'flow-workers' && <FlowWorkersPanel onOpenNetworking={() => setView('network')} />}
            {view === 'plugins' && <PluginsPanel />}
            {view === 'runs' && (
              <RunsPanel
                onOpenEditor={(flowId) => {
                  setView('flows');
                  // (that run's flow, opened in the editor as it shows; where there is no editor's page to tell, the
                  // editor alone)
                  void openFlowInEditor(flowId).catch(() => {});
                }}
              />
            )}
            {view === 'calendar' && <CalendarPanel onOpenHours={() => setView('hours')} />}
            {view === 'hours' && (
              <HoursPanel
                onOpenCalendar={() => setView('calendar')}
                onOpenServices={() => setView('services')}
                phonePage={phonePage && { where: phonePage.where, open: () => setView(phonePage.view as View) }}
              />
            )}
            {view === 'contacts' && <ContactsPanel open={contactToOpen} onOpened={() => setContactToOpen(null)} />}
            {view === 'messages' && (
              <MessagesPanel
                onOpenContact={(key) => {
                  setContactToOpen(key);
                  setView('contacts');
                }}
                onOpenAgent={() => setView('agent')}
              />
            )}
            {view === 'transfers' && <TransfersPanel />}
            {view === 'models' && <ModelsPanel onOpenEngines={() => setView('engines')} />}
            {view === 'providers' && <AiProvidersPanel />}
            {view === 'connections' && <ConnectionsPanel />}
            {view === 'orchestration' && <OrchestrationPanel onOpenNetwork={() => setView('network')} />}
            {view === 'python' && <PythonPanel />}
            {view === 'settings' && <SettingsPanel />}
            {view === 'backup' && <BackupSettings />}
            {view === 'storage' && <StorageSettings />}
            {view === 'agent-settings' && <AgentSettingsPanel onOpenEngines={() => setView('engines')} />}
            {view === 'setup' && (
              <SetupHeading.Provider value={putSetupHeading}>
                <SetupPage
                  key={setupKey}
                  pluginId={setupPlugin}
                  step={setupStep}
                  onExit={() => setView(setupReturn === 'setup' ? 'overview' : setupReturn)}
                  onNavigate={(v) => setView(v)}
                />
              </SetupHeading.Provider>
            )}
            </>}
          </div>
        </section>
        {/* (no bar at the foot: whether OAIY is answering is at the foot of the sidebar, its address in Settings →
            General, and "Keys stay on this computer" on AI providers, where keys are typed) */}
      </main>
    </div>
  );
}
