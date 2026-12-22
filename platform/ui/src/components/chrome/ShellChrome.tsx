import {
  AlertTriangle,
  Menu,
  X,
  Check,
  ChevronRight,
  Copy,
  Database,
  Download,
  Ellipsis,
  ListChecks,
  LockKeyhole,
  Moon,
  Package,
  Plus,
  Server,
  Settings2,
  Share2,
  Sun,
  Workflow,
  type LucideIcon,
} from 'lucide-react';
import { useEffect, useRef, type ReactNode } from 'react';
import type { FeatureId } from '@oaiy/shared/capabilities/features';
import { useFocusTrap } from '../../hooks/useFocusTrap';

/**
 * OAIY shell chrome — the sidebar, topbar and endpoint dock from the OAIY
 * design system.
 *
 * These three pieces are purely presentational: every label, flag and callback
 * arrives as a prop from OAIYApp, which still owns all the state. Keeping them
 * here (rather than inline in OAIYApp's 1200-line render) is what makes the
 * brand chrome readable as one thing.
 *
 * Layout comes from the `.app-shell` / `.oaiy-*` block at the bottom of
 * index.css — a 222px sidebar plus a 72px topbar / canvas / 64px dock grid.
 */

/**
 * The editor's sections. Each is a view in its main area, never a popup:
 *
 *   Workflows  the flows rail and the canvas
 *   Data       what a flow's Database nodes stored
 *   Queue      flows running in this editor, and what they returned this session
 *   Packages   .oaiy flow packages: their sources, and loading one
 *   Settings   services, API keys, constants, security, general, appearance
 *
 * In OAIY's window the dashboard's own "Run history" tab (beside "Editor")
 * lists every run on the machine; Queue is only this editor's.
 */
export type EditorSection = 'workflows' | 'data' | 'queue' | 'packages' | 'settings';

export interface ShellNavItem {
  id: EditorSection;
  label: string;
  icon: LucideIcon;
  /** Shown in the tooltip: what the section is. */
  hint: string;
  active: boolean;
  onClick: () => void;
  /** A count beside the label (the queue's running flows). */
  badge?: ReactNode;
}

const SECTIONS: Array<{ id: EditorSection; label: string; icon: LucideIcon; hint: string }> = [
  { id: 'workflows', label: 'Flows', icon: Workflow, hint: 'Your flows, on the canvas' },
  { id: 'data', label: 'Data', icon: Database, hint: "What the open flow's Database nodes stored" },
  { id: 'queue', label: 'Queue', icon: ListChecks, hint: 'Flows running in this editor, and their results this session' },
  { id: 'packages', label: 'Packages', icon: Package, hint: 'Flow packages (.oaiy): flows, macros and nodes to load' },
];
export const SETTINGS_ITEM = { id: 'settings' as const, label: 'Settings', icon: Settings2, hint: 'Services, API keys, constants, security' };

/**
 * The sections, and which is showing: the same for the web rail and for the tabs in OAIY's window.
 *
 * `features` is what the editor can do here (lib/caps.ts): Packages is left out where its feature is off, which is everywhere but OAIY's
 * own window (loading a package uses the desktop's own commands, which a browser tab does not have). Left out, every section shows, as
 * it did before the editor knew where it was.
 */
export function shellNavItems(
  section: EditorSection,
  onSelect: (s: EditorSection) => void,
  badges: Partial<Record<EditorSection, ReactNode>> = {},
  features?: Readonly<Partial<Record<FeatureId, boolean>>>,
  inOaiy = false,
): ShellNavItem[] {
  return SECTIONS.filter((s) => s.id !== 'packages' || features?.packages !== false).map((s) => ({
    ...s,
    // In OAIY's window the page is already "Flows" (the window's title, and its sidebar) and its tab "Editor": the
    // section that shows the canvas is called by what it shows, so the same word is not on three rows.
    ...(inOaiy && s.id === 'workflows' ? { label: CANVAS_LABEL, hint: 'The open flow, on the canvas' } : {}),
    active: section === s.id,
    onClick: () => onSelect(s.id),
    badge: badges[s.id],
  }));
}
/** What the canvas's section is called in OAIY's window (see shellNavItems). */
export const CANVAS_LABEL = 'Canvas';

/**
 * In OAIY's window: the editor's sections as quiet text tabs in its one row, after the flow's name. Words alone,
 * the open one underlined: the dashboard's own tabs (Editor / Run history / On other computers) are the segmented
 * bar right above, and a second bar of the same kind under it read as one control drawn twice.
 */
export function ShellQuietTabs({ items }: { items: ShellNavItem[] }) {
  return (
    <nav className="oaiy-quiet-tabs" role="tablist" aria-label="The editor's sections">
      {items.map((item) => (
        <button type="button" role="tab" key={item.id} className={item.active ? 'active' : ''} aria-selected={item.active} title={`${item.label}: ${item.hint}`} onClick={item.onClick}>
          <span>{item.label}</span>
          {item.badge}
        </button>
      ))}
    </nav>
  );
}


/* ------------------------------------------------------------------ sidebar */

export function ShellSidebar({
  navOpen = false,
  isPhone = false,
  onCloseNav,
  items,
  onNewFlow,
  onOpenSettings,
  settingsActive,
  companionOnline,
  companionDetail,
  engineAction,
  onInstall,
}: {
  /** Below md the rail is off-canvas; this slides it in. Ignored above md,
   *  where the rail is part of the grid and always present. */
  navOpen?: boolean;
  isPhone?: boolean;
  onCloseNav?: () => void;
  /** The sections (shellNavItems), the one showing marked. */
  items: ShellNavItem[];
  onNewFlow: () => void;
  onOpenSettings: () => void;
  settingsActive: boolean;
  companionOnline: boolean;
  companionDetail: string;
  /** Under the engine card: where to get OAIY Desktop, while none answers. */
  engineAction?: ReactNode;
  /** Install the editor as an app. Given only while the browser is offering to: no button otherwise. */
  onInstall?: () => void;
}) {
  const sidebarRef = useRef<HTMLElement>(null);
  const closeRef = useRef<HTMLButtonElement>(null);
  useFocusTrap(sidebarRef, isPhone && navOpen, closeRef);
  useEffect(() => {
    if (!isPhone || !navOpen) return;
    const onKey = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        event.preventDefault();
        event.stopImmediatePropagation();
        onCloseNav?.();
      }
    };
    document.addEventListener('keydown', onKey, true);
    return () => document.removeEventListener('keydown', onKey, true);
  }, [isPhone, navOpen, onCloseNav]);
  const nav = items;

  // Every control in the rail dismisses the drawer as well as doing its job.
  // Wrapped once here rather than at each call site: half of these open a panel
  // rather than switch view, and those were left sitting BEHIND the open
  // drawer. Centralising it also means a nav entry added later cannot forget.
  const andClose = (fn?: () => void) => () => {
    fn?.();
    onCloseNav?.();
  };

  return (
    <>
    {/* Scrim: only rendered while the drawer is open, and only reachable below
        md because the drawer cannot open above it. */}
    {navOpen && (
      <div className="oaiy-nav-scrim" onClick={onCloseNav} aria-hidden="true" />
    )}
    <aside id="oaiy-navigation" ref={sidebarRef} className={`oaiy-sidebar${navOpen ? ' is-open' : ''}`} inert={isPhone && !navOpen} aria-hidden={isPhone && !navOpen ? true : undefined} role={isPhone && navOpen ? 'dialog' : undefined} aria-modal={isPhone && navOpen ? true : undefined} aria-label="Application navigation">
      {isPhone && <button ref={closeRef} type="button" className="oaiy-nav-close oaiy-icon-btn" onClick={onCloseNav} aria-label="Close navigation"><X size={20} /></button>}
      <div className="oaiy-brand">
        <strong>OAIY</strong>
        <span>Orchestrate AI Yourself</span>
        <small>Connect. Draw. Run.</small>
      </div>

      <button className="oaiy-new" type="button" aria-label="New flow" onClick={andClose(onNewFlow)}>
        <Plus size={17} />
        <span>New flow</span>
      </button>

      <nav className="oaiy-nav" aria-label="Primary">
        {nav.map((item) => {
          const Icon = item.icon;
          return (
            <button
              type="button"
              key={item.id}
              className={item.active ? 'active' : ''}
              aria-current={item.active ? 'page' : undefined}
              aria-label={item.label}
              title={`${item.label}: ${item.hint}`}
              onClick={andClose(item.onClick)}
            >
              <Icon size={18} />
              <span>{item.label}</span>
              {item.badge}
            </button>
          );
        })}
      </nav>

      <div className="oaiy-fill" />

      <div
        className={companionOnline ? 'oaiy-engine' : 'oaiy-engine off'}
        title={companionDetail}
      >
        <Server size={17} />
        <span>
          <strong>Local engine</strong>
          <small>{companionDetail}</small>
        </span>
        <i />
      </div>
      {engineAction}

      {onInstall && (
        <button
          className="oaiy-settings-btn oaiy-install-btn"
          type="button"
          aria-label="Install app"
          title="Install OAIY as an app on this device"
          onClick={andClose(onInstall)}
        >
          <Download size={18} />
          <span>Install app</span>
        </button>
      )}

      <button
        className={settingsActive ? 'oaiy-settings-btn active' : 'oaiy-settings-btn'}
        type="button"
        aria-label="Settings"
        aria-current={settingsActive ? 'page' : undefined}
        title={`${SETTINGS_ITEM.label}: ${SETTINGS_ITEM.hint}`}
        onClick={andClose(onOpenSettings)}
      >
        <Settings2 size={18} />
        <span>Settings</span>
      </button>

      <div className="oaiy-trust">
        <LockKeyhole size={13} />
        <span>Keys stay on this device</span>
      </div>
    </aside>
    </>
  );
}

/* -------------------------------------------------------------------- topbar */

export function ShellTopbar({
  onOpenNav,
  navOpen = false,
  crumb,
  children,
  chips,
  savedLabel,
  savedMark = 'saved',
  theme,
  onSetTheme,
  actions,
  lead,
  tabs,
}: {
  /** Opens the off-canvas nav. Only rendered below md, where the rail is not
   *  in the grid — above md the rail is always visible and needs no opener. */
  onOpenNav?: () => void;
  navOpen?: boolean;
  /** Uppercase breadcrumb line, e.g. `Workflows › Image Review Loop`. */
  crumb: string;
  /** The title row — an editable name input, or a plain heading. */
  children: ReactNode;
  chips?: ReactNode;
  savedLabel?: string;
  /** What stands beside it: a tick once it is saved, dots while it is being saved, a warning when it is not. */
  savedMark?: 'saved' | 'saving' | 'problem';
  theme: 'light' | 'dark';
  /** Absent in OAIY's window, where the theme is OAIY's (its sidebar switches it). */
  onSetTheme?: (t: 'light' | 'dark') => void;
  actions?: ReactNode;
  /**
   * In OAIY's window the bar is ONE row (OAIY's own header, with the page's title and tabs, is right above it):
   * `lead` at its left (New flow), then the names and the saved state, then `tabs` (the sections, as quiet text
   * tabs), and the icon buttons at the right. No breadcrumb: the window says where this is.
   */
  lead?: ReactNode;
  tabs?: ReactNode;
}) {
  const oneRow = !!tabs;
  return (
    <header className={oneRow ? 'oaiy-topbar one-row' : 'oaiy-topbar'}>
      {lead}
      {onOpenNav && (
        <button
          type="button"
          className="oaiy-nav-open oaiy-icon-btn"
          onClick={onOpenNav}
          aria-label="Open navigation"
          aria-expanded={navOpen}
          aria-controls="oaiy-navigation"
          title="Menu"
        >
          <Menu size={18} />
        </button>
      )}
      <div className="oaiy-title">
        {oneRow ? null : (
          <span>
            OAIY <ChevronRight size={12} /> {crumb}
          </span>
        )}
        <div>
          {children}
          {chips}
          {savedLabel && (
            <small className={`oaiy-saved ${savedMark}`} role={savedMark === 'problem' ? 'alert' : undefined}>
              {savedMark === 'problem' ? <AlertTriangle size={13} /> : savedMark === 'saving' ? <Ellipsis size={13} /> : <Check size={13} />}
              {savedLabel}
            </small>
          )}
        </div>
      </div>
      {tabs}
      <div className="oaiy-actions">
        {/* One button, not two. A segmented pair spends double the width to
            say what one icon says, and in a topbar that already overflows on a
            phone that is width taken from controls that have nowhere else to
            go. It shows the theme you would switch TO, which is the thing you
            are choosing -- so the label is an action ("Switch to X"), not a
            state, and aria-pressed is gone with it: this is a button that does
            something, not a toggle reporting whether it is on. */}
        {onSetTheme && (
          <button
            type="button"
            className="oaiy-icon-btn"
            // (what it does, in a person's words: the design system's names for the two themes mean nothing here)
            aria-label={theme === 'dark' ? 'Light theme' : 'Dark theme'}
            title={theme === 'dark' ? 'Light theme' : 'Dark theme'}
            onClick={() => onSetTheme(theme === 'dark' ? 'light' : 'dark')}
          >
            {theme === 'dark' ? <Sun size={16} /> : <Moon size={16} />}
          </button>
        )}
        {actions}
      </div>
    </header>
  );
}

/** A round icon action for the topbar's right-hand cluster. */
export function ShellIconAction({
  label,
  on,
  onClick,
  children,
  title,
}: {
  label: string;
  on?: boolean;
  onClick: () => void;
  children: ReactNode;
  title?: string;
}) {
  return (
    <button
      type="button"
      className={`oaiy-icon-btn ${on ? 'on' : ''}`}
      aria-label={label}
      title={title ?? label}
      onClick={onClick}
    >
      {children}
    </button>
  );
}

/* ---------------------------------------------------------------------- dock */

export function ShellDock({
  companionOnline,
  endpointLabel,
  endpointUrl,
  onCopyEndpoint,
  shared,
  onManage,
  manageLabel,
}: {
  companionOnline: boolean;
  endpointLabel: string;
  endpointUrl: string;
  onCopyEndpoint: () => void;
  shared: boolean;
  onManage: () => void;
  manageLabel: string;
}) {
  return (
    <footer className={companionOnline ? 'oaiy-dock' : 'oaiy-dock off'}>
      <button type="button" onClick={onManage}>
        <i />
        <span>
          <strong>{endpointLabel}</strong>
          <small>{companionOnline ? 'companion connected' : 'browser only'}</small>
        </span>
      </button>
      <div className="oaiy-dock-url">
        <code>{endpointUrl}</code>
        <button
          type="button"
          className="oaiy-icon-btn"
          aria-label="Copy endpoint URL"
          title="Copy endpoint"
          onClick={onCopyEndpoint}
        >
          <Copy size={14} />
        </button>
      </div>
      <em className={shared ? 'ok' : ''}>
        {shared ? <Check size={12} /> : <Share2 size={12} />}
        {shared ? 'HTTP drivable' : 'not shared'}
      </em>
      <em>
        <LockKeyhole size={12} /> Runs on this device
      </em>
      <button type="button" onClick={onManage}>
        {manageLabel} <ChevronRight size={13} />
      </button>
    </footer>
  );
}
