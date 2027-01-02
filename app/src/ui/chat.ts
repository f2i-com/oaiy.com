/**
 * The chat pane: the conversation with the agent, streamed as it arrives,
 * with a row per tool call; and the prompt box, which also takes slash
 * commands.
 *
 * The log reads oldest first, the newest just above the message box, and
 * keeps to the bottom while the reader is there (chat/scroll.ts). What each
 * person said is grouped under their
 * name (a run: one speaker, one header), a call's and a text thread's words
 * are shown without the labels the agent reads them with (transcript.ts), and
 * tool calls made one after another fold into one "Used N tools" row.
 */
import { stripInjectedUserContext, SUMMARY_HEAD, type AgentEvent } from '../agent/agent';
import type { Attachment, ToolCall, ToolResult, Turn } from '../agent/protocol';
import type { Vfs } from '../vfs/vfs';
import { planAfter, planChanges, readPlan, readTasks, settlePlan, type Plan } from '../agent/tools';
import { formatTokens } from '../agent/context';
import { clear, h } from './dom';
import { fileIcon, icon } from './icons';
import { confirmAction } from './modal';
import { IN_WINDOW } from './where';
import { mediaElement, mediaKind, type Media } from './media';
import { linkedText, renderMarkdown } from './markdown';
import { SessionPicker, tabKind, tabName, type ConversationTab } from './sessionPicker';
import { closeContactCard } from './contactCard';
import { activityText, argLines, clip, duration, mediaPrompt, prettyResult, summarizeCall, toolDoing, toolIcon, toolLabel } from './chat/tools';
import {
  clock,
  conversationKind,
  dayLabel,
  formatNumber,
  initials,
  noteForPeople,
  parseCallEnd,
  parseCallStart,
  parseFlowAsk,
  parseOutreachNote,
  parsePhoneTurn,
  timeLabel,
  wayOf,
  type CallStart,
  type OutreachNote,
  type Part,
} from './chat/transcript';
import { outreachCard, outreachNoteElement, type OutreachHost } from './chat/outreachCard';
import { Follow, anchorIndex, anchoredScrollTop } from './chat/scroll';
import { thinkingLabel, thinkingStatus, type ThinkingCount } from './chat/thinking';
import { renderDeliverablesCard, showReverted } from './chat/deliverablesCard';
import { SLASH_COMMANDS, attachComposerAutocomplete, type ComposerAutocomplete, type SlashCommandItem } from './chat/mentions';
import { asideAfterLoading, asideAfterPuttingBack, composerHint, isCommand, keySends, touchScreen, waitingPlaceholder, type Aside, type Waiting } from './chat/composer';
import { useToolArgs } from '../agent/useTool';

/** Format a byte size compactly for attachment chips. */
function formatBytes(n: number): string {
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(n < 10 * 1024 ? 1 : 0)} KB`;
  return `${(n / (1024 * 1024)).toFixed(1)} MB`;
}

/** How long a flag waits for a comment before it goes without one. */
const FLAG_WAIT_SECONDS = 10;
/**
 * Streamed text (the reply, thinking, a tool call being written) arrives in
 * hundreds of pieces a second; redrawing a long text for each froze the page
 * and could garble the display. Each box redraws at most this often, with all
 * that has arrived by then.
 */
const STREAM_REDRAW_MS = 80;

/** What the model was sent for a step, as text to read: the system prompt, the tools, then the conversation. */
function promptText(e: { system: string; turns: Turn[]; tools: string[] }): string {
  const parts = [`━━ SYSTEM PROMPT ━━\n${e.system}`, `━━ TOOLS ━━\n${e.tools.join(', ')}`];
  for (const t of e.turns) {
    if (t.role === 'user') parts.push(`━━ ${t.automatic ? 'OAIY' : 'USER'} ━━\n${t.text}${t.images?.length ? `\n[${t.images.length} image(s)]` : ''}`);
    else if (t.role === 'assistant') parts.push(`━━ MODEL ━━\n${[t.text, ...t.calls.map((c) => `→ ${c.name} ${JSON.stringify(c.input, null, 2)}`)].filter(Boolean).join('\n')}`);
    else parts.push(...t.results.map((r) => `━━ RESULT of ${r.name}${r.isError ? ' (error)' : ''} ━━\n${r.content}${r.images?.length ? `\n[${r.images.length} image(s)]` : ''}`));
  }
  return parts.join('\n\n');
}

/** Steps after the one in progress that the checklist shows before folding the rest into "+N more". */
const PLAN_UPCOMING = 4;
/** How many steps' prompts are kept to read, behind the context meter. */
const PROMPTS_KEPT = 12;

/** A message of the person's longer than this (lines, or characters) is shown folded to its first lines. */
const FOLD_LINES = 14;
const FOLD_CHARS = 1500;

/** How many turns of a saved conversation are drawn at a time (the latest first; older ones as the log is scrolled up to them). */
const REPLAY_PAGE = 60;

/** What the Clear button says it does, while there is no run to stop first. */
const CLEAR_TITLE = 'Clear this conversation: its messages go and the model\'s context is empty again. The project\'s files stay.';

/** Where the last page of `turns` starts: `size` turns back, moved back to the request they belong to. */
function pageStart(turns: Turn[], size: number): number {
  let from = Math.max(0, turns.length - size);
  while (from > 0 && turns[from]?.role !== 'user') from--;
  return from;
}

/** Who is on a call, as the chat says it: their name, or their number as it is read ("0491 570 006"). */
function callerName(name: string): string {
  return /^\+?[\d\s()-]{6,}$/.test(name.trim()) ? formatNumber(name) : name;
}

/** The way the last of some turns came (a call or a text), for the dividers that follow them. */
function lastWay(turns: Turn[]): 'call' | 'sms' | null {
  for (let i = turns.length - 1; i >= 0; i--) {
    const way = wayOf(turns[i]);
    if (way) return way;
  }
  return null;
}

/** Who said something: the person, the agent, the caller, the one texting, or a flow. */
type Speaker = 'you' | 'agent' | 'caller' | 'texter' | 'flow';

/** The person's own conversation: a project's, the Front desk's runner, or "Set up OAIY". */
type OwnKind = 'project' | 'runner' | 'setup';

type Suggestion = { icon: string; label: string; prompt?: string };
const SUGGESTIONS: Record<OwnKind, { title: string; text: string; ideas: Suggestion[] }> = {
  runner: {
    title: 'Your front desk',
    text: 'Review recent calls and texts, or update what the receptionist tells people.',
    ideas: [
      { icon: 'message', label: 'Review today’s enquiries', prompt: 'What did callers and texters ask about today?' },
      { icon: 'calendar', label: 'Update availability', prompt: "This week, tell callers we're booked until Friday." },
      { icon: 'phone', label: 'Set a call guideline', prompt: "Don't quote prices for jobs that take more than a day." },
      { icon: 'file-text', label: 'Update services and prices', prompt: 'Add our services and prices to the knowledge files.' },
    ],
  },
  project: {
    title: 'Work on this project',
    text: 'Ask OAIY to explore the files, build something, or work through a change with you.',
    ideas: [
      { icon: 'folder-open', label: 'Explore the project', prompt: 'Explain what this project does and where to start reading.' },
      { icon: 'globe', label: 'Build a website', prompt: 'Build a one-page site with a contact form.' },
      { icon: 'app', label: 'Create a small app', prompt: 'Build a task list app where I can add tasks and mark them complete.' },
      { icon: 'list', label: 'Tackle a TODO', prompt: 'Find the TODOs in this project and help me fix the first one.' },
    ],
  },
  setup: {
    title: 'Set up OAIY',
    text: 'Choose what to set up. OAIY can check this computer and guide you through the next step.',
    ideas: [
      { icon: 'phone', label: 'Set up my business phone' },
      { icon: 'cpu', label: 'What can OAIY do on this computer?' },
      { icon: 'message', label: 'Use ChatGPT instead of a local model' },
      { icon: 'activity', label: 'Check that everything in OAIY is working' },
    ],
  },
};

/** What is in the message box and not sent: written, attached, and set aside while a sent message was edited in its place. */
export interface Draft {
  text: string;
  files: File[];
  aside?: Aside | null;
}

const OWN_ICON: Record<OwnKind, string> = { project: 'sparkle', runner: 'compass', setup: 'settings' };

export class ChatPane {
  readonly element = h('section.chat');
  /**
   * The log is not read out as it changes (a streamed reply is drawn again many times a second, and would be read out
   * piece by piece, or not at all while a run kept it busy): what a screen reader hears is said by `announcer`.
   */
  private readonly log = h('div.chat-log', { role: 'log', 'aria-live': 'off', 'aria-label': 'Conversation' });
  /** What a screen reader is told as the conversation goes: a reply once it is written, the app's notes, the other end's words. */
  private readonly announcer = h('div.sr-only', { 'aria-live': 'polite', 'aria-atomic': 'true' });
  private readonly input = h('textarea.chat-input', { rows: 1, placeholder: 'Ask OAIY…', 'aria-label': 'Message the agent', 'aria-describedby': 'composer-hint' }) as HTMLTextAreaElement;
  private readonly send = h('button.send-button', { type: 'button' }) as HTMLButtonElement;
  private readonly attachButton = h('button.attach', { type: 'button', title: 'Attach files or images (or drop them here, or paste an image)', 'aria-label': 'Attach files' }, icon('paperclip'), h('span', 'Attach'));
  private readonly picker = h('input.hidden-file-input', { type: 'file', multiple: true });
  private readonly pending = h('div.attachments');
  private files: File[] = [];
  /** What the agent is doing now, at the end of the log; said to a screen reader by `statusSaid`, outside the log. */
  private readonly status = h('div.chat-status', { 'aria-hidden': 'true' });
  private readonly statusSaid = h('div.sr-only', { role: 'status' });
  private readonly hint = h('span.composer-hint', { id: 'composer-hint' });
  /** Visible while the agent is busy and the user starts typing a mid-turn steer note. */
  private readonly steerPill = h('span.steer-pill', { hidden: true, title: 'Your message will steer the agent at its next step without stopping the run' }, 'Steer');
  /** Collaborative Plan Mode toggle pill inside the composer toolbar (`/plan`). */
  private readonly planToggleLabel = h('span', 'Plan');
  private readonly planToggleBtn = h('button.plan-pill', { type: 'button', 'aria-pressed': 'false', title: 'Toggle Plan Mode (/plan): agent inspects & presents a plan for approval before editing files' }, icon('list'), this.planToggleLabel) as HTMLButtonElement;
  /** Persistent slim indicator strip inside the composer while Plan Mode is active. */
  private readonly planModeBanner = h(
    'div.plan-mode-banner',
    { hidden: true, role: 'status' },
    icon('list', 'plan-mode-banner-icon'),
    h('span.plan-mode-banner-text', 'Plan Mode: no file is changed until you approve'),
    h('button.plan-mode-banner-exit', { type: 'button', title: 'Exit Plan Mode (/plan off)', onclick: () => this.handlers.togglePlanMode?.() }, 'Exit'),
  );
  private planModeActive = false;
  /** What was half written when a sent message was loaded over it to edit, and the message loaded: offered back above the box. */
  private aside: Aside | null = null;
  private readonly asideBar = h(
    'div.composer-aside',
    { hidden: true, role: 'status' },
    icon('pencil', 'composer-aside-icon'),
    h('span.composer-aside-text', 'Your unsent message was set aside.'),
    h('button', { type: 'button', title: 'Put your unsent message back in the box', onclick: () => this.putAsideBack() }, 'Put it back'),
  );
  /** The card in the conversation the agent waits on, which a message may answer. */
  private waiting: Waiting | null = null;
  private autocomplete: ComposerAutocomplete | null = null;
  /** Under the composer: how fast the model reads and writes, and Compact once its context is half full (how full it is stands at the top, on the meter). */
  private readonly statsStrip = h('div.composer-stats', { hidden: true, 'aria-label': 'Session telemetry' });
  private composerEl!: HTMLElement;
  private lastSpeed: { readTokPerSec: number | null; writeTokPerSec: number | null; ttftMs: number; cachedTokens: number } | null = null;
  private suggestionDraft: { original: string; preview: string } | null = null;
  /** How full the model's context is. */
  private readonly meterFill = h('span.context-fill');
  private readonly meterText = h('span.context-text');
  private readonly meter = h('button.context-meter', { type: 'button', 'aria-haspopup': 'dialog', 'aria-expanded': 'false', 'aria-controls': 'context-pop', title: "How much the model can read at once, and how much of it the last step used. Click for the details: the model's size, and what it was sent." }, h('span.context-label', 'Context '), h('span.context-bar', this.meterFill), this.meterText) as HTMLButtonElement;
  /**
   * Behind the meter, a click away: what was said of the model's context (its size and where that came from, when the
   * conversation is shortened) and what the model was sent for each step. Both stood in the conversation, a note
   * after the first message and a "Prompt · 1 message · about 170 tokens" line over every reply, where they read as
   * the agent's words to a person who had asked for neither.
   */
  private readonly contextPop = h('div.context-pop', { id: 'context-pop', role: 'dialog', 'aria-label': "The model's context", tabindex: '-1', hidden: true });
  private contextNotes: string[] = [];
  private prompts: Array<{ label: string; counted: boolean; text: () => string }> = [];
  private contextUsed: { used: number; window: number } | null = null;
  /** Beside the meter: the conversation started again (its messages gone, the context empty), asked first. The same as /clear. */
  private readonly clearButton = h('button.chat-clear', { type: 'button', title: CLEAR_TITLE, 'aria-label': 'Clear the conversation' }, icon('trash'), h('span', 'Clear')) as HTMLButtonElement;
  /** The agent's checklist for the current request, pinned above the log. */
  private readonly planBox = h('section.plan');
  /**
   * The conversations: the project's own, and the phone's (each call and text
   * thread, and flows' tasks), in a picker that searches them.
   */
  private readonly sessionTabs = h('nav.session-switch', { 'aria-label': 'Conversations', hidden: true });
  private readonly sessionPicker = new SessionPicker();
  /** A person's conversation: their contact (their name, the notes for the receptionist, what it remembered). */
  private readonly contactButton = h('button.convo-contact', { type: 'button', hidden: true, 'aria-haspopup': 'dialog', 'aria-expanded': 'false', title: "Their contact: the name they go by, your notes for the receptionist, and what it remembered" }, icon('user'), h('span', 'Contact'));
  /** The person whose contact the button opens. */
  private contactTab: ConversationTab | null = null;
  /** A person's conversation: their number onto the phone's blocked list (or off it again), without typing it into the phone's settings. */
  private readonly blockButton = h('button.convo-block', { type: 'button', hidden: true, 'aria-pressed': 'false' }, icon('ban'), h('span', 'Block'));
  /** A call going on now, in the conversation shown: how long it has run, and a button that ends it. */
  private readonly liveBar = h('div.call-live', { hidden: true });
  /** Said once as the strip shows, and again only when who or how changes: the time beside it is not read out each second. */
  private readonly liveStatus = h('div.live-status', { role: 'status' });
  private readonly liveLabel = h('span.live-label');
  private readonly liveName = h('span.live-name');
  private readonly liveTime = h('span.live-time', { title: 'How long the call has run', 'aria-hidden': 'true' });
  private readonly liveEnd = h('button.live-end', { type: 'button', title: 'Hang up on this call (asked first)' }, 'End call');
  private liveTimer: ReturnType<typeof setInterval> | null = null;
  /** The person's choice to show or hide the steps; null follows the run (hidden once finished). */
  private planOpen: boolean | null = null;
  /** Every step shown, not only the one in progress and the next few (the finished ones fold into one line). */
  private planAll = false;
  /** What the agent is doing now, shown under the step in progress. */
  private readonly planActivity = h('span.plan-activity');
  private current: { box: HTMLElement; text: string; body: HTMLElement } | null = null;
  /** Words the agent wrote that no one on the phone got (see unsaidWhy), shown as a quiet note as they come. */
  private quiet: { box: HTMLElement; text: string; body: HTMLElement } | null = null;
  /** A call's goodbye has been said (end_call), or the call ended: its agent's words from here are not said, until the next call. */
  private callOver: false | 'goodbye' | 'ended' = false;
  /** The model's thought being shown, and how many tokens of it the engine has counted, of its budget (OAIY's). */
  private thinking: { box: HTMLElement; text: string; count?: ThinkingCount } | null = null;
  /** A tool call being written, shown as it streams until the call is whole. */
  private draft: { box: HTMLElement; body: HTMLElement; raw: string; json: boolean } | null = null;
  /** The tool the call being written is of, as the model named it at its start (a JSON draft does not say). */
  private draftName = '';
  /** The person's last message sent from the box: sent again by an error's "Try again". */
  private lastSent: string | null = null;
  private cards = new Map<string, HTMLElement>();
  /** Sub-agent task rows, by task id (the delegate call's id, #, the task's index). */
  private taskRows = new Map<string, { row: HTMLElement; state: HTMLElement; activity: HTMLElement; report: HTMLElement }>();
  private busy = false;
  /** Blob URLs behind the media in the log, revoked when it is cleared. */
  private media: Media[] = [];
  /** What the conversation shown is, read from its words: a call's, a text thread's, a flow's tasks, or the person's own. */
  private kind: 'call' | 'sms' | 'task' | 'own' = 'own';
  /** What the person's own conversation is: a project's, the Front desk's runner, or "Set up OAIY". */
  private own: OwnKind = 'project';
  /** The person's own conversation is the Front desk's runner. */
  private get runner(): boolean {
    return this.own === 'runner';
  }
  /** The conversation shown is a call going on now. */
  private live = false;
  /** Who is on the call (from the note that began it). */
  private callName = 'Caller';
  /** When the call shown began (ms), as near as its note and the caller's times tell. */
  private callStartAt: number | null = null;
  /** Drawing a saved conversation (no times are measured). */
  private replaying = false;
  /**
   * In a person's conversation (their calls and texts as one): the way the
   * last words came, so a run of texts after a call starts under a "Texts"
   * divider, and a call's words after texts under "On the call".
   */
  private way: 'call' | 'sms' | null = null;
  /** When the turn being drawn happened (a saved one's time; a new one's is now). */
  private drawingAt: number | undefined;
  /** Where the person's message goes in the phone conversation shown: its call going on, or their texts. */
  private to: 'call' | 'sms' | null = null;
  /** The empty conversation's welcome. */
  private readonly hero = h('div.chat-empty');
  /** What the log holds, oldest first; the agent at work (`status`) is always last. */
  private readonly feed = h('div.chat-feed');
  /** Whether the log keeps to the bottom, and how much came while it did not. */
  private readonly follow = new Follow();
  private readonly jumpCount = h('span.jump-count');

  constructor(
    private readonly handlers: {
      submit: (text: string, files: File[]) => void;
      stop: () => void;
      /**
       * Run the conversation again from where a run failed (the failed request is not sent twice). False when it is
       * not taken (another run is going): the button stays.
       */
      retry?: () => boolean;
      /** A project file's bytes, for showing it (null when it is gone). */
      file: (path: string) => Uint8Array | null;
      /** Open a project file (or, for an unpacked .softn, its app) in the workspace. */
      open: (path: string, app?: string) => void;
      /** On a phone the editor toolbar is on another tab. Starters need no model. */
      newApp?: () => void;
      /** The person flagged a picture the agent made, with what is wrong ('' when they did not say). */
      flag?: (path: string, comment: string) => void;
      /** Outreach (the runner's lists of people to call or text): the live card under start_outreach. */
      outreach?: OutreachHost;
      /** A person's contact, from their conversation's Contact button (`anchor`). */
      contact?: (tab: ConversationTab, anchor: HTMLElement) => void;
      /** Block the person of a conversation, or unblock one who is (`tab.blocked`): asked first, by the handler. */
      block?: (tab: ConversationTab) => void;
      /** End the call going on in the conversation shown (the live strip's End call): asked first, by the handler. */
      hangUp?: () => void;
      /** Manually compact conversation context (`/compact` or the context popover's Compact now button). */
      compact?: () => void;
      /** Toggle collaborative Plan Mode (`/plan`). */
      togglePlanMode?: () => void;
      /** Revert the workspace files changed in a specific turn checkpoint (`/undo <id>`). */
      revert?: (checkpointId: string) => boolean | Promise<boolean>;
      /** The files the run that ended with `turn` changed, while they can still be reverted: its card, drawn again with the conversation. */
      changesAfter?: (turn: Turn) => Extract<AgentEvent, { type: 'deliverables' }> | null;
      /** Where `turn` is the first since the conversation was cleared: what is said of that, and the button that brings it back. */
      clearedBefore?: (turn: Turn) => { said: string; label: string; run: () => boolean } | null;
      /** How to start the conversation shown again, its messages gone: taken before they are asked, and run once they said yes. */
      clear?: () => () => void;
      /** An error was said in the conversation, which may not be on screen. */
      problem?: () => void;
      /** Active project VFS for `@file` composer mention autocomplete. */
      getVfs?: () => Vfs | null;
      /** Slash commands available in the currently viewed conversation. */
      getSlashCommands?: () => readonly SlashCommandItem[];
    },
  ) {
    this.planBox.hidden = true;
    this.meter.hidden = true;
    this.log.append(this.feed);
    this.feed.append(this.status);
    this.sessionTabs.append(this.sessionPicker.element, this.contactButton, this.blockButton);
    // (the time beside the region, not in it: only who, and whether it is live or with the person, is said)
    this.liveStatus.append(h('span.live-dot', { 'aria-hidden': 'true' }), this.liveLabel, this.liveName);
    this.liveBar.append(this.liveStatus, this.liveTime, this.liveEnd);
    this.liveEnd.hidden = !this.handlers.hangUp;
    this.liveEnd.addEventListener('click', () => this.handlers.hangUp?.());
    this.contactButton.addEventListener('click', () => {
      if (this.contactTab) this.handlers.contact?.(this.contactTab, this.contactButton);
    });
    this.blockButton.addEventListener('click', () => {
      if (this.contactTab) this.handlers.block?.(this.contactTab);
    });
    this.clearButton.addEventListener('click', () => void this.askToClear());
    // The meter opens what is behind it; Escape, or a click anywhere else, closes it.
    this.meter.addEventListener('click', () => this.openContext(this.contextPop.hidden));
    // (Escape closes the popover from anywhere in the document and returns focus to its trigger)
    document.addEventListener('keydown', (e: KeyboardEvent) => {
      if (e.key !== 'Escape' || this.contextPop.hidden) return;
      if (document.querySelector('dialog[open]')) return;
      e.preventDefault();
      e.stopPropagation();
      this.openContext(false);
      this.meter.focus();
    });
    document.addEventListener('pointerdown', (e) => {
      if (this.contextPop.hidden) return;
      const at = e.target as Node | null;
      if (at && (this.contextPop.contains(at) || this.meter.contains(at))) return;
      this.openContext(false);
    });
    this.log.addEventListener('scroll', () => {
      this.follow.scrolled(this.log);
      this.showJump();
      this.maybeLoadOlder();
    }, { passive: true });
    // Whatever makes the log taller or its window shorter (a reply streaming, a row opened, a picture
    // loaded, the message box growing): at the bottom, it stays there.
    if (typeof ResizeObserver === 'function') {
      const watch = new ResizeObserver(() => this.pin());
      watch.observe(this.feed);
      watch.observe(this.log);
      // A narrower message box (the window or the pane resized, a phone turned) wraps what is written onto more
      // lines: it grows again to show them, rather than hiding the rest. (Its own height changing is not a reason.)
      let width = 0;
      new ResizeObserver(() => {
        if (this.input.clientWidth === width) return;
        width = this.input.clientWidth;
        if (this.input.value) this.grow();
      }).observe(this.input);
    }
    // A code block's Copy button, and a link to one of the project's files.
    this.log.addEventListener('click', (e) => {
      const button = (e.target as Element).closest?.('.code-copy, .file-link');
      if (!(button instanceof HTMLElement)) return;
      if (button.matches('.code-copy')) void this.copyCode(button);
      else if (button.dataset.path) this.handlers.open(button.dataset.path);
    });
    const composer = h(
      'div.composer',
      this.planModeBanner,
      this.asideBar,
      this.pending,
      this.input,
      h('div.composer-bar', this.attachButton, this.planToggleBtn, this.steerPill, this.hint, this.send),
    );
    this.composerEl = composer;
    this.planToggleBtn.hidden = !this.handlers.togglePlanMode;
    this.planToggleBtn.addEventListener('click', () => this.handlers.togglePlanMode?.());
    this.autocomplete = attachComposerAutocomplete(
      this.input,
      composer,
      () => this.handlers.getVfs?.() ?? null,
      () => this.handlers.getSlashCommands?.() ?? SLASH_COMMANDS,
    );
    composer.addEventListener('click', (e) => {
      if (e.target === composer) this.input.focus();
    });
    this.element.append(
      h('div.pane-title.chat-head', h('span.pane-kicker', 'Agent'), h('span.chat-head-tools', this.meter, this.clearButton)),
      this.contextPop,
      this.sessionTabs,
      this.liveBar,
      this.planBox,
      h('div.chat-log-wrap', this.log, this.toLatest),
      h('div.chat-compose', composer, this.statsStrip),
      this.picker,
      this.statusSaid,
      this.announcer,
    );
    this.attachButton.addEventListener('click', () => this.picker.click());
    this.picker.addEventListener('change', () => {
      if (this.picker.files) this.addFiles([...this.picker.files]);
      this.picker.value = '';
    });
    this.element.addEventListener('dragover', (e) => {
      if (e.dataTransfer?.types.includes('Files')) {
        e.preventDefault();
        this.element.classList.add('dropping');
      }
    });
    this.element.addEventListener('dragleave', (e) => {
      if (e.target === this.element || !this.element.contains(e.relatedTarget as Node)) this.element.classList.remove('dropping');
    });
    this.element.addEventListener('drop', (e) => {
      this.element.classList.remove('dropping');
      if (!e.dataTransfer?.files.length) return;
      e.preventDefault();
      this.addFiles([...e.dataTransfer.files]);
    });
    this.input.addEventListener('paste', (e) => {
      const pasted = [...(e.clipboardData?.files ?? [])];
      if (!pasted.length) return;
      // Text copied from a spreadsheet or a page often carries a picture of itself (with its HTML): the text is what
      // was meant. Files copied in Finder carry their names as text, and no HTML: the files are.
      const types = [...(e.clipboardData?.types ?? [])];
      if (e.clipboardData?.getData('text/plain').trim() && types.includes('text/html')) return;
      e.preventDefault();
      // A pasted screenshot arrives as "image.png": give it a useful name.
      this.addFiles(pasted.map((f, i) => (f.name === 'image.png' ? new File([f], `pasted-${new Date().toISOString().replace(/[:.]/g, '-')}${i ? `-${i}` : ''}.png`, { type: f.type }) : f)));
    });
    // While the agent works, a written message is sent to it; with nothing written, the button stops it.
    this.send.addEventListener('click', () => (this.busy && !this.hasMessage() ? this.handlers.stop() : this.submit()));
    this.input.addEventListener('keydown', (e) => {
      if (this.autocomplete?.handleKeyDown(e)) return;
      if (keySends(e, touchScreen())) {
        e.preventDefault();
        this.submit();
      }
    });
    this.input.addEventListener('input', () => {
      this.suggestionDraft = null;
      this.updateSend();
      this.grow();
      this.autocomplete?.refresh();
    });
    this.input.addEventListener('keyup', (e) => {
      if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') this.autocomplete?.refresh();
    });
    this.updateSend();
    this.updateEmpty();
  }

  addFiles(files: File[]): void {
    this.files.push(...files);
    this.renderPending();
    this.input.focus();
  }

  private pendingUrls: string[] = [];
  private renderPending(): void {
    this.updateSend();
    for (const url of this.pendingUrls.splice(0)) URL.revokeObjectURL(url);
    clear(this.pending);
    this.files.forEach((file) => {
      const url = file.type.startsWith('image/') ? URL.createObjectURL(file) : null;
      if (url) this.pendingUrls.push(url);
      const fi = fileIcon(file.name);
      const thumb = url ? h('img', { src: url, alt: '' }) : h('span.file-icon', { class: `tone-${fi.tone}` }, icon(fi.icon));
      this.pending.append(
        h(
          'span.attachment',
          { title: `${file.name} (${file.size.toLocaleString()} bytes)` },
          thumb,
          h('span.attachment-name', file.name),
          h('span.attachment-size', formatBytes(file.size)),
          // (by the file, not its place: a second click on a row already gone removes nothing else)
          h('button.icon', { type: 'button', title: 'Remove', 'aria-label': `Remove ${file.name}`, onclick: () => {
            this.files = this.files.filter((f) => f !== file);
            this.renderPending();
          } }, icon('x')),
        ),
      );
    });
  }

  private submit(): void {
    const text = this.input.value.trim();
    if (!text && !this.files.length) return;
    // Slash commands are commands, even with files waiting.
    if (text.startsWith('/') && this.files.length) {
      this.input.value = '';
      this.grow();
      this.handlers.submit(text, []);
      return;
    }
    const files = this.files;
    this.files = [];
    this.renderPending();
    this.input.value = '';
    this.grow();
    this.updateSend();
    // (an answer to the card is not a request: Try again does not send it)
    if (text && !text.startsWith('/') && !this.answers(files, text)) this.lastSent = text;
    this.handlers.submit(text, files);
  }

  /** Whether something is written (or attached) in the box, not sent yet. */
  hasDraft(): boolean {
    return this.hasMessage();
  }

  /**
   * What is written and attached in the box, taken out of it (null when there is nothing): the message box is every
   * conversation's, so what was written for one is kept for it while another is shown (see putDraft).
   */
  takeDraft(): Draft | null {
    const draft = this.hasMessage() || this.aside ? { text: this.input.value, files: this.files, aside: this.aside } : null;
    this.input.value = '';
    this.files = [];
    this.keepAside(null);
    this.renderPending();
    this.grow();
    return draft;
  }

  /** A conversation's draft back in the box as it was left (an empty box, for one with none). */
  putDraft(draft: Draft | null): void {
    this.suggestionDraft = null;
    this.input.value = draft?.text ?? '';
    this.files = [...(draft?.files ?? [])];
    this.keepAside(draft?.aside ?? null);
    this.renderPending();
    this.grow();
  }

  /** A sent message in the box to edit and send again; what was half written there is set aside, a click from coming back. */
  private loadMessage(text: string): void {
    // (a suggestion only tried in the box was not written by them)
    const written = this.suggestionDraft?.preview === this.input.value ? this.suggestionDraft.original : this.input.value;
    this.suggestionDraft = null;
    this.keepAside(asideAfterLoading(this.aside, written, text));
    this.write(text);
  }

  /** What was set aside, back in the box. */
  private putAsideBack(): void {
    if (!this.aside) return;
    const { text } = this.aside;
    this.keepAside(asideAfterPuttingBack(this.aside, this.input.value));
    this.write(text);
  }

  private keepAside(aside: Aside | null): void {
    this.aside = aside;
    this.asideBar.hidden = !aside;
  }

  /** `text` in the box, to go on writing. */
  private write(text: string): void {
    this.input.value = text;
    this.grow();
    this.updateSend();
    this.input.focus();
    this.input.setSelectionRange(text.length, text.length);
    this.autocomplete?.refresh();
  }

  /** A message that could not be sent, back in the box as it was written, its files with it. */
  restore(text: string, files: File[] = []): void {
    if (text && !this.input.value.trim()) this.input.value = text;
    if (files.length) this.files.push(...files);
    this.renderPending();
    this.grow();
    this.updateSend();
  }

  /**
   * The Clear button (and /clear typed in a phone conversation): asked first, since these messages do not come back,
   * then the conversation shown starts again: the project's, or a phone conversation (not during its call).
   */
  async askToClear(): Promise<void> {
    if (this.busy) return;
    const clearIt = this.handlers.clear?.();
    // (a phone conversation's texts went out to the person: they stay sent)
    const yes = await confirmAction({
      title: 'Clear this conversation?',
      message: this.kind === 'own'
        ? "Its messages are removed and the model starts with an empty context. The project's files stay as they are."
        : 'Its messages are removed here, and its agents start with an empty context. Texts already sent stay sent, and the Front desk\'s files stay as they are.',
      ok: 'Clear',
      danger: true,
    });
    if (yes && !this.busy) clearIt?.();
  }

  focus(): void {
    this.input.focus();
  }

  /** The message box ready to type in, as a conversation is opened: not on a touch screen, whose keyboard would come up over what was opened. */
  focusForTyping(): void {
    if (!touchScreen()) this.input.focus();
  }

  /** The message box, to tell typing in it from typing elsewhere (typingElsewhere). */
  get box(): HTMLElement {
    return this.input;
  }

  /** The message box grows with what is written, up to a limit, then scrolls. */
  private grow(): void {
    this.input.style.height = 'auto';
    const max = Math.max(96, Math.min(240, Math.round(window.innerHeight * 0.32)));
    this.input.style.height = `${Math.min(max, this.input.scrollHeight + 2)}px`;
    this.input.style.overflowY = this.input.scrollHeight + 2 > max ? 'auto' : 'hidden';
  }

  setBusy(busy: boolean): void {
    this.busy = busy;
    // A new run: the last run's last tool is not what the agent does now.
    if (busy) this.setActivity('');
    if (!busy) this.settleRun();
    if (this.currentPlan) this.showPlan(this.currentPlan, busy);
    this.drawPlaceholder();
    this.element.classList.toggle('busy', busy);
    // While the agent works there is a run to stop first (/clear says so too).
    this.clearButton.disabled = busy;
    this.clearButton.title = busy ? 'The agent is working: stop it first, then clear the conversation.' : CLEAR_TITLE;
    this.updateSend();
    this.drawStats();
    if (!busy) this.setStatus('');
  }

  /** The card the agent waits on in the conversation shown (null: none), which the message box says and may answer. */
  setWaiting(waiting: Waiting | null): void {
    if (waiting === this.waiting) return;
    this.waiting = waiting;
    this.drawPlaceholder();
    this.updateSend();
  }

  /** Whether `text` with `files` would answer the card (one question, or a plan), not be read at the next step or be a command. */
  private answers(files: File[], text = this.input.value): boolean {
    return (this.waiting === 'question' || this.waiting === 'plan') && !files.length && !isCommand(text);
  }

  private drawPlaceholder(): void {
    this.input.placeholder = waitingPlaceholder(this.waiting) ?? (this.busy ? 'Message the agent while it works…' : this.placeholder());
  }

  /** What the message box asks for, in the conversation shown. */
  private placeholder(): string {
    if (this.kind === 'call' || this.kind === 'sms') {
      if (this.live) return 'Tell the receptionist, for its next reply…';
      // (the receptionist, as its lines in the conversation are headed)
      return (this.to ?? this.kind) === 'sms' ? 'Tell the receptionist what to text…' : 'Ask about this call, or say what to do…';
    }
    if (this.planModeActive && !this.planToggleBtn.hidden) {
      return 'Describe what you want to plan…';
    }
    return this.runner ? 'Tell the runner what the phone should know…' : this.own === 'setup' ? 'Tell the Agent what OAIY should do…' : 'Ask OAIY…';
  }

  private hasMessage(): boolean {
    return !!this.input.value.trim() || this.files.length > 0;
  }

  /** Stop while the agent works with nothing written; answer the card it waits on, or steer it, with something written; Send otherwise. */
  private updateSend(): void {
    const stop = this.busy && !this.hasMessage();
    const answer = this.busy && this.hasMessage() && this.answers(this.files);
    const steer = this.busy && this.hasMessage() && !answer;
    const touch = touchScreen();
    clear(this.send);
    this.send.append(icon(stop ? 'stop' : 'arrow-up'));
    this.send.dataset.mode = stop ? 'stop' : steer ? 'steer' : 'send';
    this.send.classList.toggle('danger', stop);
    const answers = this.waiting === 'plan' ? 'Ask for these changes to the plan' : 'Send this as your answer';
    this.send.title = stop ? 'Stop the agent' : answer ? answers : steer ? 'Steer: the agent reads this at its next step without stopping' : touch ? 'Send' : 'Send (Enter)';
    this.send.setAttribute('aria-label', stop ? 'Stop' : answer ? answers : steer ? 'Steer' : 'Send');
    this.send.disabled = !stop && !this.hasMessage();
    this.steerPill.hidden = !steer;
    if (this.composerEl) this.composerEl.dataset.mode = steer ? 'steer' : stop ? 'busy' : 'idle';
    this.input.title = touch ? 'The button sends; Enter starts a new line' : 'Enter sends; Shift+Enter starts a new line';
    this.input.setAttribute('enterkeyhint', touch ? 'enter' : 'send');
    this.hint.textContent = composerHint({
      busy: this.busy,
      written: this.hasMessage(),
      waiting: this.waiting === 'questions' || this.answers(this.files) ? this.waiting : null,
      planMode: this.planModeActive,
      planOffered: !this.planToggleBtn.hidden,
      touch,
    });
  }

  /** Update the visual state of the Plan Mode toggle pill and banner in the composer. */
  setPlanMode(active: boolean): void {
    this.planModeActive = active;
    this.planToggleBtn.classList.toggle('active', active);
    this.planToggleBtn.setAttribute('aria-pressed', active ? 'true' : 'false');
    this.planToggleLabel.textContent = active ? 'Plan: ON' : 'Plan';
    this.planModeBanner.hidden = !active || this.planToggleBtn.hidden;
    if (this.composerEl) this.composerEl.dataset.planMode = active && !this.planToggleBtn.hidden ? 'on' : 'off';
    this.drawPlaceholder();
    this.updateSend();
  }

  /** Show or hide the Plan Mode toggle pill (hidden in phone/flow sessions where Plan Mode does not apply). */
  setPlanToggleVisible(visible: boolean): void {
    this.planToggleBtn.hidden = !visible || !this.handlers.togglePlanMode;
    this.planModeBanner.hidden = !this.planModeActive || this.planToggleBtn.hidden;
    if (this.composerEl) this.composerEl.dataset.planMode = this.planModeActive && !this.planToggleBtn.hidden ? 'on' : 'off';
    this.drawPlaceholder();
    this.updateSend();
  }

  /**
   * A card the agent waits on, put in the conversation (or put back when it is shown again), and what it `asks` said to
   * a screen reader. The focus stays where it is: the person may be writing.
   */
  attachInteractiveCard(wrap: HTMLElement, asks: string): void {
    this.finishReply();
    if (!wrap.isConnected) this.add(wrap, 'agent');
    this.announce(asks);
    this.scroll();
  }

  setStatus(text: string): void {
    // (said again with each piece of a streamed reply: the line is redrawn, and said, only when its words change)
    if (this.status.textContent === text) return;
    this.status.textContent = text;
    this.statusSaid.textContent = text;
  }

  /** What is to be said with the next frame. */
  private saying: string[] = [];
  /** Tell a screen reader `text` (politely: after what it is reading). Said again when it is the same words. */
  private announce(text: string): void {
    const said = text.replace(/\s+/g, ' ').trim();
    if (!said) return;
    this.saying.push(said.length > 1200 ? `${said.slice(0, 1200)}… (the rest is in the conversation)` : said);
    // (what comes in one frame is said together: a reply, and the question under it)
    if (this.saying.length > 1) return;
    this.announcer.textContent = '';
    requestAnimationFrame(() => {
      // (a page behind another draws no frames: back on it, the last of what came is said, not all of it)
      this.announcer.textContent = this.saying.splice(0).slice(-3).join(' ');
    });
  }

  /** Open the list of conversations (the header's chip, with several calls going on, asks which to show). */
  openConversations(): void {
    this.sessionPicker.open();
  }

  /**
   * The log reads oldest first, the newest at the bottom. It keeps to the
   * bottom while the reader is there (or near it); scrolled up to read older
   * messages, they stay put, and "Latest" says how much is new below.
   */
  private scrollQueued = false;
  private scroll(): void {
    if (!this.follow.stick || this.scrollQueued || this.sink) return;
    this.scrollQueued = true;
    requestAnimationFrame(() => {
      this.scrollQueued = false;
      this.pin();
    });
  }

  /** At the bottom now, when the log follows. */
  private pin(): void {
    if (this.follow.stick && !this.sink) this.log.scrollTop = this.log.scrollHeight;
    this.showJump();
  }

  /** Down to the latest, and what the agent is doing now. */
  private readonly toLatest = h('button.to-latest', { type: 'button', hidden: true, title: 'Down to the newest messages and what the agent is doing now', onclick: () => this.toBottom(true) }, icon('arrow-down'), h('span', 'Latest'), this.jumpCount);

  /** "Latest", while the reader is away from the bottom (with how many messages came meanwhile). */
  private showJump(): void {
    this.toLatest.hidden = !this.follow.offerJump(this.log);
    this.jumpCount.textContent = this.follow.unseen ? `${this.follow.unseen} new` : '';
  }

  /** Straight to the bottom (the newest), following it from there. */
  private toBottom(smooth = false): void {
    const glide = smooth && !(typeof matchMedia === 'function' && matchMedia('(prefers-reduced-motion: reduce)').matches);
    this.log.scrollTo({ top: this.log.scrollHeight, behavior: glide ? 'smooth' : 'auto' });
    this.follow.jump(glide ? undefined : this.log.scrollTop);
    this.showJump();
  }

  /** Where new entries go: the end of the log, or (drawing older turns) a holder of their own. */
  private sink: HTMLElement | null = null;

  /** Put `node` at the end of `box` (in the log: before the agent-at-work line, which stays last). */
  private place(box: HTMLElement, node: HTMLElement): void {
    if (box === this.feed) this.feed.insertBefore(node, this.status);
    else box.append(node);
  }

  /** The last entry of `box` (the log's own lines, and the welcome, are not entries). */
  private lastEntry(box: HTMLElement): Element | null {
    let last = box === this.feed ? this.status.previousElementSibling : box.lastElementChild;
    while (last && (last === this.hero || last === this.older)) last = last.previousElementSibling;
    return last;
  }

  /**
   * Put an entry at the end: under its speaker's header when the last entry is
   * theirs already (a run), in a new run otherwise; an entry of no one's (a
   * note from the app, a day) on its own.
   */
  private add(entry: HTMLElement, speaker: Speaker | null = null, who = ''): void {
    const box = this.sink ?? this.feed;
    // Anything else after unsaid words: what the agent writes next is a note of its own.
    if (this.quiet && entry !== this.quiet.box) this.quiet = null;
    if (!this.sink && !this.replaying) {
      this.follow.arrived(entry.matches('.msg.user, .msg.incoming, .msg.assistant, .msg.system, .sms-out'));
      this.showJump();
    }
    if (!speaker) {
      this.place(box, entry);
      return;
    }
    if (!this.sink) this.hero.remove();
    let run = this.endRun(box, speaker, who);
    if (!run) {
      run = this.makeRun(speaker, who);
      this.place(box, run);
    }
    run.lastElementChild!.append(entry);
  }

  /** The run at the end of `box`, when it is `speaker`'s (and, for someone on the phone, the same someone). */
  private endRun(box: HTMLElement, speaker: Speaker, who = ''): HTMLElement | null {
    const last = this.lastEntry(box);
    return last instanceof HTMLElement && last.matches('section.run') && last.dataset.speaker === speaker && (last.dataset.who ?? '') === who ? last : null;
  }

  /** A speaker's run: their avatar and name over what they said. */
  private makeRun(speaker: Speaker, who: string): HTMLElement {
    const name = speaker === 'you' ? 'You' : speaker === 'agent' ? this.agentName() : who || 'Caller';
    const avatar = h('span.avatar', { class: `avatar-${speaker}`, 'aria-hidden': 'true' });
    const letters = speaker === 'caller' || speaker === 'texter' ? initials(who) : '';
    avatar.append(letters ? document.createTextNode(letters) : icon(speaker === 'you' ? 'user' : speaker === 'agent' ? this.agentIcon() : speaker === 'flow' ? 'flow' : speaker === 'caller' ? 'phone' : 'message'));
    return h(
      'section.run',
      { 'data-speaker': speaker, 'data-who': who },
      h('div.run-head', avatar, h('span.run-name', { 'data-role': speaker }, name)),
      h('div.run-body'),
    );
  }

  /** What the agent is called in the conversation shown. */
  private agentName(): string {
    if (this.kind === 'call' || this.kind === 'sms') return 'Receptionist';
    if (this.kind === 'own' && this.runner) return 'Runner';
    return 'Agent';
  }

  /** Take an entry out, and its run with it when that leaves the run empty. */
  private removeEntry(entry: Element): void {
    const body = entry.parentElement;
    entry.remove();
    if (body?.matches('.run-body') && !body.childElementCount) body.parentElement?.remove();
  }

  /**
   * The conversations to switch between: the project's own (id null), the
   * calls, the text-message threads and the flows' tasks, each with its unread
   * count and whether it is working. Hidden while there is only the project's own.
   */
  setSessions(tabs: ConversationTab[], active: string | null, select: (id: string | null) => void): void {
    this.sessionTabs.hidden = tabs.length < 2;
    this.sessionPicker.set(tabs, active, select);
    const shown = tabs.find((t) => t.id === active) ?? tabs[0];
    // A person's conversation (not a hidden caller's, or the pretend one): their contact, a click away.
    const person = shown && shown.id !== null && tabKind(shown) === 'person' && !shown.hidden && !!shown.key && shown.key !== 'test' ? shown : null;
    if (person?.id !== this.contactTab?.id) closeContactCard();
    this.contactTab = person;
    this.contactButton.hidden = !person || !this.handlers.contact;
    // Only a number can go on the list (a sender's name, such as the carrier's "Missed calls", is never answered anyway).
    this.blockButton.hidden = !person || !this.handlers.block || (person.key ?? '').replace(/\D/g, '').length < 6;
    const blocked = !!person?.blocked;
    this.blockButton.classList.toggle('blocked', blocked);
    this.blockButton.setAttribute('aria-pressed', String(blocked));
    this.blockButton.lastElementChild!.textContent = blocked ? 'Blocked' : 'Block';
    this.blockButton.title = blocked
      ? 'Blocked: the receptionist does not answer their calls or texts, and does not ring or text them. Click to unblock.'
      : 'Block this number: the receptionist will not answer their calls or texts, or ring or text them';
    const own = tabs.find((t) => t.id === null);
    const kind = own ? tabKind(own) : 'project';
    const ownKind: OwnKind = kind === 'runner' || kind === 'setup' ? kind : 'project';
    if (ownKind !== this.own) {
      this.own = ownKind;
      this.applyNames();
      if (this.hero.isConnected) this.drawHero();
      this.drawPlaceholder();
    }
    const to = shown?.to ?? null;
    if (to !== this.to) {
      this.to = to;
      this.drawPlaceholder();
    }
    this.showLive(!!shown?.live, shown ? tabName(shown) : '', !!shown?.withYou);
  }

  /** Name the agent's runs as the conversation calls it (the runner's is known only once the conversations are listed). */
  private applyNames(): void {
    for (const el of this.log.querySelectorAll<HTMLElement>('.run-name[data-role="agent"]')) el.textContent = this.agentName();
    for (const el of this.log.querySelectorAll<HTMLElement>('.avatar-agent')) el.replaceChildren(icon(this.agentIcon()));
  }

  /** The agent's avatar: the runner's compass, setup's sliders, or a spark. */
  private agentIcon(): string {
    return this.kind === 'own' ? OWN_ICON[this.own] : 'sparkle';
  }

  /**
   * The strip over a call going on now: a pulsing dot, who, and how long; "With you" while the person has the call
   * (it was put through to them), when End call is theirs to do on their phone and is not offered here.
   */
  private showLive(live: boolean, name: string, withYou = false): void {
    // The call shown has ended: what its agent writes now is not said.
    if (this.live && !live) this.callOver = 'ended';
    if (live !== this.live && !this.busy) {
      this.live = live;
      this.drawPlaceholder();
    }
    this.live = live;
    this.liveBar.hidden = !live;
    this.liveBar.classList.toggle('with-you', live && withYou);
    if (this.liveTimer) clearInterval(this.liveTimer);
    this.liveTimer = null;
    if (!live) {
      // (emptied, so the strip is said again when a call shows next)
      this.liveLabel.textContent = this.liveName.textContent = '';
      return;
    }
    const label = withYou ? 'With you' : 'Live call';
    const who = this.callName !== 'Caller' ? this.callName : name;
    if (this.liveLabel.textContent !== label) this.liveLabel.textContent = label;
    if (this.liveName.textContent !== who) this.liveName.textContent = who;
    this.liveBar.title = withYou ? `You have the call with ${who}: hang up on your phone, or hand it back to the receptionist there` : '';
    this.liveEnd.hidden = !this.handlers.hangUp || withYou;
    // (only the time is drawn again each second: the End call button stays, under the pointer, and nothing is read out)
    const tick = () => {
      this.liveTime.textContent = this.callStartAt ? clock(Date.now() - this.callStartAt) : '';
    };
    tick();
    this.liveTimer = setInterval(tick, 1000);
  }

  /** How full the context is: `used` tokens of `window`. */
  showContext(used: number, window: number): void {
    const share = Math.min(1, used / Math.max(1, window));
    const pct = Math.min(100, Math.round(share * 100));
    this.meter.hidden = false;
    this.meterFill.style.width = `${pct}%`;
    this.meter.dataset.level = pct >= 85 ? 'high' : pct >= 65 ? 'mid' : 'low';
    this.meterText.textContent = `${formatTokens(used)} / ${formatTokens(window)}`;
    this.contextUsed = { used, window };
    this.drawContext();
    this.drawStats();
  }

  /** The strip beneath the composer: Compact once the context is half full, and the last step's speeds. */
  private drawStats(): void {
    const ctx = this.contextUsed;
    const sp = this.lastSpeed;
    const items: HTMLElement[] = [];
    const sep = () => h('span.stat-sep', { 'aria-hidden': 'true' }, '·');
    const fmtRate = (tps: number) => (tps >= 1000 ? `${(tps / 1000).toFixed(1)}k` : `${Math.round(tps)}`);

    if (ctx && ctx.used / Math.max(1, ctx.window) >= 0.5 && this.handlers.compact && !this.busy) {
      items.push(
        h(
          'button.stat-pill.stat-action',
          {
            type: 'button',
            title: 'Prune older tool outputs and summarize earlier turns to free context room (/compact)',
            onclick: () => this.handlers.compact?.(),
          },
          icon('layers'),
          h('span', 'Compact context'),
        ),
      );
    }

    if (sp) {
      if (sp.readTokPerSec !== null && Number.isFinite(sp.readTokPerSec) && sp.readTokPerSec > 0) {
        if (items.length) items.push(sep());
        const cachedNote = sp.cachedTokens > 0 ? ` (${formatTokens(sp.cachedTokens)} cached)` : '';
        items.push(
          h(
            'span.stat-pill.stat-speed',
            {
              'data-fast': sp.readTokPerSec >= 500 ? 'true' : 'false',
              title: `Prompt read speed: ${Math.round(sp.readTokPerSec).toLocaleString()} tok/s${cachedNote} · TTFT ${(sp.ttftMs / 1000).toFixed(2)}s`,
            },
            h('span.stat-key', 'Read'),
            h('span.stat-val', `${fmtRate(sp.readTokPerSec)} t/s`),
            ...(sp.cachedTokens > 0 ? [h('span.stat-cached', `${formatTokens(sp.cachedTokens)} hit`)] : []),
          ),
        );
      } else if (sp.cachedTokens > 0) {
        if (items.length) items.push(sep());
        items.push(
          h(
            'span.stat-pill.stat-speed',
            { 'data-fast': 'true', title: `${sp.cachedTokens.toLocaleString()} prompt tokens reused from KV cache · TTFT ${(sp.ttftMs / 1000).toFixed(2)}s` },
            h('span.stat-key', 'Cached'),
            h('span.stat-val', `${formatTokens(sp.cachedTokens)} tok`),
          ),
        );
      }

      if (sp.writeTokPerSec !== null && Number.isFinite(sp.writeTokPerSec) && sp.writeTokPerSec > 0) {
        if (items.length) items.push(sep());
        items.push(
          h(
            'span.stat-pill.stat-speed',
            { 'data-fast': sp.writeTokPerSec >= 60 ? 'true' : 'false', title: `Generation speed: ${sp.writeTokPerSec.toFixed(1)} tok/s` },
            h('span.stat-key', 'Write'),
            h('span.stat-val', `${fmtRate(sp.writeTokPerSec)} t/s`),
          ),
        );
      }
    }

    this.statsStrip.hidden = items.length === 0;
    this.statsStrip.replaceChildren(...items);
  }

  /**
   * Something about the model's context that is worth knowing and not worth a line of the conversation (its size and
   * where that came from, when the conversation is shortened): kept behind the meter. `window` shows the meter where
   * no step has been counted yet, so there is something to click.
   */
  contextNote(text: string, window?: number): void {
    this.contextNotes = [...this.contextNotes.filter((n) => n !== text), text].slice(-4);
    if (this.meter.hidden && window) this.showContext(0, window);
    else this.drawContext();
  }

  /** Show or hide what is behind the meter. */
  private openContext(open: boolean): void {
    this.contextPop.hidden = !open;
    this.meter.setAttribute('aria-expanded', String(open));
    if (open) this.drawContext();
  }

  /** What is behind the meter, drawn as it changes (so it is there to read the moment it is opened). */
  private drawContext(): void {
    // (not under a prompt someone has opened to read: drawn again when it is next opened)
    if (!this.contextPop.hidden && this.contextPop.querySelector('details[open]')) return;
    const used = this.contextUsed;
    const prompts = this.prompts.slice(-PROMPTS_KEPT).reverse();
    this.contextPop.replaceChildren(
      h(
        'div.context-pop-head',
        h('strong.context-pop-title', "The model's context"),
        h(
          'div.context-pop-actions',
          ...(this.handlers.compact && used && used.used > 0
            ? [
                h(
                  'button.context-compact-btn',
                  {
                    type: 'button',
                    disabled: this.busy,
                    title: this.busy ? 'Wait for the current run to finish before compacting' : 'Prune older tool outputs and summarize earlier turns (/compact)',
                    onclick: () => {
                      this.openContext(false);
                      this.handlers.compact?.();
                    },
                  },
                  icon('layers'),
                  h('span', 'Compact now'),
                ),
              ]
            : []),
          h(
            'button.context-pop-close',
            {
              type: 'button',
              title: 'Close',
              'aria-label': 'Close context details',
              onclick: () => {
                this.openContext(false);
                this.meter.focus();
              },
            },
            icon('x'),
          ),
        ),
      ),
      ...(used ? [h('p.context-pop-used', used.used ? `${formatTokens(used.used)} of ${formatTokens(used.window)} tokens used by the last step: what the model was sent, and its reply.` : `Room for ${formatTokens(used.window)} tokens. Nothing has been counted yet.`)] : []),
      ...this.contextNotes.map((note) => h('p.context-pop-note', note)),
      ...(prompts.length
        ? [
            h('strong.context-pop-title', 'What the model was sent'),
            ...prompts.map((p, i) => {
              const pre = h('pre');
              const box = h('details.prompt-view', { title: 'What the model was sent for this step (click to read it)' }, h('summary', icon('file-text'), h('span', `${i === 0 ? 'Last step' : `${i + 1} steps ago`} · ${p.label}`)), pre);
              // (written out only when opened: it is long)
              box.addEventListener('toggle', () => {
                if ((box as HTMLDetailsElement).open && !pre.textContent) pre.textContent = p.text();
              });
              return box;
            }),
          ]
        : []),
    );
  }

  /** A summary that replaced older turns for the model: a note that opens to show it. */
  private summaryNote(text: string, heading: string): void {
    this.finishReply();
    const body = text.replace(SUMMARY_HEAD, '');
    this.add(h('details.msg.compacted', h('summary', icon('layers'), h('span', heading)), h('pre', body)));
    this.scroll();
  }

  /**
   * Show the checklist: the goal, progress, and the steps. While it runs, the
   * finished steps fold into one line and only the next few are listed, so the
   * list stays short and the log below keeps its room; "show all" lists every
   * step.
   */
  showPlan(plan: Plan | null, running = this.busy): void {
    clear(this.planBox);
    if (!plan) {
      this.planBox.hidden = true;
      return;
    }
    const done = plan.items.filter((i) => i.status === 'done').length;
    const total = plan.items.length;
    const finished = done === total;
    const open = this.planOpen ?? !(finished && !running);
    this.planBox.hidden = false;
    this.planBox.classList.toggle('finished', finished);
    this.planBox.classList.toggle('collapsed', !open);
    const head = h(
      'button.plan-head',
      { type: 'button', title: open ? 'Hide the steps' : 'Show the steps', 'aria-expanded': String(open), onclick: () => {
        this.planOpen = !open;
        this.showPlan(plan, running);
      } },
      h('span.plan-title', ...(finished ? [icon('check', 'plan-title-icon'), 'Done'] : [running ? 'Working on' : 'Plan'])),
      h('span.plan-goal', plan.goal || plan.items.find((i) => i.status === 'active')?.text || ''),
      h('span.plan-count', `${done}/${total}`),
      icon('chevron-down', 'plan-caret'),
    );
    const barFill = h('span');
    barFill.style.width = `${Math.round((done / total) * 100)}%`;
    const bar = h('div.plan-bar', barFill);
    const toggle = (label: string, title: string, withCheck = false) => h('li.plan-fold', h('button', { type: 'button', title, onclick: () => {
      this.planAll = !this.planAll;
      this.showPlan(plan, running);
    } }, ...(withCheck ? [icon('check'), h('span', label)] : [label])));
    const current = plan.items.findIndex((i) => i.status === 'active');
    const last = current < 0 ? -1 : current + PLAN_UPCOMING;
    const all = this.planAll || finished;
    const rows: HTMLElement[] = [];
    let hiddenLater = 0;
    plan.items.forEach((item, i) => {
      if (!all && item.status === 'done') return;
      if (!all && current >= 0 && i > last && item.status !== 'active') {
        hiddenLater++;
        return;
      }
      const active = item.status === 'active';
      rows.push(h(
        `li.plan-item.${item.status}`,
        { class: active && running ? 'running' : '' },
        h('span.plan-mark', { 'aria-label': item.status }, ...(item.status === 'done' ? [icon('check')] : [])),
        h('span.plan-body', h('span.plan-text', `${i + 1}. ${item.text}`), ...(active && running ? [this.planActivity] : [])),
      ));
    });
    if (!all && done) rows.unshift(toggle(`${done} step${done > 1 ? 's' : ''} done`, 'Show every step', true));
    if (!all && hiddenLater) rows.push(toggle(`+${hiddenLater} more`, 'Show every step'));
    if (this.planAll && !finished) rows.push(toggle('Show less', 'Show only the step in progress and the next ones'));
    const list = h('ol.plan-items', ...rows);
    list.hidden = !open;
    this.planBox.append(head, bar, list);
  }

  /** What the agent is doing now, under the step in progress. */
  private setActivity(text: string): void {
    this.planActivity.textContent = text;
  }

  /**
   * Marks in the log where the plan moved: a new plan, a step started or
   * finished, the steps changed. Each step's work follows the mark where it
   * started.
   */
  private planMarks(before: Plan | null, after: Plan): void {
    const fresh = !before || (!!after.goal && !!before.goal && after.goal !== before.goal);
    const { done, started } = planChanges(before, after);
    const n = after.items.length;
    const mark = (cls: string, iconName: string, text: string) => {
      this.finishReply();
      this.add(h(`div.msg.step${cls}`, h('span.step-icon', icon(iconName)), h('span.step-text', { title: text }, text)), 'agent');
    };
    if (fresh) mark('.plan-made', 'list', `Plan: ${after.goal || `${n} steps`}${after.goal ? ` (${n} steps)` : ''}`);
    else if (after.items.map((i) => i.text).join('\n') !== before.items.map((i) => i.text).join('\n')) mark('.plan-changed', 'pencil', `Plan changed: now ${n} steps`);
    for (const i of done) mark('.done', 'check', `Step ${i + 1} of ${n} done: ${after.items[i].text}`);
    for (const i of started) mark('.started', 'play', `Step ${i + 1} of ${n}: ${after.items[i].text}`);
    if (done.length || started.length || fresh) this.scroll();
  }

  private currentPlan: Plan | null = null;

  clearLog(): void {
    this.meter.hidden = true;
    // (what is behind the meter is this conversation's: gone with it)
    this.openContext(false);
    this.contextNotes = [];
    this.prompts = [];
    this.contextUsed = null;
    this.lastSpeed = null;
    this.drawStats();
    this.contextPop.replaceChildren();
    // (another conversation shown, or this one started again: an error here does not send what was written there)
    this.lastSent = null;
    this.lastPrompt = null;
    this.hiddenTurns = [];
    this.way = null;
    this.taskRows.clear();
    this.currentPlan = null;
    this.planAll = false;
    this.setActivity('');
    this.showPlan(null);
    for (const m of this.media.splice(0)) m.dispose();
    clear(this.feed);
    // What the agent is doing now shows at the end of the log, where its reply comes.
    this.feed.append(this.status);
    this.older.remove();
    this.follow.jump();
    this.showJump();
    this.cards.clear();
    for (const timer of this.redrawTimers.values()) clearTimeout(timer);
    this.redrawTimers.clear();
    for (const frame of this.redrawFrames.values()) if (typeof cancelAnimationFrame === 'function') cancelAnimationFrame(frame);
    this.redrawFrames.clear();
    this.redraws.clear();
    this.current = null;
    this.thinking = null;
    this.quiet = null;
    this.draft = null;
    this.draftName = '';
    this.callOver = false;
    for (const dispose of this.disposers.splice(0)) dispose();
    this.updateEmpty();
  }

  /** What the log's live parts (an outreach card) let go of when it is cleared. */
  private disposers: Array<() => void> = [];

  /** A note from outreach in the person's own conversation (a line after each person, the report): drawn as it is kept. */
  outreachNote(text: string): void {
    const note = parseOutreachNote(text);
    if (!note) {
      this.system(text.replace(/^\[OAIY\]\s*/, ''));
      return;
    }
    this.drawOutreach(note);
    this.scroll();
  }

  /** An outreach note: the lines and the report on their own; a person's outreach text as a text sent to them. */
  private drawOutreach(note: OutreachNote): void {
    this.finishReply();
    if (note.kind !== 'texted') {
      this.add(outreachNoteElement(note));
      return;
    }
    if (this.way !== 'sms') this.wayDivider('sms', this.replaying ? this.drawingAt : Date.now());
    this.way = 'sms';
    const bubble = h(
      'div.tool.sms-out.ok.outreach-sent',
      { 'data-tool': 'outreach' },
      h('div.tool-row',
        h('span.outreach-tag', `Outreach · ${note.name}`),
        h('span.sms-body', note.body),
        h('span.sms-state', h('span.tool-status', { role: 'img', 'aria-label': 'sent' }), h('span.sms-state-text', 'Sent'))),
    );
    this.add(bubble, 'agent');
  }

  /** Opens the settings where a provider is set up, while there is none (null: there is one, or it is not known yet). */
  private setup: (() => void) | null = null;

  /**
   * There is no AI provider yet (`open` sets one up), or there is one now (null). The empty conversation then leads
   * with that one button; a conversation that has begun says it when a message is sent.
   */
  needsProvider(open: (() => void) | null): boolean {
    if (this.setup !== open) {
      this.setup = open;
      if (this.hero.isConnected) this.drawHero();
    }
    // (whether it is on screen: a conversation that has begun has no welcome to say it in)
    return this.hero.isConnected && this.kind === 'own';
  }

  /** The empty conversation's welcome: what it is for, and a few things to ask (they fill the box; nothing is sent). */
  private updateEmpty(): void {
    if (this.feed.querySelector('section.run, details.tool, .msg.user')) {
      this.hero.remove();
      return;
    }
    this.drawHero();
    // First in the log: notes from the app come after it, nearer the message box.
    if (!this.hero.isConnected) this.feed.prepend(this.hero);
  }

  private drawHero(): void {
    const examplesOpen = !!this.hero.querySelector('details[open]');
    clear(this.hero);
    if (this.kind !== 'own') {
      const [glyph, words] = this.kind === 'call' ? ['phone', 'No words on this call yet.'] : this.kind === 'sms' ? ['message', 'No calls or texts with them yet.'] : ['flow', 'No tasks from this flow yet.'];
      this.hero.className = 'chat-empty quiet';
      this.hero.append(h('span.chat-empty-icon', icon(glyph)), h('p', words));
      return;
    }
    const s = SUGGESTIONS[this.own];
    this.hero.className = `chat-empty own-${this.own}${this.setup ? ' needs-setup' : ''}`;
    const setup = this.setup;
    const suggestions = h('div.chat-suggestions', { role: 'group', 'aria-label': 'Suggestions' }, ...s.ideas.map(({ icon: glyph, label, prompt = label }) =>
      h('button.suggestion', { type: 'button', title: prompt, onclick: () => this.suggest(prompt) },
        icon(glyph), h('span', label), icon('chevron-right', 'suggestion-arrow'))));
    this.hero.append(h('div.chat-welcome-heading', h('span.chat-empty-icon', icon(OWN_ICON[this.own])), h('h2', s.title)));
    if (setup) {
      // Let people draft before connecting a model. The example prompts take space only when opened.
      this.hero.append(h('p', 'Connect a local model to chat on this computer, or choose an online provider that will receive your messages.'),
        ...(this.own === 'project' ? [h('p.chat-local', 'You can edit files, preview apps and run commands without a model.')] : []),
        h('div.chat-setup',
          h('button.primary', { type: 'button', onclick: setup }, icon('plug'), IN_WINDOW ? "Choose the Agent's AI" : 'Set up an AI provider'),
          this.own === 'project' && this.handlers.newApp
            ? h('button.chat-new-app', { type: 'button', 'aria-haspopup': 'dialog', onclick: this.handlers.newApp }, icon('plus'), 'New SoftN app')
            : null),
        h('details.chat-examples', { open: examplesOpen }, h('summary', 'Browse example prompts', icon('chevron-down')), suggestions));
    } else {
      this.hero.append(h('p', s.text), suggestions);
    }
  }

  /** A suggestion goes into the message box, to change or send. */
  private suggest(text: string): void {
    const previous = this.suggestionDraft;
    const original = previous?.preview === this.input.value ? previous.original : this.input.value;
    const preview = original.trim() ? original + '\n\n' + text : text;
    this.input.value = preview;
    this.suggestionDraft = { original, preview };
    this.grow();
    this.updateSend();
    this.input.focus();
    this.input.setSelectionRange(this.input.value.length, this.input.value.length);
  }

  private async copyText(text: string, button: HTMLElement): Promise<void> {
    let ok = false;
    try {
      await navigator.clipboard.writeText(text);
      ok = true;
    } catch {
      // No clipboard access: copy what is selected the old way.
      const area = h('textarea.copy-fallback', text) as HTMLTextAreaElement;
      document.body.append(area);
      area.select();
      ok = document.execCommand('copy');
      area.remove();
    }
    button.textContent = ok ? 'Copied' : 'Copy failed';
    button.classList.toggle('copied', ok);
    setTimeout(() => {
      button.textContent = 'Copy';
      button.classList.remove('copied');
    }, 1600);
  }

  private copyCode(button: HTMLElement): Promise<void> {
    const code = button.closest('.code-block')?.querySelector('pre')?.textContent ?? '';
    return this.copyText(code, button);
  }

  /**
   * A project file shown in the log: an image as a thumbnail, audio and
   * video with a player, anything else as a chip; each opens the file.
   */
  private fileView(path: string, name = path.split('/').pop() ?? path, app?: string, flaggable = false): HTMLElement {
    const open = () => this.handlers.open(path, app);
    const bytes = mediaKind(path) ? this.handlers.file(path) : null;
    const media = bytes ? mediaElement(path, bytes, { compact: true, onOpen: open }) : null;
    if (media) {
      this.media.push(media);
      // A picture the agent made can be flagged: the agent makes it again.
      if (flaggable && this.handlers.flag && mediaKind(path) === 'image') {
        const wrap = h('span.flaggable', media.element);
        wrap.append(h('button.flag-button', { type: 'button', title: 'Flag this picture: say what is wrong (or let the agent find it), and it is made again', 'aria-label': `Flag ${path}`, onclick: () => this.flagBox(path, wrap) }, icon('flag')));
        return wrap;
      }
      return media.element;
    }
    const fi = app || /\.softn$/i.test(name) ? { icon: 'package', tone: 'package' } : fileIcon(name);
    return h('button.attachment', { type: 'button', title: app ? `Unpacked into ${app}/: click to preview it` : `${path}: click to open`, onclick: open }, h('span.file-icon', { class: `tone-${fi.tone}` }, icon(fi.icon)), h('span.attachment-name', name));
  }

  /**
   * The box under a flagged picture: a quick comment on what is wrong. Left
   * untouched for a few seconds, the flag goes without one, and the agent
   * looks for what is wrong itself.
   */
  private flagBox(path: string, wrap: HTMLElement): void {
    const holder = wrap.closest('.msg') ?? wrap;
    const open = holder.nextElementSibling;
    if (open instanceof HTMLElement && open.dataset.flag === path) {
      open.querySelector('textarea')?.focus();
      return;
    }
    const comment = h('textarea.flag-comment', { rows: 2, placeholder: 'What is wrong with it? e.g. three arms; his jacket should be red (optional)' });
    const note = h('span.flag-note');
    let left = FLAG_WAIT_SECONDS;
    let timer: ReturnType<typeof setInterval> | null = null;
    const stopCountdown = () => {
      if (!timer) return;
      clearInterval(timer);
      timer = null;
      note.textContent = 'Enter flags it with your comment';
    };
    const done = (text: string | null) => {
      stopCountdown();
      box.remove();
      if (text === null) return;
      wrap.classList.add('flagged');
      wrap.title = text ? `Flagged: ${text}` : 'Flagged: the agent looks for what is wrong';
      this.handlers.flag?.(path, text);
    };
    const box = h(
      'div.msg.flag-box',
      { 'data-flag': path },
      h('div.flag-title', icon('flag'), h('span', `Flag ${path.split('/').pop() ?? path}`)),
      comment,
      h('div.flag-actions', note, h('button', { type: 'button', onclick: () => done(null) }, 'Cancel'), h('button.primary', { type: 'button', onclick: () => done(comment.value.trim()) }, 'Flag')),
    );
    const tick = () => {
      note.textContent = `Flags it without a comment in ${left} s: the agent then looks for what is wrong`;
    };
    comment.addEventListener('input', stopCountdown);
    comment.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
        e.preventDefault();
        done(comment.value.trim());
      } else if (e.key === 'Escape') {
        done(null);
      }
    });
    tick();
    timer = setInterval(() => {
      left--;
      if (left <= 0) done(comment.value.trim());
      else tick();
    }, 1000);
    // (the log cleared, another project or conversation shown: the countdown goes with the box, flagging nothing)
    this.disposers.push(() => {
      if (timer) clearInterval(timer);
      timer = null;
    });
    holder.after(box);
    comment.focus();
    this.scroll();
  }

  /**
   * Words from the other end of a call or text thread while its agent answers:
   * drawn where they came (at the end), and the reply being written goes on in
   * its own box above them (it began first), not split around them. The log
   * follows them as it follows anything new: at the bottom, it keeps there.
   */
  heard(text: string): void {
    this.words(text, []);
    this.scroll();
  }

  /** A run ended (finished, or cut off): what the agent writes next is a new reply. */
  endReply(): void {
    this.finishReply();
    this.quiet = null;
    this.doneThinking();
  }

  /** The person's message: a new request, or (`during`) one sent while the agent works, which keeps its plan. */
  user(text: string, attachments: Attachment[] = [], during = false, note = 'sent while the agent works: it reads it at its next step'): void {
    this.finishReply();
    if (!during) {
      // A new request gets its own plan.
      this.currentPlan = null;
      this.planOpen = null;
      this.showPlan(null);
    }
    const own = this.words(text, attachments, during, note);
    if (this.sink || this.replaying) return;
    // The person's own message takes them to the bottom, where the reply comes; a caller's or a
    // texter's words (shown here when no reply is being written) are followed like anything new.
    if (own) this.toBottom();
    else this.scroll();
  }

  /**
   * A message's words, each part under who said it: on a call, the caller's
   * lines (with when, and how they fell against the agent's speech); in a text
   * thread, each text; a flow's task; notes from OAIY; and the person's own.
   */
  private words(text: string, attachments: Attachment[], during = false, note = ''): boolean {
    let parts: Part[];
    // A person's calls and texts are one conversation: each turn is read by what it is.
    if (this.kind === 'call' || this.kind === 'sms') parts = parsePhoneTurn(text);
    else if (this.kind === 'task') parts = [parseFlowAsk(text) ?? (/^\[OAIY\] /.test(text) ? { kind: 'note', text: text.replace(/^\[OAIY\]\s*/, '') } : { kind: 'plain', text })];
    else parts = [{ kind: 'plain', text }];
    let own = false;
    for (const part of parts) {
      switch (part.kind) {
        case 'caller': {
          // Back on the call after texts that came during it.
          if (this.way === 'sms') this.wayDivider('call');
          this.way = 'call';
          // They speak: the call goes on (a goodbye refused, or spoken over), and its agent is heard.
          this.callOver = false;
          // A live call whose start is not known (a conversation kept before turns had times): the caller's time tells
          // when it began. (Known, it is kept: the phone's clock starts again when the call is handed back.)
          if (!this.replaying && part.atMs !== undefined && this.callStartAt === null) this.callStartAt = Date.now() - part.atMs;
          if (!this.replaying) this.announce(`${this.callName}: ${part.text}`);
          const tags: HTMLElement[] = [];
          const said = part.during ? `, as the agent said "${part.during}"` : '';
          if (part.backchannel) tags.push(h('span.msg-tag.backchannel', { title: `An acknowledgement said over the agent${said}: it talked on` }, 'backchannel'));
          else if (part.cut) tags.push(h('span.msg-tag.cut', { title: `Cut the agent off${said}` }, 'cut in'));
          else if (part.over) tags.push(h('span.msg-tag.over', { title: `Said over the agent${said}` }, 'talked over'));
          const meta = [...(part.atMs !== undefined ? [h('span.msg-time', { title: 'Into the call' }, clock(part.atMs))] : []), ...tags];
          const bubble = h('div.msg.incoming.caller', { class: part.backchannel ? 'backchannel' : '' }, h('div.msg-body', part.text || ' '), ...(meta.length ? [h('div.msg-meta', ...meta)] : []));
          this.add(bubble, 'caller', this.callName);
          break;
        }
        case 'text':
          // A run of texts (after a call, or the first) starts under a divider that says so, and when.
          if (this.way !== 'sms') this.wayDivider('sms', this.replaying ? this.drawingAt : Date.now());
          this.way = 'sms';
          this.add(h('div.msg.incoming.texter', h('div.msg-body', part.text || ' ')), 'texter', part.name ?? formatNumber(part.number));
          if (!this.replaying) this.announce(`Text from ${part.name ?? formatNumber(part.number)}: ${part.text}`);
          break;
        case 'flow':
          this.add(h('div.msg.incoming.flow-ask', h('div.msg-body', part.text || ' ')), 'flow', part.flow);
          break;
        case 'note':
          this.note(part.text);
          break;
        case 'plain':
          own = true;
          this.ownBubble(part.text, attachments, during, note);
          break;
      }
    }
    if (!own && (attachments.length || !parts.length)) {
      this.ownBubble(text && parts.length ? '' : text, attachments, during, note);
      own = true;
    }
    return own;
  }

  /**
   * Where the way a person is in touch changes: "Texts" (and when) as a run of
   * texts begins, "On the call" as a call's words go on after texts.
   */
  private wayDivider(way: 'call' | 'sms', at?: number): void {
    const when = at ? `${dayLabel(new Date(at))} · ${timeLabel(new Date(at))}` : '';
    const label = way === 'sms' ? 'Texts' : 'On the call';
    this.add(h('div.day-divider', { class: `way-${way}`, 'data-way': way }, h('span.day-divider-text', icon(way === 'sms' ? 'message' : 'phone'), ...(when ? [h('strong', when), h('span', label)] : [h('strong', label)]))));
  }

  /** Build a subtle Copy action button for user/assistant messages. */
  private makeCopyBtn(getText: () => string, title = 'Copy message'): HTMLButtonElement {
    const btn = h('button.msg-act-btn', { type: 'button', title, 'aria-label': title }, icon('copy')) as HTMLButtonElement;
    let resetTimer: ReturnType<typeof setTimeout> | null = null;
    btn.addEventListener('click', (e) => {
      e.stopPropagation();
      const text = getText();
      if (!text) return;
      void navigator.clipboard?.writeText(text).then(() => {
        btn.replaceChildren(icon('check'));
        btn.classList.add('copied');
        if (resetTimer) clearTimeout(resetTimer);
        resetTimer = setTimeout(() => {
          btn.replaceChildren(icon('copy'));
          btn.classList.remove('copied');
        }, 1500);
      }).catch(() => {});
    });
    return btn;
  }

  /** Attach an unobtrusive hover/focus Copy action bar to a finished assistant message. */
  private attachAssistantActions(box: HTMLElement, text: string): void {
    if (!text.trim() || box.dataset.hasActions === '1') return;
    box.dataset.hasActions = '1';
    box.append(h('div.msg-actions', this.makeCopyBtn(() => text, 'Copy response as Markdown')));
  }

  /** The person's own words, and what they attached. */
  private ownBubble(text: string, attachments: Attachment[], during: boolean, note: string): void {
    const body = h('div.msg-body', text || (attachments.length ? '' : ' '));
    const box = h('div.msg.user', { class: during ? 'during' : '' }, body);
    if (!text && attachments.length) box.classList.add('only-files');
    // A long paste (a log, a page of text) is folded to its first lines, so it does not fill the log: Show all opens it.
    if (text.split('\n').length > FOLD_LINES || text.length > FOLD_CHARS) {
      body.classList.add('folded');
      const more = h('button.msg-more', { type: 'button', 'aria-expanded': 'false' }, 'Show all') as HTMLButtonElement;
      more.addEventListener('click', () => {
        const open = !body.classList.toggle('folded');
        more.textContent = open ? 'Show less' : 'Show all';
        more.setAttribute('aria-expanded', String(open));
      });
      box.append(more);
    }
    if (during) box.append(h('div.msg-note', note));
    if (attachments.length) box.append(h('div.msg-attachments', ...attachments.map((a) => this.fileView(a.path, a.name, a.app))));
    if (text.trim()) {
      const editBtn = h(
        'button.msg-act-btn',
        {
          type: 'button',
          title: 'Load message into composer to edit & resend',
          'aria-label': 'Edit and resend message',
          onclick: (e: Event) => {
            e.stopPropagation();
            this.loadMessage(text);
          },
        },
        icon('pencil'),
      );
      box.append(h('div.msg-actions', this.makeCopyBtn(() => text, 'Copy message'), editBtn));
    }
    this.add(box, 'you');
  }

  /**
   * A note from OAIY in a conversation (a lookup's answer, the runner's direction, what came of a transfer): quiet, set
   * apart, and in words for the person (the instructions it carries for the model are not shown). The owner's time with
   * the call and its handing back are one line: "You took the call · handed back after 1:35".
   */
  private note(text: string): void {
    this.finishReply();
    const [first, ...rest] = noteForPeople(text).split('\n');
    const back = /^You handed the call back after (.+?)\.$/.exec(first);
    const last = this.lastEntry(this.sink ?? this.feed);
    if (back && !rest.length && last instanceof HTMLElement && last.dataset.note === 'took') {
      last.dataset.note = '';
      last.lastElementChild!.textContent = `You took the call · handed back after ${back[1]}`;
      return;
    }
    const row = rest.length
      ? h('details.msg.oaiy-note', h('summary', icon('info'), h('span', first)), h('pre', rest.join('\n')))
      : h('div.msg.oaiy-note', icon('info'), h('span', first));
    if (first === 'You took the call.') row.dataset.note = 'took';
    this.add(row);
    if (!this.replaying) this.announce(first);
  }

  /** The model's thinking stays collapsible once the reply moves on; auto-collapses unless the user manually toggled it. */
  private doneThinking(): void {
    const thinking = this.thinking;
    if (!thinking) return;
    this.cancelRedraw(thinking.box);
    const pre = thinking.box.querySelector('pre');
    if (pre && thinking.text) pre.textContent = thinking.text;
    const label = thinking.box.querySelector('.thinking-label');
    if (label) label.textContent = thinkingLabel(thinking.count, false);
    thinking.box.classList.remove('streaming');
    if (thinking.box.dataset.userToggled !== '1') {
      (thinking.box as HTMLDetailsElement).open = false;
    }
    this.thinking = null;
  }

  /** A box with the model's thinking: open while streaming, collapsed by default on replay. */
  private thoughtBox(text: string, streaming = false): HTMLElement {
    const summary = h('summary', icon('sparkle'), h('span.thinking-label', streaming ? 'Thinking…' : 'What the model thought'), icon('chevron-right', 'thinking-caret'));
    const box = h('details.thinking', { open: streaming, class: streaming ? 'streaming' : '' }, summary, h('pre', text));
    summary.addEventListener('click', () => {
      box.dataset.userToggled = '1';
    });
    this.add(box, 'agent');
    return box;
  }

  /** The last step's prompt, whose line takes the model's own count of it when the model answers. */
  private lastPrompt: { entry: { label: string; counted: boolean; text: () => string }; messages: string } | null = null;

  /**
   * What the model was sent for this step: kept behind the meter (the last PROMPTS_KEPT steps), each written out
   * only when opened (it is long). It is not a line of the conversation.
   */
  private promptView(e: { system: string; turns: Turn[]; tools: string[] }): void {
    // (a new step: what the model writes now is its own run of words, as it was when the prompt's line stood before it)
    this.finishReply();
    const chars = e.system.length + e.turns.reduce((n, t) => n + (t.role === 'user' ? t.text.length : t.role === 'assistant' ? t.text.length + JSON.stringify(t.calls).length : t.results.reduce((m, r) => m + r.content.length, 0)), 0);
    const messages = `${e.turns.length} message${e.turns.length === 1 ? '' : 's'}`;
    // (an estimate of its words, until the model's own count comes with its answer: see `usage`, which the meter shows too)
    const entry = { label: `${messages} · about ${formatTokens(Math.round(chars / 4))} tokens of text`, counted: false, text: () => promptText(e) };
    this.prompts = [...this.prompts, entry].slice(-PROMPTS_KEPT);
    this.lastPrompt = { entry, messages };
    this.drawContext();
  }

  /**
   * A tool call as it is written: OAIY's raw call (its tags turned into a
   * readable layout), or JSON arguments with their strings unescaped. A script
   * written by append_file reads as it is written.
   */
  private toolDraft(text: string, start: boolean, json: boolean): void {
    // OAIY sends the finished call as JSON too: the raw draft already shows it.
    if (json && this.draft && !this.draft.json) return;
    if (!this.draft || start) {
      if (this.draft) this.removeEntry(this.draft.box);
      this.finishReply();
      const body = h('pre.tool-result.draft-body');
      const box = h('details.tool.draft', { open: true }, h('summary.tool-row', h('span.tool-status', { 'aria-hidden': 'true' }), icon('pencil', 'tool-icon'), h('span.tool-name', 'Writing a tool call…')), body);
      box.classList.add('pending');
      this.add(box, 'agent');
      this.draft = { box, body, raw: '', json };
    }
    this.draft.raw += text;
    const draft = this.draft;
    this.redraw(draft.box, () => {
      const raw = draft.raw;
      const name = draft.json ? this.draftName : /<function=([\w.-]+)>/.exec(raw)?.[1] ?? '';
      if (name) draft.box.querySelector('.tool-name')!.textContent = `${toolDoing(name)}…`;
      draft.body.textContent = draft.json
        ? raw.replace(/\\n/g, '\n').replace(/\\"/g, '"').replace(/\\t/g, '\t')
        : raw
            .replace(/<\/?tool_call>\s*/g, '')
            .replace(/<function=[\w.-]+>\s*/g, '')
            .replace(/<parameter=([\w.-]+)>\n?/g, '$1:\n')
            .replace(/\n?<\/(parameter|function)>/g, '\n');
      // A long draft scrolls in its box: the newest lines stay in view.
      draft.body.scrollTop = draft.body.scrollHeight;
    });
  }

  /** A message from the app itself (commands, errors, notices): a short one as a quiet line, a long one as a card. */
  system(text: string, kind: 'info' | 'error' = 'info'): HTMLElement {
    // (a reply being written ends here: drawn whole, a code block it left open closed)
    this.finishReply();
    const short = !text.includes('\n') && text.length <= 110;
    // (a note that begins with a mark of its own, 📞 or 🕶, needs no other beside it)
    const mark = kind === 'error' || !/^\p{Extended_Pictographic}/u.test(text) ? [icon(kind === 'error' ? 'alert' : 'info')] : [];
    // (an error is said at once, by its own role; a note is said after what is being read)
    const row = h('div.msg.system', { class: `${kind} ${short ? 'line' : 'card'}${text.includes('\n') ? ' lines' : ''}`, ...(kind === 'error' ? { role: 'alert' } : {}) }, ...mark, h('pre', text));
    this.add(row);
    if (kind === 'error') this.handlers.problem?.();
    else if (!this.replaying) this.announce(text);
    this.scroll();
    return row;
  }

  /** Run `draw` soon (see STREAM_REDRAW_MS), once for however many calls for the same box came before it ran (each box is drawn: a replayed conversation has many). */
  private redraws = new Map<HTMLElement, () => void>();
  private redrawTimers = new Map<HTMLElement, ReturnType<typeof setTimeout>>();
  private redrawFrames = new Map<HTMLElement, number>();
  private cancelRedraw(key: HTMLElement): void {
    this.redraws.delete(key);
    const timer = this.redrawTimers.get(key);
    if (timer !== undefined) {
      clearTimeout(timer);
      this.redrawTimers.delete(key);
    }
    const frame = this.redrawFrames.get(key);
    if (frame !== undefined) {
      if (typeof cancelAnimationFrame === 'function') cancelAnimationFrame(frame);
      this.redrawFrames.delete(key);
    }
  }
  private redraw(key: HTMLElement, draw: () => void): void {
    const queued = this.redraws.has(key);
    this.redraws.set(key, draw);
    if (queued) return;
    const timer = setTimeout(() => {
      this.redrawTimers.delete(key);
      const latest = this.redraws.get(key);
      this.redraws.delete(key);
      if (!latest) return;
      const prevFrame = this.redrawFrames.get(key);
      if (prevFrame !== undefined && typeof cancelAnimationFrame === 'function') cancelAnimationFrame(prevFrame);
      const frame = requestAnimationFrame(() => {
        this.redrawFrames.delete(key);
        if (!key.isConnected) return;
        latest();
        this.scroll();
      });
      this.redrawFrames.set(key, frame);
    }, STREAM_REDRAW_MS);
    this.redrawTimers.set(key, timer);
  }

  private assistantText(delta: string): void {
    if (!this.current) {
      const body = h('div.msg-body');
      const box = h('div.msg.assistant', body);
      this.add(box, 'agent');
      this.current = { box, text: '', body };
    }
    this.current.text += delta;
    const target = this.current;
    // A saved reply is drawn whole, at once: the log lands at its end, and older turns drawn in
    // above what the reader sees keep it where it is, only if nothing grows after.
    if (this.replaying) {
      target.body.innerHTML = renderMarkdown(target.text, true, this.isFile);
      this.attachAssistantActions(target.box, target.text);
      return;
    }
    // A long reply streams in many pieces: drawn a few times a second, not for each.
    this.redraw(target.box, () => {
      target.body.innerHTML = renderMarkdown(target.text, false, this.isFile);
    });
  }

  /**
   * Why the agent's words in a person's conversation reached no one, or null
   * when they did: its texts' agent reaches them only with send_text_message
   * (anything else it writes is for the person watching), and a call's agent
   * is not heard once its goodbye is said or the call has ended.
   */
  private unsaidWhy(via: string | undefined): string | null {
    if (this.kind !== 'call' && this.kind !== 'sms') return null;
    const lane = via ?? (this.kind === 'call' ? 'call' : undefined);
    if (lane === 'sms') return 'Not sent: a note for you';
    if (lane === 'call' && this.callOver) return this.callOver === 'goodbye' ? 'Not said: written after the goodbye' : 'Not said: written after the call ended';
    return null;
  }

  /** Words no one on the phone got, as they come: a quiet note of no one's (never a line of the receptionist's). */
  private quietText(delta: string, why: string): void {
    if (!this.quiet) {
      const body = h('span.unsaid-text');
      const box = h('div.msg.unsaid', { title: 'The agent wrote this, but it was neither spoken on the call nor sent as a text' }, icon('eye'), h('span.unsaid-label', why), body);
      this.add(box);
      this.quiet = { box, text: '', body };
    }
    this.quiet.text += delta;
    this.quiet.body.textContent = this.quiet.text.trim();
    if (!this.replaying) this.scroll();
  }

  /** Full formatted result text per tool card, for the Result Copy button. */
  private readonly toolOutputs = new WeakMap<HTMLElement, string>();

  /** A tool call's row: what it did in plain words, on what, and (opened) its arguments and result. */
  private toolRow(call: ToolCall, extra = ''): HTMLDetailsElement {
    const prompt = mediaPrompt(call);
    const args = h('div.tool-args');
    const copyBtn = h('button.tool-copy', {
      type: 'button',
      title: 'Copy full tool output',
      'aria-label': 'Copy tool output',
      onclick: (e: Event) => {
        e.stopPropagation();
        const text = this.toolOutputs.get(card) ?? card.querySelector('.tool-result')?.textContent ?? '';
        void this.copyText(text, copyBtn);
      },
    }, 'Copy');
    const card = h(
      'details.tool',
      { class: extra, 'data-tool': call.name },
      h(
        'summary.tool-row',
        { title: `${call.name}${summarizeCall(call) ? `: ${summarizeCall(call)}` : ''}` },
        h('span.tool-status', { role: 'img', 'aria-label': 'running' }),
        icon(toolIcon(call.name), 'tool-icon'),
        h('span.tool-name', toolLabel(call.name, call.input)),
        h('span.tool-arg', summarizeCall(call)),
        h('span.tool-time'),
        icon('chevron-right', 'tool-caret'),
        ...(prompt ? [h('span.tool-prompt', { title: prompt }, prompt)] : []),
      ),
      h(
        'div.tool-detail',
        h('div.tool-section', h('div.tool-section-head', h('span', 'Input'), h('code.tool-raw', call.name)), args),
        h('div.tool-section.tool-output', h('div.tool-section-head', h('span', 'Result'), copyBtn), h('pre.tool-result', 'running…')),
      ),
    ) as HTMLDetailsElement;
    // The arguments (a whole file, sometimes) are laid out when the row is first opened.
    card.addEventListener('toggle', () => {
      if (!card.open || args.childElementCount) return;
      const lines = argLines(call.input);
      if (!lines.length) args.append(h('span.tool-empty', 'No arguments'));
      for (const { key, value, block } of lines) {
        const { text, more } = clip(value, 40, 4000);
        const shown = block ? h('pre.tool-arg-value', text) : h('span.tool-arg-value', text);
        const row = h('div.tool-arg-row', { class: block ? 'block' : '' }, h('span.tool-arg-key', key), shown);
        if (more > 0) row.append(h('button.tool-more', { type: 'button', onclick: (e: Event) => {
          shown.textContent = value;
          (e.currentTarget as HTMLElement).remove();
        } }, `Show all (${more.toLocaleString()} more characters)`));
        args.append(row);
      }
    });
    if (!this.replaying) card.dataset.started = String(performance.now());
    card.classList.add('pending');
    return card;
  }

  /** A tool's result in its row: laid out, cut to a readable length with the rest a click away. */
  private setResult(card: HTMLElement, content: string): void {
    const pre = card.querySelector('.tool-result');
    if (!pre) return;
    const full = prettyResult(content);
    this.toolOutputs.set(card, full);
    const { text, more } = clip(full);
    // (an address in it, a sign-in page to open, is a link)
    pre.replaceChildren(...linkedText(text || '(nothing)'));
    pre.parentElement?.querySelector(':scope > .tool-more')?.remove();
    if (more > 0) pre.after(h('button.tool-more', { type: 'button', onclick: (e: Event) => {
      pre.replaceChildren(...linkedText(full));
      (e.currentTarget as HTMLElement).remove();
    } }, `Show all (${more.toLocaleString()} more characters)`));
  }

  /** A row's state: running, done or failed (and how long it took, when it ran here). */
  private settle(card: HTMLElement, failed: boolean): void {
    card.classList.remove('pending');
    card.classList.add(failed ? 'failed' : 'ok');
    card.querySelector('.tool-status')?.setAttribute('aria-label', failed ? 'failed' : 'done');
    const started = Number(card.dataset.started);
    const time = card.querySelector('.tool-time');
    if (started && time) time.textContent = duration(performance.now() - started);
    const group = card.closest<HTMLElement>('details.tool-group');
    if (group) this.updateGroup(group);
  }

  /** Whether a row folds in with the calls around it (the sub-agents', checks, drafts and texts stand alone). */
  private groupable(el: Element): boolean {
    return el.matches('details.tool') && !el.matches('.delegate, .auto, .draft, .sms-out');
  }

  /**
   * A tool's row, at the end: folded in with the calls just before it ("Used 3
   * tools"), or on its own when it is the first.
   */
  private addTool(card: HTMLElement): void {
    const box = this.sink ?? this.feed;
    const run = this.endRun(box, 'agent');
    const body = run?.lastElementChild as HTMLElement | undefined;
    if (!body) {
      this.add(card, 'agent');
      return;
    }
    // (the prompts sent for these steps are behind the meter, not among the rows)
    const before = body.lastElementChild as HTMLElement | null;
    let group: HTMLElement | null = null;
    if (before?.matches('details.tool-group')) group = before;
    else if (before && this.groupable(before)) {
      group = this.toolGroup();
      // The lone row goes into the group.
      before.before(group);
      group.lastElementChild!.append(before);
    }
    if (!group) {
      this.add(card, 'agent');
      return;
    }
    group.lastElementChild!.append(card);
    this.updateGroup(group);
  }

  private toolGroup(): HTMLElement {
    const group = h(
      'details.tool-group',
      h('summary.tool-group-head', h('span.tool-status', { role: 'img', 'aria-label': 'running' }), icon('layers', 'tool-icon'), h('span.tool-group-title'), h('span.tool-group-names'), icon('chevron-down', 'tool-group-caret')),
      h('div.tool-group-list'),
    );
    if (!this.replaying) group.dataset.started = String(performance.now());
    return group;
  }

  /** A group's line: how many tools, elapsed duration, which, and whether one is running or failed. */
  private updateGroup(group: HTMLElement): void {
    const cards = [...group.lastElementChild!.children].filter((c): c is HTMLElement => c.matches('details.tool'));
    const running = cards.find((c) => c.classList.contains('pending'));
    const failed = cards.filter((c) => c.classList.contains('failed')).length;
    group.classList.toggle('pending', !!running);
    group.classList.toggle('failed', !running && failed > 0);
    group.classList.toggle('ok', !running && !failed);
    group.querySelector('.tool-status')?.setAttribute('aria-label', running ? 'running' : failed ? `${failed} failed` : 'done');
    const title = group.querySelector('.tool-group-title')!;
    const names = group.querySelector('.tool-group-names')!;
    if (running) {
      title.textContent = `${cards.length} tools`;
      names.textContent = `now: ${`${running.querySelector('.tool-name')?.textContent ?? ''} ${running.querySelector('.tool-arg')?.textContent ?? ''}`.trim()}`;
    } else {
      const started = Number(group.dataset.started);
      const elapsed = started && !this.replaying ? performance.now() - started : 0;
      const elapsedTag = elapsed >= 300 ? `Worked ${duration(elapsed)} · ` : 'Used ';
      title.textContent = `${elapsedTag}${cards.length} tool${cards.length === 1 ? '' : 's'}`;
      const labels = [...new Set(cards.map((c) => c.querySelector('.tool-name')?.textContent ?? ''))].filter(Boolean);
      names.textContent = `${labels.slice(0, 3).join(' · ')}${labels.length > 3 ? ` · +${labels.length - 3}` : ''}${failed ? ` · ${failed} failed` : ''}`;
    }
  }

  /** What a row sits in: its group, when it is in one (what is shown beside it goes beside the group, where it is seen). */
  private anchorOf(card: HTMLElement): HTMLElement {
    return card.closest<HTMLElement>('details.tool-group') ?? card;
  }

  private toolCard(call: ToolCall): void {
    this.finishReply();
    this.thinking = null;
    // The checklist shows the plan; a card per update would only repeat it.
    if (call.name === 'update_plan') return;
    if (call.name === 'delegate') {
      this.delegateCard(call);
      return;
    }
    // A text the agent sends to the person reads as a text.
    if (call.name === 'send_text_message' && (this.kind === 'sms' || this.kind === 'call')) {
      const card = this.toolRow(call, 'sms-out');
      const summary = card.querySelector('summary')!;
      clear(summary);
      summary.append(h('span.sms-body', typeof call.input.body === 'string' ? call.input.body : ''), h('span.sms-state', h('span.tool-status', { role: 'img', 'aria-label': 'sending' }), h('span.sms-state-text', 'Sending…')));
      this.cards.set(call.id, card);
      this.add(card, 'agent');
      this.scroll();
      return;
    }
    const card = this.toolRow(call);
    this.cards.set(call.id, card);
    this.addTool(card);
    this.scroll();
  }

  /** A delegate call: its tasks, each with its state, what it is doing, and its report. */
  private delegateCard(call: ToolCall): void {
    let tasks: Array<{ title: string }> = [];
    try {
      tasks = readTasks(call.input);
    } catch {
      /* the result says what was wrong */
    }
    const list = h('ol.agent-tasks');
    const card = h(
      'details.tool.delegate',
      { open: true, 'data-tool': 'delegate' },
      h('summary.tool-row', h('span.tool-status', { role: 'img', 'aria-label': 'running' }), icon('users', 'tool-icon'), h('span.tool-name', 'Sub-agents'), h('span.tool-arg', `${tasks.length} task${tasks.length === 1 ? '' : 's'}`)),
      list,
      h('pre.tool-result', 'waiting for the tasks…'),
    );
    card.classList.add('pending');
    tasks.forEach((task, i) => this.taskRow(`${call.id}#${i}`, task.title, list));
    this.cards.set(call.id, card);
    this.add(card, 'agent');
    this.scroll();
  }

  private taskRow(id: string, title: string, list?: HTMLElement): { row: HTMLElement; state: HTMLElement; activity: HTMLElement; report: HTMLElement } {
    const existing = this.taskRows.get(id);
    if (existing) return existing;
    const state = h('span.task-state', 'queued');
    const activity = h('span.task-activity');
    const report = h('pre.task-report');
    const row = h('li.agent-task.queued', h('div.task-head', h('span.task-mark'), h('span.task-title', { title }, title), state), activity, h('details.task-more', h('summary', 'Report'), report));
    const card = this.cards.get(id.split('#')[0]);
    let target = list ?? card?.querySelector('.agent-tasks');
    // A sub-agent under another tool's row (the review of a picture): a list of its own just after the row (or its group), seen without opening it.
    if (!target && card) {
      const anchor = this.anchorOf(card);
      let next = anchor.nextElementSibling;
      while (next?.matches('.msg.presented')) next = next.nextElementSibling;
      target = next instanceof HTMLElement && next.matches('ol.agent-tasks.under') ? next : null;
      if (!target) {
        target = h('ol.agent-tasks.under');
        anchor.after(target);
      }
    }
    target?.append(row);
    const entry = { row, state, activity, report };
    this.taskRows.set(id, entry);
    return entry;
  }

  private agentTask(e: Extract<AgentEvent, { type: 'agent_task' }>): void {
    const entry = this.taskRow(e.id, e.title);
    entry.row.className = `agent-task ${e.state}`;
    entry.state.textContent = e.state === 'running' ? 'working' : e.state === 'failed' ? 'not finished' : e.state;
    if (e.activity) entry.activity.textContent = activityText(e.activity);
    if (e.result !== undefined) {
      entry.report.textContent = e.result || '(no report)';
      // (done, its badge says so: the last thing it was doing is no longer news)
      entry.activity.textContent = e.state === 'done' ? '' : entry.activity.textContent;
    }
    if (e.state === 'running') this.setStatus(`Sub-agent: ${e.title}${e.activity ? `: ${activityText(e.activity)}` : ''}`);
  }

  /** The automatic check after the agent changed an app: a row like a tool's. */
  private checkCard(e: Extract<AgentEvent, { type: 'check' }>): void {
    if (e.state === 'running') {
      this.finishReply();
      this.thinking = null;
      this.setStatus(`checking ${e.root || 'the app'}…`);
      const card = h(
        'details.tool.auto',
        { 'data-tool': 'check' },
        h('summary.tool-row', h('span.tool-status', { role: 'img', 'aria-label': 'running' }), icon('app', 'tool-icon'), h('span.tool-name', 'Automatic check'), h('span.tool-arg', e.root ? `${e.root}/` : '/'), h('span.tool-time')),
        h('div.tool-detail', h('div.tool-section.tool-output', h('pre.tool-result', 'checking the files and rendering the app…'))),
      );
      card.classList.add('pending');
      if (!this.replaying) card.dataset.started = String(performance.now());
      this.cards.set(e.id, card);
      this.add(card, 'agent');
      this.scroll();
      return;
    }
    const card = this.cards.get(e.id);
    if (!card) return;
    this.settle(card, e.state !== 'ok');
    this.setResult(card, e.text ?? '');
    // A failed check is worth seeing without a click: the agent fixes it next.
    if (e.state === 'failed') (card as HTMLDetailsElement).open = true;
    this.scroll();
  }

  private toolResult(result: ToolResult): void {
    // The goodbye is being said: the call's agent is not heard from here.
    if (result.name === 'end_call' && !result.isError && !/^(Not yet|Could not)/.test(result.content)) this.callOver = 'goodbye';
    const card = this.cards.get(result.id);
    if (!card) return;
    this.settle(card, result.isError);
    this.setResult(card, result.content);
    if (card.classList.contains('sms-out')) {
      const test = /^Not sent \(a test conversation\)/.test(result.content);
      card.querySelector('.sms-state-text')!.textContent = result.isError ? 'Not sent' : test ? 'Shown, not sent (a test)' : 'Sent';
      card.querySelector('.sms-state .tool-status')?.setAttribute('aria-label', result.isError ? 'not sent' : 'sent');
    }
    // An outreach started: its live card under the row, how far it has got and a row a person.
    const started = result.name === 'start_outreach' && !result.isError ? /\(outreach (out-[\w-]+)\)/.exec(result.content)?.[1] : undefined;
    if (started && this.handlers.outreach) {
      const live = outreachCard(started, this.handlers.outreach);
      this.disposers.push(live.dispose);
      this.anchorOf(card).after(live.element);
    }
    // A delegate card replayed from a saved chat: its tasks' outcomes come from the report.
    if (result.name === 'delegate') {
      for (const m of result.content.matchAll(/### Task (\d+): .*? \((done|not finished)\)\n([\s\S]*?)(?=\n\n### Task |\n\nApps still failing|\n\nCheck the results|$)/g)) {
        const entry = this.taskRows.get(`${result.id}#${Number(m[1]) - 1}`);
        if (!entry || !entry.row.classList.contains('queued')) continue;
        entry.row.className = `agent-task ${m[2] === 'done' ? 'done' : 'failed'}`;
        entry.state.textContent = m[2];
        entry.report.textContent = m[3];
      }
      (card as HTMLDetailsElement).open = false;
      const arg = card.querySelector('summary .tool-arg');
      if (arg) arg.textContent = result.content.split('\n')[0];
    }
    const output = card.querySelector('.tool-output') ?? card;
    if (result.spillPath) {
      const head = output.querySelector('.tool-section-head');
      head?.querySelector('.tool-spill-open')?.remove();
      const spillPath = result.spillPath;
      head?.append(
        h(
          'button.tool-spill-open',
          {
            type: 'button',
            title: `Open verbatim saved output (${spillPath}) in the editor`,
            onclick: () => this.handlers.open(spillPath),
          },
          icon('file-text'),
          h('span', 'View full output'),
        ),
      );
    }
    for (const image of result.images ?? []) {
      output.append(h('img.tool-image', { src: `data:${image.mediaType};base64,${image.data}`, alt: image.label ?? 'image shown to the model' }));
    }
    // A file the agent hands over is shown outside the (folded) row.
    if (result.files?.length) {
      // Pictures the agent made can be flagged; files it only shows (uploads, extracted frames) cannot.
      const shown = h('div.msg.presented', ...result.files.map((path) => this.fileView(path, undefined, undefined, result.name === 'generate_image')));
      let after = this.anchorOf(card);
      while (after.nextElementSibling?.classList.contains('presented')) {
        after = after.nextElementSibling as HTMLElement;
      }
      after.after(shown);
    }
    this.scroll();
  }

  /** What an agent is doing; `via`, in a person's conversation, the lane it is (their calls' agent, or their texts'). */
  event(e: AgentEvent, via?: 'call' | 'sms' | 'task'): void {
    switch (e.type) {
      case 'stream_reset':
        if (this.current) {
          this.cancelRedraw(this.current.box);
          this.removeEntry(this.current.box);
          this.current = null;
        }
        if (this.quiet) {
          this.removeEntry(this.quiet.box);
          this.quiet = null;
        }
        if (this.thinking) {
          this.cancelRedraw(this.thinking.box);
          this.removeEntry(this.thinking.box);
          this.thinking = null;
        }
        if (this.draft) {
          this.cancelRedraw(this.draft.box);
          this.removeEntry(this.draft.box);
          this.draft = null;
          this.draftName = '';
        }
        break;
      case 'text': {
        this.doneThinking();
        const why = this.unsaidWhy(via);
        if (why) this.quietText(e.delta, why);
        else this.assistantText(e.delta);
        this.setStatus('writing…');
        break;
      }
      case 'thinking':
        if (!this.thinking) {
          const box = this.thoughtBox('', true);
          this.thinking = { box, text: '' };
        }
        // (with how far it has gone, as its engine counted last: the thought's next words do not take that away)
        this.setStatus(thinkingStatus(this.thinking.count));
        this.thinking.text += e.delta;
        {
          const thinking = this.thinking;
          this.redraw(thinking.box, () => {
            const pre = thinking.box.querySelector('pre')!;
            pre.textContent = thinking.text;
            // The newest thoughts stay in view as they stream.
            pre.scrollTop = pre.scrollHeight;
          });
        }
        break;
      case 'thinking_count': {
        // (OAIY's engine counts the thought against its budget: "Thinking… 812 / 2,048 tokens" while it goes on)
        const count = { used: e.used, budget: e.budget };
        if (!e.done) this.setStatus(thinkingStatus(count));
        // (a count before the thought's first words starts its box, which keeps it for them)
        if (!this.thinking && !e.done) this.thinking = { box: this.thoughtBox('', true), text: '' };
        if (this.thinking) {
          this.thinking.count = count;
          const label = this.thinking.box.querySelector('.thinking-label');
          if (label) label.textContent = thinkingLabel(count, !e.done);
        }
        break;
      }
      case 'prompt':
        this.promptView(e);
        // The model is asked: the agent is at work from here, before its first words (a local model can take a while:
        // OAIY's engine then says how far it has read the prompt, and its thoughts show as they come).
        this.setStatus('asking the model…');
        break;
      case 'tool_draft':
        this.doneThinking();
        this.toolDraft(e.text, e.start, e.index !== undefined);
        break;
      case 'tool_start':
        this.draftName = e.name;
        this.setStatus(`${toolDoing(e.name)}…`);
        break;
      case 'tool_call': {
        this.doneThinking();
        if (this.draft) this.removeEntry(this.draft.box);
        this.draft = null;
        this.draftName = '';
        // (what it does now, as it runs: the row says what it did once it has)
        const doing = `${toolDoing(e.call.name, e.call.input)}${summarizeCall(e.call) ? ` · ${summarizeCall(e.call)}` : ''}`;
        this.setStatus(`${doing}…`);
        if (e.call.name !== 'update_plan') this.setActivity(doing);
        this.toolCard(e.call);
        break;
      }
      case 'tool_result':
        this.toolResult(e.result);
        if (![...this.cards.values()].some((c) => c.classList.contains('pending'))) {
          this.setStatus('thinking…');
        }
        break;
      case 'status':
        this.setStatus(e.message);
        break;
      case 'notice':
        // (a call's agent stopping is how a call goes, not news: said in passing there)
        if (via === 'call') this.setStatus(e.message);
        else this.system(e.message);
        break;
      case 'usage':
        // The model's count of the prompt it was sent (its tools' descriptions with it): what the meter counts too.
        if (this.lastPrompt && e.usage.inputTokens > 0) {
          // (the model's own count of what it was sent: the conversation, the instructions and the tools' descriptions)
          this.lastPrompt.entry.label = `${this.lastPrompt.messages} · ${formatTokens(e.usage.inputTokens)} tokens, as the model counted them`;
          this.lastPrompt.entry.counted = true;
          this.lastPrompt = null;
          this.drawContext();
        }
        break;
      case 'check':
        this.checkCard(e);
        break;
      case 'plan':
        if (this.currentPlan?.goal !== e.plan.goal) {
          this.planOpen = null;
          this.planAll = false;
        }
        this.planMarks(this.currentPlan, e.plan);
        this.currentPlan = e.plan;
        this.showPlan(e.plan, true);
        break;
      case 'plan_mode':
        this.setPlanMode(e.active);
        break;
      case 'context':
        this.showContext(e.used, e.window);
        break;
      case 'agent_task':
        this.agentTask(e);
        break;
      case 'speed':
        this.lastSpeed = {
          readTokPerSec: e.readTokPerSec,
          writeTokPerSec: e.writeTokPerSec,
          ttftMs: e.ttftMs,
          cachedTokens: e.cachedTokens,
        };
        this.drawStats();
        break;
      case 'deliverables':
        this.changesCard(e);
        break;
      case 'compact':
        this.finishReply();
        this.add(
          h(
            'div.msg.nudge.compacted',
            { 'data-how': e.how },
            icon('layers'),
            h(
              'span',
              e.how === 'pruned'
                ? `Context pruned: ${e.turns} older tool output${e.turns === 1 ? '' : 's'} trimmed (${formatTokens(e.before)} → ${formatTokens(e.after)} tokens). Full copies stay in spill storage.`
                : e.how === 'summary'
                  ? `Context compacted: ${e.turns} earlier turns summarized for the model (${formatTokens(e.before)} → ${formatTokens(e.after)} tokens). The chat keeps everything.`
                  : `Context compacted: the model could not write a summary, so ${e.turns} earlier turns were reduced to their requests and changes (${formatTokens(e.before)} → ${formatTokens(e.after)} tokens).`,
            ),
          ),
        );
        this.scroll();
        break;
      case 'nudge':
        this.finishReply();
        // (the people's words for the push, not the model's; one that has none of its own reads as before)
        {
          const said = noteForPeople(e.message);
          this.add(h('div.msg.nudge', icon('refresh'), h('span', said !== e.message || /^It (gave|said)/.test(said) ? said : `Not finished yet, so the agent carries on: ${said}`)), 'agent');
        }
        this.scroll();
        break;
      case 'done':
        this.finishReply();
        this.quiet = null;
        this.setActivity('');
        break;
      case 'error':
        this.runError(e.message, !via && e.retry === true);
        break;
    }
  }

  /** The files a run changed, each to open or compare, and Revert for them all. */
  private changesCard(e: Extract<AgentEvent, { type: 'deliverables' }>): void {
    if (!e.files.length) return;
    this.finishReply();
    this.add(
      renderDeliverablesCard(
        e.files,
        { durationMs: e.durationMs, toolCount: e.toolCount, checkpointId: e.checkpointId },
        (path) => this.handlers.open(path),
        this.handlers.revert,
      ),
      'agent',
    );
    this.scroll();
  }

  /** A turn's changes were taken away (its card says so, however it was done), or put back (its card's Revert is spent; the note that says so has its own). */
  turnReverted(checkpointId: string, reverted: boolean): void {
    for (const button of this.log.querySelectorAll<HTMLButtonElement>('.deliverables-revert')) {
      if (button.dataset.checkpoint !== checkpointId) continue;
      if (reverted) showReverted(button);
      else button.remove();
    }
  }

  /**
   * A note with something to do beside it: a call that came in while the person was writing, Show it. `run` says false
   * when it was not done (the agent is working): the button stays, to press again.
   */
  systemAction(text: string, label: string, run: () => boolean | void): HTMLElement {
    const button = h('button.retry', { type: 'button', onclick: () => {
      if (run() !== false) button.remove();
    } }, h('span', label));
    this.system(text).append(button);
    return button;
  }

  /**
   * A run's error, with a way to try again where trying again can help (the model or its connection failed, not a
   * step limit or a check): the run carried on from where it stopped, its request not sent twice. Not in a phone
   * conversation.
   */
  private runError(message: string, retry: boolean): void {
    const row = this.system(message, 'error');
    if (!retry || this.kind !== 'own' || !this.handlers.retry) return;
    const again = this.lastSent;
    row.append(h('button.retry', { type: 'button', 'data-again': '', title: again ? `Carry on with "${again.length > 60 ? `${again.slice(0, 60)}…` : again}" from where it stopped` : 'Carry on from where it stopped', onclick: (ev: Event) => {
      // (taken while the failed run is still ending too: it carries on once that has)
      const button = ev.currentTarget as HTMLElement;
      if (this.handlers.retry?.() !== false) button.remove();
    } }, icon('refresh'), h('span', 'Try again')));
  }

  /** A new run started: the Try again of a run before it goes (it would carry on from where the new one ends). */
  dropRetries(): void {
    for (const button of this.log.querySelectorAll('button.retry[data-again]')) button.remove();
  }

  /** Whether the conversation's project has this file: a link to it in a reply opens it. */
  private readonly isFile = (path: string): boolean => {
    try {
      return this.handlers.getVfs?.()?.stat(`/${path}`)?.type === 'file';
    } catch {
      return false;
    }
  };

  /**
   * The reply being written, drawn whole (a code block it left open is closed), with its Copy button, and said once:
   * the next words are a new reply. Whatever comes after a reply ends it this way (a tool call, a note, a card).
   */
  private finishReply(): void {
    const reply = this.current;
    // (a saved reply was drawn whole as it came)
    if (reply && !this.replaying) {
      // (a redraw still queued for it would draw it unfinished again, its code block open)
      this.cancelRedraw(reply.box);
      reply.body.innerHTML = renderMarkdown(reply.text, true, this.isFile);
      this.attachAssistantActions(reply.box, reply.text);
      // Written whole: said once (not as it streamed).
      if (!this.sink) this.announce(`${this.agentName()}: ${reply.body.textContent ?? ''}`);
    }
    this.current = null;
  }

  /**
   * A run is over (done, stopped or failed): what it left going stops looking busy. Its thinking is done, a tool
   * call it was writing goes, and a row still running says it was not finished (a stopped run's last calls).
   */
  private settleRun(): void {
    this.doneThinking();
    if (this.draft) this.removeEntry(this.draft.box);
    this.draft = null;
    this.draftName = '';
    this.finishReply();
    for (const card of this.feed.querySelectorAll<HTMLElement>('details.tool.pending')) {
      if (card.matches('.sms-out')) continue;
      this.settle(card, true);
      this.setResult(card, 'Not finished: the run ended before this tool answered.');
      if (card.matches('.delegate')) {
        for (const row of card.querySelectorAll<HTMLElement>('.agent-task.queued, .agent-task.running')) {
          row.className = 'agent-task failed';
          const state = row.querySelector('.task-state');
          if (state) state.textContent = 'not finished';
        }
      }
    }
  }

  /** Turns of a long saved conversation not drawn yet: drawn as the person scrolls up to them. */
  private hiddenTurns: Turn[] = [];
  /** The start of the log while older turns are left: scrolling near it draws them. */
  private readonly older = h('button.show-earlier', { type: 'button', onclick: () => this.loadOlder() });

  /**
   * Show a saved conversation, oldest first, at its end (the latest). A long
   * one opens at its latest turns, and older ones are drawn a page at a time
   * as the person scrolls up to them: drawing hundreds of tool cards at once
   * is slow.
   */
  replay(turns: Turn[], latest = REPLAY_PAGE, kind?: 'call' | 'sms' | 'task' | 'own'): void {
    // What the conversation is: as the app says (a person's calls and texts), or from its words.
    this.kind = kind ?? conversationKind(turns);
    this.callName = 'Caller';
    this.callStartAt = null;
    for (const t of turns) {
      const start = t.role === 'user' && t.automatic ? parseCallStart(t.text) : null;
      if (start) {
        this.callName = callerName(start.name);
        // (the turn's own time, to the millisecond; the note says only the minute, from a conversation kept before turns had times)
        this.callStartAt = t.at ?? start.at?.getTime() ?? null;
      }
    }
    this.drawPlaceholder();
    this.clearLog();
    const from = pageStart(turns, latest);
    this.hiddenTurns = turns.slice(0, from);
    // The plan the turns drawn change (one step at a time, maybe) is the one the older turns left.
    this.currentPlan = planAfter(this.hiddenTurns);
    this.way = lastWay(this.hiddenTurns);
    this.drawTurns(turns.slice(from));
    this.showOlder();
    this.updateEmpty();
    // A conversation opens at its end, following what comes.
    this.toBottom();
  }

  /**
   * Turns of another agent of the conversation shown (a person's texts'
   * agent, answering while their call's streams here): drawn at the end as
   * they were saved, leaving the reply being written where it is.
   */
  insertTurns(turns: Turn[]): void {
    if (!turns.length) return;
    const live = { current: this.current, thinking: this.thinking, draft: this.draft };
    this.current = null;
    this.thinking = null;
    this.draft = null;
    this.drawTurns(turns, false);
    ({ current: this.current, thinking: this.thinking, draft: this.draft } = live);
    this.follow.arrived(true);
    this.showJump();
    this.scroll();
  }

  /** The note at the start of the log: how much older conversation there is. */
  private showOlder(): void {
    if (!this.hiddenTurns.length) {
      this.older.remove();
      return;
    }
    this.older.textContent = `${this.hiddenTurns.length} older turns: scroll up, or click, to show them`;
    if (this.feed.firstElementChild !== this.older) this.feed.prepend(this.older);
    // A short page does not fill the log: nothing to scroll, so draw on.
    requestAnimationFrame(() => this.maybeLoadOlder());
  }

  private maybeLoadOlder(): void {
    if (this.hiddenTurns.length && this.log.scrollTop < 400) this.loadOlder();
  }

  /**
   * What the reader sees at the top of the log, and where: it is held there
   * while older turns go in above it.
   */
  private topAnchor(): { el: Element; top: number } | null {
    const view = this.log.getBoundingClientRect().top;
    // What is inside the runs (the older page's last run may go on into the first one shown, above what is read in it).
    const entries = [...this.feed.children].filter((el) => el !== this.older).flatMap((el) => (el.matches('section.run') ? [...(el.lastElementChild?.children ?? [])] : [el]));
    const spans = entries.map((el) => {
      const r = el.getBoundingClientRect();
      return { top: r.top - view, bottom: r.bottom - view };
    });
    const i = anchorIndex(spans);
    return i < 0 ? null : { el: entries[i], top: spans[i].top };
  }

  /** Draw the next page of older turns at the start of the log, leaving what is live (the current reply, the plan) as it is, and what the reader sees where it was. */
  private loadOlder(): void {
    if (!this.hiddenTurns.length || this.sink) return;
    const from = pageStart(this.hiddenTurns, REPLAY_PAGE);
    const page = this.hiddenTurns.slice(from);
    this.hiddenTurns = this.hiddenTurns.slice(0, from);
    const live = { current: this.current, thinking: this.thinking, draft: this.draft, quiet: this.quiet, callOver: this.callOver, plan: this.currentPlan, planOpen: this.planOpen, callName: this.callName, way: this.way };
    const anchor = this.topAnchor();
    this.current = null;
    this.thinking = null;
    this.draft = null;
    this.quiet = null;
    this.callOver = false;
    // The page's marks follow the plan as it was then, not as it is now; its dividers, the way things came then.
    this.currentPlan = planAfter(this.hiddenTurns);
    this.way = lastWay(this.hiddenTurns);
    this.sink = h('div');
    try {
      this.drawTurns(page, false);
    } finally {
      // Where the pages meet, one speaker's run goes on under the header it has.
      let first = this.older.isConnected ? this.older.nextElementSibling : this.feed.firstElementChild;
      while (first && (first === this.hero || first === this.status)) first = first.nextElementSibling;
      const last = this.sink.lastElementChild;
      if (first instanceof HTMLElement && last instanceof HTMLElement && first.matches('section.run') && last.matches('section.run') && first.dataset.speaker === last.dataset.speaker && first.dataset.who === last.dataset.who) {
        first.lastElementChild!.prepend(...last.lastElementChild!.children);
        last.remove();
      }
      if (this.older.isConnected) this.older.after(...this.sink.children);
      else this.feed.prepend(...this.sink.children);
      this.sink = null;
      ({ current: this.current, thinking: this.thinking, draft: this.draft, quiet: this.quiet, callOver: this.callOver, plan: this.currentPlan, planOpen: this.planOpen, callName: this.callName, way: this.way } = live);
      this.showPlan(this.currentPlan);
      this.showOlder();
      // What the reader was looking at stays where it was (at the bottom, the log keeps to it).
      if (this.follow.stick) this.pin();
      else if (anchor?.el.isConnected) {
        const view = this.log.getBoundingClientRect().top;
        this.log.scrollTop = anchoredScrollTop(this.log.scrollTop, anchor.top, anchor.el.getBoundingClientRect().top - view);
      }
    }
  }

  /** Where a call began: the day and time, who, and what the phone said first. */
  private callStart(start: CallStart): void {
    this.finishReply();
    const name = callerName(start.name);
    this.callName = name;
    this.way = 'call';
    this.callOver = false;
    const what = start.direction === 'in' ? `Call from ${name}` : start.direction === 'back' ? `Called ${name} back` : `Called ${name}`;
    const when = start.at ? `${dayLabel(start.at)} · ${timeLabel(start.at)}` : start.when;
    this.add(h('div.day-divider', { title: start.number ? `${start.name} (${formatNumber(start.number)})` : start.name }, h('span.day-divider-text', icon('phone'), h('strong', when), h('span', what))));
    if (start.greeting) {
      this.add(h('div.msg.assistant.greeting', h('div.msg-body', start.greeting), h('div.msg-meta', h('span.msg-time', '0:00'), h('span.msg-tag', { title: 'What the phone said as it answered' }, 'greeting'))), 'agent');
    }
  }

  /**
   * A note OAIY wrote into the conversation for the model (a call's start or end, what came of a transfer, a push to
   * carry on), drawn as what happened: in a phone conversation as a quiet note, in the person's own as the agent's.
   */
  private automaticTurn(text: string): void {
    this.finishReply();
    const start = parseCallStart(text);
    if (start) {
      this.callStart(start);
      return;
    }
    const ended = parseCallEnd(text);
    if (ended !== null) {
      this.add(h('div.call-end', h('span.call-end-pill', icon('phone-off'), h('span', ended ? `The call ended: ${ended}` : 'The call ended'))));
      this.callOver = 'ended';
      if (!this.replaying) this.announce(ended ? `The call ended: ${ended}` : 'The call ended.');
      return;
    }
    if (this.kind === 'call' || this.kind === 'sms') {
      this.note(text);
      return;
    }
    this.add(h('div.msg.nudge', icon('refresh'), h('span', noteForPeople(text).split('\n')[0])), 'agent');
  }

  /**
   * A note OAIY wrote into the conversation shown outside a run (the call ended, the owner took the call or handed it
   * back): drawn as it comes, not only when the conversation is drawn again. A call that ended as its reply was being
   * written: that reply, cut off, reads as not said.
   */
  noteTurn(turn: Turn): void {
    // (what a model that holds a call itself said or did, outside any run of the call's agent)
    if (turn.role !== 'user') {
      this.drawTurns([turn], false);
      this.scroll();
      return;
    }
    // (the reply being written is the call's while the call shown is live: the call streams here first)
    let cut: typeof this.quiet = null;
    if (this.current && this.live && parseCallEnd(turn.text) !== null) {
      const reply = this.current;
      this.cancelRedraw(reply.box);
      this.current = null;
      this.removeEntry(reply.box);
      this.quietText(reply.text, 'Not said: the call ended as it was written');
      cut = this.quiet;
    }
    this.automaticTurn(turn.text);
    // (what the stopped run still writes goes on in that note, above the call's end)
    if (cut) this.quiet = cut;
    this.scroll();
  }

  /** Draw turns in the order they came (each after the ones before). */
  private drawTurns(turns: Turn[], showPlan = true): void {
    this.replaying = true;
    try {
      for (const turn of turns) {
        // (one turn that cannot be drawn, written by an older app or a tool's odd input, does not hide the rest)
        try {
          const cleared = this.handlers.clearedBefore?.(turn);
          if (cleared) this.systemAction(cleared.said, cleared.label, cleared.run);
          this.drawTurn(turn);
          // (the files its run changed, under its last words, as they were when it ended)
          const changes = this.handlers.changesAfter?.(turn);
          if (changes) this.changesCard(changes);
        } catch (error) {
          this.current = null;
          this.add(h('div.msg.system.error.line', icon('alert'), h('pre', `A part of this conversation could not be shown: ${error instanceof Error ? error.message : String(error)}`)));
        }
      }
    } finally {
      this.replaying = false;
    }
    if (showPlan) this.showPlan(this.currentPlan, false);
  }

  private drawTurn(turn: Turn): void {
    this.drawingAt = turn.at;
    if (turn.role === 'user' && turn.summary) {
      this.summaryNote(turn.text, 'Earlier conversation summarized for the model (click to read the summary)');
      return;
    }
    // What outreach wrote here (a line after each person, its report, a person's outreach text): drawn as what it is.
    const outreach = turn.role === 'user' && /^(\[The user sent this while you[^\]]*\]\n\n)?\[OAIY\] Outreach "/.test(turn.text) ? parseOutreachNote(turn.text) : null;
    if (outreach) {
      this.drawOutreach(outreach);
      return;
    }
    if (turn.role === 'user' && turn.automatic) {
      this.automaticTurn(turn.text);
      return;
    }
    if (turn.role === 'user') {
      // A message sent while the agent worked carries a note for the model: show it as the person wrote it.
      const during = /^\[The user sent this while you[^\]]*\]\n\n/.exec(turn.text);
      const text = turn.displayText ?? stripInjectedUserContext(during ? turn.text.slice(during[0].length) : turn.text);
      const attached = /\n\n\[Attached and saved in the project: ([\s\S]*)\]$/.exec(text);
      // Chats saved before attachments were kept on the turn: read them from the note.
      const fallback = attached ? attached[1].split('; ').map((n) => n.split(/ \(|: /)[0]).filter((p) => /^uploads\/[^\s]+$/.test(p)).map((path) => ({ name: path.split('/').pop()!, path })) : [];
      this.user(attached ? text.slice(0, attached.index) : text, turn.attachments ?? fallback, !!during);
    } else if (turn.role === 'assistant') {
      if (turn.thinking) this.thoughtBox(turn.thinking);
      // Words that reached no one on the phone (kept in the turn as the agent wrote them) read as a quiet note.
      const why = turn.text ? this.unsaidWhy(turn.via) : null;
      if (why) this.quietText(turn.text, why);
      else if (turn.text) this.assistantText(turn.text);
      this.current = null;
      this.quiet = null;
      for (const rawCall of turn.calls) {
        let call = rawCall;
        if (rawCall.name === 'use_tool' && typeof rawCall.input.name === 'string' && rawCall.input.name.trim()) {
          const innerArgs = useToolArgs(rawCall.input);
          let input: Record<string, unknown> = {};
          if (innerArgs && typeof innerArgs === 'object' && !Array.isArray(innerArgs)) {
            input = innerArgs as Record<string, unknown>;
          } else if (typeof innerArgs === 'string' && innerArgs.trim()) {
            try {
              const parsed: unknown = JSON.parse(innerArgs);
              if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) input = parsed as Record<string, unknown>;
            } catch {
              /* malformed saved args */
            }
          }
          call = { ...rawCall, name: rawCall.input.name.trim(), input };
        }
        this.toolCard(call);
        if (call.name === 'update_plan') {
          try {
            const next = settlePlan(readPlan(call.input, this.currentPlan));
            this.planMarks(this.currentPlan, next);
            this.currentPlan = next;
          } catch {
            /* a plan the tool refused */
          }
        }
      }
    } else for (const r of turn.results) this.toolResult(r);
  }
}
