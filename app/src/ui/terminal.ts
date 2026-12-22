/**
 * The terminal pane: the same emulated shell the agent uses, for the person.
 * Commands run on the Zipp VM against the project, through the network gate.
 * It folds down to its header (remembered in this browser), giving the editor
 * the room.
 */
import type { NetGate } from '../gate/netgate';
import { SandboxHost, summarize } from '../sandbox/host';
import { runInSandbox } from '../sandbox/runner';
import type { Vfs } from '../vfs/vfs';
import { h } from './dom';
import { icon } from './icons';

/** Where this browser remembers the terminal folded. */
const FOLDED = 'oaiy.terminal.folded';

/** What the input says to type, and, while a command runs, how to stop it. */
const READY = 'Type a command, then press Enter';
const BUSY = 'Running: Ctrl+C stops it. A command typed now runs next.';

/** The shell's report, with the order its stdout and stderr were written in (runs of [fd, length], oldest first). */
type ShellReport = { stdout: string; stderr: string; order?: Array<[number, number]> };

/**
 * The shell's output as it was written: stdout and stderr in turn, as the report's order says (an error between two
 * lines of output shows between them), each piece marked with the stream it came on. Without an order, stdout then
 * stderr; anything the order does not reach (cut short) comes after it.
 */
export function inOrder(report: ShellReport): Array<{ text: string; err: boolean }> {
  const pieces: Array<{ text: string; err: boolean }> = [];
  const put = (text: string, err: boolean) => {
    if (!text) return;
    const last = pieces.at(-1);
    if (last && last.err === err) last.text += text;
    else pieces.push({ text, err });
  };
  let out = 0;
  let err = 0;
  for (const [fd, n] of report.order ?? []) {
    if (fd === 2) {
      put(report.stderr.slice(err, err + n), true);
      err += n;
    } else {
      put(report.stdout.slice(out, out + n), false);
      out += n;
    }
  }
  put(report.stdout.slice(out), false);
  put(report.stderr.slice(err), true);
  return pieces;
}

function remembered(): boolean {
  try {
    return localStorage.getItem(FOLDED) === '1';
  } catch {
    return false;
  }
}

function remember(folded: boolean): void {
  try {
    localStorage.setItem(FOLDED, folded ? '1' : '0');
  } catch {
    // storage can be unavailable: it is only a convenience
  }
}

export class TerminalPane {
  readonly element = h('section.terminal');
  // (a log: what each command prints is read out as it comes, not the whole of it again)
  private readonly out = h('pre.term-out', { role: 'log', 'aria-label': 'Terminal output' });
  private readonly examples = h('div.term-examples', { role: 'group', 'aria-label': 'Insert a command' });
  private readonly cwdLabel = h('span.term-cwd', '/');
  private readonly prompt = h('span.term-prompt', { 'aria-hidden': 'true' }, this.cwdLabel, h('span.term-sigil', '$'));
  private readonly input = h('input.term-input', { spellcheck: false, autocomplete: 'off', 'aria-label': 'Terminal command', placeholder: READY }) as HTMLInputElement;
  /** While a command runs: stops it, as Ctrl+C in the input does (shown so the way to stop it is seen). */
  private readonly stopButton = h('button.term-stop', { type: 'button', hidden: true, title: 'Stop the command that is running (Ctrl+C)' }, 'Stop', h('kbd', 'Ctrl+C')) as HTMLButtonElement;
  private readonly clearButton = h('button.term-clear', { type: 'button', title: 'Clear terminal output (Ctrl+L)', 'aria-label': 'Clear terminal output' }, icon('trash')) as HTMLButtonElement;
  private readonly toggle = h('button.term-toggle', { type: 'button' }) as HTMLButtonElement;
  private readonly where = h('span.term-where');
  private cwd = '/';
  private env: Record<string, string> = {};
  private history: string[] = [];
  private cursor = 0;
  private running = false;
  private queue: string[] = [];
  /** Stops the command that is running (Ctrl+C). */
  private stop: AbortController | null = null;
  /** Bumped on `setVfs` so an in-flight command from a previous project never writes into the new one. */
  private generation = 0;

  constructor(private vfs: Vfs, private readonly gate: NetGate) {
    const head = h(
      'div.pane-title.term-head',
      { title: 'An emulated shell on the Zipp VM, confined to the project' },
      h('span.pane-kicker', 'Terminal'),
      h('span.term-about', 'Zipp sandbox'),
      this.where,
      this.clearButton,
      this.toggle,
    );
    // The header folds it too (not its button's own click, which does it already).
    head.addEventListener('click', (e) => {
      if (!(e.target as Element).closest('button') && this.toggle.getClientRects().length) this.toggleFold();
    });
    this.clearButton.addEventListener('click', (e) => {
      e.stopPropagation();
      this.out.textContent = '';
    });
    this.toggle.addEventListener('click', (e) => {
      // Its icon changes as it folds: the header must not take the same click again.
      e.stopPropagation();
      this.fold(!this.element.classList.contains('folded'));
    });
    this.element.append(head, this.out, this.examples, h('div.term-line', this.prompt, this.input, this.stopButton));
    this.stopButton.addEventListener('click', () => {
      this.interrupt();
      this.input.focus();
    });
    this.fold(remembered(), false);
    this.input.addEventListener('keydown', (e) => {
      // Let the input method finish composing, including legacy IME events.
      if (e.isComposing || e.keyCode === 229) return;
      if (e.key === 'Enter') void this.run(this.input.value);
      else if (e.key === 'ArrowUp' && this.history.length) {
        this.cursor = Math.max(0, this.cursor - 1);
        this.input.value = this.history[this.cursor] ?? '';
        e.preventDefault();
      } else if (e.key === 'ArrowDown') {
        this.cursor = Math.min(this.history.length, this.cursor + 1);
        this.input.value = this.history[this.cursor] ?? '';
        e.preventDefault();
      } else if (e.key === 'l' && e.ctrlKey) {
        this.out.textContent = '';
        e.preventDefault();
      } else if (e.key === 'c' && e.ctrlKey && !this.input.value.slice(this.input.selectionStart ?? 0, this.input.selectionEnd ?? 0) && this.running) {
        this.interrupt();
        e.preventDefault();
      }
    });
  }

  /** The first project's examples also work without a model. Only Enter runs a command. */
  refreshExamples(): void {
    const commands = this.vfs.stat('/hello.py')?.type === 'file' && this.vfs.stat('/hello.js')?.type === 'file'
      ? ['python hello.py', 'node hello.js']
      : ['ls', 'pwd', 'help'];
    this.examples.replaceChildren(...commands.map((command) => h('button', {
      type: 'button',
      title: `Insert ${command} · Press Enter to run`,
      onclick: () => {
        if (this.input.value || this.running) return;
        this.input.value = command;
        this.input.focus();
      },
    }, icon('terminal'), command)));
  }

  /** Stop the command that is running, and the ones typed to run after it (Ctrl+C, or the Stop button). */
  private interrupt(): void {
    if (!this.running) return;
    this.queue = [];
    this.stop?.abort();
    this.write('^C\n', 'term-err');
  }

  /** Whether a command runs: the prompt pulses, and the input and the Stop button say how to stop it. */
  private setRunning(running: boolean): void {
    this.running = running;
    this.prompt.classList.toggle('busy', running);
    this.stopButton.hidden = !running;
    this.input.placeholder = running ? BUSY : READY;
  }

  /** Fold the terminal down to its header, or open it (and remember which, for this browser). */
  private fold(folded: boolean, save = true): void {
    this.element.classList.toggle('folded', folded);
    this.toggle.setAttribute('aria-expanded', String(!folded));
    this.toggle.title = folded ? 'Show the terminal' : 'Hide the terminal';
    this.toggle.setAttribute('aria-label', this.toggle.title);
    this.toggle.replaceChildren(icon(folded ? 'chevron-up' : 'chevron-down'));
    if (save) remember(folded);
    if (!folded && save) this.input.focus();
  }

  /** Toggle terminal folded state (used by global shortcut Ctrl+`). */
  toggleFold(): void {
    this.fold(!this.element.classList.contains('folded'));
  }

  setVfs(vfs: Vfs): void {
    this.generation++;
    this.stop?.abort();
    this.stop = null;
    this.queue = [];
    this.setRunning(false);
    // A draft and the Up-arrow history belong to the previous project, possibly an incognito one.
    this.input.value = '';
    this.history = [];
    this.cursor = 0;
    this.vfs = vfs;
    this.cwd = '/';
    this.env = {};
    this.showPrompt();
    this.out.textContent = '';
    this.refreshExamples();
  }

  private showPrompt(): void {
    this.cwdLabel.textContent = this.cwd;
    this.where.textContent = this.cwd === '/' ? '' : this.cwd;
    this.where.title = this.cwd;
  }

  private write(text: string, cls?: string): void {
    const span = h('span', text);
    if (cls) span.className = cls;
    this.out.append(span);
    // Bound DOM scrollback so long-running loops cannot bog down the tab.
    while (this.out.childElementCount > 2_000) this.out.firstElementChild?.remove();
    this.out.scrollTop = this.out.scrollHeight;
  }

  private async run(command: string): Promise<void> {
    // A command entered while another runs goes next, in order.
    if (this.running) {
      if (command.trim()) this.queue.push(command);
      this.input.value = '';
      return;
    }
    this.input.value = '';
    if (!command.trim()) return;
    this.history.push(command);
    this.cursor = this.history.length;
    if (this.out.textContent && !this.out.textContent.endsWith('\n')) this.write('\n');
    this.write(`${this.cwd} $ ${command}\n`, 'term-cmd');
    if (command.trim() === 'clear') {
      this.out.textContent = '';
      return;
    }
    const gen = this.generation;
    const ctrl = new AbortController();
    this.setRunning(true);
    this.stop = ctrl;
    try {
      const host = new SandboxHost(this.vfs, this.gate, 'terminal', 60_000);
      host.signal = ctrl.signal;
      const cwd = this.vfs.stat(this.cwd)?.type === 'dir' ? this.cwd : '/';
      const outcome = await runInSandbox({ lang: 'shell', source: command, cwd, env: this.env, limits: { maxSteps: 2_000_000_000 } }, host, { timeoutMs: 60_000, signal: ctrl.signal });
      if (gen !== this.generation) return;
      const shell = outcome.result?.shell;
      if (shell && !outcome.result?.error) {
        this.cwd = shell.cwd;
        this.env = shell.env;
        for (const piece of inOrder(shell)) this.write(piece.text, piece.err ? 'term-err' : undefined);
      } else {
        const { stdout, stderr } = summarize(outcome);
        if (stdout) this.write(stdout);
        // (stopped with Ctrl+C or Stop: the ^C says so, not "sandbox failed")
        if (!ctrl.signal.aborted) this.write(stderr || 'the command did not finish\n', 'term-err');
      }
    } catch (error) {
      if (gen !== this.generation) return;
      if (!ctrl.signal.aborted) this.write(`${(error as Error).message}\n`, 'term-err');
    } finally {
      if (gen === this.generation) {
        this.setRunning(false);
        this.showPrompt();
        if (this.stop === ctrl) this.stop = null;
        // Back to the prompt only when the person was typing in the terminal, not somewhere else meanwhile.
        if (document.activeElement === document.body || this.element.contains(document.activeElement)) this.input.focus();
      }
    }
    if (gen !== this.generation) return;
    const next = this.queue.shift();
    if (next !== undefined) await this.run(next);
  }
}
