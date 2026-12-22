import { memo, useEffect, useRef, useCallback, useMemo, useState } from 'react';
import { ArrowDown, ScrollText, Search, X } from 'lucide-react';
import type { LogEntry } from 'oaiy-core';
import { CopyButton } from '../ui/CopyButton';

/**
 * The execution log: what the flow's run said, line by line. It sits in the
 * inspector under the node's properties (or alone there), with the same head
 * as every side panel: its name and count, then Copy, Clear and hide.
 */
interface LogConsoleProps {
  logs: LogEntry[];
  onClear?: () => void;
  onClose: () => void;
  /** Goes to the step the run failed at, where it is on the canvas: offered on the run's last error line. */
  onShowFailedStep?: () => void;
}

type LogFilter = 'all' | 'errors' | 'output';

interface LogEntryRowProps {
  log: LogEntry;
  formatTime: (timestamp: number) => string;
  onShowStep?: () => void;
}

// Memoized log entry component for better performance with large log lists
const LogEntryRow = memo(function LogEntryRow({ log, formatTime, onShowStep }: LogEntryRowProps) {
  const isOutput = log.source === 'Output';
  const isNode = log.source !== 'System' && !isOutput;
  // Where the line came from, as a pill: the run's output, a node, or the system.
  const pill = isOutput ? 'oaiy-pill ok' : log.type === 'error' ? 'oaiy-pill err' : isNode ? 'oaiy-pill accent' : 'oaiy-pill info';
  const kind = isOutput ? 'output' : log.type || 'info';

  return (
    <div className={`oaiy-log-line ${kind}`}>
      <time>{formatTime(log.timestamp)}</time>
      <span className={pill}>{isOutput ? 'OUT' : log.type === 'error' ? 'ERR' : isNode ? 'NODE' : 'SYS'}</span>
      <span className="oaiy-log-msg">
        {isNode && log.source && (
          <span className="oaiy-log-source" title={log.source}>{log.source}</span>
        )}
        {log.message}
        {/* Blinking cursor for streaming */}
        {log.isStreaming && <span className="oaiy-log-cursor" />}
        {onShowStep && (
          <button type="button" className="oaiy-log-step" onClick={onShowStep}>
            Show step
          </button>
        )}
      </span>
    </div>
  );
});

function LogConsole({ logs, onClear, onClose, onShowFailedStep }: LogConsoleProps) {
  const scrollRef = useRef<HTMLDivElement>(null);
  const searchRef = useRef<HTMLInputElement>(null);
  const [filter, setFilter] = useState<LogFilter>('all');
  const [query, setQuery] = useState('');
  const [isScrolledUp, setIsScrolledUp] = useState(false);

  // Whether the user is pinned to the bottom — tracked from the scroll event (not
  // measured post-render) so stick-to-bottom only resumes when they're near the
  // bottom; otherwise scrolling up to read history gets yanked back down mid-run.
  const isPinnedRef = useRef(true);
  const handleScroll = useCallback(() => {
    const el = scrollRef.current;
    if (!el) return;
    const pinned = el.scrollHeight - el.scrollTop - el.clientHeight < 48;
    isPinnedRef.current = pinned;
    setIsScrolledUp(!pinned && el.scrollHeight > el.clientHeight + 24);
  }, []);

  const errorCount = useMemo(() => logs.filter((l) => l.type === 'error').length, [logs]);
  const lastErrorId = useMemo(() => logs.filter((l) => l.type === 'error').at(-1)?.id, [logs]);
  const outputCount = useMemo(() => logs.filter((l) => l.source === 'Output').length, [logs]);

  const filteredLogs = useMemo(() => {
    const q = query.trim().toLowerCase();
    return logs.filter((log) => {
      if (filter === 'errors' && log.type !== 'error') return false;
      if (filter === 'output' && log.source !== 'Output') return false;
      if (q) {
        const msg = (log.message || '').toLowerCase();
        const src = (log.source || '').toLowerCase();
        if (!msg.includes(q) && !src.includes(q)) return false;
      }
      return true;
    });
  }, [logs, filter, query]);

  // Auto-scroll to bottom when new logs arrive — only if already pinned there.
  useEffect(() => {
    const el = scrollRef.current;
    if (el && isPinnedRef.current) {
      el.scrollTop = el.scrollHeight;
      setIsScrolledUp(false);
    }
  }, [filteredLogs]);

  const jumpToLatest = useCallback(() => {
    const el = scrollRef.current;
    if (!el) return;
    isPinnedRef.current = true;
    el.scrollTo({ top: el.scrollHeight, behavior: 'smooth' });
    setIsScrolledUp(false);
  }, []);

  const formatTime = useCallback((timestamp: number) => {
    const date = new Date(timestamp);
    return date.toLocaleTimeString('en-US', {
      hour12: false,
      hour: '2-digit',
      minute: '2-digit',
      second: '2-digit',
    });
  }, []);

  // Format all visible logs as text for copying
  const logsAsText = useMemo(() => {
    return filteredLogs.map(log => {
      const time = formatTime(log.timestamp);
      const source = log.source === 'Output' ? 'OUT' : log.source === 'System' ? 'SYS' : `NODE:${log.source}`;
      return `[${time}] [${source}] ${log.message}`;
    }).join('\n');
  }, [filteredLogs, formatTime]);

  return (
    <>
      <div className="oaiy-side-head">
        <h2>
          Log <small>{filteredLogs.length !== logs.length ? `${filteredLogs.length}/${logs.length}` : logs.length}</small>
        </h2>
        <div className="oaiy-side-tools">
          {filteredLogs.length > 0 && <CopyButton text={logsAsText} label="Copy" size="sm" />}
          {onClear && logs.length > 0 && (
            <button type="button" onClick={onClear} className="btn btn-ghost btn-sm">
              Clear
            </button>
          )}
          <button type="button" onClick={onClose} className="oaiy-icon-btn" title="Hide the log" aria-label="Hide execution log">
            <X size={15} />
          </button>
        </div>
      </div>

      {logs.length > 0 && (
        <div className="oaiy-log-bar">
          <div className="oaiy-log-filters" role="group" aria-label="Filter log lines">
            <button
              type="button"
              className={`oaiy-chip${filter === 'all' ? ' accent' : ''}`}
              aria-pressed={filter === 'all'}
              onClick={() => setFilter('all')}
            >
              All
            </button>
            <button
              type="button"
              className={`oaiy-chip${filter === 'errors' ? ' accent' : ''}`}
              aria-pressed={filter === 'errors'}
              onClick={() => setFilter('errors')}
            >
              Errors{errorCount > 0 ? ` (${errorCount})` : ''}
            </button>
            <button
              type="button"
              className={`oaiy-chip${filter === 'output' ? ' accent' : ''}`}
              aria-pressed={filter === 'output'}
              onClick={() => setFilter('output')}
            >
              Output{outputCount > 0 ? ` (${outputCount})` : ''}
            </button>
          </div>
          <div className="oaiy-search oaiy-log-search">
            <Search size={12} />
            <input
              ref={searchRef}
              type="search"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              onKeyDown={(e) => { if (e.key === 'Escape' && query) { e.stopPropagation(); setQuery(''); } }}
              placeholder="Filter logs…"
              aria-label="Filter logs"
              className="oaiy-input oaiy-input-sm"
            />
            {query && (
              <button
                type="button"
                onClick={() => { setQuery(''); searchRef.current?.focus(); }}
                aria-label="Clear log filter"
              >
                <X size={12} />
              </button>
            )}
          </div>
        </div>
      )}

      <div className="relative flex min-h-0 flex-1 flex-col">
        <div
          ref={scrollRef}
          onScroll={handleScroll}
          role="log"
          aria-live="polite"
          aria-relevant="additions"
          aria-label="Execution log"
          className="oaiy-log"
        >
          {logs.length === 0 ? (
            <div className="oaiy-empty bare">
              <ScrollText size={20} />
              <p className="oaiy-empty-title">Nothing yet</p>
              <p className="oaiy-empty-text">Run the flow, and what it says shows here.</p>
            </div>
          ) : filteredLogs.length === 0 ? (
            <div className="oaiy-empty bare">
              <Search size={18} />
              <p className="oaiy-empty-title">No matching log lines</p>
              <p className="oaiy-empty-text">Try another filter or clear the search.</p>
            </div>
          ) : (
            filteredLogs.map((log) => (
              <LogEntryRow key={log.id} log={log} formatTime={formatTime} onShowStep={log.id === lastErrorId ? onShowFailedStep : undefined} />
            ))
          )}
        </div>
        {isScrolledUp && filteredLogs.length > 0 && (
          <button
            type="button"
            onClick={jumpToLatest}
            className="oaiy-log-jump"
            aria-label="Jump to latest log entry"
          >
            <ArrowDown size={12} aria-hidden="true" />
            Jump to latest
          </button>
        )}
      </div>
    </>
  );
}

export default memo(LogConsole);
