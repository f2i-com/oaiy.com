import { useEffect, useMemo, useRef, useState } from 'react';
import { Clock } from 'lucide-react';
import type { Flow } from 'oaiy-core';
import { computerZone, knownZone, ownZone } from 'oaiy-core/src/flow-clock';
import Dialog from '../ui/Dialog';

/** The zones the browser knows, by name. UTC has its own line in the list. */
function zoneNames(): string[] {
  try {
    return (Intl as { supportedValuesOf?: (key: string) => string[] }).supportedValuesOf?.('timeZone').filter((z) => z !== 'UTC') ?? [];
  } catch {
    return [];
  }
}

/** The day and time it is in a zone, as the person's own computer writes them. */
function nowIn(timeZone: string | undefined): string {
  return new Date().toLocaleString(undefined, { timeZone, weekday: 'long', hour: 'numeric', minute: '2-digit' });
}

/**
 * The time a flow's code goes by: this computer's, unless it is set to a zone
 * of its own (a shop's in another country, UTC for a server's records).
 */
export default function FlowTimeZoneDialog({ flow, onClose, onSet }: { flow: Flow; onClose: () => void; onSet: (timeZone: string | undefined) => void }) {
  const [zone, setZone] = useState(ownZone(flow.timeZone) ?? '');
  const selectRef = useRef<HTMLSelectElement>(null);
  const names = useMemo(() => {
    const all = zoneNames();
    // (one saved elsewhere under a name this browser does not list is still what the flow has)
    const saved = ownZone(flow.timeZone);
    return saved && saved !== 'UTC' && !all.includes(saved) ? [saved, ...all] : all;
  }, [flow.timeZone]);
  const here = computerZone();
  const known = !zone || knownZone(zone);

  // The time shown keeps up while the dialog is open.
  const [, tick] = useState(0);
  useEffect(() => {
    const timer = window.setInterval(() => tick((n) => n + 1), 10_000);
    return () => window.clearInterval(timer);
  }, []);

  return (
    <Dialog
      open
      onClose={onClose}
      title="Time zone"
      description={`The time “${flow.name}” goes by when its code asks for the date or the hour.`}
      icon={<Clock size={16} />}
      tone="accent"
      size="sm"
      initialFocusRef={selectRef}
      testId="flow-time-zone-dialog"
      footer={
        <>
          <button type="button" className="btn btn-secondary" onClick={onClose}>
            Cancel
          </button>
          <button type="submit" form="oaiy-flow-time-zone" className="btn btn-primary" disabled={!known}>
            Save
          </button>
        </>
      }
    >
      <form
        id="oaiy-flow-time-zone"
        onSubmit={(e) => {
          e.preventDefault();
          if (known) onSet(zone || undefined);
        }}
      >
        <label className="oaiy-field" htmlFor="flow-time-zone">
          <span>Runs on</span>
          <select ref={selectRef} id="flow-time-zone" className="oaiy-select" value={zone} onChange={(e) => setZone(e.target.value)}>
            <option value="">This computer’s time{here ? ` (${here})` : ''}</option>
            <option value="UTC">UTC</option>
            {names.map((name) => (
              <option key={name} value={name}>
                {name.replaceAll('_', ' ')}
              </option>
            ))}
          </select>
        </label>
        <p className="oaiy-help mt-2" role="status">
          {known ? `${zone ? 'There it is' : 'It is'} ${nowIn(zone || undefined)} now.` : 'This computer does not know that time zone: choose another.'}
        </p>
      </form>
    </Dialog>
  );
}
