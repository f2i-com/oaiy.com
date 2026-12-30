import { useCallback, useState } from 'react';
import { orchestration, type OrchestrationOverview } from './api';
import LoadError from './LoadError';
import OrchestrationApps from './OrchestrationApps';
import OrchestrationConnect from './OrchestrationConnect';
import OrchestrationRoutes from './OrchestrationRoutes';
import OrchestrationTry from './OrchestrationTry';
import { useToast } from './Toasts';
import { useVisiblePoll } from './useVisiblePoll';

/**
 * Connections → Orchestration: which model does which work, for every app that puts questions to AI models through OAIY.
 * The apps say what the work is; the order here says who does it. Under it: the apps that are let in and what each asked,
 * one question tried on a few models, and how to connect an app.
 */

const POLL_MS = 3000;

/** What the parts of the page share: what the desktop says, and how to change something of it. */
export interface Orchestrating {
  all: OrchestrationOverview;
  busy: boolean;
  /** Do `what`, say `done` or why not, and read everything again. Whether it was done. */
  act: (what: () => Promise<unknown>, done: string) => Promise<boolean>;
}

export default function OrchestrationPanel({ onOpenNetwork }: { onOpenNetwork: () => void }) {
  const toast = useToast();
  const [all, setAll] = useState<OrchestrationOverview | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const refresh = useCallback(async () => {
    try {
      setAll(await orchestration.overview(true));
      setError(null);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  }, []);
  useVisiblePoll(() => void refresh(), POLL_MS);

  const act: Orchestrating['act'] = async (what, done) => {
    setBusy(true);
    let did = true;
    try {
      await what();
      toast.push({ kind: 'success', title: done });
    } catch (e) {
      did = false;
      toast.push({ kind: 'error', title: 'That did not work', body: e instanceof Error ? e.message : String(e) });
    }
    await refresh();
    setBusy(false);
    return did;
  };

  if (!all) return <div className="panel">{error ? <LoadError error={error} onRetry={refresh} /> : <p className="form-hint">Reading your models…</p>}</div>;
  const shared = { all, busy, act };
  return (
    <div className="panel">
      <OrchestrationRoutes {...shared} refresh={refresh} onOpenNetwork={onOpenNetwork} />
      <OrchestrationApps {...shared} />
      <OrchestrationTry {...shared} />
      <OrchestrationConnect />
    </div>
  );
}
