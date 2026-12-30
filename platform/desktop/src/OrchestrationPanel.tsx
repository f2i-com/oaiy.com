import { useCallback, useRef, useState } from 'react';
import { orchestration, type AgentWork, type OrchestrationOverview } from './api';
import LoadError from './LoadError';
import OrchestrationApps from './OrchestrationApps';
import OrchestrationConnect from './OrchestrationConnect';
import OrchestrationQueue from './OrchestrationQueue';
import OrchestrationRoutes from './OrchestrationRoutes';
import OrchestrationTry from './OrchestrationTry';
import { useToast } from './Toasts';
import { useVisiblePoll } from './useVisiblePoll';

/**
 * Connections → Orchestration: which model does which work, for every app that puts questions to AI models through OAIY or
 * has them make pictures. The apps say what the work is; the order here says who does it. With it: the jobs that wait and
 * are under way, any kind of work tried on a few models, the apps that are let in, and how to connect one.
 */

const POLL_MS = 3000;
/** The same while a job waits or is under way. */
const POLL_WORKING_MS = 1000;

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
  const [trying, setTrying] = useState<AgentWork>('everyday');
  const tryIt = useRef<HTMLDivElement>(null);

  const refresh = useCallback(async () => {
    try {
      setAll(await orchestration.overview(true));
      setError(null);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  }, []);
  useVisiblePoll(() => void refresh(), POLL_MS);
  // (the jobs alone, between two looks at everything: whether each model can be asked is not looked up every second)
  const lookAtJobs = useCallback(async () => {
    const now = await orchestration.overview().catch(() => null);
    if (now) setAll((was) => ({ ...now, choices: now.choices ?? was?.choices }));
  }, []);
  useVisiblePoll(() => void lookAtJobs(), POLL_WORKING_MS, Boolean(all?.queue?.length));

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
  const test = (work: AgentWork) => {
    setTrying(work);
    tryIt.current?.scrollIntoView?.({ behavior: 'smooth', block: 'start' });
  };

  if (!all) return <div className="panel">{error ? <LoadError error={error} onRetry={refresh} /> : <p className="form-hint">Reading your models…</p>}</div>;
  const shared = { all, busy, act };
  return (
    <div className="panel">
      <OrchestrationQueue {...shared} />
      <OrchestrationRoutes {...shared} refresh={refresh} onOpenNetwork={onOpenNetwork} onTest={test} />
      <div ref={tryIt}>
        <OrchestrationTry {...shared} work={trying} onWork={setTrying} onAsked={lookAtJobs} />
      </div>
      <OrchestrationApps {...shared} />
      <OrchestrationConnect />
    </div>
  );
}
