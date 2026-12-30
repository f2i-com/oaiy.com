import { ListOrdered } from 'lucide-react';
import { orchestration, type OrchestrationJob } from './api';
import type { Orchestrating } from './OrchestrationPanel';
import { WORK, dollars, isPictures, quoted } from './orchestrationWords';
import { shownName } from './pairingWords';

/** What the apps have asked for: the jobs under way and the ones that wait their turn, and what became of the last few. */

const whose = (job: OrchestrationJob) => (job.app.from?.kind === 'own' ? 'Your try' : `“${quoted(job.app.name) || 'an app'}”, ${shownName(job.agent) || 'an agent'}`);
const kind = (job: OrchestrationJob) => WORK.find((w) => w.id === job.work)?.name.toLowerCase() ?? 'work';
const by = (job: OrchestrationJob) => (job.model ? `${job.model}${job.provider ? ` · ${job.provider}` : ''}` : '');
const jobKey = (job: OrchestrationJob) => `${job.runId} ${job.requestId}`;

/** A length of time, in the unit a person would say it in. */
export function lasted(ms: number): string {
  if (ms < 10_000) return `${(Math.max(0, ms) / 1000).toFixed(1)} s`;
  const seconds = Math.round(ms / 1000);
  return seconds < 60 ? `${seconds} s` : `${Math.floor(seconds / 60)} min ${seconds % 60} s`;
}

/** Where a job that waits stands. */
export function placeInQueue(queue: { ahead: number; paused: boolean } | undefined): string {
  if (queue?.paused) return 'waits for the model, which is busy with something else';
  return queue?.ahead ? `waits, ${queue.ahead} before it` : 'is next';
}

export default function OrchestrationQueue({ all, busy, act }: Orchestrating) {
  const jobs = all.queue ?? [];
  const recent = all.recent ?? [];
  const waiting = jobs.filter((j) => j.status === 'queued').length;
  const working = jobs.length - waiting;
  return (
    <section className="service-section orchestration-queue">
      <div className="section-title-row">
        <h3 className="section-title">
          <ListOrdered size={17} aria-hidden />
          Jobs
        </h3>
        {jobs.length > 0 && (
          <span className="section-count">
            {working} under way, {waiting} waiting
          </span>
        )}
      </div>
      {jobs.length === 0 ? (
        <p className="form-hint">Nothing is under way. When several jobs come for one model, they wait here and are done one after another.</p>
      ) : (
        <ol className="job-list" aria-label="Jobs under way and waiting">
          {jobs.map((job) => (
            <li key={jobKey(job)} className={job.status === 'queued' ? 'is-waiting' : 'is-working'}>
              <span className="job-dot" aria-hidden />
              <span className="job-what">
                <strong>{whose(job)}</strong> {kind(job)}
                <small className="link-line">
                  {job.status === 'queued' ? sentence(placeInQueue(job.queue)) : `${by(job) || 'A model'} has it${job.sentAtMs ? `, for ${lasted(Date.now() - job.sentAtMs)}` : ''}.`}
                </small>
              </span>
              <button className="btn-tiny" disabled={busy} aria-label={`Stop ${kind(job)} for ${whose(job)}`} onClick={() => void act(() => orchestration.withdraw(job.runId, job.requestId), 'The job was stopped')}>
                Stop
              </button>
            </li>
          ))}
        </ol>
      )}
      {recent.length > 0 && (
        <details className="setup-more">
          <summary>Done lately</summary>
          <ul className="asked-list" aria-label="Jobs done lately">
            {recent.map((job) => (
              <li key={jobKey(job)}>
                <strong>{whose(job)}</strong> {became(job)}
              </li>
            ))}
          </ul>
        </details>
      )}
    </section>
  );
}

const sentence = (words: string) => `${words[0].toUpperCase()}${words.slice(1)}.`;

function became(job: OrchestrationJob): string {
  const cost = job.settlement === 'uncertain' ? ', cost not known' : job.costUsd > 0 ? `, ${dollars(job.costUsd)}` : '';
  if (job.status === 'cancelled') return `${kind(job)}: stopped${cost}`;
  if (job.status === 'failed') return `${kind(job)}: ${job.error ?? 'it failed'}${cost}`;
  const did = job.work === 'edit' ? 'changed a picture' : isPictures(job.work) ? 'made a picture' : 'answered';
  return `${by(job) || 'a model'} ${did} in ${lasted(job.latencyMs)}${cost}`;
}
