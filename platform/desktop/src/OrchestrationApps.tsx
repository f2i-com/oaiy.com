import { useEffect, useState } from 'react';
import { Bot } from 'lucide-react';
import { orchestration, type AgentRouting, type OrchestrationDecision, type OrchestrationRun, type OrchestrationSession } from './api';
import { ask } from './ask';
import type { Orchestrating } from './OrchestrationPanel';
import { askingWho, dollars, isHere, isOaiy, keyOf, optionsFor, placeWords, priceOf, quoted, routeOf, wayName, forWork, workName, type ModelOption } from './orchestrationWords';
import { lasted, placeInQueue } from './OrchestrationQueue';
import { shownName } from './pairingWords';

/**
 * The apps that may ask the AI models now: who answers each agent, what each has spent of its limit and asked, and the
 * calls whose charge nobody could confirm. Letting one in is `OrchestrationPrompt`'s.
 */

/** How many of the sessions that are over are shown, the newest first; and of a run's questions. */
const ENDED_SHOWN = 5;
const ASKED_SHOWN = 30;

const nameOf = (s: OrchestrationSession) => quoted(s.app.name) || s.app.id;
const day = (ms: number) => new Date(ms).toLocaleString(undefined, { dateStyle: 'medium', timeStyle: 'short' });
const spentOf = (s: OrchestrationSession) =>
  s.ceilingUsd > 0 ? `${dollars(s.spentUsd)} of ${dollars(s.ceilingUsd)} spent${s.heldUsd > 0 ? `, ${dollars(s.heldUsd)} held for calls not settled yet` : ''}. ` : '';

export default function OrchestrationApps({ all, busy, act }: Orchestrating) {
  const end = async (s: OrchestrationSession) => {
    if (await ask(`Stop “${nameOf(s)}” from using your AI models? What it is asking now is stopped, and it will have to ask you again.`)) {
      await act(() => orchestration.end(s.id), `“${nameOf(s)}” was stopped`);
    }
  };

  // (the person's own questions, asked further down the page, are no app's; what one of them may have cost still counts)
  const apps = all.sessions.filter((s) => s.from.kind !== 'own');
  const live = apps.filter((s) => s.live);
  const ended = apps.filter((s) => !s.live);
  const uncertain = all.sessions.flatMap((s) => s.uncertain.map((u) => ({ ...u, app: nameOf(s) })));
  return (
    <section className="service-section orchestration-apps">
      <div className="section-title-row">
        <h3 className="section-title"><Bot size={17} aria-hidden />Apps using your AI models</h3>
        {live.length > 0 && <span className="section-count">{live.length} now</span>}
      </div>
      {live.length === 0 ? (
        <p className="form-hint">None now. An app that wants to use your models has to ask you first, in this window, and you say the most it may spend.</p>
      ) : (
        <ul className="pairing-list">
          {live.map((s) => (
            <li key={s.id} className="routed-app">
              <div className="routed-app-head">
                <span>
                  <strong className="pairing-from">{askingWho(s.from)}</strong> <span className="pairing-product">calls itself “{nameOf(s)}”</span>
                  <small className="link-line">
                    {spentOf(s)}Until {day(s.expiresAtMs)}.
                  </small>
                </span>
                <button className="btn-tiny btn-danger" disabled={busy} aria-label={`Stop “${nameOf(s)}” from using your AI models`} onClick={() => void end(s)}>
                  Stop
                </button>
              </div>
              <Agents session={s} all={all} busy={busy} act={act} />
              <Asked session={s} />
            </li>
          ))}
        </ul>
      )}

      {uncertain.length > 0 && (
        <>
          <p className="form-hint">
            These calls were sent and OAIY never learned what they cost: the answer was lost, came too late, or did not say. The most each can have cost
            stays counted against the app’s limit until you have looked at the provider’s own usage page.
          </p>
          <ul className="pairing-list" aria-label="Calls with an unconfirmed charge">
            {uncertain.map((u) => (
              <li key={`${u.runId} ${u.requestId}`}>
                <span>
                  “{u.app}”, {u.requestId}: up to {dollars(u.heldUsd)}
                </span>
                <span className="banner-actions">
                  <button className="btn-tiny" disabled={busy} onClick={() => void act(() => orchestration.settle(u.runId, u.requestId, true), 'Counted as charged')}>
                    It was charged
                  </button>
                  <button className="btn-tiny" disabled={busy} onClick={() => void act(() => orchestration.settle(u.runId, u.requestId, false), 'Counted as not charged')}>
                    It was not
                  </button>
                </span>
              </li>
            ))}
          </ul>
        </>
      )}

      {ended.length > 0 && (
        <details className="setup-more">
          <summary>Earlier</summary>
          <ul className="pairing-list">
            {ended.slice(0, ENDED_SHOWN).map((s) => (
              <li key={s.id} className="routed-app">
                <span>
                  “{nameOf(s)}”, from {askingWho(s.from)}
                  <small className="link-line">
                    {day(s.createdAtMs)}. Spent {dollars(s.spentUsd)}.
                  </small>
                </span>
                <Asked session={s} />
              </li>
            ))}
          </ul>
        </details>
      )}
    </section>
  );
}

/** Who answers each agent: OAIY's order, unless the person fixes one to a model. */
function Agents({ session, all, busy, act }: Orchestrating & { session: OrchestrationSession }) {
  const choices = all.choices ?? [];
  const route = (change: Partial<AgentRouting>, done: string) => {
    const agents = Object.fromEntries(session.agents.flatMap((a) => (a.pinned ? [[a.id, { provider: a.pinned.provider, model: a.pinned.model }]] : [])));
    return act(() => orchestration.reroute(session.id, { agents, cloud: session.cloud, ...change }), done);
  };
  const fix = (id: string, option: ModelOption | undefined) => {
    const agents = Object.fromEntries(session.agents.flatMap((a) => (a.id !== id && a.pinned ? [[a.id, { provider: a.pinned.provider, model: a.pinned.model }]] : [])));
    if (option) agents[id] = { provider: option.provider, model: option.model };
    return route({ agents }, option ? `${option.model} answers it from now on` : 'OAIY chooses for it from now on');
  };
  const companies = session.agents.some((a) => !a.pinned && !a.local && routeOf(all.routes, a.work).some((w) => w.destination.kind === 'cloud'));
  const stillOut = session.agents.some((a) => a.pinned?.destination.kind === 'cloud');
  const kept = stillOut ? 'Only the agents you fixed to a company’s model still ask one' : 'None of its questions go to a company from now on';
  return (
    <>
      <ul className="ask-agents">
        {session.agents.map((a) => {
          const pinned = a.pinned && keyOf(a.pinned);
          // (a model with no price is asked nothing: it is given one under "Which model does what", or on the approval)
          const fits = optionsFor(choices, all.routes, a.work).filter((o) => (!a.local || isHere(o.destination)) && (isOaiy(o.provider) || priceOf(all.prices, o.provider, o.model, a.work)) && o.key !== pinned);
          return (
            <li key={a.id}>
              <label className="form-row">
                <span>{shownName(a.label) || a.id}</span>
                <select value={pinned ?? ''} disabled={busy} onChange={(e) => void fix(a.id, fits.find((o) => o.key === e.target.value))}>
                  <option value="">OAIY chooses ({workName(a.work).toLowerCase()})</option>
                  {a.pinned && <option value={pinned!}>Always {wayName(a.pinned, forWork(choices, a.work))}</option>}
                  {fits.map((o) => (
                    <option key={o.key} value={o.key}>
                      Always {o.model} · {o.name}
                    </option>
                  ))}
                </select>
              </label>
              <p className="form-hint">
                {a.last ? `Last answered by ${a.last.model}. ${placeWords(a.last.destination)}` : 'Has asked nothing yet.'}
                {a.local && ' It asked to stay on this computer.'}
              </p>
            </li>
          );
        })}
      </ul>
      {(companies || session.cloud) && (
        <label className="form-row form-row-inline ask-cloud">
          <input type="checkbox" checked={session.cloud} disabled={busy} onChange={(e) => void route({ cloud: e.target.checked }, e.target.checked ? 'It may be sent to a company from now on' : kept)} />
          <span>OAIY may send its questions to a company</span>
        </label>
      )}
      {session.ceilingUsd === 0 && (session.cloud || session.agents.some((a) => a.pinned && !isOaiy(a.pinned.provider))) && (
        <p className="form-hint">It was let in to spend nothing, so a model that costs something is not asked for it. Stop it and let it ask again to give it a limit.</p>
      )}
    </>
  );
}

/** What became of the questions of a session's runs, read when it is opened and as more are asked. */
function Asked({ session }: { session: OrchestrationSession }) {
  const [open, setOpen] = useState(false);
  const [runs, setRuns] = useState<OrchestrationRun[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const count = session.runs.reduce((sum, r) => sum + r.decisions, 0);
  const shown = session.runs.filter((r) => r.decisions > 0).slice(0, 3).map((r) => `${r.id} ${r.decisions}`).join('\n');
  const spent = `${session.spentUsd} ${session.heldUsd}`;
  useEffect(() => {
    if (!open || !shown) return;
    let gone = false;
    Promise.all(shown.split('\n').map((line) => orchestration.run(line.split(' ')[0]))).then(
      (read) => { if (!gone) { setRuns(read); setError(null); } },
      (e: unknown) => { if (!gone) setError(e instanceof Error ? e.message : String(e)); },
    );
    return () => { gone = true; };
  }, [open, shown, spent, session.agents]);
  if (count === 0) return null;
  const label = (run: OrchestrationRun, id: string) => shownName(run.agents.find((a) => a.id === id)?.label) || id;
  const asked = (runs ?? []).flatMap((run) => run.decisions.map((d) => ({ ...d, who: label(run, d.agentId), key: `${run.runId} ${d.requestId}` })));
  return (
    <details className="setup-more" open={open} onToggle={(e) => setOpen(e.currentTarget.open)}>
      <summary>
        {count === 1 ? '1 job' : `${count} jobs`}: who did what
      </summary>
      {error && <p className="form-hint">{error}</p>}
      <ul className="asked-list">
        {asked.reverse().slice(0, ASKED_SHOWN).map((d) => (
          <li key={d.key}>
            <strong>{d.who}</strong> {becameOf(d)}
            {d.passed.map((p, i) => (
              <small key={i} className="link-line">
                Not {p.model}: {p.why}.
              </small>
            ))}
          </li>
        ))}
      </ul>
      {asked.length > ASKED_SHOWN && <p className="form-hint">The newest {ASKED_SHOWN} are shown.</p>}
      <p className="form-hint">What was said stays between the app and its agents (it may be a game of yours).</p>
    </details>
  );
}

function becameOf(d: OrchestrationDecision): string {
  const model = d.model.answered ?? d.model.asked;
  const cost = d.settlement === 'uncertain' ? ', cost not known' : d.costUsd > 0 ? `, ${dollars(d.costUsd)}` : '';
  switch (d.status) {
    case 'decided':
      if (d.pictures) return `${model} made ${d.pictures.length === 1 ? 'a picture' : `${d.pictures.length} pictures`} in ${lasted(d.latencyMs)}${cost}`;
      return `${model} chose “${quoted(d.action)}” in ${(d.latencyMs / 1000).toFixed(1)} s${cost}`;
    case 'failed':
      return `no answer${model ? ` from ${model}` : ''}: ${d.error?.message ?? 'it failed'}${cost}`;
    case 'cancelled':
      return `was stopped${cost}`;
    default:
      return d.status === 'running' && model ? `${model} has it…` : placeInQueue(d.queue);
  }
}
