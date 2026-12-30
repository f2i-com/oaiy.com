import { useEffect, useState } from 'react';
import { FlaskConical } from 'lucide-react';
import { orchestration, type OrchestrationDecision, type OrchestrationRun } from './api';
import type { Orchestrating } from './OrchestrationPanel';
import { dollars, isOaiy, modelOptions, priceOf, routeOf, typedAmount, waysFor } from './orchestrationWords';

/** One question, put to two models at once, the way an app's are: to see OAIY route, and to compare. */

const LOOK_MS = 700;
const ENDED = ['decided', 'failed', 'cancelled'];

export default function OrchestrationTry({ all }: Orchestrating) {
  const choices = all.choices ?? [];
  const options = modelOptions(choices.filter((c) => c.available), all.routes).filter((o) => isOaiy(o.provider) || priceOf(all.prices, o.provider, o.model));
  const [question, setQuestion] = useState('A customer writes: “My heating stopped and I have a newborn at home.” Is this urgent?');
  const [answers, setAnswers] = useState('urgent, can wait');
  const [picked, setPicked] = useState<[string, string]>(['', '']);
  const [limit, setLimit] = useState('0.05');
  const [run, setRun] = useState<{ id: string; seen: OrchestrationRun | null } | null>(null);
  const [error, setError] = useState<string | null>(null);

  // (the second is only asked where it is another than the first)
  const second = picked[1] !== picked[0];
  const chosen = picked.filter((_, i) => i === 0 || second).map((key) => options.find((o) => o.key === key) ?? null);
  const paid = chosen.some((o) => (o ? [o] : waysFor(routeOf(all.routes, 'everyday'), false, true)).some((w) => {
    const price = priceOf(all.prices, w.provider, w.model);
    return price !== undefined && (price.inputUsd > 0 || price.outputUsd > 0);
  }));
  const most = typedAmount(limit);
  const decisions = run?.seen?.decisions ?? [];
  const going = run !== null && !(run.seen && decisions.every((d) => ENDED.includes(d.status)));

  useEffect(() => {
    if (!run || !going) return;
    const timer = window.setTimeout(() => {
      orchestration.run(run.id).then(
        (seen) => setRun((now) => (now?.id === run.id ? { id: run.id, seen } : now)),
        (e: unknown) => { setError(e instanceof Error ? e.message : String(e)); setRun(null); },
      );
    }, LOOK_MS);
    return () => window.clearTimeout(timer);
  }, [run, going]);

  const askThem = async () => {
    setError(null);
    try {
      const { runId } = await orchestration.trial({
        question,
        answers: answers.split(',').map((a) => a.trim()).filter(Boolean),
        models: chosen.map((o) => o && { provider: o.provider, model: o.model }),
        ceilingUsd: paid ? (most ?? 0) : 0,
      });
      setRun({ id: runId, seen: null });
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  };

  return (
    <section className="service-section">
      <h3 className="section-title">
        <FlaskConical size={17} aria-hidden />
        Try it
      </h3>
      <p className="form-hint">Put one question to two models at once, the way an app does.</p>
      <label className="form-row">
        <span>Question</span>
        <textarea rows={2} value={question} onChange={(e) => setQuestion(e.target.value)} />
      </label>
      <label className="form-row">
        <span>Answers to choose from, with commas between (or none)</span>
        <input value={answers} onChange={(e) => setAnswers(e.target.value)} />
      </label>
      <div className="form-row-pair">
        {(['Ask', 'And at the same time'] as const).map((label, i) => (
          <label key={label} className="form-row">
            <span>{label}</span>
            <select value={picked[i]} onChange={(e) => setPicked((p) => (i === 0 ? [e.target.value, p[1]] : [p[0], e.target.value]))}>
              <option value="">{i === 1 && !second ? 'Nobody else' : 'OAIY chooses (everyday work)'}</option>
              {options.map((o) => (
                <option key={o.key} value={o.key}>
                  {o.model} · {o.name}
                </option>
              ))}
            </select>
          </label>
        ))}
      </div>
      <div className="card-actions">
        <button className="btn btn-primary" disabled={going || !question.trim() || (paid && !most)} onClick={() => void askThem()}>
          {going ? 'Asking…' : 'Ask'}
        </button>
        {paid && (
          <label className="form-row form-row-inline ask-limit">
            <span>Spend at most $</span>
            <input inputMode="decimal" size={7} value={limit} onChange={(e) => setLimit(e.target.value)} />
          </label>
        )}
      </div>
      {error && (
        <p className="card-reason" role="alert">
          {error}
        </p>
      )}
      {run && (
        <ul className="try-answers" aria-live="polite">
          {decisions.map((d) => (
            <li key={d.requestId}>
              <Answer d={d} />
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}

function Answer({ d }: { d: OrchestrationDecision }) {
  const said = d.arguments ?? {};
  const reason = typeof said.reason === 'string' ? said.reason : '';
  return (
    <>
      <small className="link-line">
        {d.model.answered ?? d.model.asked ?? 'Waiting for its turn'}
        {d.provider && ` · ${d.provider}`}
      </small>
      {d.status === 'decided' ? (
        <>
          <strong>{String(said.choice ?? said.text ?? d.action)}</strong>
          {reason && <span>{reason}</span>}
          <small className="link-line">
            {(d.latencyMs / 1000).toFixed(1)} s, {d.costUsd > 0 ? dollars(d.costUsd) : d.settlement === 'uncertain' ? 'cost not known' : 'cost nothing'}
          </small>
        </>
      ) : ENDED.includes(d.status) ? (
        <span className="card-reason">{d.error?.message ?? 'It gave no answer.'}</span>
      ) : (
        <span>Thinking…</span>
      )}
      {d.passed.map((p, i) => (
        <small key={i} className="link-line">
          Not {p.model}: {p.why}.
        </small>
      ))}
    </>
  );
}
