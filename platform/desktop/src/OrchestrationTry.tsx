import { useEffect, useState } from 'react';
import { FlaskConical, ImagePlus, X } from 'lucide-react';
import { isNotFound, orchestration, type AgentWork, type ModelRate, type OrchestrationDecision, type OrchestrationRun } from './api';
import type { Orchestrating } from './OrchestrationPanel';
import { lasted, placeInQueue } from './OrchestrationQueue';
import { WORK, dollars, forWork, isFree, isOaiy, isPictures, optionsFor, priceOf, routeOf, typedAmount, wayName, waysFor } from './orchestrationWords';
import { MAX_PICTURES, PICTURE_TYPES, fitTogether, readPicture, samplePicture } from './tryPictures';

/**
 * Any kind of work, tried the way an app has it done: a question, one about a picture, a picture to make or to change, put
 * to one model or to a few at once, and more than once to see them queue.
 */

const LOOK_MS = 700;
const ENDED = ['decided', 'failed', 'cancelled'];
/** The desktop's own limits for a try: `trial.rs`. */
const MAX_MODELS = 4;
const MAX_ASKED = 8;
/** OAIY's choice, among the models that are ticked. */
const CHOOSES = '';

const ASKS: Record<'words' | 'look' | 'picture' | 'edit', { label: string; text: string }> = {
  words: { label: 'Question', text: 'A customer writes: “My heating stopped and I have a newborn at home.” Is this urgent?' },
  look: { label: 'Question', text: 'What is in this picture? Answer in one sentence.' },
  picture: { label: 'What to make', text: 'A small lighthouse on a rocky island at dusk, ink and watercolour.' },
  edit: { label: 'What to change', text: 'Make it winter, with snow on the ground.' },
};
const SIZES = [
  { size: '', name: 'As the model likes' },
  { size: '1024x1024', name: 'Square, 1024 × 1024' },
  { size: '1536x1024', name: 'Wide, 1536 × 1024' },
  { size: '1024x1536', name: 'Tall, 1024 × 1536' },
];

type Props = Orchestrating & { work: AgentWork; onWork: (work: AgentWork) => void; onAsked: () => Promise<void> };

export default function OrchestrationTry({ all, work, onWork, onAsked }: Props) {
  const pictures = isPictures(work);
  const kind = pictures || work === 'look' ? (work as 'look' | 'picture' | 'edit') : 'words';
  const [texts, setTexts] = useState<Partial<Record<typeof kind, string>>>({});
  const [answers, setAnswers] = useState('urgent, can wait');
  const [images, setImages] = useState<string[]>([]);
  const [size, setSize] = useState('');
  /** The models that are asked, by their keys, for each kind of work. */
  const [picked, setPicked] = useState<Partial<Record<AgentWork, string[]>>>({});
  const [times, setTimes] = useState(1);
  const [limit, setLimit] = useState<string | null>(null);
  /** The run that is followed, as it was last seen, and why it could not be seen just now. */
  const [run, setRun] = useState<{ id: string; seen: OrchestrationRun | null; lost?: string } | null>(null);
  const [starting, setStarting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const choices = forWork(all.choices ?? [], work);
  const free = (rate: ModelRate | undefined) => rate !== undefined && isFree(rate);
  const options = optionsFor(all.choices ?? [], all.routes, work).filter((o) => o.available && (isOaiy(o.provider) || priceOf(all.prices, o.provider, o.model, work)));
  const ticked = (picked[work] ?? [CHOOSES]).filter((key) => key === CHOOSES || options.some((o) => o.key === key));
  const models = ticked.map((key) => options.find((o) => o.key === key) ?? null);
  const order = waysFor(routeOf(all.routes, work), false, true);
  const paid = models.some((o) => (o ? [o] : order).some((w) => !isOaiy(w.provider) && !free(priceOf(all.prices, w.provider, w.model, work))));
  const spend = limit ?? (pictures ? '0.50' : '0.05');
  const most = typedAmount(spend);
  const text = texts[kind] ?? ASKS[kind].text;
  const often = Math.min(times, Math.floor(MAX_ASKED / Math.max(1, models.length)));
  const needsPicture = work === 'look' || work === 'edit';

  const decisions = run?.seen?.decisions ?? [];
  const going = run !== null && !(run.seen && decisions.every((d) => ENDED.includes(d.status)));
  const missing = !text.trim()
    ? 'Write what to ask first.'
    : needsPicture && images.length === 0
      ? 'Add a picture first.'
      : models.length === 0
        ? 'Choose who is asked.'
        : paid && !most
          ? 'Say the most it may spend.'
          : null;

  useEffect(() => {
    if (!run || !going) return;
    const timer = window.setTimeout(() => {
      orchestration.run(run.id).then(
        (seen) => setRun((now) => (now?.id === run.id ? { id: run.id, seen } : now)),
        (e: unknown) => {
          const why = e instanceof Error ? e.message : String(e);
          // (one look that fails says nothing of the run, which goes on and may cost: it is looked at again, its Stop
          // kept, unless OAIY has no such run any more)
          if (isNotFound(e)) { setError(why); setRun(null); }
          else setRun((now) => (now?.id === run.id ? { ...now, lost: why } : now));
        },
      );
    }, LOOK_MS);
    return () => window.clearTimeout(timer);
  }, [run, going]);

  const askThem = async () => {
    setError(null);
    setStarting(true);
    try {
      const { runId } = await orchestration.trial({
        work,
        question: text,
        answers: kind === 'words' ? answers.split(',').map((a) => a.trim()).filter(Boolean) : [],
        images: needsPicture ? images : [],
        ...(pictures && size ? { size } : {}),
        models: models.map((o) => o && { provider: o.provider, model: o.model }),
        times: often,
        ceilingUsd: paid ? (most ?? 0) : 0,
      });
      setRun({ id: runId, seen: null });
      void onAsked();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
    setStarting(false);
  };
  const stop = () => {
    if (run) void Promise.allSettled(decisions.filter((d) => !ENDED.includes(d.status)).map((d) => orchestration.withdraw(run.id, d.requestId))).then(onAsked);
  };
  const add = (more: string[]) => {
    setError(fitTogether([...images, ...more]) ? null : `At most ${MAX_PICTURES} pictures of 11 MB together can go with one question.`);
    if (fitTogether([...images, ...more])) setImages([...images, ...more]);
  };
  const read = (files: Iterable<File>) => void Promise.all([...files].map(readPicture)).then(add, (e: unknown) => setError(e instanceof Error ? e.message : String(e)));
  const tick = (key: string) => setPicked((p) => ({ ...p, [work]: ticked.includes(key) ? ticked.filter((k) => k !== key) : [...ticked, key] }));

  return (
    <section className="service-section orchestration-try">
      <h3 className="section-title">
        <FlaskConical size={17} aria-hidden />
        Try it
      </h3>
      <div className="seg-tabs" role="group" aria-label="What to try">
        {WORK.map((w) => (
          <button key={w.id} type="button" className={w.id === work ? 'active' : ''} aria-pressed={w.id === work} title={w.what} onClick={() => onWork(w.id)}>
            {w.short}
          </button>
        ))}
      </div>

      <label className="form-row">
        <span>{ASKS[kind].label}</span>
        <textarea rows={2} value={text} onChange={(e) => setTexts((t) => ({ ...t, [kind]: e.target.value }))} />
      </label>
      {kind === 'words' && (
        <label className="form-row">
          <span>Answers to choose from, with commas between (or none)</span>
          <input value={answers} onChange={(e) => setAnswers(e.target.value)} />
        </label>
      )}
      {needsPicture && (
        <div
          className="try-pictures"
          onDragOver={(e) => e.preventDefault()}
          onDrop={(e) => {
            e.preventDefault();
            read(e.dataTransfer.files);
          }}
        >
          {images.map((url, i) => (
            <span key={i} className="try-thumb">
              <img src={url} alt={`Picture ${i + 1}`} />
              <button type="button" className="btn-tiny btn-icon-tiny" aria-label={`Take picture ${i + 1} out`} onClick={() => setImages(images.filter((_, at) => at !== i))}>
                <X size={12} aria-hidden />
              </button>
            </span>
          ))}
          <label className="btn-tiny try-choose">
            <ImagePlus size={12} aria-hidden /> {images.length ? 'Add another' : 'Choose a picture'}
            <input
              type="file"
              accept={PICTURE_TYPES.join()}
              multiple
              onChange={(e) => {
                read(e.target.files ?? []);
                e.target.value = '';
              }}
            />
          </label>
          {images.length === 0 && (
            <>
              <button type="button" className="btn-tiny" onClick={() => { const drawn = samplePicture(); if (drawn) add([drawn]); }}>
                Use a sample
              </button>
              <small className="form-hint">or drop one here</small>
            </>
          )}
        </div>
      )}

      <fieldset className="try-models">
        <legend>Who does it</legend>
        {[{ key: CHOOSES, name: 'OAIY chooses', from: order.map((w) => wayName(w, choices)).join(', then ') }, ...options.map((o) => ({ key: o.key, name: o.model || o.name, from: o.model ? o.name : '' }))].map((o) => (
          <label key={o.key} className="try-model">
            <input type="checkbox" checked={ticked.includes(o.key)} disabled={!ticked.includes(o.key) && ticked.length >= MAX_MODELS} onChange={() => tick(o.key)} />
            <span>
              {o.name} {o.from && <small>{o.from}</small>}
            </span>
          </label>
        ))}
      </fieldset>

      <div className="try-go">
        <button className="btn btn-primary" disabled={going || starting || missing !== null} onClick={() => void askThem()}>
          {going || starting ? 'Under way…' : pictures ? (work === 'edit' ? 'Change it' : 'Make it') : 'Ask'}
        </button>
        {going && decisions.length > 0 && (
          <button className="btn btn-ghost" onClick={stop}>
            Stop
          </button>
        )}
        {pictures && (
          <label className="form-row form-row-inline">
            <span>Size</span>
            <select value={size} onChange={(e) => setSize(e.target.value)}>
              {SIZES.map((s) => (
                <option key={s.size} value={s.size}>
                  {s.name}
                </option>
              ))}
            </select>
          </label>
        )}
        <label className="form-row form-row-inline" title="More than once, and they queue">
          <span>Each</span>
          <select value={often} onChange={(e) => setTimes(Number(e.target.value))}>
            {Array.from({ length: Math.floor(MAX_ASKED / Math.max(1, models.length)) }, (_, i) => i + 1).map((n) => (
              <option key={n} value={n}>
                {n === 1 ? 'once' : `${n} times`}
              </option>
            ))}
          </select>
        </label>
        {paid && (
          <label className="form-row form-row-inline ask-limit">
            <span>Spend at most $</span>
            <input inputMode="decimal" size={7} value={spend} onChange={(e) => setLimit(e.target.value)} />
          </label>
        )}
        {missing && !going && <span className="form-hint">{missing}</span>}
      </div>

      {error && (
        <p className="card-reason" role="alert">
          {error}
        </p>
      )}
      {run?.lost && (
        <p className="card-reason" role="status">
          How it goes could not be read just now ({run.lost}). Trying again…
        </p>
      )}
      {run && decisions.length > 0 && (
        <ul className="try-answers" aria-live="polite">
          {decisions.map((d) => (
            <li key={`${run.id} ${d.requestId}`}>
              <Answer
                d={d}
                run={run.id}
                onUse={(url, next) => {
                  setImages([url]);
                  onWork(next);
                }}
              />
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}

function Answer({ d, run, onUse }: { d: OrchestrationDecision; run: string; onUse: (url: string, work: AgentWork) => void }) {
  const said = d.arguments ?? {};
  const reason = typeof said.reason === 'string' ? said.reason : '';
  return (
    <>
      <small className="link-line">
        {d.model.answered ?? d.model.asked ?? 'Waiting'}
        {d.provider && ` · ${d.provider}`}
      </small>
      {d.status === 'decided' ? (
        <>
          {d.pictures ? d.pictures.map((p) => <Made key={p.id} run={run} picture={p} onUse={onUse} />) : <strong>{String(said.choice ?? said.text ?? d.action)}</strong>}
          {reason && <span>{reason}</span>}
          <small className="link-line">
            {lasted(d.latencyMs)}, {d.costUsd > 0 ? dollars(d.costUsd) : d.settlement === 'uncertain' ? 'cost not known' : 'cost nothing'}
          </small>
        </>
      ) : ENDED.includes(d.status) ? (
        <span className="card-reason">{d.status === 'cancelled' ? 'Stopped.' : (d.error?.message ?? 'It gave no answer.')}</span>
      ) : (
        <span>{d.status === 'queued' ? `It ${placeInQueue(d.queue)}.` : 'Under way…'}</span>
      )}
      {d.passed.map((p, i) => (
        <small key={i} className="link-line">
          Not {p.model}: {p.why}.
        </small>
      ))}
    </>
  );
}

/** A picture that was made, read once it is there. */
function Made({ run, picture, onUse }: { run: string; picture: NonNullable<OrchestrationDecision['pictures']>[number]; onUse: (url: string, work: AgentWork) => void }) {
  const [url, setUrl] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    let gone = false;
    orchestration.picture(run, picture.id).then(
      (read) => { if (!gone) setUrl(read.url); },
      (e: unknown) => { if (!gone) setError(e instanceof Error ? e.message : String(e)); },
    );
    return () => { gone = true; };
  }, [run, picture.id]);
  if (error) return <span className="card-reason">{error}</span>;
  return (
    <figure className="try-made">
      {url && <img src={url} alt="What the model made" width={picture.width} height={picture.height} />}
      <figcaption>
        {picture.width} × {picture.height}
        {url && (
          <span className="banner-actions">
            <a className="btn-tiny" href={url} download={`oaiy-${picture.id}.${picture.type.replace('image/', '').replace('jpeg', 'jpg')}`}>
              Save
            </a>
            <button type="button" className="btn-tiny" onClick={() => onUse(url, 'edit')}>
              Change it
            </button>
            <button type="button" className="btn-tiny" onClick={() => onUse(url, 'look')}>
              Ask about it
            </button>
          </span>
        )}
      </figcaption>
    </figure>
  );
}
