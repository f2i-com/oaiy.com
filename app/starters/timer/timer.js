// A time that runs: this part is the same in every app, and needs no change. What is particular to one is in app.js.

/** Seconds as a clock shows them: clock(65) is "01:05", clock(3665) is "1:01:05", clock(2.46, 1) is "00:02.4". */
export function clock(seconds, places = 0) {
  const step = 10 ** places;
  const all = Math.floor(Math.max(0, seconds) * step + 1e-6);
  const whole = Math.floor(all / step);
  const two = (n) => String(n).padStart(2, '0');
  const [h, m, s] = [Math.floor(whole / 3600), Math.floor(whole / 60) % 60, whole % 60];
  return `${h ? `${h}:` : ''}${two(m)}:${two(s)}${places ? `.${String(all % step).padStart(places, '0')}` : ''}`;
}

/** Today's date, as a date field writes it: "2027-01-31". */
export const today = () => new Date(Date.now() - new Date().getTimezoneOffset() * 60_000).toISOString().slice(0, 10);

/** What this app times: see app.js for what it takes. */
export function timer({ key, stages = null, rounds = 1, ready = 'Ready', over = 'Done', summary = () => [] }) {
  const form = document.getElementById('settings') ?? document.querySelector('form');
  // (where index.html has no place for something, it goes below everything)
  const place = (id, tag) => document.getElementById(id) ?? (document.querySelector('main') ?? document.body).appendChild(Object.assign(document.createElement(tag), { id }));
  const button = (id, text) => {
    const found = document.getElementById(id) ?? place('controls', 'div').appendChild(Object.assign(document.createElement('button'), { id, textContent: text }));
    found.type = 'button';
    return found;
  };
  const [stageShown, timeShown] = [place('stage', 'p'), place('time', 'p')];
  const [start, reset] = [button('start', 'Start'), button('reset', 'Reset')];
  const lap = stages ? document.getElementById('lap') : button('lap', 'Lap');
  const [lapsShown, summaryShown] = [stages ? null : place('laps', 'ol'), place('summary', 'ul')];

  // before: what had run when it was last started (ms). since: when that was; null while it stands still.
  const begin = () => ({ before: 0, since: null, stage: 0, round: 1, over: false, laps: [] });
  let state = { ...begin(), finished: {}, byDay: {} };
  try {
    state = { ...state, ...JSON.parse(localStorage.getItem(key)) };
  } catch {
    // (nothing is kept yet, or not by this app)
  }

  const fields = () => {
    const values = {};
    for (const field of form?.elements ?? []) {
      if (!field.name || (field.type === 'radio' && !field.checked)) continue;
      values[field.name] = field.type === 'checkbox' ? field.checked : field.type === 'number' || field.type === 'range' ? Number(field.value) : field.value;
    }
    return values;
  };
  /** The stages as the fields have them, those that take any time. */
  const list = () => [typeof stages === 'function' ? stages(fields()) : stages].flat().filter((stage) => stage && stage.seconds > 0);
  const ran = () => (state.before + (state.since === null ? 0 : Date.now() - state.since)) / 1000;
  const keep = () => localStorage.setItem(key, JSON.stringify({ ...state, fields: fields() }));
  let going = null;

  function lines(where, all) {
    where.replaceChildren(...all.flat().filter((line) => line || line === 0).map((line) => {
      const item = document.createElement('li');
      item.textContent = line;
      return item;
    }));
  }

  function sound() {
    try {
      const audio = new AudioContext();
      const tone = audio.createOscillator();
      tone.connect(audio.destination);
      tone.start();
      tone.stop(audio.currentTime + 0.4);
    } catch {
      // (no sound here: the page says it)
    }
  }

  function show() {
    const all = stages ? list() : [];
    const stage = all[state.stage];
    const running = state.since !== null;
    const fresh = !running && !state.before && !state.stage && state.round === 1;
    stageShown.textContent = state.over ? over : stages ? (stage?.name ?? ready) : running ? 'Running' : fresh ? ready : 'Paused';
    // (a second that has begun is still to come: it begins at the full time, and ends at 00:00)
    timeShown.textContent = !stages ? clock(ran(), 1) : clock(state.over || !stage ? 0 : Math.ceil(stage.seconds - ran() - 1e-6));
    start.textContent = running ? 'Pause' : fresh || state.over ? 'Start' : 'Continue';
    start.disabled = !!stages && !all.length;
    if (lap) lap.disabled = !running;
    const laps = state.laps.map((at, i) => at - (state.laps[i - 1] ?? 0));
    if (lapsShown) lines(lapsShown, laps.map((long, i) => `${clock(long, 1)} (${clock(state.laps[i], 1)})`));
    lines(summaryShown, [summary({ finished: state.finished, today: state.byDay.day === today() ? state.byDay.finished : {}, round: state.round, laps, elapsed: ran(), running })]);
  }

  /** Go on to the next stage where this one's time is up: to more than one, where the app was shut meanwhile. */
  function step() {
    const all = stages ? list() : [];
    let passed = false;
    while (state.since !== null && all[state.stage] && ran() >= all[state.stage].seconds) {
      const { name, seconds } = all[state.stage];
      const day = state.byDay.day === today() ? state.byDay.finished : {};
      state.finished = { ...state.finished, [name]: (state.finished[name] ?? 0) + 1 };
      state.byDay = { day: today(), finished: { ...day, [name]: (day[name] ?? 0) + 1 } };
      state.before -= seconds * 1000;
      state.stage += 1;
      if (state.stage >= all.length) {
        if (!rounds || state.round < rounds) [state.stage, state.round] = [0, state.round + 1];
        else Object.assign(state, { over: true, since: null, before: 0 });
      }
      passed = true;
    }
    if (passed) {
      keep();
      sound();
    }
    show();
    if (state.since === null) {
      clearInterval(going);
      going = null;
    }
  }

  function run() {
    clearInterval(going);
    going = setInterval(step, stages ? 200 : 100);
    step();
  }

  start.addEventListener('click', () => {
    if (state.since !== null) {
      Object.assign(state, { before: ran() * 1000, since: null });
    } else {
      if (state.over) Object.assign(state, begin());
      state.since = Date.now();
    }
    keep();
    run();
  });
  reset.addEventListener('click', () => {
    Object.assign(state, begin());
    keep();
    run();
  });
  lap?.addEventListener('click', () => {
    state.laps = [...state.laps, ran()];
    keep();
    show();
  });
  form?.addEventListener('submit', (event) => event.preventDefault());
  form?.addEventListener('input', () => {
    keep();
    show();
  });

  // (what was typed is there again, and a time that was running has gone on)
  for (const field of form?.elements ?? []) {
    const was = state.fields?.[field.name];
    if (!field.name || was === undefined) continue;
    if (field.type === 'checkbox') field.checked = was;
    else if (field.type === 'radio') field.checked = field.value === was;
    else field.value = was;
  }
  run();
}
