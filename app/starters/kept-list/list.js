// A list that is kept: this part is the same in every app, and needs no change. What is particular to one is in app.js.

/** The sum of a field of the rows: sum(rows, 'price'); or of what is worked out for each: sum(rows, (row) => row.price * row.count). */
export const sum = (rows, field) => round(rows.reduce((all, row) => all + (Number(of(row, field)) || 0), 0));

/** The average of a field of the rows (or of what is worked out for each), to two places; 0 where there are none. */
export const average = (rows, field) => (rows.length ? round(sum(rows, field) / rows.length) : 0);

/** The sum of `field` for each value of `by`, the largest first: totals(rows, 'category', 'amount') is [['Food', 20], …]. Without a field, how many there are of each: totals(rows, 'who') is [['Anna', 3], …]. */
export function totals(rows, by, field) {
  const all = new Map();
  for (const row of rows) all.set(row[by], round((all.get(row[by]) ?? 0) + (field === undefined ? 1 : Number(of(row, field)) || 0)));
  return [...all].sort((a, b) => b[1] - a[1]);
}

/** An amount of money: money(12.5) is "12.50", money(12.5, '$') is "$12.50". */
export const money = (amount, sign = '') => `${sign}${Number(amount).toFixed(2)}`;

/** Today's date, as a date field writes it: "2027-01-31". */
export const today = () => new Date(Date.now() - new Date().getTimezoneOffset() * 60_000).toISOString().slice(0, 10);

/** The days from one date of a date field to another: daysBetween(today(), row.date) is 1 for tomorrow, -1 for yesterday. */
export const daysBetween = (from, to) => Math.round((Date.parse(to) - Date.parse(from)) / 86_400_000);

const of = (row, field) => (typeof field === 'function' ? field(row) : row[field]);

const round = (n) => Math.round(n * 100) / 100;

/** The list of this app: see app.js for what it takes. */
export function keptList({ key, line, tick = true, summary = () => [], sort, edit = false, search = false, only = null, ask = '', buttons = {} }) {
  const at = (id) => document.getElementById(id);
  const form = at('new') ?? document.querySelector('form');
  // (what index.html has no place for goes below everything)
  const place = (id, tag) => at(id) ?? form.parentElement.appendChild(Object.assign(document.createElement(tag), { id }));
  const [list, sums] = [place('rows', 'ul'), place('summary', 'ul')];
  let rows = JSON.parse(localStorage.getItem(key) ?? '[]');

  // Above the list: a box to search in, and a choice of one value of a field. Below it: the buttons for all of it.
  const above = element('div', '', 'above');
  const below = element('div', '', 'below');
  list.before(above);
  list.after(below);
  const find = search ? labelled(above, 'Search', element('input', '', 'find')) : null;
  const choice = only ? labelled(above, `Show ${only}`, element('select', '', 'only')) : null;
  find?.addEventListener('input', show);
  choice?.addEventListener('change', show);
  for (const [words, next] of Object.entries(buttons)) pressed(below, words, () => change(next(rows)));

  // The row that is being changed: its values are in the form, and the form's button saves them.
  let held = null;
  const add = form.querySelector('button:not([type="button"]), input[type="submit"]');
  const adds = add?.textContent;
  const cancel = edit ? pressed(form, 'Cancel', () => hold(null)) : null;
  if (cancel) cancel.hidden = true;
  function hold(row) {
    held = row;
    form.reset();
    for (const field of row ? form.elements : []) {
      if (!field.name || row[field.name] === undefined) continue;
      if (field.type === 'checkbox') field.checked = row[field.name];
      else if (field.type === 'radio') field.checked = field.value === row[field.name];
      else field.value = row[field.name];
    }
    if (add) add.textContent = row ? 'Save' : adds;
    if (cancel) cancel.hidden = !row;
    form.querySelector('input, select, textarea')?.focus();
  }

  // Every change goes through here: it is kept, then shown.
  function change(next) {
    rows = next;
    localStorage.setItem(key, JSON.stringify(rows));
    show();
  }

  function show() {
    if (choice) {
      const now = choice.value;
      const values = [...new Set(rows.map((row) => String(row[only] ?? '')))].filter(Boolean).sort();
      choice.replaceChildren(...['All', ...values].map((value) => element('option', value)));
      choice.value = values.includes(now) ? now : 'All';
    }
    const words = find?.value.trim().toLowerCase() ?? '';
    const fits = rows.filter((row) => (!choice || choice.value === 'All' || String(row[only] ?? '') === choice.value) && line(row).toLowerCase().includes(words));
    list.replaceChildren(...(sort ? [...fits].sort(sort) : fits).map(drawn));
    if (at('empty')) at('empty').hidden = rows.length > 0;
    below.hidden = !rows.length;
    sums.replaceChildren(...(rows.length ? [summary(fits, rows)].flat() : []).map((words) => element('li', words)));
  }

  function drawn(row) {
    const words = element('label', '');
    if (tick) {
      const box = element('input', '');
      box.type = 'checkbox';
      box.checked = !!row.done;
      box.addEventListener('change', () => change(rows.map((r) => (r.id === row.id ? { ...r, done: box.checked } : r))));
      words.append(box);
    }
    words.append(element('span', line(row)));
    const item = element('li', '');
    item.classList.toggle('done', !!row.done);
    item.append(words);
    if (edit) pressed(item, 'Edit', () => hold(row));
    pressed(item, 'Delete', () => sure(ask, () => {
      if (held?.id === row.id) hold(null);
      change(rows.filter((r) => r.id !== row.id));
    }));
    return item;
  }

  form.addEventListener('submit', (event) => {
    event.preventDefault();
    const row = held ? { ...rows.find((r) => r.id === held.id) } : { id: crypto.randomUUID(), done: false };
    for (const field of form.elements) {
      if (!field.name) continue;
      if (field.type === 'radio' && !field.checked) continue;
      row[field.name] = field.type === 'checkbox' ? field.checked : field.type === 'number' || field.type === 'range' ? Number(field.value) : field.value.trim();
    }
    change(held ? rows.map((r) => (r.id === row.id ? row : r)) : [...rows, row]);
    hold(null);
  });

  show();
}

function element(tag, words, id = '') {
  const made = document.createElement(tag);
  made.textContent = words;
  if (id) made.id = id;
  return made;
}

/** A button put into `where`, and what it does. */
function pressed(where, words, does) {
  const button = element('button', words);
  button.type = 'button';
  button.addEventListener('click', does);
  where.append(button);
  return button;
}

/** Ask `question` in the page, and do it on Yes; at once where there is nothing to ask. (confirm() is not there in every app's window.) */
function sure(question, does) {
  if (!question) return does();
  const dialog = element('dialog', '');
  dialog.append(element('p', question));
  const close = () => { dialog.close(); dialog.remove(); };
  pressed(dialog, 'Yes', () => { close(); does(); });
  pressed(dialog, 'No', close);
  document.body.append(dialog);
  dialog.showModal();
}

/** A field put into `where`, with its label. */
function labelled(where, words, field) {
  const label = element('label', `${words} `);
  label.append(field);
  where.append(label);
  return field;
}
