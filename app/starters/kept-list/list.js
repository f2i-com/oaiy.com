// A list that is kept: this part is the same in every app, and needs no change. What is particular to one is in app.js.

/** The sum of a field of the rows. */
export const sum = (rows, field) => round(rows.reduce((all, row) => all + (Number(row[field]) || 0), 0));

/** The average of a field of the rows, to two places; 0 where there are none. */
export const average = (rows, field) => (rows.length ? round(sum(rows, field) / rows.length) : 0);

/** The sum of `field` for each value of `by`, the largest first: totals(rows, 'category', 'amount') is [['Food', 20], …]. */
export function totals(rows, by, field) {
  const all = new Map();
  for (const row of rows) all.set(row[by], round((all.get(row[by]) ?? 0) + (Number(row[field]) || 0)));
  return [...all].sort((a, b) => b[1] - a[1]);
}

/** An amount of money: money(12.5) is "12.50", money(12.5, '$') is "$12.50". */
export const money = (amount, sign = '') => `${sign}${Number(amount).toFixed(2)}`;

/** Today's date, as a date field writes it: "2027-01-31". */
export const today = () => new Date(Date.now() - new Date().getTimezoneOffset() * 60_000).toISOString().slice(0, 10);

/** The days from one date of a date field to another: daysBetween(today(), row.date) is 1 for tomorrow, -1 for yesterday. */
export const daysBetween = (from, to) => Math.round((Date.parse(to) - Date.parse(from)) / 86_400_000);

const round = (n) => Math.round(n * 100) / 100;

/** The list of this app: see app.js for what it takes. */
export function keptList({ key, line, tick = true, summary = () => [], sort }) {
  const at = (id) => document.getElementById(id);
  const form = at('new') ?? document.querySelector('form');
  // (what index.html has no place for goes below everything)
  const place = (id, tag) => at(id) ?? form.parentElement.appendChild(Object.assign(document.createElement(tag), { id }));
  const [list, sums] = [place('rows', 'ul'), place('summary', 'ul')];
  let rows = JSON.parse(localStorage.getItem(key) ?? '[]');

  // Every change goes through here: it is kept, then shown.
  function change(next) {
    rows = next;
    localStorage.setItem(key, JSON.stringify(rows));
    show();
  }

  function show() {
    const inOrder = sort ? [...rows].sort(sort) : rows;
    list.replaceChildren(...inOrder.map(drawn));
    if (at('empty')) at('empty').hidden = rows.length > 0;
    sums.replaceChildren(...(rows.length ? [summary(rows)].flat() : []).map((words) => element('li', words)));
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
    const remove = element('button', 'Delete');
    remove.type = 'button';
    remove.addEventListener('click', () => change(rows.filter((r) => r.id !== row.id)));
    const item = element('li', '');
    item.classList.toggle('done', !!row.done);
    item.append(words, remove);
    return item;
  }

  form.addEventListener('submit', (event) => {
    event.preventDefault();
    const row = { id: crypto.randomUUID(), done: false };
    for (const field of form.elements) {
      if (!field.name) continue;
      if (field.type === 'radio' && !field.checked) continue;
      row[field.name] = field.type === 'checkbox' ? field.checked : field.type === 'number' || field.type === 'range' ? Number(field.value) : field.value.trim();
    }
    change([...rows, row]);
    form.reset();
    form.querySelector('input, select, textarea')?.focus();
  });

  show();
}

function element(tag, words) {
  const made = document.createElement(tag);
  made.textContent = words;
  return made;
}
