// Something that is worked out: this part is the same in every app, and needs no change. What is particular to one is in app.js.

/** A number to so many places, with no zeros after it: round(2.345) is 2.35, round(2.5, 0) is 3. */
export const round = (n, places = 2) => Math.round((n + Number.EPSILON) * 10 ** places) / 10 ** places;

/** An amount of money: money(12.5) is "12.50", money(12.5, '$') is "$12.50". */
export const money = (amount, sign = '') => `${sign}${Number(amount).toFixed(2)}`;

/** Today's date, as a date field writes it: "2027-01-31". */
export const today = () => new Date(Date.now() - new Date().getTimezoneOffset() * 60_000).toISOString().slice(0, 10);

/** The days from one date of a date field to another: daysBetween(today(), row.date) is 1 for tomorrow, -1 for yesterday. */
export const daysBetween = (from, to) => Math.round((Date.parse(to) - Date.parse(from)) / 86_400_000);

/** What this app works out: see app.js for what it takes. */
export function calculator({ answer }) {
  const form = document.getElementById('ask') ?? document.querySelector('form');
  // (where index.html has no place for the answer, it goes below everything)
  const shown = document.getElementById('answer') ?? form.parentElement.appendChild(Object.assign(document.createElement('ul'), { id: 'answer' }));
  let asked = false;

  function show() {
    const values = {};
    for (const field of form.elements) {
      if (!field.name || (field.type === 'radio' && !field.checked)) continue;
      const number = field.type === 'number' || field.type === 'range';
      values[field.name] = field.type === 'checkbox' ? field.checked : !number ? field.value : field.value === '' ? null : Number(field.value);
    }
    shown.replaceChildren(...[answer(values)].flat().filter((line) => line || line === 0).map((line) => {
      const item = document.createElement('li');
      item.textContent = line;
      return item;
    }));
  }

  form.addEventListener('submit', (event) => {
    event.preventDefault();
    asked = true;
    show();
  });
  form.addEventListener('input', () => {
    if (asked && form.checkValidity()) show();
  });
}
