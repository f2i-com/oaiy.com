import { keptList, sum, average, totals, money, today, daysBetween } from './list.js';

// What is particular to this app. list.js does the rest, and needs no change: it reads the form in index.html (each
// field by its name, a number field as a number), adds, ticks and deletes rows, keeps them and shows them.
keptList({
  // the name it is kept under: this app's own
  key: 'kept-list',
  // whether a row has a box to tick
  tick: true,
  // what a row shows, in words
  line: (row) => `${row.name} (${row.count})`,
  // what is worked out of all the rows, a line for each (of those not ticked yet: rows.filter((row) => !row.done)).
  // Also there: average(rows, 'count'), money(amount), today(), daysBetween(from, to),
  // and the totals of one field for each value of another: totals(rows, 'name', 'count').map(([name, n]) => `${name}: ${n}`)
  summary: (rows) => [`In all: ${sum(rows, 'count')}`, `Left to do: ${rows.filter((row) => !row.done).length}`],
  // the order they are shown in: sort: (a, b) => a.name.localeCompare(b.name),
});
