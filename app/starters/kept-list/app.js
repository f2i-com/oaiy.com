import { keptList, sum, average, totals, money, today, daysBetween } from './list.js';

// What is particular to this app. list.js does the rest, and needs no change.
keptList({
  key: 'kept-list',
  tick: true,
  line: (row) => `${row.name} (${row.count})`,
  summary: (rows) => [
    `In all: ${sum(rows, 'count')}`,
    `Left to do: ${rows.filter((row) => !row.done).length}`,
  ],
});
