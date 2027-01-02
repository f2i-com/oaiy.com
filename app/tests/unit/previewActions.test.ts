import { describe, expect, it } from 'vitest';
import { previewActions } from '../../src/agent/previewActions';

describe('the actions of softn_interact and page_interact', () => {
  const read = (input: Record<string, unknown>) => previewActions(input, 'softn_inspect');

  it('are the list they are described as', () => {
    const list = [{ fill: 'New task', value: 'Milk' }, { click: 'Add', nth: 2 }, { key: 'Enter', times: 3 }, { wait: 200 }, { select: 'Size', value: ['S', 'M'] }];
    expect(read({ app: 'todo', actions: list })).toEqual(list);
  });

  it('are taken as models write them in other words', () => {
    expect(read({ actions: '[{"click": "Add"}]' })).toEqual([{ click: 'Add' }]);
    expect(read({ actions: { click: 'Add' } })).toEqual([{ click: 'Add' }]);
    expect(read({ app: 'todo', click: 'Add' })[0]).toMatchObject({ click: 'Add' });
    expect(read({ path: 'todo', action: 'click', selector: '#add' })).toEqual([{ click: '#add' }]);
    expect(read({ action: 'type', selector: "input[type='text']", text: 'Buy milk' })).toEqual([{ fill: "input[type='text']", value: 'Buy milk' }]);
    expect(read({ actions: [{ do: 'click', target: 'Next', nth: 2 }, { type: 'fill', label: 'People', value: 4 }, { action: 'select', target: 'Size', value: 'Large' }, { action: 'press', key: 'Enter' }, { action: 'wait', ms: 300 }] }))
      .toEqual([{ click: 'Next', nth: 2 }, { fill: 'People', value: '4' }, { select: 'Size', value: 'Large' }, { action: 'press', key: 'Enter' }, { wait: 300 }]);
    // (one inside the other, and named by the line softn_inspect writes of a control)
    expect(read({ actions: [{ fill: { label: 'Task', value: 'Milk' } }, { fill: { Task: 'Milk' } }, { click: { text: 'Add' } }, { click: '[button "Add"]' }, { fill: '[text input "Task title" = ""]', value: 'x' }, { click: '[Add]' }, { fill: 'Task', text: 'Eggs' }, { key: { key: 'Enter', times: 2 } }, { wait: { ms: 50 } }] }))
      .toEqual([{ fill: 'Task', value: 'Milk' }, { fill: 'Task', value: 'Milk' }, { click: 'Add' }, { click: 'Add' }, { fill: 'Task title', value: 'x' }, { click: 'Add' }, { fill: 'Task', text: 'Eggs', value: 'Eggs' }, { action: 'key', key: 'Enter', times: 2 }, { wait: 50 }]);
    expect(read({ actions: [{ fill: { control: 'Task title', value: 'Milk' } }, { click: { control: 'Add' } }, { key: { control: '[text input]', key: 'Enter' } }, { fill: { control: 'Task' }, value: 'Eggs' }] }))
      .toMatchObject([{ fill: 'Task title', value: 'Milk' }, { click: 'Add' }, { key: 'Enter' }, { fill: 'Task', value: 'Eggs' }]);
    // (a control by its "key", which is no key of the keyboard)
    expect(read({ actions: [{ fill: { key: 'amount', value: '10' } }, { click: { key: 'Add' } }, { action: 'fill', key: 'Date', value: '2026-01-01' }] }))
      .toMatchObject([{ fill: 'amount', value: '10' }, { click: 'Add' }, { fill: 'Date', value: '2026-01-01' }]);
    expect(read({ actions: [{ click: '[name=title]' }, { click: 'li [data-x] button' }] })).toEqual([{ click: '[name=title]' }, { click: 'li [data-x] button' }]);
  });

  it('are asked for where there are none, and not taken as done', () => {
    for (const input of [{}, { app: 'todo' }, { path: 'todo', action: 'click' }, { actions: [] }, { actions: 'click Add' }, { actions: [null] }]) expect(() => read(input), JSON.stringify(input)).toThrow(/nothing was done: .*"actions": \[.*softn_inspect only looks/);
    // (one in a list that cannot be read goes to the preview, which says what it takes)
    expect(read({ actions: [{ hover: 'Menu' }] })).toEqual([{ hover: 'Menu' }]);
  });
});
