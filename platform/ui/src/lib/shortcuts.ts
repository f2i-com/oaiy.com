/**
 * The editor's keys and mouse, as its "Keyboard shortcuts" list shows them. What answers them is OAIYBuilder's `onKeyDown`
 * (and React Flow, for the mouse) and OAIYApp's window listener: a key added there is added here.
 */
import { isMac, shortcut } from './keys';

export interface ShortcutGroup {
  title: string;
  keys: Array<{ keys: string; does: string }>;
}

export function shortcutGroups(mac: boolean = isMac): ShortcutGroup[] {
  const key = (k: string, shift = false) => shortcut(k, { shift, mac });
  return [
    {
      title: 'Flow',
      keys: [
        { keys: key('Enter'), does: 'Run the flow, from a text field too' },
        { keys: key('S'), does: 'Save now (changes are saved by themselves a moment later)' },
        { keys: key('N'), does: 'New flow' },
        { keys: key('B'), does: 'Show or hide the flows' },
        { keys: '?', does: 'This list' },
      ],
    },
    {
      title: 'Nodes',
      keys: [
        { keys: key('Z'), does: 'Undo' },
        { keys: key('Z', true), does: 'Redo' },
        { keys: key('A'), does: 'Select all' },
        { keys: key('C'), does: 'Copy' },
        { keys: key('V'), does: 'Paste' },
        { keys: key('D'), does: 'Duplicate' },
        { keys: key('G'), does: 'Group' },
        { keys: 'Delete', does: 'Delete what is selected' },
      ],
    },
    {
      title: 'Mouse',
      keys: [
        { keys: 'Drag the canvas', does: 'Move around' },
        { keys: 'Wheel', does: 'Zoom' },
        { keys: mac ? '⌘ click' : 'Ctrl click', does: 'Select one more node' },
        { keys: mac ? '⇧ drag' : 'Ctrl drag', does: 'Select with a box' },
        { keys: 'Right-click', does: 'A menu for the node, or for the canvas' },
        { keys: 'Escape', does: 'While dragging a node in: add nothing' },
      ],
    },
  ];
}
