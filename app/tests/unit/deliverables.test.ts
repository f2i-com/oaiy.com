/** Undoing a turn: what was written since is told apart, and an undone turn can be put back. */
import { describe, expect, it } from 'vitest';
import { changedSince, createCheckpoint, reversed, revertCheckpoint, snapshotVfs, type TurnCheckpoint } from '../../src/agent/deliverables';
import { Vfs } from '../../src/vfs/vfs';

/** A project, and the checkpoint of a turn that made `turn`'s changes to it. */
function after(files: Record<string, string>, turn: (vfs: Vfs) => void): { vfs: Vfs; cp: TurnCheckpoint } {
  const vfs = new Vfs();
  for (const [path, text] of Object.entries(files)) vfs.writeFile(path, text, { parents: true });
  const before = snapshotVfs(vfs);
  turn(vfs);
  return { vfs, cp: createCheckpoint('cp-1', 'a turn', before, snapshotVfs(vfs))! };
}

describe('what a revert would throw away', () => {
  const turn = () =>
    after({ '/notes.md': 'mine\n', '/old.md': 'old\n', '/still.md': 'still\n' }, (vfs) => {
      vfs.writeFile('/new.md', 'from the agent\n');
      vfs.writeFile('/notes.md', 'mine\nthe agent\n');
      vfs.remove('/old.md');
    });

  it('is nothing while no one has touched the files since', () => {
    const { vfs, cp } = turn();
    expect(changedSince(vfs, cp)).toEqual([]);
    // (a file the turn did not change is not the revert's business, and one written with the same words is the same)
    vfs.writeFile('/still.md', 'edited\n');
    vfs.writeFile('/new.md', 'from the agent\n');
    expect(changedSince(vfs, cp)).toEqual([]);
  });

  it('is the files edited since: one the turn made, one it changed, and one put back where it had deleted it', () => {
    const { vfs, cp } = turn();
    vfs.writeFile('/new.md', 'from the agent\nand an hour of mine\n');
    expect(changedSince(vfs, cp)).toEqual(['new.md']);
    vfs.writeFile('/notes.md', 'mine\nthe agent\na paragraph\n');
    vfs.writeFile('/old.md', 'written again\n');
    expect(changedSince(vfs, cp)).toEqual(['new.md', 'notes.md', 'old.md']);
  });

  it('is not a file removed since: the revert loses nothing there', () => {
    const { vfs, cp } = turn();
    vfs.remove('/new.md');
    vfs.remove('/notes.md');
    expect(changedSince(vfs, cp)).toEqual([]);
  });

  it('is what is in a folder made since where the revert takes a file away, and a file where it needs a folder', () => {
    const made = after({}, (vfs) => vfs.writeFile('/page', 'x'));
    made.vfs.remove('/page');
    made.vfs.writeFile('/page/index.html', 'mine', { parents: true });
    expect(changedSince(made.vfs, made.cp)).toEqual(['page/index.html']);

    const gone = after({ '/docs/a.md': 'a' }, (vfs) => vfs.remove('/docs', true));
    gone.vfs.writeFile('/docs', 'a file of mine now');
    expect(changedSince(gone.vfs, gone.cp)).toEqual(['docs']);
  });

  it('is not the folder a turn itself put where a file was', () => {
    const { vfs, cp } = after({ '/page': 'a file' }, (v) => {
      v.remove('/page');
      v.writeFile('/page/index.html', 'the agent', { parents: true });
    });
    expect(changedSince(vfs, cp)).toEqual([]);
    vfs.writeFile('/page/mine.html', 'mine');
    expect(changedSince(vfs, cp)).toEqual(['page/mine.html']);
  });
});

describe('a reverted turn put back', () => {
  it('leaves the files as the turn did: made, changed and deleted', () => {
    const { vfs, cp } = after({ '/notes.md': 'mine\n', '/old.md': 'old\n' }, (v) => {
      v.writeFile('/new.md', 'from the agent\n');
      v.writeFile('/notes.md', 'mine\nthe agent\n');
      v.remove('/old.md');
    });
    revertCheckpoint(vfs, cp);
    expect([vfs.readText('/notes.md'), vfs.exists('/new.md'), vfs.exists('/old.md')]).toEqual(['mine\n', false, true]);
    const back = reversed(cp);
    expect(changedSince(vfs, back)).toEqual([]);
    revertCheckpoint(vfs, back);
    expect([vfs.readText('/notes.md'), vfs.readText('/new.md'), vfs.exists('/old.md')]).toEqual(['mine\nthe agent\n', 'from the agent\n', false]);
    // (and again: the turn as it was, to revert once more)
    expect(reversed(back)).toEqual(cp);
  });

  it('knows when a file was written after the revert, so putting back does not write over it', () => {
    const { vfs, cp } = after({ '/notes.md': 'mine\n' }, (v) => v.writeFile('/notes.md', 'the agent\n'));
    revertCheckpoint(vfs, cp);
    vfs.writeFile('/notes.md', 'mine, and more\n');
    expect(changedSince(vfs, reversed(cp))).toEqual(['notes.md']);
  });
});
