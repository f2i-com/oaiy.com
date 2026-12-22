import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { OpenProject, type ProjectMeta } from '../../src/vfs/projects';

const bytesOf = (text: string) => new TextEncoder().encode(text);

/**
 * A folder as the browser's private file system gives one, in memory. `ignoreCase`: names that differ only by case
 * are one entry, as on a Mac's disk. `failing(name)`: opening that folder throws (a passing storage error).
 * `writing(name)`: waited for as that file is written. `room`: how many bytes a folder's files may come to together.
 */
class FakeDir {
  readonly kind = 'directory' as const;
  readonly entries = new Map<string, FakeDir | Uint8Array>();
  constructor(readonly store: { ignoreCase?: boolean; failing?: (name: string) => boolean; writing?: (name: string) => Promise<void>; room?: number } = {}) {}

  private key(name: string): string | undefined {
    if (!this.store.ignoreCase) return this.entries.has(name) ? name : undefined;
    return [...this.entries.keys()].find((k) => k.toLowerCase() === name.toLowerCase());
  }

  async getDirectoryHandle(name: string, options: { create?: boolean } = {}): Promise<FakeDir> {
    if (this.store.failing?.(name)) throw new DOMException('The storage could not be opened', 'UnknownError');
    const key = this.key(name);
    const had = key === undefined ? undefined : this.entries.get(key);
    if (had instanceof FakeDir) return had;
    if (had) throw new DOMException('A file is there', 'TypeMismatchError');
    if (!options.create) throw new DOMException('Not found', 'NotFoundError');
    const made = new FakeDir(this.store);
    this.entries.set(name, made);
    return made;
  }

  async getFileHandle(name: string, options: { create?: boolean } = {}) {
    let key = this.key(name);
    if (key === undefined) {
      if (!options.create) throw new DOMException('Not found', 'NotFoundError');
      key = name;
      this.entries.set(name, new Uint8Array());
    }
    const at = key;
    if (this.entries.get(at) instanceof FakeDir) throw new DOMException('A folder is there', 'TypeMismatchError');
    return this.file(at);
  }

  private file(at: string) {
    return {
      kind: 'file' as const,
      getFile: async () => new Blob([this.entries.get(at) as BlobPart]),
      createWritable: async () => {
        let next: Uint8Array = new Uint8Array();
        return {
          write: async (chunk: Blob | string) => (await this.store.writing?.(at), void (next = typeof chunk === 'string' ? bytesOf(chunk) : new Uint8Array(await chunk.arrayBuffer()))),
          close: async () => {
            const others = [...this.entries].filter(([name]) => name !== at).reduce((n, [, entry]) => n + (entry instanceof FakeDir ? 0 : entry.length), 0);
            if (others + next.length > (this.store.room ?? Infinity)) throw new DOMException('The storage is full', 'QuotaExceededError');
            this.entries.set(at, next);
          },
          abort: async () => {},
        };
      },
    };
  }

  async removeEntry(name: string): Promise<void> {
    const key = this.key(name);
    if (key === undefined) throw new DOMException('Not found', 'NotFoundError');
    this.entries.delete(key);
  }

  async *[Symbol.asyncIterator](): AsyncGenerator<[string, unknown]> {
    for (const [name, entry] of [...this.entries]) yield [name, entry instanceof FakeDir ? entry : this.file(name)];
  }

  /** Every file below, by path, as text. */
  texts(prefix = ''): Record<string, string> {
    const out: Record<string, string> = {};
    for (const [name, entry] of this.entries) {
      if (entry instanceof FakeDir) Object.assign(out, entry.texts(`${prefix}${name}/`));
      else out[`${prefix}${name}`] = new TextDecoder().decode(entry);
    }
    return out;
  }
}

/** The project's files on the disk, by path. */
function onDisk(opfs: FakeDir): Record<string, string> {
  const project = (opfs.entries.get('projects') as FakeDir).entries.get('p1') as FakeDir;
  return (project.entries.get('files') as FakeDir).texts();
}

const meta: ProjectMeta = { id: 'p1', name: 'One', created: 1, updated: 1 };

function useStore(store: ConstructorParameters<typeof FakeDir>[0]): FakeDir {
  const opfs = new FakeDir(store);
  vi.stubGlobal('navigator', { storage: { getDirectory: async () => opfs } });
  return opfs;
}

describe('a project kept in the browser: what is written behind', () => {
  beforeEach(() => void vi.useFakeTimers());
  afterEach(() => {
    vi.useRealTimers();
    vi.unstubAllGlobals();
  });

  it('goes on saving after the files folder could not be opened once, says so, and saves what it held', async () => {
    let fail = 0;
    const opfs = useStore({ failing: (name) => name === 'files' && fail-- > 0 });
    const project = await OpenProject.open(meta);
    const notices: string[] = [];
    project.onError = (message) => void notices.push(message);
    project.vfs.writeFile('/a.txt', 'first');
    await project.flush();
    expect(onDisk(opfs)).toEqual({ 'a.txt': 'first' });

    fail = 1;
    project.vfs.writeFile('/a.txt', 'second');
    project.vfs.writeFile('/b.txt', 'new');
    await project.flush();
    expect(notices).toHaveLength(1);
    expect(notices[0]).toContain('The storage could not be opened');
    expect(notices[0]).toContain('Trying again.');
    // Still to be written: leaving the page now asks first.
    expect(project.dirty).toBe(true);

    // A later change is written, and so is what could not be.
    project.vfs.writeFile('/c.txt', 'later');
    await project.flush();
    expect(onDisk(opfs)).toEqual({ 'a.txt': 'second', 'b.txt': 'new', 'c.txt': 'later' });
    expect(project.dirty).toBe(false);
  });

  it('tries again by itself, with no other change', async () => {
    let fail = 0;
    const opfs = useStore({ failing: (name) => name === 'files' && fail-- > 0 });
    const project = await OpenProject.open(meta);
    project.onError = () => {};
    fail = 1;
    project.vfs.writeFile('/a.txt', 'kept');
    await project.flush();
    expect(onDisk(opfs)).toEqual({});
    await vi.advanceTimersByTimeAsync(2_500);
    expect(onDisk(opfs)).toEqual({ 'a.txt': 'kept' });
  });

  it('closes (the person opens another project) with its last changes saved, though the folder failed to open once', async () => {
    let fail = 0;
    const opfs = useStore({ failing: (name) => name === 'files' && fail-- > 0 });
    const project = await OpenProject.open(meta);
    project.onError = () => {};
    project.vfs.writeFile('/a.txt', 'kept');
    fail = 1;
    await project.close();
    expect(onDisk(opfs)).toEqual({ 'a.txt': 'kept' });
  });

  it('saves changes made while the last writes are in progress, including edits to the same path', async () => {
    let project: OpenProject;
    let edit = true;
    const opfs = useStore({ writing: async (name) => {
      if (edit && name === 'a.txt') {
        edit = false;
        project.vfs.writeFile('/a.txt', 'newer');
        project.vfs.writeFile('/b.txt', 'late');
      }
    } });
    project = await OpenProject.open(meta);
    project.vfs.writeFile('/a.txt', 'before');
    await project.close();
    expect(onDisk(opfs)).toEqual({ 'a.txt': 'newer', 'b.txt': 'late' });
    expect(vi.getTimerCount()).toBe(0);
  });

  it('closes with all of them saved when a save before had failed as it was closed', async () => {
    let fail = 0;
    const opfs = useStore({ failing: (name) => name === 'files' && fail-- > 0 });
    const project = await OpenProject.open(meta);
    project.onError = () => {};
    project.vfs.writeFile('/a.txt', 'first');
    fail = 1;
    // (on its way, and about to fail, as the person opens another project; the change after it is a batch of its own)
    void project.flush();
    project.vfs.writeFile('/b.txt', 'second');
    await project.close();
    expect(onDisk(opfs)).toEqual({ 'a.txt': 'first', 'b.txt': 'second' });
  });

  it('stays open, with its changes, while they cannot be saved at all, and closes without them only when asked again', async () => {
    let fail = 0;
    const opfs = useStore({ failing: (name) => name === 'files' && fail-- > 0 });
    const project = await OpenProject.open(meta);
    const notices: string[] = [];
    project.onError = (message) => void notices.push(message);
    project.vfs.writeFile('/a.txt', 'kept');
    fail = 2;
    const closing = project.close();
    // (written as it was closing: it stayed open, so this is its too)
    project.vfs.writeFile('/b.txt', 'late');
    await expect(closing).rejects.toThrow(/"One" stays open/);
    expect(notices.at(-1)).toMatch(/"One" stays open: .*Export/);
    expect(project.dirty).toBe(true);
    // It is still the open project: what it holds is saved once it can be.
    project.vfs.writeFile('/c.txt', 'after');
    await vi.advanceTimersByTimeAsync(10_000);
    expect(onDisk(opfs)).toEqual({ 'a.txt': 'kept', 'b.txt': 'late', 'c.txt': 'after' });
    await project.close();

    // A project deleted from another tab never can be: asked again, it closes, and no timer is left behind.
    const gone = await OpenProject.open(meta);
    gone.onError = () => {};
    gone.vfs.writeFile('/a.txt', 'nowhere to go');
    fail = Infinity;
    await expect(gone.close()).rejects.toThrow(/stays open/);
    await gone.close();
    expect(vi.getTimerCount()).toBe(0);
  });

  it('asks again before it closes without what was written after it had said so', async () => {
    let fail = 0;
    const opfs = useStore({ failing: (name) => name === 'files' && fail-- > 0 });
    const project = await OpenProject.open(meta);
    project.onError = () => {};
    project.vfs.writeFile('/a.txt', 'a');
    fail = Infinity;
    await expect(project.close()).rejects.toThrow(/stays open/);
    // The person went on in it: that is not what they were told would be lost.
    project.vfs.writeFile('/more.txt', 'an hour of work');
    await expect(project.close()).rejects.toThrow(/stays open/);
    fail = 0;
    await project.close();
    expect(onDisk(opfs)).toEqual({ 'a.txt': 'a', 'more.txt': 'an hour of work' });
  });

  it('stays open however often it is asked while the storage itself is away, as no other project can be opened', async () => {
    let away = false;
    const opfs = new FakeDir({ failing: () => away });
    vi.stubGlobal('navigator', { storage: { getDirectory: async () => (away ? Promise.reject(new DOMException('Away', 'UnknownError')) : opfs) } });
    const project = await OpenProject.open(meta);
    project.onError = () => {};
    project.vfs.writeFile('/a.txt', 'a');
    away = true;
    await expect(project.close()).rejects.toThrow(/stays open: its last changes/);
    for (let ask = 0; ask < 2; ask++) await expect(project.close()).rejects.toThrow(/stays open: .*no other project can be either/);
    away = false;
    project.vfs.writeFile('/b.txt', 'b');
    await vi.advanceTimersByTimeAsync(1_000);
    expect(onDisk(opfs)).toEqual({ 'a.txt': 'a', 'b.txt': 'b' });
    await project.close();
  });

  it('lets a project deleted from another tab go when its conversation cannot be saved, and stays open where one can be later', async () => {
    let gone = false;
    let room = Infinity;
    const store = { failing: () => false, get room() { return room; }, writing: async (name: string) => { if (gone && name === 'chat.json') throw new DOMException('Its folder is gone', 'NotFoundError'); } };
    const opfs = useStore(store);
    // (what is done on opening another project: closed, then its conversation saved)
    const leave = async (project: OpenProject) => (await project.close(), await project.saveChat([]));
    const deleted = await OpenProject.open(meta);
    const notices: string[] = [];
    deleted.onError = (message) => void notices.push(message);
    gone = true;
    await leave(deleted);
    expect(notices).toEqual([expect.stringMatching(/^The conversation of "One" could not be saved: /)]);

    gone = false;
    const full = await OpenProject.open(meta);
    full.onError = () => {};
    room = 1;
    await expect(leave(full)).rejects.toThrow(/full/);
    // It is still the project on the screen: what is written in it is saved.
    room = Infinity;
    full.vfs.writeFile('/a.txt', 'after');
    await leave(full);
    expect(onDisk(opfs)).toEqual({ 'a.txt': 'after' });
  });

  it('writes a renamed file on a disk that has room for it only once', async () => {
    const opfs = useStore({ room: 6 });
    const project = await OpenProject.open(meta);
    const notices: string[] = [];
    project.onError = (message) => void notices.push(message);
    project.vfs.writeFile('/clip.mov', 'long');
    await project.flush();
    project.vfs.rename('/clip.mov', '/intro.mov');
    await project.close();
    expect(onDisk(opfs)).toEqual({ 'intro.mov': 'long' });
    expect(notices).toEqual([]);
  });

  it('never leaves a renamed file on the disk under neither name (the page can close at any moment)', async () => {
    let written = () => {};
    let hold = false;
    const opfs = useStore({ writing: () => (hold ? new Promise<void>((resolve) => (written = resolve)) : Promise.resolve()) });
    const project = await OpenProject.open(meta);
    project.vfs.writeFile('/clip.mov', 'long');
    project.vfs.mkdir('/shots');
    project.vfs.writeFile('/shots/one.png', 'one');
    await project.flush();
    hold = true;
    project.vfs.rename('/clip.mov', '/intro.mov');
    project.vfs.rename('/shots', '/pictures');
    const saving = project.flush();
    await vi.advanceTimersByTimeAsync(10);
    // The new one is being written, and the old one is there until it has been.
    expect(onDisk(opfs)).toMatchObject({ 'clip.mov': 'long', 'shots/one.png': 'one' });
    hold = false;
    written();
    await saving;
    expect(onDisk(opfs)).toEqual({ 'intro.mov': 'long', 'pictures/one.png': 'one' });
  });

  it('keeps a file renamed only by case where the disk ignores case', async () => {
    const opfs = useStore({ ignoreCase: true });
    const project = await OpenProject.open(meta);
    project.vfs.writeFile('/Button.js', 'export const Button = 1;');
    project.vfs.writeFile('/ui/Card/index.js', 'card', { parents: true });
    await project.flush();
    project.vfs.rename('/Button.js', '/button.js');
    project.vfs.rename('/ui/Card', '/ui/card');
    await project.flush();
    expect(onDisk(opfs)).toEqual({ 'button.js': 'export const Button = 1;', 'ui/card/index.js': 'card' });
    // Opened again, it is all there.
    const again = await OpenProject.open(meta);
    expect(again.vfs.files().map(([path]) => path)).toEqual(['button.js', 'ui/card/index.js']);
  });

  it('keeps a file written under its new case first, the old name removed later', async () => {
    const opfs = useStore({ ignoreCase: true });
    const project = await OpenProject.open(meta);
    project.vfs.writeFile('/Button.js', 'old');
    await project.flush();
    project.vfs.writeFile('/button.js', 'new');
    await project.flush();
    project.vfs.remove('/Button.js');
    await project.flush();
    expect(Object.values(onDisk(opfs))).toEqual(['new']);
  });
});
