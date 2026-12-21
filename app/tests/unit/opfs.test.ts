import { describe, expect, it } from 'vitest';
import { replaceContents } from '../../src/vfs/replaceContents';

function file(initial: number[]) {
  const bytes = [...initial];
  const store = {
    bytes,
    flushed: false,
    failAt: -1,
    getSize: () => bytes.length,
    read(target: Uint8Array, { at }: { at: number }) { target[0] = bytes[at]; return 1; },
    write(data: Uint8Array, { at }: { at: number }) {
      if (at === this.failAt) {
        this.failAt = -1;
        return 0;
      }
      bytes[at] = data[0];
      return 1;
    },
    truncate(size: number) { bytes.length = size; },
    flush() { this.flushed = true; },
  };
  return { store, access: store as unknown as FileSystemSyncAccessHandle };
}

describe('Agent OPFS sync writer', () => {
  it('handles partial reads and writes, subarrays, and shorter and empty files', async () => {
    const { store, access } = file([1, 2, 3, 4]);
    await replaceContents(access, new Uint8Array([8, 0, 255, 9]).subarray(1, 3));
    expect(store.bytes).toEqual([0, 255]);
    expect(store.flushed).toBe(true);
    await replaceContents(access, new Uint8Array());
    expect(store.bytes).toEqual([]);
  });

  it('restores the previous bytes when a write stops part way through', async () => {
    const { store, access } = file([4, 2, 0]);
    store.failAt = 1;
    await expect(replaceContents(access, new Uint8Array([9, 8, 7]))).rejects.toThrow(/finish writing/);
    expect(store.bytes).toEqual([4, 2, 0]);
    expect(store.flushed).toBe(true);
  });
});
