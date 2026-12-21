type Access = Pick<FileSystemSyncAccessHandle, 'read' | 'write' | 'getSize' | 'flush' | 'truncate'>;

// Older WebKit returns promises from some of the otherwise synchronous methods.
// The sync handle writes in place. Save the previous contents in case the new
// version runs out of space or a write stops part way through.
export async function replaceContents(file: Access, bytes: Uint8Array): Promise<void> {
  const previous = new Uint8Array(await file.getSize());
  for (let at = 0; at < previous.length;) {
    const n = file.read(previous.subarray(at), { at });
    if (!n) throw new Error('Could not read the existing project file.');
    at += n;
  }
  async function write(data: Uint8Array) {
    for (let at = 0; at < data.length;) {
      const n = file.write(data.subarray(at) as Uint8Array<ArrayBuffer>, { at });
      if (!n) throw new Error('Could not finish writing the project file.');
      at += n;
    }
    await file.truncate(data.byteLength);
    await file.flush();
  }
  try {
    await write(bytes);
  } catch (error) {
    try {
      await write(previous);
    } catch (rollback) {
      throw new AggregateError([error, rollback], 'Could not write or restore the project file.');
    }
    throw error;
  }
}
