/** Keep the native writable stream where available. Older WKWebViews expose
 * OPFS on the main thread but only allow writes via a worker's sync handle. */
export async function writeOpfsFile(handle: FileSystemFileHandle, data: Uint8Array | string): Promise<void> {
  if (typeof handle.createWritable !== 'function') {
    // One writer per Agent. Serialize requests to avoid simultaneous locks on
    // the same file, and keep the queue usable after a rejected write.
    const bytes = typeof data === 'string' ? new TextEncoder().encode(data) : data.slice();
    const job = queue.then(() => workerWrite(handle, bytes));
    queue = job.catch(() => {});
    return job;
  }
  const writable = await handle.createWritable();
  try {
    await writable.write(typeof data === 'string' ? data : new Blob([data as BlobPart]));
    await writable.close();
  } catch (error) {
    await writable.abort?.().catch(() => {});
    throw error;
  }
}

let queue = Promise.resolve();
let writer: Worker | undefined;

async function workerWrite(handle: FileSystemFileHandle, bytes: Uint8Array): Promise<void> {
  // Some WebKit versions cannot clone a FileSystemFileHandle to a worker.
  // Resolve from the private root and reopen only an existing file there.
  const path = await (await navigator.storage.getDirectory()).resolve(handle);
  if (!path?.length) throw new Error('Could not locate the project file in local storage.');
  return new Promise((resolve, reject) => {
    const worker = writer ??= new Worker(new URL('./opfsWriter.worker.ts', import.meta.url), { type: 'module' });
    function finish(error?: Error) {
      clearTimeout(timeout);
      worker.onmessage = worker.onerror = worker.onmessageerror = null;
      if (error) {
        worker.terminate();
        writer = undefined;
        reject(error);
      } else resolve();
    }
    const timeout = setTimeout(() => finish(new Error('Saving a project file timed out.')), 120_000);
    worker.onmessage = ({ data }) => finish(data === null ? undefined : new Error(data));
    worker.onerror = e => finish(new Error(e.message || 'Could not start local project storage.'));
    worker.onmessageerror = () => finish(new Error('Could not receive the project storage result.'));
    try {
      worker.postMessage({ path, bytes }, [bytes.buffer]);
    } catch (error) {
      finish(error instanceof Error ? error : new Error(String(error)));
    }
  });
}
