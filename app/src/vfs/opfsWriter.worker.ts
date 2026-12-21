// WebKit versions without createWritable provide OPFS writes only in a
// dedicated worker. The handle stays locked until close, even after a failure.
import { replaceContents } from './replaceContents';

const scope = self as unknown as DedicatedWorkerGlobalScope;
scope.onmessage = async ({ data }: MessageEvent<{ path: string[]; bytes: Uint8Array }>) => {
  try {
    let dir = await navigator.storage.getDirectory();
    const name = data.path.pop();
    if (!name) throw new Error('Missing project file name.');
    for (const segment of data.path) dir = await dir.getDirectoryHandle(segment);
    const file = await (await dir.getFileHandle(name)).createSyncAccessHandle();
    try {
      await replaceContents(file, data.bytes);
    } finally {
      await file.close();
    }
    scope.postMessage(null);
  } catch (error) {
    scope.postMessage(error instanceof Error ? error.message : String(error));
  }
};
