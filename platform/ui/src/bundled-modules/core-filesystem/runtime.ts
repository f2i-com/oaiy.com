/**
 * Core Filesystem Module Runtime
 *
 * Provides file system operations: read, write, list directories.
 * Uses native Tauri commands for filesystem access.
 */

import type { RuntimeContext, RuntimeModule, RuntimeMethod } from 'oaiy-core/src/module-types';

// =============================================================================
// PATH VALIDATION (exported so core-input and tests share the exact same guard)
// =============================================================================

/**
 * Validates a file path to prevent path traversal and Windows device-path attacks.
 * Throws an error if the path is unsafe.
 */
export function validatePath(path: string, operation: string): void {
  if (!path || typeof path !== 'string') {
    throw new Error(`${operation}: Path is required`);
  }

  // Check length (Windows MAX_PATH is 260, long paths up to 32767)
  if (path.length > 32767) {
    throw new Error(`${operation}: Path exceeds maximum length`);
  }

  // Check for null bytes (can be used to truncate paths)
  if (path.includes('\0')) {
    throw new Error(`${operation}: Path contains null bytes`);
  }

  // Reject Windows drive-relative paths like "C:foo.txt" (must be "C:\..." or "C:/...")
  if (/^[a-zA-Z]:(?![\\/])/.test(path)) {
    throw new Error(`${operation}: Drive-relative Windows path is not allowed`);
  }

  // Normalize slashes for consistent checking
  const normalizedPath = path.replace(/\\/g, '/');

  // Check for path traversal sequences as whole segments so filenames like
  // "report..final.txt" remain valid while "../x", "x/../y", "x/..", and ".." fail.
  if (normalizedPath.split('/').includes('..')) {
    throw new Error(`${operation}: Path traversal detected`);
  }

  // Check for URL-encoded traversal
  if (normalizedPath.includes('%2e%2e') || normalizedPath.includes('%2E%2E')) {
    throw new Error(`${operation}: Encoded path traversal detected`);
  }

  // Unconditionally reject Windows device / extended-length namespace prefixes
  // (works even when paths use forward slashes without a drive letter, e.g. //./COM1)
  const dangerousPrefixes = [
    '\\\\.\\',      // Device namespace
    '\\\\?\\',      // Extended-length path prefix
    '//?/',         // Forward-slash extended path prefix
    '//./',         // Forward-slash device namespace prefix
  ];

  for (const prefix of dangerousPrefixes) {
    if (path.startsWith(prefix) || normalizedPath.startsWith(prefix.replace(/\\/g, '/'))) {
      throw new Error(`${operation}: Dangerous path prefix detected`);
    }
  }

  // Unconditionally reject Windows reserved device names (CON, PRN, AUX, NUL, COM1-9, LPT1-9)
  // in any path segment (regardless of OS heuristics or slash style).
  const devicePattern = /^(con|prn|aux|nul|com[1-9]|lpt[1-9])(\.|$)/i;
  for (const segment of normalizedPath.split('/')) {
    if (segment && devicePattern.test(segment)) {
      throw new Error(`${operation}: Reserved device name in path`);
    }
  }
}

/** The pictures a flow passes on as a data URL, by the ending of their file's name. */
const PICTURE_TYPES: Record<string, string> = {
  png: 'image/png', jpg: 'image/jpeg', jpeg: 'image/jpeg', gif: 'image/gif', webp: 'image/webp', bmp: 'image/bmp', svg: 'image/svg+xml',
};

/**
 * What File Write puts in a file: text, or base64 for the host to decode. 'auto' (the step's default) takes a data URL
 * for the file it holds and the rest for text. A list or an object is its JSON, whichever the type: it was written as
 * "[object Object]".
 */
export function fileContent(content: unknown, contentType: string): { content: string; contentType: string } {
  const text = typeof content === 'string' ? content
    : content === null || content === undefined ? ''
    : typeof content === 'object' ? JSON.stringify(content, null, 2) ?? '' : String(content);
  if (contentType !== 'auto') return { content: text, contentType };
  const url = /^data:[\w.+-]+\/[\w.+-]+(?:;[\w.+-]+=[\w.+-]*)*(;base64)?,/.exec(text);
  if (url) {
    const held = text.slice(url[0].length);
    // (one that is only the beginning of a text is not a file: what follows the comma has to fit the address)
    if (url[1] && !/[^A-Za-z0-9+/=]/.test(held.trimEnd())) return { content: text.trimEnd(), contentType: 'base64' };
    if (!url[1] && !/\s/.test(held)) {
      try {
        return { content: decodeURIComponent(held), contentType: 'text' };
      } catch {
        // not an address after all: the text it is
      }
    }
  }
  return { content: text, contentType: 'text' };
}

/**
 * The path a File Input was given as its value, or null when the value is content. `sure` when it can be nothing else
 * (`C:/notes.txt`, `\\\\server\\share\\a.txt`, `/home/ann/a.txt`); "/help" may be a word somebody sent.
 */
export function givenPath(value: unknown): { path: string; sure: boolean } | null {
  if (typeof value !== 'string' || value.length > 4096) return null;
  const one = value.trim().replace(/^"(.*)"$/, '$1'); // (in quotes, as Windows' Copy as path gives it)
  if (/[\r\n]/.test(one)) return null;
  if (/^[a-zA-Z]:[\\/]\S/.test(one) || /^\\\\[^\\]+\\[^\\]/.test(one)) return { path: one, sure: true };
  if (/^\/[^/]/.test(one)) return { path: one, sure: /^\/[^/\s]+\/.*\.\w{1,8}$/.test(one) };
  return null;
}

function mintFileRefToken(): string {
  try {
    if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
      return `fileref_${crypto.randomUUID()}`;
    }
  } catch {
    // Fallback below
  }
  return `fileref_${Date.now().toString(36)}_${Math.random().toString(36).slice(2)}_${Math.random().toString(36).slice(2)}`;
}

// Per-job method factory: methods close over THIS job's `ctx` (no module-level
// singleton), so concurrent jobs don't cross-contaminate. Invoked once per job.
function createFilesystemMethods(ctx: RuntimeContext): Record<string, RuntimeMethod> {
  // Per-job table of runtime-issued large-file tokens -> verified file metadata.
  // Prevents untrusted text containing forged {"__type":"file_ref","path":...}
  // from tricking text_chunker into reading arbitrary files off disk.
  const issuedFileRefs = new Map<string, { path: string; size: number }>();

/**
 * Format a path for log output through the project's `logPathPolicy`.
 * Falls back to a basename-only mask if `ctx.formatPath` isn't wired in
 * (older runtime instances) — the safer default for shared logs.
 */
function formatPath(path: string): string {
  if (typeof ctx?.formatPath === 'function') return ctx.formatPath(path);
  if (!path) return '';
  const normalized = String(path).replace(/\\/g, '/');
  const idx = normalized.lastIndexOf('/');
  return idx >= 0 ? normalized.slice(idx + 1) : normalized;
}

/**
 * Sanitizes a file path by removing potentially dangerous sequences.
 * Use this for display/logging, not for actual file operations.
 */
function sanitizePath(path: string): string {
  if (!path) return '';

  // Replace backslashes with forward slashes for consistency
  let sanitized = path.replace(/\\/g, '/');

  // Remove null bytes
  sanitized = sanitized.replace(/\0/g, '');

  // Collapse multiple slashes
  sanitized = sanitized.replace(/\/+/g, '/');

  // Remove leading/trailing whitespace
  sanitized = sanitized.trim();

  return sanitized;
}

// Types matching Rust fs.rs structs (camelCase - Rust commands use rename_all = "camelCase")
interface FileInfo {
  path: string;
  name: string;
  nameWithoutExt: string;
  ext: string;
  size: number;
  modifiedAt: string;
  isDirectory: boolean;
}

interface FileContent {
  content: string;
  size: number;
  path: string;
  name: string;
  nameWithoutExt: string;
  ext: string;
  isLargeFile: boolean;
}

/**
 * List files in a folder
 */
async function listFolder(
  path: string,
  recursive: boolean,
  includePatterns: string,
  maxFiles: number,
  nodeId: string
): Promise<FileInfo[]> {
  // Check for abort before starting
  if (ctx.abortSignal?.aborted) {
    ctx.log('info', '[FileSystem] Aborted by user before listFolder');
    throw new Error('Operation aborted by user');
  }

  // Validate path before proceeding
  validatePath(path, 'listFolder');

  ctx.onNodeStatus?.(nodeId, 'running');
  ctx.log('info', `[FileSystem] Listing folder: ${formatPath(sanitizePath(path))} (recursive: ${recursive}, max: ${maxFiles})`);

  if (!ctx.tauri) {
    ctx.onNodeStatus?.(nodeId, 'error');
    throw new Error('Tauri not available for filesystem operations');
  }

  try {
    // Parse include patterns (comma-separated)
    const include_patterns = includePatterns
      .split(',')
      .map(p => p.trim())
      .filter(p => p.length > 0);

    // Plugin commands use format: plugin:plugin-name|command
    // Note: Tauri v2 converts Rust snake_case params to JS camelCase
    const files = await ctx.tauri.invoke<FileInfo[]>('plugin:oaiy-filesystem|list_folder', {
      path,
      recursive,
      includePatterns: include_patterns,
      excludePatterns: [], // Empty exclusions
      maxFiles,
    });

    ctx.onNodeStatus?.(nodeId, 'completed');
    if (files.length === 0) {
      ctx.log('warn', `[FileSystem] No file in ${formatPath(sanitizePath(path))} fits ${include_patterns.join(', ') || '*'}${recursive ? '' : ' (its sub-folders were not looked in: Recursive is off)'}`);
    } else {
      ctx.log('success', `[FileSystem] Found ${files.length} files${files.length >= maxFiles ? ', the most this step takes: raise Max Files for more' : ''}`);
    }
    return files;
  } catch (error) {
    ctx.onNodeStatus?.(nodeId, 'error');
    // Tauri returns error strings directly, not Error objects
    const errMsg = error instanceof Error ? error.message : (typeof error === 'string' ? error : 'Unknown error');
    ctx.log('error', `[FileSystem] listFolder failed: ${errMsg}`);
    throw new Error(errMsg);
  }
}

/**
 * Read a file's contents
 */
async function readFile(
  path: string,
  readAs: string,
  nodeId: string
): Promise<string> {
  // Check for abort before starting
  if (ctx.abortSignal?.aborted) {
    ctx.log('info', '[FileSystem] Aborted by user before readFile');
    throw new Error('Operation aborted by user');
  }

  // Validate path before proceeding
  validatePath(path, 'readFile');

  ctx.onNodeStatus?.(nodeId, 'running');
  ctx.log('info', `[FileSystem] Reading file: ${formatPath(sanitizePath(path))} as ${readAs}`);

  if (!ctx.tauri) {
    ctx.onNodeStatus?.(nodeId, 'error');
    throw new Error('Tauri not available for filesystem operations');
  }

  try {
    // Plugin commands use format: plugin:plugin-name|command
    // Note: Tauri v2 converts Rust snake_case params to JS camelCase
    const result = await ctx.tauri.invoke<FileContent>('plugin:oaiy-filesystem|read_file', {
      path,
      readAs,
    });

    // Handle large file references with an unforgeable per-job token
    if (result.isLargeFile) {
      const token = mintFileRefToken();
      issuedFileRefs.set(token, { path: result.path, size: result.size });
      ctx.onNodeStatus?.(nodeId, 'completed');
      ctx.log('warn', `[FileSystem] File too large for memory: ${formatPath(path)} (${result.size} bytes)`);
      // Return an opaque reference marker that can only be resolved within this run
      return JSON.stringify({
        __type: 'file_ref',
        token,
        size: result.size,
        name: result.name,
      });
    }

    ctx.onNodeStatus?.(nodeId, 'completed');
    ctx.log('success', `[FileSystem] Read ${result.content.length} chars from ${formatPath(path)}`);
    return result.content;
  } catch (error) {
    ctx.onNodeStatus?.(nodeId, 'error');
    // Tauri returns error strings directly, not Error objects
    const errMsg = error instanceof Error ? error.message : (typeof error === 'string' ? error : 'Unknown error');
    ctx.log('error', `[FileSystem] readFile failed: ${errMsg}`);
    throw new Error(errMsg);
  }
}

/**
 * What a run gave a File Input: the file, when it is a file's path, read as the step reads the one it names itself (a
 * picture as a data URL, anything else as text); else the value, which is the content. A flow given a path worked on
 * the letters of the path, and said completed. (A recording or a video is neither: it goes on by its path, which is what
 * the steps that take one take.)
 */
async function readGiven(value: unknown, nodeId: string): Promise<unknown> {
  const given = givenPath(value);
  if (!given || !ctx.tauri) return value;
  const picture = PICTURE_TYPES[given.path.toLowerCase().split('.').pop() || ''];
  try {
    validatePath(given.path, 'File Input');
    // (not `read_file`: the path came with the run, so a run with outside input is refused it, wherever it points, and
    // the browser, whose shared flows are run from outside and which has only its flows' files, answers nothing)
    const file = await ctx.tauri.invoke<(FileContent & { contentType?: string }) | null>('plugin:oaiy-filesystem|read_given_file', { path: given.path, readAs: picture ? 'base64' : 'text' });
    if (!file) throw new Error('a flow in the browser reads no file by its path. Give it what the file holds (a picture as a data URL).');
    if (file.contentType === 'path') {
      ctx.log('info', `[InputFile] ${formatPath(given.path)} is neither text nor a picture: passed on by its path`);
      return given.path;
    }
    ctx.log('info', `[InputFile] Read ${formatPath(given.path)}`);
    return picture && !file.content.startsWith('data:') ? `data:${picture};base64,${file.content}` : file.content;
  } catch (error) {
    const said = error instanceof Error ? error.message : String(error);
    // (a folder's path has no file name to know it by off Windows: the computer says it is one. "/run" may be a word all the same)
    const folder = /\bEISDIR\b/.test(said) && /^\/[^/]+\/./.test(given.path);
    if (!given.sure && !folder) return value;
    ctx.onNodeStatus?.(nodeId, 'error');
    const why = folder ? 'it is a folder, not a file' : said;
    throw new Error(`File Input was given ${given.path}, which could not be read: ${why}`);
  }
}

/**
 * Calculate chunk boundaries for a large file (streaming support).
 * Requires a runtime-issued file_ref token from readFile (never raw paths).
 */
async function calculateFileChunks(
  token: string,
  chunkSize: number,
  overlap: number,
  nodeId: string
): Promise<Array<{token: string; start: number; length: number; index: number; total: number}>> {
  if (ctx.abortSignal?.aborted) {
    ctx.log('info', '[FileSystem] Aborted by user before calculateFileChunks');
    throw new Error('Operation aborted by user');
  }

  const ref = typeof token === 'string' ? issuedFileRefs.get(token) : undefined;
  if (!ref) {
    ctx.onNodeStatus?.(nodeId, 'error');
    throw new Error('calculateFileChunks: Invalid or unissued file reference token');
  }

  validatePath(ref.path, 'calculateFileChunks');

  ctx.onNodeStatus?.(nodeId, 'running');
  ctx.log('info', `[FileSystem] Calculating chunks for: ${formatPath(sanitizePath(ref.path))} (size: ${chunkSize}, overlap: ${overlap})`);

  if (!ctx.tauri) {
    ctx.onNodeStatus?.(nodeId, 'error');
    throw new Error('Tauri not available for filesystem operations');
  }

  try {
    const chunks = await ctx.tauri.invoke<Array<{path?: string; start: number; length: number; index: number; total: number}>>(
      'plugin:oaiy-filesystem|calculate_file_chunks',
      { path: ref.path, chunkSize, overlap }
    );

    ctx.onNodeStatus?.(nodeId, 'completed');
    ctx.log('success', `[FileSystem] Calculated ${chunks.length} chunks`);
    return chunks.map((c) => ({
      token,
      start: c.start,
      length: c.length,
      index: c.index,
      total: c.total,
    }));
  } catch (error) {
    ctx.onNodeStatus?.(nodeId, 'error');
    const errMsg = error instanceof Error ? error.message : (typeof error === 'string' ? error : 'Unknown error');
    ctx.log('error', `[FileSystem] calculateFileChunks failed: ${errMsg}`);
    throw new Error(errMsg);
  }
}

/**
 * Read a specific chunk from a file (streaming support).
 * Requires a runtime-issued file_ref token from readFile (never raw paths).
 */
async function readChunkContent(
  token: string,
  start: number,
  length: number,
  readAs: string = 'text'
): Promise<string> {
  if (ctx.abortSignal?.aborted) {
    throw new Error('Operation aborted by user');
  }

  const ref = typeof token === 'string' ? issuedFileRefs.get(token) : undefined;
  if (!ref) {
    throw new Error('readChunkContent: Invalid or unissued file reference token');
  }

  validatePath(ref.path, 'readChunkContent');

  if (!ctx.tauri) {
    throw new Error('Tauri not available for filesystem operations');
  }

  try {
    const content = await ctx.tauri.invoke<string>(
      'plugin:oaiy-filesystem|read_chunk_content',
      { path: ref.path, start, length, readAs }
    );
    return content;
  } catch (error) {
    const errMsg = error instanceof Error ? error.message : (typeof error === 'string' ? error : 'Unknown error');
    ctx.log('error', `[FileSystem] readChunkContent failed: ${errMsg}`);
    throw new Error(errMsg);
  }
}

/**
 * Copy a file from source to destination
 */
async function copyFile(
  source: string,
  destination: string,
  createDirs: boolean = false,
  nodeId: string = ''
): Promise<string> {
  // Validate paths before proceeding
  validatePath(source, 'copyFile (source)');
  validatePath(destination, 'copyFile (destination)');

  if (nodeId) {
    ctx.onNodeStatus?.(nodeId, 'running');
  }
  ctx.log('info', `[FileSystem] Copying file: ${formatPath(sanitizePath(source))} -> ${formatPath(sanitizePath(destination))}`);

  if (!ctx.tauri) {
    if (nodeId) {
      ctx.onNodeStatus?.(nodeId, 'error');
    }
    throw new Error('Tauri not available for filesystem operations');
  }

  try {
    await ctx.tauri.invoke<number>('plugin:oaiy-filesystem|native_copy_file', {
      source,
      destination,
      createDirs,
    });

    if (nodeId) {
      ctx.onNodeStatus?.(nodeId, 'completed');
    }
    ctx.log('success', `[FileSystem] Copied to ${formatPath(destination)}`);
    return destination;
  } catch (error) {
    if (nodeId) {
      ctx.onNodeStatus?.(nodeId, 'error');
    }
    const errMsg = error instanceof Error ? error.message : (typeof error === 'string' ? error : 'Unknown error');
    ctx.log('error', `[FileSystem] copyFile failed: ${errMsg}`);
    throw new Error(errMsg);
  }
}

/**
 * Write content to a file
 */
async function writeFile(
  path: string,
  content: unknown,
  contentType: string,
  createDirs: boolean,
  nodeId: string
): Promise<string> {
  // Check for abort before starting
  if (ctx.abortSignal?.aborted) {
    ctx.log('info', '[FileSystem] Aborted by user before writeFile');
    throw new Error('Operation aborted by user');
  }

  // Defensive path validation - happens BEFORE any file operations to prevent
  // writing to wrong locations on accidental upstream type errors. Each fails the step: they were answered as the
  // written file's path ('ERROR_NOT_ABSOLUTE_PATH'), and the flow went on as if the file was written.
  if (!path || typeof path !== 'string') {
    ctx.log('error', `[FileSystem] writeFile skipped: path is not a string (got ${typeof path})`);
    throw new Error(`File Write was given no path to write to (it was ${typeof path})`);
  }

  // Check for common corruption patterns
  if (path === '[object Object]' ||
      path.includes('[object Object]') ||
      path.includes('[object ') ||
      path.startsWith('[') ||
      path.startsWith('undefined') ||
      path.startsWith('null') ||
      path.startsWith('NaN') ||
      path.includes('__downloads_path__') ||
      path.includes('[FileWrite]') ||
      path.includes('[Module') ||
      /^(true|false)$/i.test(path)) {
    ctx.log('error', `[FileSystem] writeFile skipped: corrupted path detected: ${formatPath(path)}`);
    throw new Error(`File Write was given a path that is not one: ${formatPath(path)}`);
  }

  // On Windows, valid absolute paths must have a drive letter followed by a separator (e.g., C:\ or C:/)
  const hasWindowsDrive = /^[a-zA-Z]:[\\/]/.test(path);
  const hasUnixRoot = path.startsWith('/');

  if (!hasWindowsDrive && !hasUnixRoot) {
    ctx.log('error', `[FileSystem] writeFile skipped: path is not absolute: ${formatPath(path)}`);
    throw new Error(`File Write needs a whole path (from / or a drive letter): ${formatPath(path)}`);
  }

  // Validate path before proceeding (security checks)
  validatePath(path, 'writeFile');

  const file = fileContent(content, contentType);
  ctx.onNodeStatus?.(nodeId, 'running');
  ctx.log('info', `[FileSystem] Writing file: ${formatPath(sanitizePath(path))} (type: ${file.contentType})`);

  if (!ctx.tauri) {
    ctx.onNodeStatus?.(nodeId, 'error');
    throw new Error('Tauri not available for filesystem operations');
  }

  try {
    // Plugin commands use format: plugin:plugin-name|command
    // Note: Tauri v2 converts Rust snake_case params to JS camelCase
    await ctx.tauri.invoke<string>('plugin:oaiy-filesystem|write_file', {
      path,
      content: file.content,
      contentType: file.contentType,
      createDirs,
    });

    ctx.onNodeStatus?.(nodeId, 'completed');
    ctx.log('success', `[FileSystem] Wrote to ${formatPath(path)}`);
    return path;
  } catch (error) {
    ctx.onNodeStatus?.(nodeId, 'error');
    // Tauri returns error strings directly, not Error objects
    const errMsg = error instanceof Error ? error.message : (typeof error === 'string' ? error : 'Unknown error');
    ctx.log('error', `[FileSystem] writeFile failed: ${errMsg}`);
    throw new Error(errMsg);
  }
}

/**
 * Get the user's Downloads folder path.
 * Returns null if not available.
 */
async function getDownloadsPath(): Promise<string | null> {
  if (!ctx.tauri) {
    return null;
  }

  try {
    const path = await ctx.tauri.invoke<string>('get_downloads_path');
    return path || null;
  } catch {
    return null;
  }
}

  return {
    listFolder,
    readFile,
    readGiven,
    writeFile,
    copyFile,
    calculateFileChunks,
    readChunkContent,
    getDownloadsPath,
  };
}

/**
 * Core Filesystem Runtime Module — per-job methods via createMethods (no shared ctx).
 */
const CoreFilesystemRuntime: RuntimeModule = {
  name: 'FileSystem',
  createMethods: createFilesystemMethods,
  methods: {},
  async cleanup(): Promise<void> {},
};

export default CoreFilesystemRuntime;
