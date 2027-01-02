/**
 * The arguments of a use_tool call: in `arguments`, or, where that is missing or empty, written beside the name. Ajax 9B
 * wrote {"name": "read_file", "path": "…"}, was told three times that there was no path, and stopped.
 */
export function useToolArgs(input: Record<string, unknown>): unknown {
  const { name: _name, arguments: args, ...beside } = input;
  const empty = args === undefined || args === null || (typeof args === 'object' && !Array.isArray(args) && !Object.keys(args).length);
  const keys = Object.keys(beside);
  if (!empty || !keys.length) return args;
  const only = beside[keys[0]!];
  return keys.length === 1 && /^(?:parameters|params|args)$/.test(keys[0]!) && only && typeof only === 'object' ? only : beside;
}
