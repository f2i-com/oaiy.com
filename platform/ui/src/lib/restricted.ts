/**
 * Why a flow runs restricted, as the editor says it and what it offers.
 *
 * A flow that came from outside (a shared link, an imported file) is marked `untrusted` where it is brought in, and runs
 * with no code blocks and no saved keys. That is right for a stranger's flow, and it is also what a person's own backup
 * came back as, for good and with nothing said of it: its code steps failed with the name of an internal package. The
 * mark stays the default, is said beside the flow's name, and is the person's to take off, one flow at a time.
 *
 * What a flow may do is decided where it runs (oaiy-core's JobManager and runtime), not here.
 */
import type { Flow } from 'oaiy-core';
import { FLOW_REFS } from './flowIds';

export type Restriction =
  /** The flow itself came from outside: the person can trust it. */
  | { why: 'imported' }
  /** It uses a flow that did: that one is the one to trust. */
  | { why: 'uses'; flow: Pick<Flow, 'id' | 'name'> }
  /** The whole project is marked (one imported by an earlier version): a flow of it cannot be trusted by itself. */
  | { why: 'project' };

/**
 * Why `flow` runs restricted, among the project's `flows`, or null when it does not. A package's flow has the
 * permissions its package was given, and is never offered trust here.
 */
export function restrictionOf(flow: Flow | null | undefined, flows: readonly Flow[], projectUntrusted = false): Restriction | null {
  if (!flow || flow.packageId) return null;
  if (projectUntrusted) return { why: 'project' };
  if (flow.untrusted === true) return { why: 'imported' };
  const byId = new Map(flows.map((f) => [f.id, f]));
  const seen = new Set([flow.id]);
  const queue: Flow[] = [flow];
  for (let current = queue.shift(); current; current = queue.shift()) {
    for (const node of current.graph?.nodes ?? []) {
      for (const field of FLOW_REFS) {
        const used = byId.get(String((node?.data as Record<string, unknown> | undefined)?.[field] ?? ''));
        if (!used || seen.has(used.id)) continue;
        if (used.untrusted === true && !used.packageId) return { why: 'uses', flow: { id: used.id, name: used.name } };
        seen.add(used.id);
        queue.push(used);
      }
    }
  }
  return null;
}

/** Said when a flow or a project is imported: a backup of one's own is brought back restricted as well. */
export const IMPORTED_RESTRICTED = 'What is imported runs restricted (no code, none of your saved keys) until you trust it: “Imported: restricted”, beside the flow’s name.';

/** The question before a flow is trusted: what trusting it lets it do. */
export function trustQuestion(name: string, inOaiy: boolean): { title: string; message: string; confirmLabel: string } {
  return {
    title: `Trust “${name}”?`,
    message:
      'It came from outside this project, so it runs restricted: no code, and none of your saved keys. '
      + 'Trust it only if you made it, or have looked through its steps. '
      + 'Trusted, it can run its code, use your saved keys, and reach files and services on this computer, as a flow you made can'
      + `${inOaiy ? '. It is then kept in OAIY too, where the Agent can run it.' : '.'}`,
    confirmLabel: 'Trust this flow',
  };
}
