/**
 * What a failed run says in its toast, and what the toast's button does about it.
 *
 * The toast offered the log and nothing else. In a flow larger than the screen the person then looked for the red mark by
 * hand, and an imported flow's refusal named an internal package and no way on.
 */
import type { Node } from '@xyflow/react';
import type { Restriction } from './restricted';
import { stepName } from './stepName';

export interface RunFailure {
  message: string;
  /** The button: go to the step that failed, trust the flow, open the flow that is to be trusted, or the log. */
  action: { kind: 'step'; nodeId: string } | { kind: 'trust' } | { kind: 'open'; flowId: string; name: string } | { kind: 'log' };
}

/** The refusals of a restricted flow (oaiy-core), by the permission each names. */
const REFUSED = /__untrusted_imported__.*permission '([a-z:_-]+)'/i;
const MAY_NOT: Record<string, string> = {
  'code:execute': 'run code',
  'secrets:read': 'use your saved keys',
  'network:local': 'reach your own network',
  filesystem: 'use files on this computer',
  'filesystem:read': 'read files on this computer',
  'process:execute': 'start programs',
  browser: 'drive a browser',
};

/** Whether a run was stopped because its flow is restricted, and by nothing in the flow itself. */
export const isRefusal = (error: unknown): boolean => REFUSED.test(String(error ?? ''));

/** `error` is the job's, `failedNodeId` the step it said failed: not on the canvas when it is inside a macro or a subflow. */
export function runFailure(error: unknown, failedNodeId: string | undefined, nodes: readonly Node[], restriction: Restriction | null): RunFailure {
  const full = String(error ?? '').replace(/^(Error:\s*)+/, '').trim();
  const failed = nodes.find((n) => n.id === failedNodeId);

  const permission = restriction ? REFUSED.exec(full)?.[1] : undefined;
  if (restriction && permission) {
    const step = failed ? `“${stepName(failed)}”` : 'A step';
    const may = MAY_NOT[permission] ?? 'do that';
    if (restriction.why === 'uses') {
      return {
        message: `${step} was not run: this flow uses “${restriction.flow.name}”, which came from outside, so it may not ${may} until you trust that one.`,
        action: { kind: 'open', flowId: restriction.flow.id, name: restriction.flow.name },
      };
    }
    if (restriction.why === 'imported') {
      return { message: `${step} was not run: this flow came from outside, so it may not ${may} until you trust it.`, action: { kind: 'trust' } };
    }
    return { message: `${step} was not run: this project came from outside, so its flows may not ${may}.`, action: { kind: 'log' } };
  }

  // Its first sentence (the rest, advice that can run to a paragraph, is with the step and in the log).
  const why = full.match(/^.+?[.!?](?=\s|$)/s)?.[0] ?? full;
  return {
    message: why ? `The run failed: ${why.length > 220 ? `${why.slice(0, 220)}…` : why}` : 'The run failed.',
    action: failed ? { kind: 'step', nodeId: failed.id } : { kind: 'log' },
  };
}
