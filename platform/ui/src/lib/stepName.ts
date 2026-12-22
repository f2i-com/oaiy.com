/** A step of the canvas as the person knows it: its own name, else its kind's ("Image Gen", not "image_gen"). */
import type { Node } from '@xyflow/react';
import { getModuleLoader } from 'oaiy-core';

export function stepName(node: Pick<Node, 'type' | 'data'>): string {
  const label = (node.data as { label?: unknown } | undefined)?.label;
  return (typeof label === 'string' && label.trim()) || getModuleLoader().getNodeDefinition(String(node.type))?.name || String(node.type);
}
