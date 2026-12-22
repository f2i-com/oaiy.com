// src/agent/flowNodes.json, the node types the Agent builds flows with: made from the flow editor's own node definitions
// by scripts/flow-nodes.mjs, and kept in the repository. It was out of date by 13 node types, and nothing said so.
import { describe, expect, it } from 'vitest';
// @ts-expect-error a plain .mjs script, with no types of its own
import { buildFlowNodes } from '../../scripts/flow-nodes.mjs';
import catalog from '../../src/agent/flowNodes.json';
import { NODE_TYPES, checkFlow } from '../../src/desktop/flowBuilder';
import textToImage from '../../../platform/examples/flows/text-to-image.flow.json';
import imageToImage from '../../../platform/examples/flows/image-to-image.flow.json';

type Graph = { nodes: Parameters<typeof checkFlow>[0]; edges: Parameters<typeof checkFlow>[1] };

describe("the Agent's list of the flow editor's node types", () => {
  it('is what the node definitions make: after a node changes, run `npm run flow-nodes` in app and commit the file', () => {
    const made = buildFlowNodes() as Array<{ type: string }>;
    expect(catalog.map((n) => n.type)).toEqual(made.map((n) => n.type));
    // (one node at a time, so a failure names the nodes that changed and not the whole file)
    const kept = new Map(catalog.map((n) => [n.type, n as unknown]));
    expect(made.filter((n) => JSON.stringify(n) !== JSON.stringify(kept.get(n.type))).map((n) => n.type)).toEqual([]);
  });

  it("names OAIY's own service for each node that runs on one", () => {
    const engine = Object.fromEntries(NODE_TYPES.filter((n) => n.engine).map((n) => [n.type, n.engine]));
    expect(engine).toMatchObject({ ai_llm: 'engine:llm', image_gen: 'engine:image', text_to_speech: 'engine:speech' });
    // OAIY Voice writes recordings out: the engine has no transcription of its own.
    expect(engine.speech_to_text).toBe('voice:transcribe');
    expect(engine.service_call).toBeUndefined();
  });

  it('accepts the example flows OAIY ships, as the editor saved them', () => {
    for (const flow of [textToImage, imageToImage]) {
      const { nodes, edges } = flow as unknown as Graph;
      expect(nodes.length).toBeGreaterThan(5);
      expect(checkFlow(nodes, edges)).toEqual([]);
    }
  });
});
