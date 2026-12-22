/**
 * Clipboard Hook
 *
 * Manages copy/paste operations for workflow nodes and edges.
 * Uses localStorage for persistence across sessions.
 */

import { useCallback, useRef, type CSSProperties } from 'react';
import { v4 as uuidv4 } from 'uuid';
import type { Node, Edge } from '@xyflow/react';
import { isSecretField } from '../utils/ProjectIO';
import { INHERITED, isMedia, whyNotKept } from '../utils/savedGraph';
import { PERSISTENT_UNDERSCORE_FIELDS } from '../utils/WorkflowIO';

/**
 * A node's field named as a key, password or token. Fewer names than an export goes by: a copy stays in this browser, and
 * a field of a plugin's node that only has `key` in its name (`keywords`) would be missing from it with no word said.
 */
const namedAsSecret = (field: string) => /api_?key|password|secret|token|authorization/i.test(field);

const CLIPBOARD_KEY = 'oaiy_workflow_clipboard';

/** Forget the steps last copied, for the room they take in this browser's storage; whether there were any. */
export function dropClipboard(): boolean {
  const had = localStorage.getItem(CLIPBOARD_KEY) !== null;
  localStorage.removeItem(CLIPBOARD_KEY);
  return had;
}

/** Clipboard data structure */
export interface ClipboardData {
  nodes: Array<{
    id: string;
    type: string;
    position: { x: number; y: number };
    /** Grouping: only kept when the parent is also in the copy set (else dropped + position absolutized). */
    parentId?: string;
    extent?: 'parent';
    /** Group geometry lives in node.style.width/height; preserve it so groups paste at size. */
    style?: CSSProperties;
    width?: number;
    height?: number;
    data: Record<string, unknown>;
  }>;
  edges: Array<{
    source: string;
    target: string;
    sourceHandle?: string;
    targetHandle?: string;
  }>;
  copiedAt: number;
}

export interface UseClipboardOptions {
  /** Current workflow nodes */
  nodes: Node[];
  /** Current workflow edges */
  edges: Edge[];
  /** Setter for nodes */
  setNodes: React.Dispatch<React.SetStateAction<Node[]>>;
  /** Setter for edges */
  setEdges: React.Dispatch<React.SetStateAction<Edge[]>>;
  /** Optional log callback */
  addLog?: (entry: { source: string; message: string; type?: 'info' | 'error' | 'success' | 'node' }) => void;
}

export interface UseClipboardResult {
  /** Copy selected nodes and their connecting edges to clipboard */
  copySelected: () => boolean;
  /** Check if clipboard has valid data */
  hasClipboard: () => boolean;
  /** Get clipboard data */
  getClipboardData: () => ClipboardData | null;
  /** Paste nodes from clipboard at a given position */
  pasteClipboard: (pastePosition?: { x: number; y: number }) => boolean;
  /** Put a copy of the selected nodes and their connecting edges beside them; the clipboard stays as it was */
  duplicateSelected: () => boolean;
}

/**
 * Hook for managing workflow clipboard operations.
 */
export function useClipboard({
  nodes,
  edges,
  setNodes,
  setEdges,
  addLog,
}: UseClipboardOptions): UseClipboardResult {
  // Cascades successive keyboard pastes diagonally so repeated Ctrl+V doesn't stack
  // every copy at the identical spot (mirrors addNode's offset cascade).
  const pasteCounterRef = useRef(0);

  /**
   * The selected nodes and the edges between them, as a copy. `stored`: for the clipboard, which is this browser's
   * storage; a duplicate goes nowhere and has everything its original has.
   */
  const collectSelected = useCallback((stored: boolean): ClipboardData | null => {
    const selectedNodes = nodes.filter((n) => n.selected);
    if (selectedNodes.length === 0) {
      return null;
    }

    const selectedNodeIds = new Set(selectedNodes.map((n) => n.id));

    // Get edges that connect selected nodes (both ends must be selected)
    const selectedEdges = edges.filter(
      (e) => selectedNodeIds.has(e.source) && selectedNodeIds.has(e.target)
    );

    // Strip temporary status fields from node data, but keep persistent ones, and
    // capture grouping state (parentId/extent/style/width/height) so groups + their
    // children survive a copy/paste.
    const cleanedNodes = selectedNodes.map((n) => {
      const keepParent = !!(n.parentId && selectedNodeIds.has(n.parentId));
      let position = n.position;
      let parentId = n.parentId;
      let extent: 'parent' | undefined = n.extent === 'parent' ? 'parent' : undefined;
      if (n.parentId && !keepParent) {
        // Parent isn't in the copy set: the child's position is RELATIVE to it, so
        // convert to absolute and drop the parent link — otherwise paste would
        // reinterpret the small relative coords as absolute and detach the child.
        const parent = nodes.find((p) => p.id === n.parentId);
        if (parent) position = { x: n.position.x + parent.position.x, y: n.position.y + parent.position.y };
        parentId = undefined;
        extent = undefined;
      }
      return {
        id: n.id,
        type: n.type || 'unknown',
        position,
        ...(parentId ? { parentId } : {}),
        ...(extent ? { extent } : {}),
        ...(n.style ? { style: n.style as CSSProperties } : {}),
        ...(typeof n.width === 'number' ? { width: n.width } : {}),
        ...(typeof n.height === 'number' ? { height: n.height } : {}),
        data: Object.fromEntries(
          Object.entries(n.data as Record<string, unknown>).filter(([key, value]) => {
            // Keep persistent underscore fields
            if (PERSISTENT_UNDERSCORE_FIELDS.includes(key)) return true;
            // (a duplicate follows the project's default provider where its original does)
            if (key === INHERITED && !stored) return true;
            // Strip other underscore-prefixed fields (like _status)
            if (key.startsWith('_')) return false;
            // Not a run's outputs (a copy has not run)
            const type = n.type || 'unknown';
            if (whyNotKept(type, key, value, n.data) === 'run') return false;
            if (!stored) return true;
            // Nor, in storage, a picture or a clip (they filled it, and the paste was then the clipboard before), or a
            // key or password typed into the node (it would stay there with no end). Text is copied whatever its length.
            return !isMedia(value) && !isSecretField(type, key, value, namedAsSecret);
          })
        ),
      };
    });

    return {
      nodes: cleanedNodes,
      edges: selectedEdges.map((e) => ({
        source: e.source,
        target: e.target,
        sourceHandle: e.sourceHandle || undefined,
        targetHandle: e.targetHandle || undefined,
      })),
      copiedAt: Date.now(),
    };
  }, [nodes, edges]);

  /**
   * Copy selected nodes and their connecting edges to clipboard.
   */
  const copySelected = useCallback((): boolean => {
    const clipboardData = collectSelected(true);
    if (!clipboardData) return false;
    const { nodes: copiedNodes, edges: copiedEdges } = clipboardData;

    try {
      localStorage.setItem(CLIPBOARD_KEY, JSON.stringify(clipboardData));
      addLog?.({
        source: 'System',
        message: `Copied ${copiedNodes.length} node${copiedNodes.length > 1 ? 's' : ''} and ${copiedEdges.length} connection${copiedEdges.length !== 1 ? 's' : ''}`,
        type: 'info',
      });
      return true;
    } catch {
      return false;
    }
  }, [collectSelected, addLog]);

  /**
   * Check if clipboard has valid data.
   */
  const hasClipboard = useCallback((): boolean => {
    try {
      const data = localStorage.getItem(CLIPBOARD_KEY);
      if (!data) return false;
      const parsed = JSON.parse(data) as ClipboardData;
      return parsed.nodes && parsed.nodes.length > 0;
    } catch {
      return false;
    }
  }, []);

  /**
   * Get clipboard data (for checking before paste).
   */
  const getClipboardData = useCallback((): ClipboardData | null => {
    try {
      const data = localStorage.getItem(CLIPBOARD_KEY);
      if (!data) return null;
      return JSON.parse(data) as ClipboardData;
    } catch {
      return null;
    }
  }, []);

  /**
   * Put copied nodes on the canvas, selected, at a given position or beside where they were copied.
   */
  const putCopy = useCallback(
    (clipboardData: ClipboardData, pastePosition?: { x: number; y: number }): boolean => {
      try {
        if (!clipboardData.nodes || clipboardData.nodes.length === 0) return false;

        // Anchor bounds on TOP-LEVEL nodes only — a child's position is relative to
        // its parent, so including children would skew the offset anchor.
        const topLevel = clipboardData.nodes.filter((n) => !n.parentId);
        const anchorNodes = topLevel.length > 0 ? topLevel : clipboardData.nodes;
        const minX = Math.min(...anchorNodes.map((n) => n.position.x));
        const minY = Math.min(...anchorNodes.map((n) => n.position.y));

        // Explicit position (drag/drop) anchors there; keyboard paste cascades
        // diagonally (wrapping every 8) so repeated Ctrl+V doesn't stack copies.
        const step = pastePosition ? 0 : pasteCounterRef.current++ % 8;
        const offsetX = pastePosition ? pastePosition.x - minX : 50 + step * 30;
        const offsetY = pastePosition ? pastePosition.y - minY : 50 + step * 30;

        // Create ID mapping from old to new IDs
        const idMapping = new Map<string, string>();
        clipboardData.nodes.forEach((n) => {
          idMapping.set(n.id, uuidv4());
        });

        // Create new nodes with new IDs, remapped parents, and offset positions
        const newNodes: Node[] = clipboardData.nodes.map((n) => {
          const mappedParent = n.parentId ? idMapping.get(n.parentId) : undefined;
          const isChild = !!mappedParent;
          return {
            id: idMapping.get(n.id)!,
            type: n.type,
            // A child's position is relative to its re-parented parent (which
            // already got the offset) — don't offset it again or it drifts out.
            position: isChild
              ? { ...n.position }
              : { x: n.position.x + offsetX, y: n.position.y + offsetY },
            ...(mappedParent ? { parentId: mappedParent, extent: n.extent } : {}),
            ...(n.style ? { style: n.style } : {}),
            ...(typeof n.width === 'number' ? { width: n.width } : {}),
            ...(typeof n.height === 'number' ? { height: n.height } : {}),
            data: { ...n.data },
            selected: true, // Select newly pasted nodes
          };
        });

        // Create new edges with updated source/target IDs
        const newEdges: Edge[] = clipboardData.edges
          .filter((e) => idMapping.has(e.source) && idMapping.has(e.target))
          .map((e) => ({
            id: `e-${idMapping.get(e.source)}-${idMapping.get(e.target)}-${uuidv4().slice(0, 8)}`,
            source: idMapping.get(e.source)!,
            target: idMapping.get(e.target)!,
            sourceHandle: e.sourceHandle,
            targetHandle: e.targetHandle,
            selected: true, // Select newly pasted edges
          }));

        // Deselect existing nodes and edges, then add new ones
        setNodes((nds) => [...nds.map((n) => ({ ...n, selected: false })), ...newNodes]);
        setEdges((eds) => [...eds.map((e) => ({ ...e, selected: false })), ...newEdges]);

        addLog?.({
          source: 'System',
          message: `Pasted ${newNodes.length} node${newNodes.length > 1 ? 's' : ''} and ${newEdges.length} connection${newEdges.length !== 1 ? 's' : ''}`,
          type: 'info',
        });

        return true;
      } catch {
        return false;
      }
    },
    [setNodes, setEdges, addLog]
  );

  /**
   * Paste nodes from clipboard at a given position.
   */
  const pasteClipboard = useCallback(
    (pastePosition?: { x: number; y: number }): boolean => {
      const data = getClipboardData();
      return !!data && putCopy(data, pastePosition);
    },
    [getClipboardData, putCopy]
  );

  const duplicateSelected = useCallback((): boolean => {
    const data = collectSelected(false);
    return !!data && putCopy(data);
  }, [collectSelected, putCopy]);

  return {
    copySelected,
    duplicateSelected,
    hasClipboard,
    getClipboardData,
    pasteClipboard,
  };
}
