import { useCallback, useRef, useMemo, useState, useEffect, useLayoutEffect } from 'react';
import { ChevronsDownUp, ChevronsUpDown, Copy, Group, LayoutGrid, Layers, Loader2, Map as MapIcon, Package as PackageIcon, Play, Plus, Redo2, RefreshCw, RotateCcw, Save, ScrollText, SlidersHorizontal, Square, Trash2, Undo2, X } from 'lucide-react';
import {
  ReactFlow,
  Background,
  Controls,
  MiniMap,
  ConnectionMode,
  type Node,
  type NodeChange,
  type Edge,
  type Viewport,
  type FitViewOptions,
} from '@xyflow/react';
import '@xyflow/react/dist/style.css';
import { createLogger } from '../utils/logger';
import { dropsOnCanvas, isCanvasTarget, isTextTarget } from '../lib/canvasTarget';
import type { Restriction } from '../lib/restricted';
import { stepName } from '../lib/stepName';
import type { NotKept } from '../utils/savedGraph';
import { sanitizeSandboxUpdates } from '../lib/sandboxData';
import { Respacer } from '../lib/respace';

const logger = createLogger('OAIYBuilder');

import { getNodeTypes, getRegistryVersion } from 'oaiy-ui-components';
import { edgeTypes } from './edges';
import NodePalette, { type MacroNodeData } from './panels/NodePalette';
import LogConsole from './panels/LogConsole';
import PropertiesPanel from './panels/PropertiesPanel';
import { SWATCH_CLASS } from './panels/nodeSwatches';
import { useWorkflow } from '../hooks/useWorkflow';
import { useStableHandlers } from '../hooks/useStableHandlers';
import { useQuickConnect } from '../hooks/useQuickConnect';
import { useWorkflowExecution } from '../hooks/useWorkflowExecution';
import { useTrustFlow } from '../hooks/useTrustFlow';
import { useModuleNodes } from '../hooks/useModuleNodes';
import { useEdgeScrolling } from '../hooks/useEdgeScrolling';
import { useNodeGrouping } from '../hooks/useNodeGrouping';
import { QuickConnectPopup } from './OAIYBuilder/QuickConnectPopup';
import type { PackageNodeInfo } from '../hooks/usePackageNodes';
import type { NodeType, WorkflowGraph, GraphNode, GraphEdge, Flow, LLMEndpoint, ProjectConstant, ProjectSettings, ComfyUIAnalysis, OAIYPackageManifest } from 'oaiy-core';
import { analyzeSelection, convertSelectionToMacro, type SelectionAnalysis } from 'oaiy-core/src/macro/selection-analyzer';
import RunWorkflowModal, { hasInputNodes } from './ui/RunWorkflowModal';
import ConvertToMacroDialog, { type MacroConversionOptions } from './dialogs/ConvertToMacroDialog';
import ComfyUIWorkflowDialog, { type ComfyUIWorkflowConfig } from 'oaiy-core/modules/core-image/ui/ComfyUIWorkflowDialog';
import { ServiceStartupDialog } from './PackageManager/ServiceStartupDialog';
import { CanvasContextMenu } from './OAIYBuilder/CanvasContextMenu';
import { useUndoHistory } from '../hooks/useUndoHistory';
import { isMac, shortcut } from '../lib/keys';
import { makeIsValidConnection } from '../utils/edgeTypeValidation';
import TypedConnectionLine from './OAIYBuilder/TypedConnectionLine';
import UnknownNode from './OAIYBuilder/UnknownNode';

// Render-invariant literals hoisted to module scope so they keep a stable
// identity across renders (none close over render state). Recreating these
// inline forced ReactFlow + Background + MiniMap to treat every render as a
// prop change. Keep transparent so .oaiy-canvas-wrap::before's ambient prism
// wash shows cleanly behind the dot grid.
const CANVAS_STYLE = { backgroundColor: 'transparent' } as const;
const DEFAULT_EDGE_OPTIONS = {
  type: 'selectable',
  deletable: true,
  selectable: true,
  focusable: true,
} as const;
const CONNECTION_LINE_STYLE = { stroke: 'rgb(var(--accent-primary))', strokeWidth: 3 } as const;
const PRO_OPTIONS = { hideAttribution: true } as const;
// A small map, so it leaves the toolbar its room at the canvas's foot.
const MINIMAP_STYLE = { width: 168, height: 112 } as const;
// The canvas's dots in the dashboard's --dot over a transparent layer so the
// parent .oaiy-canvas-wrap background and ::before radial wash remain visible.
const BACKGROUND_STYLE = { backgroundColor: 'transparent', color: 'rgb(var(--dot))' } as const;

// Shared (non-per-node) dependencies that get spread into every node's data
// object. Used as the per-id data cache's invalidation key — if any of these
// change identity, every cached node data object must be rebuilt.
interface NodeDataSharedKey {
  handlers: ReturnType<typeof useStableHandlers>;
  availableFlows: Flow[];
  llmEndpoints: LLMEndpoint[];
  projectConstants: ProjectConstant[];
  projectSettings: ProjectSettings | undefined;
  onShowToast: ((message: string, type?: 'success' | 'error' | 'info' | 'warning') => void) | undefined;
  handleOpenComfyWorkflowDialog: (nodeId: string, analysis: ComfyUIAnalysis, fileName: string) => void;
}

// Color swatch palette matching nodeSwatches.ts for consistent MiniMap rendering
const SWATCH_HEX: Record<string, string> = {
  amber: '#f59e0b',
  blue: '#3b82f6',
  cyan: '#06b6d4',
  emerald: '#10b981',
  gray: '#64748b',
  green: '#22c55e',
  indigo: '#6366f1',
  orange: '#f97316',
  pink: '#ec4899',
  purple: '#a855f7',
  red: '#ef4444',
  slate: '#64748b',
  teal: '#14b8a6',
  violet: '#8b5cf6',
};

const humanizeNodeType = (type: string | undefined): string => {
  if (!type) return 'Node';
  const cleaned = type.startsWith('pkg:') ? type.split(':').slice(2).join(':') || type : type;
  return cleaned
    .split(/[_-]+/)
    .filter(Boolean)
    .map((w) => w.charAt(0).toUpperCase() + w.slice(1))
    .join(' ');
};

/** What is said of something in a step that is too big to be saved with the flow (utils/savedGraph.ts). */
const notKeptWords = (lost: NotKept, nodes: readonly Node[]): string => {
  const node = nodes.find((n) => n.id === lost.nodeId);
  const step = `“${node ? stepName(node) : lost.type}”`;
  return lost.field === 'fileContent'
    ? `The file in ${step} is too big to be saved with the flow (about 3 MB is the most). It is there until you leave this flow: pick it again after that.`
    : `The text in ${step} is too long to be saved with the flow (about 4 million characters is the most). It is there until you leave this flow: shorten it, or read it from a file.`;
};

const miniMapNodeColor = (node: Node): string => {
  const data = node.data as { __definition?: { color?: string }; color?: string } | undefined;
  const rawColor = data?.__definition?.color || (node.type === 'group' ? data?.color : undefined);
  if (typeof rawColor === 'string' && rawColor) {
    const base = rawColor.toLowerCase().split('-')[0];
    if (SWATCH_HEX[base]) return SWATCH_HEX[base];
  }
  if (node.type?.startsWith('pkg:')) return '#d946ef';
  switch (node.type) {
    case 'input_text': return SWATCH_HEX.green;
    case 'input_file':
    case 'input_folder': return '#84cc16';
    case 'input_video': return SWATCH_HEX.blue;
    case 'input_audio': return SWATCH_HEX.violet;
    case 'ai_llm':
    case 'agent_task':
    case 'service_call': return SWATCH_HEX.purple;
    case 'logic_block':
    case 'condition':
    case 'loop_start':
    case 'loop_end':
    case 'subflow': return SWATCH_HEX.indigo;
    case 'browser_request':
    case 'browser_session':
    case 'browser_extract':
    case 'browser_control':
    case 'memory':
    case 'database': return SWATCH_HEX.cyan;
    case 'template':
    case 'text_chunker':
    case 'text_split':
    case 'regex_extract':
    case 'json_parse': return SWATCH_HEX.amber;
    case 'image_gen':
    case 'image_combiner':
    case 'image_resize':
    case 'image_upscale':
    case 'background_removal': return SWATCH_HEX.pink;
    case 'image_view': return SWATCH_HEX.indigo;
    case 'image_save':
    case 'file_read':
    case 'file_write':
    case 'file_list':
    case 'terminal_session':
    case 'terminal_run': return SWATCH_HEX.teal;
    case 'video_gen':
    case 'video_append':
    case 'video_pip':
    case 'video_frame_extractor':
    case 'video_avatar':
    case 'video_save': return SWATCH_HEX.blue;
    case 'text_to_speech':
    case 'speech_to_text':
    case 'music_gen':
    case 'sound_effect':
    case 'audio_mixer':
    case 'audio_append':
    case 'audio_save': return SWATCH_HEX.violet;
    case 'model_3d': return SWATCH_HEX.orange;
    case 'macro':
    case 'macro_input':
    case 'macro_output': return '#d946ef';
    case 'output': return SWATCH_HEX.emerald;
    default: return SWATCH_HEX.slate;
  }
};

/**
 * The builder's own width (the canvas and its side panels, without the flows
 * rail or OAIY's sidebar) decides how the side panels behave, not the
 * window's: the same 1440px window leaves the canvas far less room beside the
 * web editor's sidebar than in OAIY's window.
 *
 * Under COMPACT_WIDTH the panels start closed and only one side is open at a
 * time; under NARROW_WIDTH a panel lies over the canvas's edge instead of
 * pushing it, so the canvas keeps its width. Under PALETTE_DOCK_WIDTH (about a
 * 1500px window beside the flows rail) the palette alone lies over the canvas's
 * left edge: docked, it took 300 of the canvas's pixels and moved the flow
 * each time it opened.
 */
const COMPACT_WIDTH = 1100;
const NARROW_WIDTH = 640;
const PALETTE_DOCK_WIDTH = 1250;
/** The palette's width (`.oaiy-side`), over the canvas where it lies over it. */
const PALETTE_WIDTH = 300;
/** A first guess before the builder is measured (it is, before the first paint). */
const isCompactNow = (): boolean => typeof window !== 'undefined' && window.innerWidth < 1240;

// Per-panel open state on a wide window, persisted across reloads.
const loadBoolPref = (key: string, fallback: boolean): boolean => {
  try {
    const raw = localStorage.getItem(key);
    if (raw === 'true') return true;
    if (raw === 'false') return false;
  } catch { /* SSR/private-mode — fall through */ }
  return fallback;
};
const saveBoolPref = (key: string, val: boolean): void => {
  try { localStorage.setItem(key, val ? 'true' : 'false'); } catch { /* ignore quota */ }
};

// Props for integrated mode (with OAIYApp)
interface OAIYBuilderProps {
  initialGraph?: WorkflowGraph;
  onGraphChange?: (graph: WorkflowGraph) => void;
  onMarkUntrusted?: (flowId?: string) => void;
  availableFlows?: Flow[];
  /** Package macros (higher priority than project macros for execution) */
  packageMacros?: Flow[];
  llmEndpoints?: LLMEndpoint[];
  projectConstants?: ProjectConstant[];
  projectSettings?: ProjectSettings;
  onUpdateSettings?: (updates: Partial<ProjectSettings>) => void;
  // Flow identification for job queue
  flowId?: string;
  flowName?: string;
  /** Whether this flow is a macro */
  isMacro?: boolean;
  /** Whether this macro has been modified from original */
  isMacroModified?: boolean;
  /** Save macro changes callback */
  onSaveMacro?: () => void;
  /** Revert macro to original callback */
  onRevertMacro?: () => void;
  /** Run macro callback - opens the macro runner modal */
  onRunMacro?: () => void;
  /** Why this flow runs restricted, if it does (lib/restricted.ts) */
  restriction?: Restriction | null;
  /** The person trusts this flow (they are asked first, here) */
  onTrustFlow?: () => void;
  /** Open another flow of the project */
  onOpenFlow?: (flowId: string) => void;
  /** Bring the canvas up, where another section of the editor is over it */
  onShowCanvas?: () => void;
  /** Create a new reusable macro flow from selected nodes */
  onCreateMacro?: (flow: Flow) => void;
  /**
   * False while another section of the editor (Data, Queue, Settings…) is
   * showing over the canvas: it stays mounted, but keys meant for that page
   * (Backspace in a list, Ctrl+Shift+R) must not reach the flow.
   */
  active?: boolean;
  // Toast notifications
  onShowToast?: (message: string, type?: 'success' | 'error' | 'info' | 'warning', duration?: number, action?: { label: string; onClick: () => void }, key?: string) => void;
  // Package mode props
  packageMode?: {
    manifest: OAIYPackageManifest;
    flow: Flow;
    sourcePath: string;
  } | null;
  /**
   * Granted-permission subset captured at trust-confirm time. Forwarded
   * into the JobManager submit call so the runtime applies the
   * fail-closed permission gate to package flows. `null` means trusted
   * local flow (no gate).
   */
  packagePermissionContext?: {
    packageId: string;
    grantedPermissions: string[];
    packageTrustLevel: 'untrusted' | 'trusted' | 'verified' | 'blocked';
  } | null;
  onLoadPackage?: () => void;
  onClosePackage?: () => void;
  onReloadPackage?: () => void;
  // Package nodes for the node palette
  activePackageId?: string | null;
  packageNodes?: PackageNodeInfo[];
  /** Settings → Services (the palette's Services category offers it). */
  onAddService?: () => void;
  /** The welcome wizard (likewise, where no service is set up yet). */
  onOpenWizard?: () => void;
}

export default function OAIYBuilder({
  initialGraph,
  onGraphChange,
  onMarkUntrusted,
  availableFlows = [],
  llmEndpoints = [],
  projectConstants = [],
  projectSettings,
  onUpdateSettings,
  flowId = 'default',
  flowName = 'Untitled Flow',
  isMacro = false,
  isMacroModified = false,
  onSaveMacro,
  onRevertMacro,
  onRunMacro,
  onCreateMacro,
  restriction = null,
  onTrustFlow,
  onOpenFlow,
  onShowCanvas,
  active = true,
  onShowToast,
  packageMode,
  packagePermissionContext,
  onLoadPackage,
  onClosePackage,
  onReloadPackage,
  activePackageId,
  packageNodes,
  onAddService,
  onOpenWizard,
}: OAIYBuilderProps = {}) {
  // Dynamic node types from registry - updated when plugins register new components
  const [nodeTypesVersion, setNodeTypesVersion] = useState(() => getRegistryVersion());
  const nodeTypes = useMemo(() => {
    const types = getNodeTypes();
    const pkgNodes = Object.keys(types).filter(k => k.startsWith('pkg:'));
    if (pkgNodes.length > 0) {
      logger.debug(`nodeTypes includes ${pkgNodes.length} package nodes`, { packageNodes: pkgNodes });
    }
    // (a node of a kind with no component: drawn saying which kind it is, components/OAIYBuilder/UnknownNode.tsx)
    return { ...types, default: UnknownNode };
  }, [nodeTypesVersion]);

  // Poll for registry changes (plugins may load after component mounts).
  // The 10s cap is an ABSOLUTE deadline from mount: a functional state update
  // + empty deps mean a version bump no longer re-runs this effect (which
  // previously restarted both the interval and the stop-timer, so the cap
  // never fired while nodes kept registering and polling ran unbounded).
  useEffect(() => {
    const deadline = Date.now() + 10000;
    const checkRegistry = () => {
      const currentVersion = getRegistryVersion();
      setNodeTypesVersion((prev) => (currentVersion !== prev ? currentVersion : prev));
      if (Date.now() >= deadline) clearInterval(interval);
    };

    // Check immediately and then periodically until the deadline.
    const interval = setInterval(checkRegistry, 100);
    checkRegistry();

    return () => clearInterval(interval);
  }, []);

  // ComfyUI workflow dialog state (rendered here to escape React Flow transform context)
  const [comfyWorkflowDialogState, setComfyWorkflowDialogState] = useState<{
    nodeId: string;
    analysis: ComfyUIAnalysis;
    fileName: string;
  } | null>(null);

  // Handle ComfyUI workflow dialog open (called from ImageGenNode)
  const handleOpenComfyWorkflowDialog = useCallback((nodeId: string, analysis: ComfyUIAnalysis, fileName: string) => {
    setComfyWorkflowDialogState({ nodeId, analysis, fileName });
  }, []);

  // Keyboard shortcut for package reload (Ctrl+Shift+R)
  useEffect(() => {
    if (!packageMode || !onReloadPackage || !active) return;

    const handleKeyDown = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.shiftKey && e.key === 'R') {
        e.preventDefault();
        onReloadPackage();
      }
    };

    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [packageMode, onReloadPackage, active]);


  const {
    nodes,
    edges,
    setNodes,
    setEdges,
    onNodesChange,
    onEdgesChange,
    onConnect: onConnectBase,
    onReconnect,
    addNode,
    updateNodeData,
    deleteSelected,
    copySelected,
    pasteClipboard,
    duplicateSelected,
    hasClipboard,
    autoLayout,
    getWorkflowGraph,
  } = useWorkflow({
    flowId,
    availableFlows,
    initialGraph,
    onGraphChange,
    // (it runs with what it has, here and now; the saved flow, which OAIY's Agent runs too, does not have it)
    onNotKept: (fields) => {
      for (const lost of fields) onShowToast?.(notKeptWords(lost, nodesRef.current), 'warning', 0, undefined, `not-kept:${lost.nodeId}:${lost.field}`);
    },
    onMarkUntrusted,
    projectSettings,
    onUpdateSettings,
  });

  // Undo and redo (⌘Z, ⇧⌘Z): a delete offers its undo as it happens, as nothing asks before it.
  const { undo: undoBase, redo: redoBase, canUndo, canRedo } = useUndoHistory({
    nodes,
    edges,
    setNodes,
    setEdges,
    onRemoved: (count) =>
      onShowToast?.(`Deleted ${count} node${count === 1 ? '' : 's'}`, 'info', 6000, { label: 'Undo', onClick: () => undoRef.current() }),
  });
  // What had the focus is gone after a delete, an undo or a redo of the step it was in (or a menu's item with its menu):
  // the focus then went to the page, and the next key, ⌘Z among them, to nothing. The builder takes it instead.
  const builderRef = useRef<HTMLDivElement>(null);
  const keepFocus = useCallback(() => {
    requestAnimationFrame(() => {
      const at = document.activeElement;
      if (!at || at === document.body || (at instanceof HTMLButtonElement && at.disabled)) builderRef.current?.focus({ preventScroll: true });
    });
  }, []);
  const undo = useCallback(() => { undoBase(); keepFocus(); }, [undoBase, keepFocus]);
  const redo = useCallback(() => { redoBase(); keepFocus(); }, [redoBase, keepFocus]);
  const undoRef = useRef(undo);
  undoRef.current = undo;
  const handleDeleteSelected = useCallback(() => { deleteSelected(); keepFocus(); }, [deleteSelected, keepFocus]);

  // Ref to hold quick connect close function (set after hook initialization)
  const quickConnectCloseRef = useRef<(() => void) | null>(null);

  // Wrap onConnect to also close quick connect popup when a connection is made
  const onConnect = useCallback((connection: Parameters<typeof onConnectBase>[0]) => {
    onConnectBase(connection);
    // Close quick connect popup if open
    quickConnectCloseRef.current?.();
  }, [onConnectBase]);

  // Reject connections whose source/target handles declare incompatible
  // types (e.g., wiring a text source into a service's `image` input).
  // Re-built per render so the validator always sees the current nodes
  // — `isValidConnection` only fires during a drag, so the closure cost
  // is bounded to user interaction.
  const isValidConnection = useMemo(
    () => makeIsValidConnection(nodes, edges),
    [nodes, edges],
  );

  const askTrust = useTrustFlow();

  // Workflow execution hook - manages job submission, running, stopping, and completion
  const {
    isRunning,
    isWaiting,
    logs,
    showRunModal,
    showServiceDialog,
    flowTransitioning,
    failure,
    runWorkflow,
    stopWorkflow,
    clearLogs,
    closeRunModal,
    confirmRunModal: handleRunModalConfirm,
    closeServiceDialog,
    proceedAfterServiceDialog,
    finishFlowTransition,
  } = useWorkflowExecution({
    flowId,
    flowName,
    isMacro,
    nodes,
    edges,
    getWorkflowGraph,
    setNodes,
    updateNodeData,
    onShowToast,
    hasInputNodes,
    packageMode,
    packagePermissionContext,
    onShowLog: () => showLogRef.current?.(),
    onShowStep: (nodeId) => showStepRef.current?.(nodeId),
    restriction,
    onTrustFlow: onTrustFlow ? () => void askTrust({ name: flowName }, onTrustFlow) : undefined,
    onOpenFlow,
  });
  /** Goes to a step (set below, with the canvas and its panels). */
  const showStepRef = useRef<((nodeId: string) => void) | null>(null);
  /** Opens the log (set below, where the panels are). */
  const showLogRef = useRef<(() => void) | null>(null);

  // Cards kept clear of one another as they grow (lib/respace.ts): while a run fills them in, or just after (its results
  // arrive as it ends), and when they are opened, one by its chevron or all at once (Expand), and for a moment after (a
  // code editor in one loads, and it grows again). Folded again (one, or Compact), the cards they pushed go back. Not a
  // card measured as the flow opens, nor one that changes size by itself at another time.
  //
  // Every card measured in one go is taken at once, each against where the others are by then. The push was only made
  // during a run, card by card against where every card had been before any of them moved, and only downwards: Expand
  // left the cards of a flow of several columns over one another and over the next column until Tidy was pressed.
  const growthUntilRef = useRef(0);
  useEffect(() => {
    if (isRunning) growthUntilRef.current = Number.POSITIVE_INFINITY;
    else if (growthUntilRef.current === Number.POSITIVE_INFINITY) growthUntilRef.current = Date.now() + 4000;
  }, [isRunning]);
  const nodesRef = useRef(nodes);
  nodesRef.current = nodes;
  const respacerRef = useRef<Respacer | null>(null);
  const handleNodesChange = useCallback((changes: NodeChange[]) => {
    onNodesChange(changes);
    const sizes = new Map<string, { width: number; height: number }>();
    for (const change of changes) if (change.type === 'dimensions' && change.dimensions) sizes.set(change.id, change.dimensions);
    if (!sizes.size) return;
    const respacer = (respacerRef.current ??= new Respacer());
    const now = Date.now();
    const cards = nodesRef.current.map((n) => ({ id: n.id, parentId: n.parentId, position: n.position, measured: n.measured, folded: (n.data as { _collapsed?: boolean })._collapsed !== false }));
    const moves = respacer.measured(cards, sizes, now, now <= growthUntilRef.current);
    if (moves.size) setNodes((nds) => nds.map((n) => (moves.has(n.id) ? { ...n, position: { ...moves.get(n.id)! } } : n)));
  }, [onNodesChange, setNodes]);

  // Calculate selected nodes for multi-selection display
  const selectedNodes = useMemo(() => nodes.filter(n => n.selected), [nodes]);

  // Reference for reactFlowInstance (needed by flow transition effect)
  const reactFlowWrapper = useRef<HTMLDivElement>(null);
  const reactFlowInstance = useRef<{
    screenToFlowPosition: (position: { x: number; y: number }) => { x: number; y: number };
    getViewport: () => { x: number; y: number; zoom: number };
    setViewport: (viewport: Viewport, options?: { duration?: number }) => void;
    fitView: (options?: { padding?: FitViewOptions['padding']; duration?: number; maxZoom?: number; nodes?: Array<{ id: string }> }) => void;
  } | null>(null);
  // What lies over the canvas, for fitting the flow in view clear of it: the map in its top-right corner (while it is
  // shown), the zoom buttons in its bottom-left and the toolbar along its foot. A fraction of the canvas (0.2) put the first nodes under the map. Kept in a
  // ref (set below, where the map's state is known) for the fits made before it.
  const fitPaddingRef = useRef<FitViewOptions['padding']>(0.2);
  /** How much of the canvas's left edge the palette lies over (set below, where that is known). */
  const overRef = useRef(0);

  // A flow as it opens: all of it in view, where that is at a size its cards can be read; a flow too wide for that
  // (an example of a dozen steps in a row) from its start, as many of its first steps as fit at that size (the map,
  // and Fit View, show the rest). The whole of it was a strip of thumbnails nothing on could be read.
  const fitOnOpen = useCallback((instance: NonNullable<typeof reactFlowInstance.current>) => {
    const READABLE_ZOOM = 0.6;
    const all = nodesRef.current.filter((n) => !n.parentId);
    const width = reactFlowWrapper.current?.clientWidth ?? 0;
    const pad = fitPaddingRef.current;
    const sides = typeof pad === 'object' && pad ? parseFloat(String((pad as { left?: unknown }).left ?? 0)) + parseFloat(String((pad as { right?: unknown }).right ?? 0)) : 0;
    if (all.length > 1 && width > 0) {
      const right = (n: Node) => n.position.x + (n.measured?.width ?? 230);
      const start = Math.min(...all.map((n) => n.position.x));
      const span = (width - (Number.isFinite(sides) ? sides : 0)) / READABLE_ZOOM;
      if (Math.max(...all.map(right)) - start > span) {
        const first = all.filter((n) => right(n) <= start + span);
        if (first.length) {
          instance.fitView({ padding: pad, duration: 0, maxZoom: 1, nodes: first.map((n) => ({ id: n.id })) });
          return;
        }
      }
    }
    instance.fitView({ padding: pad, duration: 0, maxZoom: 1 });
  }, []);

  // Clear transitioning state once nodes are ready (after a microtask to ensure render)
  // This effect must come AFTER useWorkflow since it depends on 'nodes'
  useEffect(() => {
    if (flowTransitioning && nodes.length >= 0) {
      // Use double RAF to ensure:
      // 1. First RAF: nodes are rendered in DOM
      // 2. Second RAF: fitView is applied, then show canvas
      let innerRaf = 0;
      const rafId = requestAnimationFrame(() => {
        // Fit view to new nodes before showing
        if (reactFlowInstance.current) {
          fitOnOpen(reactFlowInstance.current);
        }
        // Second RAF ensures fitView is painted before revealing
        innerRaf = requestAnimationFrame(() => {
          finishFlowTransition();
        });
      });
      // Cancel BOTH frames on cleanup so the inner one can't fire finishFlowTransition
      // after the deps change / unmount (OAIYBuilder remounts on flow switch).
      return () => {
        cancelAnimationFrame(rafId);
        cancelAnimationFrame(innerRaf);
      };
    }
  }, [flowTransitioning, nodes, finishFlowTransition, fitOnOpen]);

  // The canvas's two side panels, one family: the node palette on the left,
  // and the inspector on the right (the selected node's properties above the
  // execution log). On a wide window they are docked and the inspector
  // remembers whether it was open; the palette opens with an empty flow, and a
  // flow with nodes opens without it. Below the xl width (1240px: Tailwind's xl
  // and the shell's rail rule) they start closed and only one side is open at
  // a time, so the canvas keeps its room; under 760px a panel lies over the
  // canvas's edge. The toolbar at the foot of the canvas opens and closes all
  // three.
  const [builderWidth, setBuilderWidth] = useState(0);
  const compact = builderWidth > 0 ? builderWidth < COMPACT_WIDTH : isCompactNow();
  const narrow = builderWidth > 0 && builderWidth < NARROW_WIDTH;
  // (the palette over the canvas's left edge, the rest docked)
  const paletteOver = !narrow && builderWidth > 0 && builderWidth < PALETTE_DOCK_WIDTH;
  const [paletteOpen, setPaletteOpen] = useState<boolean>(() => !isCompactNow() && (initialGraph?.nodes?.length ?? 0) === 0);
  const [propsOpen, setPropsOpen] = useState<boolean>(() => !isCompactNow() && loadBoolPref('oaiy.ui.propertiesVisible', true));
  const [logOpen, setLogOpen] = useState<boolean>(() => !isCompactNow() && loadBoolPref('oaiy.ui.logPanelVisible', true));
  // Measured before the first paint: a compact builder opens with its panels
  // closed, a wide one as it was left.
  useLayoutEffect(() => {
    const el = builderRef.current;
    if (!el) return;
    const w = el.getBoundingClientRect().width;
    setBuilderWidth(w);
    if (w > 0) {
      const wide = w >= COMPACT_WIDTH;
      const isNarrow = w < NARROW_WIDTH;
      // An empty flow's first step is a node, so it opens with the palette on wide/medium
      // viewports; on narrow/mobile viewports keep the canvas unobstructed until Nodes is tapped.
      const empty = nodes.length === 0;
      setPaletteOpen(empty && !isNarrow);
      setPropsOpen(wide && loadBoolPref('oaiy.ui.propertiesVisible', true));
      setLogOpen(wide && loadBoolPref('oaiy.ui.logPanelVisible', true));
    }
    if (typeof ResizeObserver === 'undefined') return;
    const ro = new ResizeObserver((entries) => setBuilderWidth(entries[0]?.contentRect.width ?? 0));
    ro.observe(el);
    return () => ro.disconnect();
    // Once, when the flow opens (the builder remounts per flow).
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);
  // Growing narrow with both sides open (the rail opened, the window
  // shrank): the palette gives way, so one side is open at a time.
  useEffect(() => {
    if (compact && paletteOpen && (propsOpen || logOpen)) setPaletteOpen(false);
    // Only on crossing into compact, not on every toggle (the toggles keep it true).
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [compact]);
  const setPalette = useCallback((open: boolean) => {
    setPaletteOpen(open);
    if (compact && open) { setPropsOpen(false); setLogOpen(false); }
  }, [compact]);
  const setProps = useCallback((open: boolean) => {
    setPropsOpen(open);
    if (compact) {
      if (open) setPaletteOpen(false);
    } else {
      saveBoolPref('oaiy.ui.propertiesVisible', open);
    }
  }, [compact]);
  const setLog = useCallback((open: boolean) => {
    setLogOpen(open);
    if (compact) {
      if (open) setPaletteOpen(false);
    } else {
      saveBoolPref('oaiy.ui.logPanelVisible', open);
    }
  }, [compact]);
  showLogRef.current = () => { onShowCanvas?.(); setLog(true); };
  // To one step: chosen, in view, and its Properties open.
  showStepRef.current = (nodeId) => {
    onShowCanvas?.();
    setNodes((nds) => nds.map((n) => (!!n.selected === (n.id === nodeId) ? n : { ...n, selected: n.id === nodeId })));
    setEdges((eds) => eds.map((e) => (e.selected ? { ...e, selected: false } : e)));
    setProps(true);
    requestAnimationFrame(() => requestAnimationFrame(() => reactFlowInstance.current?.fitView({ nodes: [{ id: nodeId }], padding: fitPaddingRef.current, duration: 300, maxZoom: 1 })));
  };
  const showFailedStep = useMemo(() => (failure ? () => showStepRef.current?.(failure.nodeId) : undefined), [failure]);
  const [contextMenu, setContextMenu] = useState<{ x: number; y: number } | null>(null);
  const [showMiniMap, setShowMiniMap] = useState(true); // Toggle minimap visibility
  // The canvas's own width: the map gives way to the toolbar when it is
  // narrow, and the toolbar drops its words when narrower still.
  const [canvasWidth, setCanvasWidth] = useState(0);

  // Get module nodes for quick-connect filtering
  const { nodes: moduleNodes } = useModuleNodes();

  // Quick-connect hook for drag-to-create node functionality
  const {
    quickConnectState,
    quickConnectCompatibleNodes,
    quickConnectHandlePosition,
    handleConnectStart,
    handleConnectEnd,
    handleQuickConnectClose,
    handleQuickConnectNodeSelect,
    onViewportChange: onQuickConnectViewportChange,
    setSearchQuery: setQuickConnectSearchQuery,
  } = useQuickConnect({
    nodes,
    moduleNodes,
    addNode,
    onConnect,
    reactFlowInstance,
  });

  // Keep quick connect close ref in sync with the hook's close function
  useEffect(() => {
    quickConnectCloseRef.current = handleQuickConnectClose;
  }, [handleQuickConnectClose]);

  // Use stable handlers to avoid recreating functions on each render
  const handlers = useStableHandlers(updateNodeData);

  // Laid out, then the whole flow in view (once React Flow has the new positions).
  const layOut = useCallback((direction: 'LR' | 'TB') => {
    autoLayout(direction);
    setContextMenu(null);
    requestAnimationFrame(() => requestAnimationFrame(() => reactFlowInstance.current?.fitView({ padding: fitPaddingRef.current, duration: 300, maxZoom: 1 })));
  }, [autoLayout]);
  const handleAutoLayoutHorizontal = useCallback(() => layOut('LR'), [layOut]);
  const handleAutoLayoutVertical = useCallback(() => layOut('TB'), [layOut]);

  // Node grouping hook
  const {
    handleGroupSelected: groupSelectedBase,
    handleUngroupSelected: ungroupSelectedBase,
  } = useNodeGrouping({ nodes, setNodes, onShowToast });

  // Wrap handlers to also close context menu
  const handleGroupSelected = useCallback(() => {
    groupSelectedBase();
    setContextMenu(null);
  }, [groupSelectedBase]);

  const handleUngroupSelected = useCallback(() => {
    ungroupSelectedBase();
    setContextMenu(null);
  }, [ungroupSelectedBase]);

  // Collapse/Expand all nodes — single batched setNodes pass instead of a
  // per-node updateNodeData forEach (each call ran its own O(N) setNodes,
  // making this O(N^2)).
  const handleCollapseAll = useCallback(() => {
    setNodes((nds) => nds.map((n) => ({ ...n, data: { ...n.data, _collapsed: true } })));
    setContextMenu(null);
  }, [setNodes]);

  // (a node never opened or closed is compact: the cards' default)
  const allCollapsed = nodes.length > 0 && nodes.every((n) => (n.data as { _collapsed?: boolean })._collapsed !== false);

  const handleExpandAll = useCallback(() => {
    setNodes((nds) => nds.map((n) => ({ ...n, data: { ...n.data, _collapsed: false } })));
    setContextMenu(null);
  }, [setNodes]);

  // Context menu handler for right-click on canvas
  const handlePaneContextMenu = useCallback((event: MouseEvent | React.MouseEvent) => {
    event.preventDefault();
    setContextMenu({ x: event.clientX, y: event.clientY });
  }, []);

  // On a step or a wire: it is what the menu is for, so it is selected first (one already selected keeps the rest of the
  // selection with it). In a text field on a card the browser's own menu opens, with its Copy and Paste.
  const handleItemContextMenu = useCallback((event: React.MouseEvent, item: { id: string; selected?: boolean }) => {
    if (isTextTarget(event.target as Element)) return;
    handlePaneContextMenu(event);
    if (item.selected) return;
    setNodes((nds) => nds.map((n) => (!!n.selected === (n.id === item.id) ? n : { ...n, selected: n.id === item.id })));
    setEdges((eds) => eds.map((e) => (!!e.selected === (e.id === item.id) ? e : { ...e, selected: e.id === item.id })));
  }, [handlePaneContextMenu, setNodes, setEdges]);

  // Kept as the canvas click hook: the floating workflow menu it used to
  // close is gone, and nothing else opens on canvas click today.
  const handleCanvasClick = useCallback(() => {}, []);

  // Handle clicking on the pane (background) to deselect nodes and close menus
  const handlePaneClick = useCallback(() => {
    if (contextMenu) setContextMenu(null);
  }, [contextMenu]);

  // Handle edge click to select it
  const handleEdgeClick = useCallback(
    (_event: React.MouseEvent, edge: Edge) => {
      // Toggle selection on the clicked edge
      onEdgesChange([
        {
          id: edge.id,
          type: 'select',
          selected: !edge.selected,
        },
      ]);
    },
    [onEdgesChange]
  );

  // Wrap nodes with stable onChange handlers - handlers object is stable
  // so this only re-runs when nodes array changes
  // During flow transition, mark nodes as hidden to prevent visible jump
  //
  // Per-id data cache: rebuilding the ~160-field `data` object for EVERY node
  // on every `nodes` change gives each node a fresh `data` identity, defeating
  // the React.memo on the node components — a drag (which only mutates
  // `node.position`) would otherwise re-render every node. We cache the built
  // `data` keyed by node id and reuse it unless THAT node's own `node.data`
  // reference changed, `flowTransitioning` flipped, or any shared dependency
  // changed since the last build.
  const nodeDataCacheRef = useRef<Map<string, {
    dataKey: unknown;
    flowTransitioning: boolean;
    sharedKey: NodeDataSharedKey;
    data: Record<string, unknown>;
  }>>(new Map());
  const nodesWithHandlers = useMemo(() => {
    const cache = nodeDataCacheRef.current;
    // Shared dependencies — if any of these change identity, every node's data
    // must be rebuilt (they're spread into every node's data object).
    const sharedKey: NodeDataSharedKey = { handlers, availableFlows, llmEndpoints, projectConstants, projectSettings, onShowToast, handleOpenComfyWorkflowDialog };
    const liveIds = new Set<string>();
    const result = nodes.map((node: Node) => {
      liveIds.add(node.id);
      const cached = cache.get(node.id);
      if (
        cached &&
        cached.dataKey === node.data &&
        cached.flowTransitioning === flowTransitioning &&
        cached.sharedKey.handlers === sharedKey.handlers &&
        cached.sharedKey.availableFlows === sharedKey.availableFlows &&
        cached.sharedKey.llmEndpoints === sharedKey.llmEndpoints &&
        cached.sharedKey.projectConstants === sharedKey.projectConstants &&
        cached.sharedKey.projectSettings === sharedKey.projectSettings &&
        cached.sharedKey.onShowToast === sharedKey.onShowToast &&
        cached.sharedKey.handleOpenComfyWorkflowDialog === sharedKey.handleOpenComfyWorkflowDialog
      ) {
        // Reuse the cached data object so its identity stays stable; only the
        // node wrapper (position etc.) is fresh from React Flow.
        return { ...node, hidden: flowTransitioning, data: cached.data };
      }
      const data = buildNodeData(node);
      cache.set(node.id, { dataKey: node.data, flowTransitioning, sharedKey, data });
      return { ...node, hidden: flowTransitioning, data };
    });
    // Evict cache entries for nodes that no longer exist.
    for (const id of cache.keys()) {
      if (!liveIds.has(id)) cache.delete(id);
    }
    return result;

    // The per-node data object builder. Extracted so the cache-hit path can
    // skip it entirely.
    function buildNodeData(node: Node): Record<string, unknown> {
      // SECURITY: never attach host-wide secrets/context (projectConstants,
      // projectSettings, llmEndpoints, availableFlows) onto package custom nodes.
      // Wire only minimal safe update callbacks for GenericNode + SandboxedCustomNodeUI.
      if (typeof node.type === 'string' && node.type.startsWith('pkg:')) {
        return {
          ...node.data,
          onChange: handlers.onChange(node.id),
          onCollapsedChange: handlers.onCollapsedChange(node.id),
          onDataChange: (updates: Record<string, unknown>) => {
            const clean = sanitizeSandboxUpdates(updates);
            if (clean) updateNodeData(node.id, clean);
          },
        };
      }
      return {
        ...node.data,
        // Use stable handlers bound to node.id
        onChange: handlers.onChange(node.id),
        onFileLoad: handlers.onFileLoad(node.id),
        onModelChange: handlers.onModelChange(node.id),
        onSystemPromptChange: handlers.onSystemPromptChange(node.id),
        onEndpointChange: handlers.onEndpointChange(node.id),
        onApiKeyChange: handlers.onApiKeyChange(node.id),
        onHeadersChange: handlers.onHeadersChange(node.id),
        onImageFormatChange: handlers.onImageFormatChange(node.id),
        onRequestFormatChange: handlers.onRequestFormatChange(node.id),
        onEnableThinkingChange: handlers.onEnableThinkingChange(node.id),
        onContextLengthChange: handlers.onContextLengthChange(node.id),
        onMaxTokensChange: handlers.onMaxTokensChange(node.id),
        onCodeChange: handlers.onCodeChange(node.id),
        onMethodChange: handlers.onMethodChange(node.id),
        onUrlChange: handlers.onUrlChange(node.id),
        onBodyChange: handlers.onBodyChange(node.id),
        onKeyChange: handlers.onKeyChange(node.id),
        onModeChange: handlers.onModeChange(node.id),
        onDefaultValueChange: handlers.onDefaultValueChange(node.id),
        onLabelChange: handlers.onLabelChange(node.id),
        onShowToast: onShowToast,
        onNegativePromptChange: handlers.onNegativePromptChange(node.id),
        onSeedChange: handlers.onSeedChange(node.id),
        onWorkflowTemplateChange: handlers.onWorkflowTemplateChange(node.id),
        onFilenameChange: handlers.onFilenameChange(node.id),
        onFormatChange: handlers.onFormatChange(node.id),
        onInputCountChange: handlers.onInputCountChange(node.id),
        onTemplateChange: handlers.onTemplateChange(node.id),
        onInputNamesChange: handlers.onInputNamesChange(node.id),
        onIterationsChange: handlers.onIterationsChange(node.id),
        onLoopModeChange: handlers.onLoopModeChange(node.id),
        onLoopNameChange: handlers.onLoopNameChange(node.id),
        // Loop End handlers
        onStopConditionChange: handlers.onStopConditionChange(node.id),
        onStopValueChange: handlers.onStopValueChange(node.id),
        onStopFieldChange: handlers.onStopFieldChange(node.id),
        onOperatorChange: handlers.onOperatorChange(node.id),
        onCompareValueChange: handlers.onCompareValueChange(node.id),
        // Subflow node specific
        onFlowSelect: handlers.onFlowSelect(node.id),
        onInputMappingsChange: handlers.onInputMappingsChange(node.id),
        availableFlows: availableFlows,
        // Endpoint selection for AI LLM nodes
        onEndpointIdChange: handlers.onEndpointIdChange(node.id),
        llmEndpoints: llmEndpoints,
        // Provider and API key constant handlers
        onProviderChange: handlers.onProviderChange(node.id),
        onApiKeyConstantChange: handlers.onApiKeyConstantChange(node.id),
        // Project constants and settings (for defaults and autocomplete)
        projectConstants: projectConstants,
        projectSettings: projectSettings,
        // Image gen specific
        onApiFormatChange: handlers.onApiFormatChange(node.id),
        onSizeChange: handlers.onSizeChange(node.id),
        onQualityChange: handlers.onQualityChange(node.id),
        onOutputFormatChange: handlers.onOutputFormatChange(node.id),
        onBackgroundChange: handlers.onBackgroundChange(node.id),
        onAspectRatioChange: handlers.onAspectRatioChange(node.id),
        // Browser Session handlers
        onBrowserProfileChange: handlers.onBrowserProfileChange(node.id),
        onSessionModeChange: handlers.onSessionModeChange(node.id),
        onCustomUserAgentChange: handlers.onCustomUserAgentChange(node.id),
        onCustomHeadersChange: handlers.onCustomHeadersChange(node.id),
        onInitialCookiesChange: handlers.onInitialCookiesChange(node.id),
        onViewportWidthChange: handlers.onViewportWidthChange(node.id),
        onViewportHeightChange: handlers.onViewportHeightChange(node.id),
        // Browser Request handlers
        onBodyTypeChange: handlers.onBodyTypeChange(node.id),
        onResponseFormatChange: handlers.onResponseFormatChange(node.id),
        onFollowRedirectsChange: handlers.onFollowRedirectsChange(node.id),
        onMaxRedirectsChange: handlers.onMaxRedirectsChange(node.id),
        onWaitForSelectorChange: handlers.onWaitForSelectorChange(node.id),
        onWaitTimeoutChange: handlers.onWaitTimeoutChange(node.id),
        // Browser Extract handlers
        onExtractionTypeChange: handlers.onExtractionTypeChange(node.id),
        onSelectorChange: handlers.onSelectorChange(node.id),
        onPatternChange: handlers.onPatternChange(node.id),
        onExtractTargetChange: handlers.onExtractTargetChange(node.id),
        onAttributeNameChange: handlers.onAttributeNameChange(node.id),
        onMaxLengthChange: handlers.onMaxLengthChange(node.id),
        // Browser Control handlers
        onActionChange: handlers.onActionChange(node.id),
        onValueChange: handlers.onValueChange(node.id),
        onScrollDirectionChange: handlers.onScrollDirectionChange(node.id),
        onScrollAmountChange: handlers.onScrollAmountChange(node.id),
        // Database handlers
        onOperationChange: handlers.onOperationChange(node.id),
        onStorageTypeChange: handlers.onStorageTypeChange(node.id),
        onCollectionNameChange: handlers.onCollectionNameChange(node.id),
        onFilterJsonChange: handlers.onFilterJsonChange(node.id),
        onTableNameChange: handlers.onTableNameChange(node.id),
        onWhereClauseChange: handlers.onWhereClauseChange(node.id),
        onRawSqlChange: handlers.onRawSqlChange(node.id),
        onLimitChange: handlers.onLimitChange(node.id),
        onAutoCreateTableChange: handlers.onAutoCreateTableChange(node.id),
        onTableSchemaChange: handlers.onTableSchemaChange(node.id),
        onColumnMappingsChange: handlers.onColumnMappingsChange(node.id),
        // Text-to-Speech handlers
        onVoiceChange: handlers.onVoiceChange(node.id),
        onCustomSpeakerIdChange: handlers.onCustomSpeakerIdChange(node.id),
        onSpeedChange: handlers.onSpeedChange(node.id),
        // Collapsible node handlers
        onCollapsedChange: handlers.onCollapsedChange(node.id),
        // Folder Input handlers
        onPathChange: handlers.onPathChange(node.id),
        onRecursiveChange: handlers.onRecursiveChange(node.id),
        onIncludePatternsChange: handlers.onIncludePatternsChange(node.id),
        onExcludePatternsChange: handlers.onExcludePatternsChange(node.id),
        onMaxFilesChange: handlers.onMaxFilesChange(node.id),
        onBrowse: handlers.onBrowse(node.id),
        // File Read handlers
        onReadAsChange: handlers.onReadAsChange(node.id),
        onCsvHasHeaderChange: handlers.onCsvHasHeaderChange(node.id),
        // Text Chunker handlers
        onChunkSizeChange: handlers.onChunkSizeChange(node.id),
        onOverlapChange: handlers.onOverlapChange(node.id),
        // Video Frame Extractor handlers
        onIntervalSecondsChange: handlers.onIntervalSecondsChange(node.id),
        onStartTimeChange: handlers.onStartTimeChange(node.id),
        onEndTimeChange: handlers.onEndTimeChange(node.id),
        onMaxFramesChange: handlers.onMaxFramesChange(node.id),
        onBatchSizeChange: handlers.onBatchSizeChange(node.id),
        // Video Input handlers
        onVideoLoad: handlers.onVideoLoad(node.id),
        // File Write handlers
        onTargetPathChange: handlers.onTargetPathChange(node.id),
        onFilenamePatternChange: handlers.onFilenamePatternChange(node.id),
        onContentTypeChange: handlers.onContentTypeChange(node.id),
        onCreateDirectoriesChange: handlers.onCreateDirectoriesChange(node.id),
        onBrowseFolder: handlers.onBrowseFolder(node.id),
        // Vectorize node handlers
        onOutputPathChange: handlers.onOutputPathChange(node.id),
        onColorCountChange: handlers.onColorCountChange(node.id),
        onSmoothnessChange: handlers.onSmoothnessChange(node.id),
        onMinAreaChange: handlers.onMinAreaChange(node.id),
        onRemoveBackgroundChange: handlers.onRemoveBackgroundChange(node.id),
        onOptimizeChange: handlers.onOptimizeChange(node.id),
        // ComfyUI workflow handlers
        onComfyWorkflowChange: handlers.onComfyWorkflowChange(node.id),
        onComfyWorkflowNameChange: handlers.onComfyWorkflowNameChange(node.id),
        onComfyPrimaryPromptNodeIdChange: handlers.onComfyPrimaryPromptNodeIdChange(node.id),
        onComfyImageInputNodeIdsChange: handlers.onComfyImageInputNodeIdsChange(node.id),
        onComfyImageInputConfigsChange: handlers.onComfyImageInputConfigsChange(node.id),
        onComfySeedModeChange: handlers.onComfySeedModeChange(node.id),
        onComfyFixedSeedChange: handlers.onComfyFixedSeedChange(node.id),
        // Video parameter handlers
        onComfyFrameCountNodeIdChange: handlers.onComfyFrameCountNodeIdChange(node.id),
        onComfyFrameCountChange: handlers.onComfyFrameCountChange(node.id),
        onComfyResolutionNodeIdChange: handlers.onComfyResolutionNodeIdChange(node.id),
        onComfyWidthChange: handlers.onComfyWidthChange(node.id),
        onComfyHeightChange: handlers.onComfyHeightChange(node.id),
        onComfyFrameRateNodeIdChange: handlers.onComfyFrameRateNodeIdChange(node.id),
        onComfyFrameRateChange: handlers.onComfyFrameRateChange(node.id),
        // Wan2GP handlers
        onWan2gpModelChange: handlers.onWan2gpModelChange(node.id),
        onWan2gpStepsChange: handlers.onWan2gpStepsChange(node.id),
        onWan2gpDurationChange: handlers.onWan2gpDurationChange(node.id),
        onWan2gpVramChange: handlers.onWan2gpVramChange(node.id),
        onWan2gpSeedChange: handlers.onWan2gpSeedChange(node.id),
        onWan2gpRandomSeedChange: handlers.onWan2gpRandomSeedChange(node.id),
        onWan2gpResolutionChange: handlers.onWan2gpResolutionChange(node.id),
        onWan2gpSamplerChange: handlers.onWan2gpSamplerChange(node.id),
        // Dynamic image input count
        onImageInputCountChange: handlers.onImageInputCountChange(node.id),
        // mmproj path picker (AI LLM node, Internal mode)
        onMmprojPathChange: handlers.onMmprojPathChange(node.id),
        // ComfyUI workflow dialog opener (opens dialog at OAIYBuilder level to escape transform context)
        onOpenComfyWorkflowDialog: (analysis: ComfyUIAnalysis, fileName: string) => handleOpenComfyWorkflowDialog(node.id, analysis, fileName),
      };
    }
  }, [nodes, handlers, updateNodeData, availableFlows, llmEndpoints, projectConstants, projectSettings, handleOpenComfyWorkflowDialog, onShowToast, flowTransitioning]);

  // Make all edges selectable and use custom edge type
  // Also filter to only show edges with valid source and target nodes (prevents flicker during flow loading)
  // During flow transition, return empty array to completely hide edges until nodes are positioned
  const edgesWithOptions = useMemo(() => {
    // Hide all edges during flow transition to prevent flicker
    if (flowTransitioning) {
      return [];
    }
    const nodeIds = new Set(nodes.map(n => n.id));
    return edges
      .filter((edge: Edge) => nodeIds.has(edge.source) && nodeIds.has(edge.target))
      .map((edge: Edge) => ({
        ...edge,
        type: 'selectable',
        selectable: true,
        deletable: true,
        focusable: true,
      }));
  }, [edges, nodes, flowTransitioning]);

  // Calculate smart pan bounds based on node positions
  // This limits panning to the area where nodes exist plus generous padding
  const translateExtent = useMemo((): [[number, number], [number, number]] => {
    if (nodes.length === 0) {
      // Default bounds when no nodes - allow reasonable movement
      return [[-2000, -2000], [2000, 2000]];
    }

    // Calculate bounding box of all nodes
    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    for (const node of nodes) {
      const x = node.position.x;
      const y = node.position.y;
      // Estimate node size (most nodes are ~300x200)
      const width = (node.measured?.width ?? node.width ?? 300);
      const height = (node.measured?.height ?? node.height ?? 200);

      minX = Math.min(minX, x);
      minY = Math.min(minY, y);
      maxX = Math.max(maxX, x + width);
      maxY = Math.max(maxY, y + height);
    }

    // Add very generous padding (3000px) around the node bounds
    // This allows plenty of space to pan and add new nodes while preventing infinite scrolling
    const padding = 3000;
    return [
      [minX - padding, minY - padding],
      [maxX + padding, maxY + padding]
    ];
  }, [nodes]);

  // Store viewport to persist zoom level across flow switches
  // Using a ref so it persists across re-renders and flow changes
  const savedViewportRef = useRef<Viewport | null>(null);
  const hasInitializedViewport = useRef(false);

  // Track viewport changes to save the current zoom/pan state
  const handleViewportChange = useCallback((viewport: Viewport) => {
    savedViewportRef.current = viewport;
    // Notify quick connect hook of viewport changes to update handle position
    onQuickConnectViewportChange();
  }, [onQuickConnectViewportChange]);

  // Reset hasInitializedViewport when flow changes so we can set viewport on first load
  useEffect(() => {
    hasInitializedViewport.current = false;
  }, [flowId]);

  // Edge scrolling - pan when mouse moves near edges of the canvas
  useEdgeScrolling({
    wrapperRef: reactFlowWrapper,
    reactFlowInstance,
    translateExtent,
  });

  // Cascade offset for click-to-add so successive palette clicks don't stack
  // every node at the exact viewport centre (hiding the earlier ones). Drag
  // -from-palette is unaffected — it drops at the cursor. Wraps every 8 to stay
  // near the centre.
  const clickAddOffsetRef = useRef(0);

  // Handle adding node from palette click
  const handleAddNode = useCallback(
    (type: NodeType) => {
      // Add at center of viewport
      if (reactFlowInstance.current) {
        // screenToFlowPosition already accounts for pan AND zoom, so use its result
        // directly. Subtracting the viewport translation again (a screen-pixel value
        // from a flow coordinate) misplaced every palette-click node after any pan —
        // matching the correct pattern already used by handleAddNodeAtPosition/Macro.
        // (the middle of the canvas seen: beside the palette, where it lies over the canvas's left edge)
        const bounds = reactFlowWrapper.current?.getBoundingClientRect();
        const over = overRef.current;
        const position = reactFlowInstance.current.screenToFlowPosition({
          x: bounds ? bounds.left + over + (bounds.width - over) / 2 : window.innerWidth / 2,
          y: bounds ? bounds.top + bounds.height / 2 : window.innerHeight / 2,
        });
        // Where it lands: the middle of the canvas seen, or, with a node already there, the first free place to
        // its right (a flow reads left to right), then a row down, as far as the canvas seen goes. Clicked nodes
        // used to cascade diagonally, 36 px apart, each lying over most of the one before, and had to be dragged
        // apart before anything could be read or wired. With no free place in view, the cascade is what is left.
        const W = 280, H = 170, GAP = 28;
        const taken = nodesRef.current.filter((n) => !n.parentId).map((n) => ({ x: n.position.x, y: n.position.y, w: n.measured?.width ?? W, h: n.measured?.height ?? H }));
        const free = (x: number, y: number) => !taken.some((t) => x < t.x + t.w + GAP && x + W + GAP > t.x && y < t.y + t.h + GAP && y + H + GAP > t.y);
        const end = bounds ? reactFlowInstance.current.screenToFlowPosition({ x: bounds.right, y: bounds.bottom }) : { x: position.x + 640, y: position.y + 400 };
        let spot: { x: number; y: number } | null = null;
        for (let y = position.y - 64; !spot && y + H <= end.y; y += H + GAP) {
          for (let x = position.x - 128; !spot && x + W <= end.x; x += W + GAP) if (free(x, y)) spot = { x, y };
        }
        const k = (clickAddOffsetRef.current++ % 8) * 36;
        addNode(type, spot ?? { x: position.x - 128 + k, y: position.y - 64 + k });
      } else {
        addNode(type);
      }
    },
    [addNode]
  );

  // Whether what was dragged from the palette was let go on the canvas, and not on something over it
  const landsOnCanvas = useCallback((x: number, y: number) => {
    const canvas = reactFlowWrapper.current;
    return !!canvas && dropsOnCanvas({ x, y }, canvas.getBoundingClientRect(), overRef.current) && canvas.contains(document.elementFromPoint(x, y));
  }, []);

  // Handle adding node at specific screen position (from drag and drop)
  const handleAddNodeAtPosition = useCallback(
    (type: NodeType, screenX: number, screenY: number) => {
      if (!landsOnCanvas(screenX, screenY)) return;
      if (reactFlowInstance.current) {
        const position = reactFlowInstance.current.screenToFlowPosition({
          x: screenX,
          y: screenY,
        });
        addNode(type, position);
      } else {
        addNode(type);
      }
    },
    [addNode, landsOnCanvas]
  );

  // Filter macros from available flows
  const macros = useMemo(() => {
    return availableFlows.filter(flow => flow.isMacro);
  }, [availableFlows]);

  // Handle adding macro from palette click
  const handleAddMacro = useCallback(
    (macroData: MacroNodeData) => {
      const extraData = {
        _macroWorkflowId: macroData._macroWorkflowId,
        _macroName: macroData._macroName,
        _macroInputs: macroData._macroInputs,
        _macroOutputs: macroData._macroOutputs,
      };

      if (reactFlowInstance.current) {
        // (the middle of the canvas seen: beside the palette, where it lies over the canvas's left edge)
        const bounds = reactFlowWrapper.current?.getBoundingClientRect();
        const over = overRef.current;
        const position = reactFlowInstance.current.screenToFlowPosition({
          x: bounds ? bounds.left + over + (bounds.width - over) / 2 : window.innerWidth / 2,
          y: bounds ? bounds.top + bounds.height / 2 : window.innerHeight / 2,
        });
        addNode('macro' as NodeType, { x: position.x - 128, y: position.y - 64 }, extraData);
      } else {
        addNode('macro' as NodeType, undefined, extraData);
      }
    },
    [addNode]
  );

  // Handle adding macro at specific screen position (from drag and drop)
  const handleAddMacroAtPosition = useCallback(
    (macroData: MacroNodeData, screenX: number, screenY: number) => {
      if (!landsOnCanvas(screenX, screenY)) return;
      const extraData = {
        _macroWorkflowId: macroData._macroWorkflowId,
        _macroName: macroData._macroName,
        _macroInputs: macroData._macroInputs,
        _macroOutputs: macroData._macroOutputs,
      };

      if (reactFlowInstance.current) {
        const position = reactFlowInstance.current.screenToFlowPosition({
          x: screenX,
          y: screenY,
        });
        addNode('macro' as NodeType, position, extraData);
      } else {
        addNode('macro' as NodeType, undefined, extraData);
      }
    },
    [addNode, landsOnCanvas]
  );

  const handleDuplicateSelected = useCallback(() => {
    if (!duplicateSelected()) onShowToast?.('Select a step to duplicate it', 'info');
    keepFocus();
  }, [duplicateSelected, onShowToast, keepFocus]);

  // Keyboard shortcuts (the list the person reads is lib/shortcuts.ts: keep the two together)
  // Run: ⌘Enter, from a text field too, so a prompt can be changed and tried without the mouse. (Not from a dialog
  // opened here: it is drawn outside the builder, and its keys come up to it all the same.)
  const onRunKey = useCallback(
    (event: React.KeyboardEvent): boolean => {
      if (!(event.ctrlKey || event.metaKey) || event.key !== 'Enter' || !active || event.repeat || event.nativeEvent.isComposing || event.defaultPrevented || !event.currentTarget.contains(event.target as globalThis.Node)) return false;
      event.preventDefault();
      if (isMacro) onRunMacro?.();
      else if (nodes.length > 0 && !isRunning && !isWaiting) void runWorkflow();
      return true;
    },
    [active, isMacro, onRunMacro, nodes.length, isRunning, isWaiting, runWorkflow],
  );
  // (a code editor takes these keys for a new line in the code, and lets nobody after it have them: heard before it is)
  const onKeyDownCapture = useCallback(
    (event: React.KeyboardEvent) => {
      if ((event.target as HTMLElement).closest('.monaco-editor') && onRunKey(event)) event.stopPropagation();
    },
    [onRunKey],
  );
  const onKeyDown = useCallback(
    (event: React.KeyboardEvent) => {
      if (onRunKey(event)) return;

      // Don't handle shortcuts when typing in inputs, textareas, or contenteditable elements
      const target = event.target as HTMLElement;
      const isEditing =
        target.tagName === 'INPUT' ||
        target.tagName === 'TEXTAREA' ||
        target.tagName === 'SELECT' ||
        target.isContentEditable ||
        target.closest('.monaco-editor'); // Monaco editor

      if (isEditing || !active) {
        return;
      }

      const key = event.key.toLowerCase();

      // Undo / Redo: ⌘Z, ⇧⌘Z (Ctrl+Z, Ctrl+Shift+Z or Ctrl+Y elsewhere). A text field's own undo is its own (above).
      if ((event.ctrlKey || event.metaKey) && key === 'z') {
        event.preventDefault();
        if (event.shiftKey) redo();
        else undo();
        return;
      }
      if (event.ctrlKey && !event.metaKey && key === 'y') {
        event.preventDefault();
        redo();
        return;
      }

      // Copy, paste, select all, group and delete are the canvas's on the canvas alone (the builder itself counts:
      // it has the focus after a click on an empty part of the canvas): text selected in the Log or the Properties
      // panel keeps its own behaviour.
      const onCanvas = isCanvasTarget(target, event.currentTarget);
      const textSelected = (window.getSelection()?.toString() ?? '').length > 0;
      if ((event.ctrlKey || event.metaKey) && ['c', 'v', 'a'].includes(key) && (!onCanvas || textSelected)) {
        return;
      }

      // Copy: Ctrl+C / Cmd+C
      if ((event.ctrlKey || event.metaKey) && key === 'c') {
        event.preventDefault();
        if (!copySelected() && nodes.some((n) => n.selected)) {
          onShowToast?.('Not copied: this browser’s storage is full or unavailable', 'error');
        }
        return;
      }

      // Paste: Ctrl+V / Cmd+V
      if ((event.ctrlKey || event.metaKey) && key === 'v') {
        event.preventDefault();
        // Get mouse position relative to the flow canvas for paste location
        // If we don't have a good position, paste with default offset
        pasteClipboard();
        return;
      }

      // Duplicate: Ctrl+D / Cmd+D (canvas only)
      if ((event.ctrlKey || event.metaKey) && key === 'd') {
        if (!onCanvas) return;
        event.preventDefault();
        handleDuplicateSelected();
        return;
      }

      // Select All: Ctrl+A / Cmd+A
      if ((event.ctrlKey || event.metaKey) && key === 'a') {
        event.preventDefault();
        setNodes((nds) => nds.map((n) => ({ ...n, selected: true })));
        setEdges((eds) => eds.map((e) => ({ ...e, selected: true })));
        return;
      }

      // Group: Ctrl+G / Cmd+G (canvas only)
      if ((event.ctrlKey || event.metaKey) && key === 'g') {
        if (!onCanvas) return;
        event.preventDefault();
        handleGroupSelected();
        return;
      }

      // Delete / Backspace (canvas only; React Flow's own deleteKeyCode is disabled so Backspace isn't double-handled)
      if (event.key === 'Delete' || event.key === 'Backspace') {
        if (!onCanvas) return;
        event.preventDefault();
        handleDeleteSelected();
      }
    },
    [active, handleDeleteSelected, handleDuplicateSelected, copySelected, pasteClipboard, setNodes, setEdges, handleGroupSelected, nodes, onShowToast, undo, redo, onRunKey]
  );

  // Handle ComfyUI workflow dialog confirmation
  const handleComfyWorkflowDialogConfirm = useCallback((config: ComfyUIWorkflowConfig) => {
    if (comfyWorkflowDialogState) {
      const { nodeId, fileName } = comfyWorkflowDialogState;
      updateNodeData(nodeId, {
        comfyWorkflow: config.workflowJson,
        comfyWorkflowName: fileName,
        comfyPrimaryPromptNodeId: config.primaryPromptNodeId,
        comfyImageInputNodeIds: config.imageInputNodeIds,
        comfyImageInputConfigs: config.imageInputConfigs,
        comfyAllImageNodeIds: config.allImageNodeIds, // All image nodes for bypassing unselected ones
        comfySeedMode: config.seedMode,
        comfyFixedSeed: config.fixedSeed,
      });
      setComfyWorkflowDialogState(null);
    }
  }, [comfyWorkflowDialogState, updateNodeData]);

  // Handle ComfyUI workflow dialog cancel
  const handleComfyWorkflowDialogCancel = useCallback(() => {
    setComfyWorkflowDialogState(null);
  }, []);

  // Multi-select batch action: convert selection to a macro
  const [macroAnalysis, setMacroAnalysis] = useState<SelectionAnalysis | null>(null);

  const handleOpenMakeMacro = useCallback(() => {
    if (selectedNodes.length < 2) return;
    const graphNodes: GraphNode[] = nodes.map((n) => ({
      id: n.id,
      type: (n.type || 'default') as NodeType,
      position: n.position,
      data: n.data as Record<string, unknown>,
    }));
    const graphEdges: GraphEdge[] = edges.map((e) => ({
      id: e.id,
      source: e.source,
      target: e.target,
      sourceHandle: e.sourceHandle ?? undefined,
      targetHandle: e.targetHandle ?? undefined,
    }));
    const analysis = analyzeSelection(
      graphNodes,
      graphEdges,
      selectedNodes.map((n) => n.id),
    );
    setMacroAnalysis(analysis);
  }, [nodes, edges, selectedNodes]);

  const handleConfirmMakeMacro = useCallback((options: MacroConversionOptions) => {
    if (!macroAnalysis || !onCreateMacro) {
      setMacroAnalysis(null);
      return;
    }
    const macroId = `user-macro-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
    const result = convertSelectionToMacro(
      macroAnalysis,
      macroId,
      options.name,
      options.inputNames,
      options.outputNames,
    );
    const now = new Date().toISOString();
    const macroInputs = result.macroInputNodes.map((n) => ({
      id: n.id,
      name: String(n.data.name || 'input'),
      type: String(n.data.inputType || 'any'),
      required: Boolean(n.data.required),
      defaultValue: n.data.defaultValue ? String(n.data.defaultValue) : undefined,
    }));
    const macroOutputs = result.macroOutputNodes.map((n) => ({
      id: n.id,
      name: String(n.data.name || 'output'),
      type: String(n.data.outputType || 'any'),
    }));
    onCreateMacro({
      id: macroId,
      name: options.name,
      description: options.description || undefined,
      isMacro: true,
      tags: ['user-created'],
      createdAt: now,
      updatedAt: now,
      graph: {
        nodes: [...result.macroInputNodes, ...result.macroNodes, ...result.macroOutputNodes],
        edges: result.macroEdges,
      },
      macroMetadata: { inputs: macroInputs, outputs: macroOutputs },
    });
    const removeNodeIds = new Set(result.nodesToRemove);
    const removeEdgeIds = new Set(result.edgesToRemove);
    const replacementNode: Node = {
      id: result.macroNode.id,
      type: result.macroNode.type,
      position: result.macroNode.position ?? { x: 0, y: 0 },
      data: result.macroNode.data,
      selected: true,
    };
    const addedEdges: Edge[] = result.parentEdges.map((e, idx) => ({
      id: e.id || `edge-${e.source}-${e.target}-${idx}`,
      source: e.source,
      target: e.target,
      sourceHandle: e.sourceHandle ?? null,
      targetHandle: e.targetHandle ?? null,
    }));
    setNodes((nds) => [...nds.filter((n) => !removeNodeIds.has(n.id)).map((n) => ({ ...n, selected: false })), replacementNode]);
    setEdges((eds) => [...eds.filter((e) => !removeEdgeIds.has(e.id)), ...addedEdges]);
    setMacroAnalysis(null);
    onShowToast?.(`Created macro "${options.name}"`, 'success');
  }, [macroAnalysis, onCreateMacro, setNodes, setEdges, onShowToast]);

  // Watch the canvas's width (the side panels and the window both change it).
  useEffect(() => {
    const el = reactFlowWrapper.current;
    if (!el || typeof ResizeObserver === 'undefined') return;
    const ro = new ResizeObserver((entries) => setCanvasWidth(entries[0]?.contentRect.width ?? 0));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  // The toolbar's width, and where the zoom buttons end (from the canvas's left): where the two meet, the zoom buttons
  // stand above the toolbar instead of under it (a narrow canvas, the palette open beside it).
  const toolbarRef = useRef<HTMLDivElement>(null);
  const [toolbarWidth, setToolbarWidth] = useState(0);
  const [controlsWidth, setControlsWidth] = useState(0);
  useEffect(() => {
    const bar = toolbarRef.current;
    const wrap = reactFlowWrapper.current;
    if (!bar || !wrap || typeof ResizeObserver === 'undefined') return;
    const measure = () => {
      setToolbarWidth(bar.getBoundingClientRect().width);
      const controls = wrap.querySelector('.react-flow__controls');
      if (controls) setControlsWidth(controls.getBoundingClientRect().width);
    };
    measure();
    const ro = new ResizeObserver(measure);
    ro.observe(bar);
    ro.observe(wrap);
    return () => ro.disconnect();
  }, []);

  // Drawn over the canvas's foot: the map only while there is room beside the toolbar.
  const mapRoom = nodes.length > 0 && (canvasWidth === 0 || canvasWidth >= 520);
  const mapShown = mapRoom && showMiniMap;
  // (the palette over the canvas's left edge: the canvas seen beside it)
  const over = paletteOver && paletteOpen ? PALETTE_WIDTH : 0;
  overRef.current = over;
  fitPaddingRef.current = { top: mapShown ? '140px' : '32px', right: '32px', bottom: '88px', left: `${64 + over}px` };
  const fitViewOptions = useMemo(() => ({ padding: fitPaddingRef.current, maxZoom: 1 }), [mapShown, over]); // eslint-disable-line react-hooks/exhaustive-deps
  const inspectorOpen = propsOpen || logOpen;
  // The toolbar drops its words where, with them (about 530px), it would cover the zoom buttons at the canvas's
  // corner, and where a panel lies over the canvas (the toolbar moves to the side left clear, about 300px of it: with
  // its words it ran off the window).
  const tightToolbar = (canvasWidth > 0 && canvasWidth - over < 650) || (narrow && (paletteOpen || inspectorOpen));
  // Where the toolbar's left edge is (centred on the canvas seen; beside a panel lying over a narrow canvas, at the side
  // left clear), where the zoom buttons end (15px in from the canvas's corner, or from the palette lying over it), and
  // whether the two meet: the zoom buttons stand above the toolbar then (only their height changes, so this does not
  // change with it). At 900px with the palette open the toolbar lay over them.
  const toolbarLeft = narrow && paletteOpen ? canvasWidth - 10 - toolbarWidth : narrow && inspectorOpen ? 58 : over + (canvasWidth - over - toolbarWidth) / 2;
  const controlsRight = over + 15 + controlsWidth;
  const liftControls = canvasWidth > 0 && toolbarWidth > 0 && controlsWidth > 0 && toolbarLeft < controlsRight + 8;

  return (
    <div
      ref={builderRef}
      className={`oaiy-builder${narrow ? ' narrow' : ''}${paletteOver ? ' palette-over' : ''}${paletteOpen ? ' left-open' : ''}${propsOpen || logOpen ? ' right-open' : ''}`}
      onKeyDown={onKeyDown}
      onKeyDownCapture={onKeyDownCapture}
      tabIndex={0}
    >
      {/* Left: the node palette, docked beside the canvas. */}
      {paletteOpen && (
        <NodePalette
          onAddNode={handleAddNode}
          onAddNodeAtPosition={handleAddNodeAtPosition}
          onClose={() => setPalette(false)}
          closeOnAdd={narrow}
          macros={macros}
          onAddMacro={handleAddMacro}
          onAddMacroAtPosition={handleAddMacroAtPosition}
          activePackageId={activePackageId}
          packageNodes={packageNodes}
          onAddService={onAddService}
          onOpenWizard={onOpenWizard}
        />
      )}

      {/* Center - Canvas */}
      <div
        ref={reactFlowWrapper}
        className={`relative h-full min-w-0 flex-1${liftControls ? ' lift-controls' : ''}`}
        onClick={handleCanvasClick}
        onContextMenu={(e) => { if (!isTextTarget(e.target as Element)) e.preventDefault(); }}
      >
        {/* Loading overlay for flow transitions */}
        {flowTransitioning && (
          <div className="oaiy-canvas-busy">
            <div>
              <span className="oaiy-spinner" aria-hidden="true" />
              <span>Opening {flowName}…</span>
            </div>
          </div>
        )}

        <ReactFlow
          nodes={nodesWithHandlers}
          edges={edgesWithOptions}
          onNodesChange={handleNodesChange}
          onEdgesChange={onEdgesChange}
          onConnect={onConnect}
          onReconnect={onReconnect}
          isValidConnection={isValidConnection}
          onEdgeClick={handleEdgeClick}
          onInit={(instance) => {
            reactFlowInstance.current = instance;
            // Restore saved viewport or fit view on first load
            if (!hasInitializedViewport.current) {
              hasInitializedViewport.current = true;
              if (savedViewportRef.current) {
                // Restore the saved viewport (preserves zoom level)
                instance.setViewport(savedViewportRef.current, { duration: 0 });
              } else if (nodes.length > 0) {
                // First time: the flow in view, at a size it can be read by (fitOnOpen)
                fitOnOpen(instance);
              } else {
                // Fitting empty bounds can zoom to the maximum before the first node exists.
                instance.setViewport({ x: 0, y: 0, zoom: 1 }, { duration: 0 });
              }
            }
            // Clear transitioning state after viewport is set - use RAF to ensure paint
            if (flowTransitioning) {
              requestAnimationFrame(() => finishFlowTransition());
            }
          }}
          onViewportChange={handleViewportChange}
          nodeTypes={nodeTypes}
          edgeTypes={edgeTypes}
          className={`touch-manipulation transition-opacity duration-100 ${flowTransitioning ? 'opacity-0' : 'opacity-100'}`}
          style={CANVAS_STYLE}
          defaultEdgeOptions={DEFAULT_EDGE_OPTIONS}
          edgesReconnectable
          connectOnClick={true}
          connectionLineStyle={CONNECTION_LINE_STYLE}
          connectionLineComponent={TypedConnectionLine}
          proOptions={PRO_OPTIONS}
          onPaneClick={handlePaneClick}
          onPaneContextMenu={handlePaneContextMenu}
          onNodeContextMenu={handleItemContextMenu}
          onEdgeContextMenu={handleItemContextMenu}
          onSelectionContextMenu={handlePaneContextMenu}
          onConnectStart={handleConnectStart}
          onConnectEnd={handleConnectEnd}
          // Both Delete and Backspace are handled by OAIYBuilder's onKeyDown (gated on
          // `active && onCanvas`, cascading group children and cleaning edge state), so
          // disable React Flow's own Backspace listener to prevent double-handling.
          deleteKeyCode={null}
          // Navigation: scroll wheel zooms, left/middle/right-drag to pan
          panOnScroll={false}
          panOnDrag
          zoomOnPinch
          zoomOnScroll
          zoomActivationKeyCode={null}
          preventScrolling
          // Multi-select: Ctrl+drag creates selection box (overrides pan when Ctrl held); on a Mac, where Ctrl-click
          // is a right click, Shift+drag draws the box and ⌘-click adds to the selection
          selectionOnDrag
          selectionKeyCode={isMac ? 'Shift' : 'Control'}
          multiSelectionKeyCode={isMac ? 'Meta' : 'Control'}
          elementsSelectable
          selectNodesOnDrag={false}
          // Auto-pan when dragging nodes or connections near edges
          autoPanOnNodeDrag
          autoPanOnConnect
          autoPanSpeed={8}
          // Require minimum movement before starting drag (prevents accidental drags)
          nodeDragThreshold={3}
          // A wire runs from an output to an input (Loose let an output be wired to an output, which ran nothing);
          // a generous radius snaps a wire let go near a handle onto it.
          connectionMode={ConnectionMode.Strict}
          connectionRadius={36}
          // Zoom settings
          minZoom={0.1}
          maxZoom={2}
        // No pan limits - allow free panning in any direction
        >
          <Background color="currentColor" style={BACKGROUND_STYLE} gap={20} size={1} />
          {/* The toolbar is icons only on a phone. Give the palette an
              explicit label here without intercepting drags on the canvas. */}
          {nodes.length === 0 && !flowTransitioning && (
            <div className="oaiy-canvas-hint">
              <div>
                <p>Add your first node</p>
                {paletteOpen ? (
                  <small>Choose a node from the palette or drag it onto the canvas.</small>
                ) : (
                  <button type="button" className="btn btn-primary pointer-events-auto nopan" onClick={() => setPalette(true)}>
                    <Plus size={14} /> Browse nodes
                  </button>
                )}
              </div>
            </div>
          )}
          <Controls position="bottom-left" fitViewOptions={fitViewOptions} />
          {/* The map, while there is room for it beside the toolbar. */}
          {mapRoom && (
            <div className="oaiy-minimap">
              {showMiniMap ? (
                <>
                  <button
                    type="button"
                    onClick={() => setShowMiniMap(false)}
                    className="oaiy-icon-btn"
                    title="Hide the map"
                    aria-label="Hide the map"
                  >
                    <X size={12} />
                  </button>
                  {/* (the part in view framed: index.css colours the frame) */}
                  <MiniMap nodeColor={miniMapNodeColor} style={MINIMAP_STYLE} maskStrokeWidth={1.5} />
                </>
              ) : (
                <button type="button" onClick={() => setShowMiniMap(true)} className="oaiy-map-toggle" title="Show the map">
                  <MapIcon size={14} /> Map
                </button>
              )}
            </div>
          )}
        </ReactFlow>

        {/* Right-click Context Menu */}
        {contextMenu && (
          <CanvasContextMenu
            position={contextMenu}
            nodes={nodes}
            hasClipboard={hasClipboard()}
            onCopy={() => {
              if (!copySelected()) onShowToast?.('Not copied: this browser’s storage is full or unavailable', 'error');
            }}
            onDuplicate={handleDuplicateSelected}
            onDelete={handleDeleteSelected}
            hasSelectedEdges={edges.some((e) => e.selected)}
            onPaste={pasteClipboard}
            onGroupSelected={handleGroupSelected}
            onUngroupSelected={handleUngroupSelected}
            onAutoLayoutHorizontal={handleAutoLayoutHorizontal}
            onAutoLayoutVertical={handleAutoLayoutVertical}
            onCollapseAll={handleCollapseAll}
            onExpandAll={handleExpandAll}
            onClose={() => { setContextMenu(null); keepFocus(); }}
            screenToFlowPosition={reactFlowInstance.current?.screenToFlowPosition}
            onUndo={undo}
            onRedo={redo}
            canUndo={canUndo}
            canRedo={canRedo}
          />
        )}

        {/* Quick-Connect Popup - shown when a wire is held still for a moment, or let go on the empty canvas */}
        {quickConnectState && (
          <QuickConnectPopup
            state={quickConnectState}
            handlePosition={quickConnectHandlePosition}
            compatibleNodes={quickConnectCompatibleNodes}
            onNodeSelect={handleQuickConnectNodeSelect}
            onClose={handleQuickConnectClose}
            onSearchChange={setQuickConnectSearchQuery}
          />
        )}

        {/* The canvas's toolbar, the same at every width: the palette, the
            properties, Run (or Stop), and the log. A macro's own actions join
            it while one is open. */}
        <div ref={toolbarRef} className={`oaiy-toolbar${tightToolbar ? ' tight' : ''}`} role="toolbar" aria-label="Canvas">
          <button
            type="button"
            onClick={() => setPalette(!paletteOpen)}
            className={`oaiy-tool${paletteOpen ? ' on' : ''}`}
            aria-pressed={paletteOpen}
            aria-label={paletteOpen ? 'Hide the node palette' : 'Show the node palette'}
            title={paletteOpen ? 'Hide the nodes' : 'Add a node: click one, or drag it onto the canvas'}
          >
            <Plus size={16} />
            <span>Nodes</span>
          </button>
          <button
            type="button"
            onClick={() => setProps(!propsOpen)}
            className={`oaiy-tool${propsOpen ? ' on' : ''}`}
            aria-pressed={propsOpen}
            aria-label={propsOpen ? 'Hide the properties' : 'Show the properties'}
            title={selectedNodes.length === 0 ? 'Properties: select a node to set it up' : 'The selected node’s properties'}
          >
            <SlidersHorizontal size={16} />
            <span>Properties</span>
          </button>
          <button
            type="button"
            onClick={handleAutoLayoutHorizontal}
            disabled={nodes.length === 0}
            className="oaiy-tool"
            aria-label="Lay the flow out neatly"
            title="Tidy: lay the flow out neatly, left to right in the order its steps run (right-click the canvas for top to bottom)"
            data-testid="flow-tidy"
          >
            <LayoutGrid size={16} />
            <span>Tidy</span>
          </button>
          <button
            type="button"
            onClick={allCollapsed ? handleExpandAll : handleCollapseAll}
            disabled={nodes.length === 0}
            className="oaiy-tool"
            aria-label={allCollapsed ? 'Show every node’s settings' : 'Make every node compact'}
            title={allCollapsed ? 'Expand every node: their settings on the canvas' : 'Compact every node: their names and connections only'}
          >
            {allCollapsed ? <ChevronsUpDown size={16} /> : <ChevronsDownUp size={16} />}
            <span>{allCollapsed ? 'Expand' : 'Compact'}</span>
          </button>
          <span className="sep" aria-hidden="true" />
          <button
            type="button"
            onClick={undo}
            disabled={!canUndo}
            className="oaiy-tool"
            aria-label="Undo"
            title={`Undo (${shortcut('Z')})`}
          >
            <Undo2 size={15} />
          </button>
          <button
            type="button"
            onClick={redo}
            disabled={!canRedo}
            className="oaiy-tool"
            aria-label="Redo"
            title={`Redo (${shortcut('Z', { shift: true })})`}
          >
            <Redo2 size={15} />
          </button>
          <span className="sep" aria-hidden="true" />

          {isMacro && (
            <span className="oaiy-pill accent" title="This flow is a macro: other flows use it as a node">
              <Layers size={11} /> macro
            </span>
          )}
          {isMacro && isMacroModified && onSaveMacro && (
            <button type="button" onClick={onSaveMacro} className="btn" title="Save the macro's changes" aria-label="Save macro changes">
              <Save size={14} /> Save
            </button>
          )}
          {isMacro && isMacroModified && onRevertMacro && (
            <button type="button" onClick={onRevertMacro} className="btn btn-warning" title="Go back to the original macro" aria-label="Revert to original macro">
              <RotateCcw size={14} /> Revert
            </button>
          )}

          {isRunning ? (
            <button type="button" onClick={stopWorkflow} className="btn btn-danger solid" aria-label="Stop Workflow" title="Stop the flow">
              <Square size={13} fill="currentColor" /> Stop
            </button>
          ) : isWaiting ? (
            <button
              type="button"
              onClick={stopWorkflow}
              className="btn btn-secondary"
              aria-label="Waiting to run: cancel"
              title="Another flow is running: this one starts when it ends. Click to cancel."
            >
              <Loader2 size={13} className="animate-spin" /> Waiting… Cancel
            </button>
          ) : isMacro ? (
            <button
              type="button"
              onClick={onRunMacro}
              disabled={!onRunMacro}
              className="btn btn-primary"
              aria-label="Run Macro"
              title={`Run this macro with inputs of your own (${shortcut('Enter')})`}
            >
              <Play size={13} fill="currentColor" /> Run macro
            </button>
          ) : (
            <button
              type="button"
              onClick={runWorkflow}
              disabled={nodes.length === 0}
              className="btn btn-primary"
              aria-label={nodes.length === 0 ? 'Run the flow (it has no nodes yet)' : 'Run the flow'}
              title={nodes.length === 0 ? 'Add at least one node before running' : `Run the flow (${shortcut('Enter')})`}
            >
              <Play size={13} fill="currentColor" /> Run
            </button>
          )}

          <span className="sep" aria-hidden="true" />
          <button
            type="button"
            onClick={() => setLog(!logOpen)}
            className={`oaiy-tool${logOpen ? ' on' : ''}`}
            aria-pressed={logOpen}
            aria-label={logOpen ? 'Hide the log' : 'Show the log'}
            title="The execution log"
          >
            <ScrollText size={16} />
            <span>Log</span>
            {logs.length > 0 && !logOpen && <em>{logs.length > 99 ? '99+' : logs.length}</em>}
          </button>
        </div>

        {/* A package's flow: which package, and its reload and close. */}
        {packageMode && (
          <div className="oaiy-canvas-banner">
            <PackageIcon size={14} />
            <span>{packageMode.manifest.name}</span>
            <small>v{packageMode.manifest.version}</small>
            {onReloadPackage && (
              <button type="button" onClick={onReloadPackage} className="oaiy-icon-btn sm" title={`Reload package (${shortcut('R', { shift: true })})`} aria-label="Reload package">
                <RefreshCw size={13} />
              </button>
            )}
            {onClosePackage && (
              <button type="button" onClick={onClosePackage} className="oaiy-icon-btn sm" title="Close package" aria-label="Close package">
                <X size={13} />
              </button>
            )}
          </div>
        )}
      </div>

      {/* Right: the inspector, the palette's sibling — the selected node's
          properties above the execution log. */}
      {inspectorOpen && (
        <aside className="oaiy-side right" aria-label="Inspector">
          <div className="oaiy-side-split">
            {propsOpen && (
              <section className="grow">
                <div className="oaiy-side-head">
                  <h2>
                    Properties
                    {selectedNodes.length > 1 && <small>{selectedNodes.length} selected</small>}
                  </h2>
                  <div className="oaiy-side-tools">
                    <button type="button" onClick={() => setProps(false)} className="oaiy-icon-btn" title="Hide the properties" aria-label="Hide the properties">
                      <X size={15} />
                    </button>
                  </div>
                </div>
                <div className="oaiy-side-body">
                  {selectedNodes.length > 1 ? (
                    <div className="flex flex-col gap-3 p-3">
                      <div className="grid grid-cols-2 gap-1.5" role="group" aria-label="Selection actions">
                        <button
                          type="button"
                          onClick={handleGroupSelected}
                          className="btn btn-sm justify-center"
                          title={`Group selected nodes (${shortcut('G')})`}
                        >
                          <Group size={13} /> Group
                        </button>
                        {onCreateMacro && !isMacro && (
                          <button
                            type="button"
                            onClick={handleOpenMakeMacro}
                            className="btn btn-sm justify-center"
                            title="Extract selected nodes into a reusable macro"
                          >
                            <Layers size={13} /> Make Macro
                          </button>
                        )}
                        <button
                          type="button"
                          onClick={handleDuplicateSelected}
                          className="btn btn-sm justify-center"
                          title={`Duplicate selected nodes (${shortcut('D')})`}
                        >
                          <Copy size={13} /> Duplicate
                        </button>
                        <button
                          type="button"
                          onClick={handleDeleteSelected}
                          className="btn btn-danger btn-sm justify-center"
                          title="Delete selected nodes (Delete)"
                        >
                          <Trash2 size={13} /> Delete
                        </button>
                      </div>
                      <p className="oaiy-help faint px-1">Pick one node below to edit its properties.</p>
                      <ul className="m-0 flex list-none flex-col gap-1 p-0">
                        {selectedNodes.map((node) => {
                          const def = node.data.__definition as { name?: string; color?: string; icon?: string } | undefined;
                          const customLabel = typeof node.data.label === 'string' && node.data.label.trim() ? node.data.label.trim() : '';
                          const kindLabel = def?.name || humanizeNodeType(node.type);
                          const displayName = customLabel || kindLabel;
                          const subtitle = customLabel && customLabel !== kindLabel ? kindLabel : humanizeNodeType(node.type);
                          const rawColor = (def?.color || 'slate').toLowerCase().split('-')[0];
                          const nodeColor = SWATCH_CLASS[rawColor] ? rawColor : 'slate';
                          return (
                            <li key={node.id}>
                              <button
                                type="button"
                                className="oaiy-node-item w-full text-left"
                                onClick={() => {
                                  // Deselect all others and select just this one
                                  setNodes(nds => nds.map(n => ({ ...n, selected: n.id === node.id })));
                                }}
                                title={`${displayName} (${node.id})`}
                              >
                                <span className={`h-6 w-1.5 shrink-0 rounded-full ${SWATCH_CLASS[nodeColor] ?? SWATCH_CLASS.slate}`} />
                                <span className="oaiy-node-text">
                                  <strong>{displayName}</strong>
                                  <small>{subtitle}</small>
                                </span>
                              </button>
                            </li>
                          );
                        })}
                      </ul>
                    </div>
                  ) : (
                    <PropertiesPanel
                      selectedNode={selectedNodes[0] || null}
                      updateNodeData={updateNodeData}
                      onDuplicate={handleDuplicateSelected}
                      onDelete={handleDeleteSelected}
                      failure={failure && failure.nodeId === selectedNodes[0]?.id ? failure.error : null}
                      onShowLog={logOpen ? undefined : () => setLog(true)}
                    />
                  )}
                </div>
              </section>
            )}
            {logOpen && (
              <section className={`log${propsOpen ? '' : ' alone'}`}>
                <LogConsole logs={logs} onClear={clearLogs} onClose={() => setLog(false)} onShowFailedStep={showFailedStep} />
              </section>
            )}
          </div>
        </aside>
      )}

      {/* Convert selection to reusable macro dialog */}
      <ConvertToMacroDialog
        isOpen={Boolean(macroAnalysis)}
        analysis={macroAnalysis}
        onConvert={handleConfirmMakeMacro}
        onCancel={() => setMacroAnalysis(null)}
      />

      {/* ComfyUI Workflow Configuration Dialog (rendered here to escape React Flow transform context) */}
      {comfyWorkflowDialogState && (
        <ComfyUIWorkflowDialog
          analysis={comfyWorkflowDialogState.analysis}
          onConfirm={handleComfyWorkflowDialogConfirm}
          onCancel={handleComfyWorkflowDialogCancel}
        />
      )}

      {/* Run workflow modal - review/modify inputs before running */}
      <RunWorkflowModal
        isOpen={showRunModal}
        nodes={nodes}
        onRun={handleRunModalConfirm}
        onCancel={closeRunModal}
      />

      {/* Service startup dialog for package flows */}
      {packageMode && showServiceDialog && (
        <ServiceStartupDialog
          isOpen={showServiceDialog}
          packageId={packageMode.manifest.id}
          manifest={packageMode.manifest}
          sourcePath={packageMode.sourcePath}
          onServicesReady={proceedAfterServiceDialog}
          onCancel={closeServiceDialog}
          onSkip={proceedAfterServiceDialog}
        />
      )}
    </div>
  );
}
