import { memo, useMemo } from 'react';
import { CopyPlus, MousePointerClick, Trash2 } from 'lucide-react';
import type { Node } from '@xyflow/react';
import { PropertyField, shouldShowProperty } from 'oaiy-ui-components/nodes/fields/PropertyField';
import { useNodeNotice } from 'oaiy-ui-components';
import type { NodeDefinition } from 'oaiy-core';
import { BUNDLED_MODULES, getModuleLoader } from 'oaiy-core';
import { getCustomNodeDefinition } from '../../services/customNodeRegistry';
import { getService, listAllServices } from '../../utils/serviceRegistry';
import { listDesktopServices } from '../../lib/desktopServices';
import { CARD_HELP } from '../../lib/nodeHelp';
import { editorRunNotice } from '../../lib/nodeAvailability';
import { currentCaps } from '../../lib/caps';
import { readableError } from '../../lib/readableError';
import { shortcut } from '../../lib/keys';
import { useLoopMode } from '../../hooks/useLoopMode';

import { SWATCH_CLASS } from './nodeSwatches';

export { SWATCH_CLASS };

interface PropertiesPanelProps {
    selectedNode: Node | null;
    updateNodeData: (id: string, data: Record<string, unknown>) => void;
    /** Duplicate and delete the node shown (it is the one selected). */
    onDuplicate?: () => void;
    onDelete?: () => void;
    /** What the last run said when it failed at this node, and the way to its log. */
    failure?: string | null;
    onShowLog?: () => void;
    className?: string;
}

const PropertiesPanel = memo(({ selectedNode, updateNodeData, onDuplicate, onDelete, failure, onShowLog, className = '' }: PropertiesPanelProps) => {
    // Get definition from node data, or fallback to looking it up in the registry
    // This handles legacy nodes or nodes that lost their definition reference
    // NOTE: Hooks must be called unconditionally before any early returns
    const definition = useMemo((): NodeDefinition | undefined => {
        if (!selectedNode) return undefined;

        if (selectedNode.data.__definition) {
            return selectedNode.data.__definition as NodeDefinition;
        }

        // Fallback lookup in bundled modules
        for (const module of BUNDLED_MODULES) {
            const found = module.nodes.find(n => n.id === selectedNode.type);
            if (found) return found;
        }

        // Fallback lookup in custom node registry (for TypeScript-based embedded nodes)
        if (selectedNode.type) {
            const customDef = getCustomNodeDefinition(selectedNode.type);
            if (customDef) return customDef;

            // Fallback lookup in ModuleLoader (for path-based package nodes)
            const moduleLoader = getModuleLoader();
            const loaderDef = moduleLoader.getNodeDefinition(selectedNode.type);
            if (loaderDef) return loaderDef;
        }

        return undefined;
    }, [selectedNode?.data.__definition, selectedNode?.type, selectedNode]);

    // For a service_call node with a service picked, build a fallback
    // map of `{endpoint, method, headers, bodyTemplate, …}` lifted from
    // the linked service. Properties for which the node's own data is
    // null/undefined fall through to these so the panel shows the
    // service's effective config rather than blanks — matches what
    // happens on the canvas at run time, and lets users see at a
    // glance what a node inherits from its service vs what they've
    // overridden locally.
    //
    // Without this, a node where `service` was set programmatically
    // (e.g. by the WelcomeWizard's starter flow, or by an imported
    // package) shows empty endpoint / method / body fields until the
    // user re-picks the same service from the dropdown — which is
    // exactly the bug we're fixing here.
    const serviceFallbacks = useMemo<Record<string, unknown>>(() => {
        if (selectedNode?.type !== 'service_call') return {};
        const svcId = selectedNode.data.service;
        if (typeof svcId !== 'string' || svcId.length === 0) return {};
        const svc = getService(svcId);
        if (!svc) return {};
        const fb: Record<string, unknown> = {};
        if (svc.endpoint) fb.endpoint = svc.endpoint;
        if (svc.method) fb.method = svc.method;
        // Treat the literal "{}" the same as missing — it's the empty
        // placeholder the service form uses, and falling through to it
        // overwrites real per-node header overrides with nothing.
        if (svc.headers && svc.headers !== '{}') fb.headers = svc.headers;
        if (svc.bodyTemplate) fb.bodyTemplate = svc.bodyTemplate;
        if (svc.responseType) fb.responseType = svc.responseType;
        if (svc.responsePath !== undefined) fb.responsePath = svc.responsePath;
        if (svc.apiKeyConstant) fb.apiKeyConstant = svc.apiKeyConstant;
        if (svc.model) fb.model = svc.model;
        return fb;
    }, [selectedNode]);

    const loopId = selectedNode?.type === 'loop_start' ? selectedNode.id : undefined;
    const loopMode = useLoopMode(loopId, selectedNode?.data.loopMode);

    // Calculate all current values for conditional visibility logic.
    // Resolution order: explicit node-data override → service fallback
    // → property-schema default. Conditional-visibility predicates
    // (e.g. "show responsePath only when responseType=json") need the
    // effective value, not the raw stored value, otherwise a service
    // that ships responseType=json wouldn't reveal its responsePath
    // field until the user manually typed "json" into the dropdown.
    const allValues = useMemo(() => {
        if (!selectedNode || !definition) return {};

        const values: Record<string, unknown> = {};
        const props = definition.properties || [];
        for (const prop of props) {
            const own = selectedNode.data[prop.id];
            values[prop.id] = own ?? serviceFallbacks[prop.id] ?? prop.default;
        }
        if (loopId) values.loopMode = loopMode;
        return values;
    }, [definition, selectedNode, serviceFallbacks, loopId, loopMode]);

    // What the node's card says of it (its model offline or not installed), said here too, above its settings.
    const cardNotice = useNodeNotice(selectedNode?.type, (selectedNode?.data ?? {}) as Record<string, unknown>);
    const notice = cardNotice ?? editorRunNotice(selectedNode?.type, currentCaps().features);

    // One node's Duplicate and Delete, as several selected have them: with no keyboard (a touch screen) there was no way
    // to delete a single one.
    const actions = (
        <div className="oaiy-props-actions">
            {onDuplicate && (
                <button type="button" className="oaiy-icon-btn sm" onClick={onDuplicate} aria-label="Duplicate this node" title={`Duplicate (${shortcut('D')})`}>
                    <CopyPlus size={14} />
                </button>
            )}
            {onDelete && (
                <button type="button" className="oaiy-icon-btn sm danger" onClick={onDelete} aria-label="Delete this node" title="Delete (Delete)">
                    <Trash2 size={14} />
                </button>
            )}
        </div>
    );

    // If no node selected, say how to pick one.
    if (!selectedNode) {
        return (
            <div className={`p-3 ${className}`}>
                <div className="oaiy-empty bare">
                    <MousePointerClick size={22} />
                    <p className="oaiy-empty-title">No node selected</p>
                    <p className="oaiy-empty-text">Click a node on the canvas to set it up here.</p>
                </div>
            </div>
        );
    }

    if (selectedNode.type === 'group') {
        return (
            <div className={`p-3 ${className}`}>
                <div className="oaiy-note">
                    <strong>Group</strong>
                    <p className="mt-1 mb-0">The nodes in it move together. Deleting it deletes them too: to keep them, right-click it and choose Ungroup.</p>
                    {actions}
                </div>
            </div>
        );
    }

    if (!definition) {
        return (
            <div className={`p-3 ${className}`}>
                <div className="oaiy-note warn">
                    <strong>Unknown node type</strong>
                    <p className="mt-1 mb-0">
                        This editor has no <code className="oaiy-code">{selectedNode.type}</code> node. The flow
                        was saved with a node from a plugin that is not installed here, one only OAIY Desktop
                        runs, or one renamed in an update. It is the dashed card on the canvas: delete it, or
                        replace it with a current one.
                    </p>
                    {actions}
                </div>
            </div>
        );
    }

    const handleFieldChange = (fieldId: string) => (value: unknown) => {
        // Direct update via updateNodeData
        // We do NOT use selectedNode.data.onChange here because that handler is often
        // bound specifically to the 'value' property in OAIYBuilder (created via createHandler('value')).
        // Using it for other fields would incorrectly overwrite the 'value' property.
        //
        // Service-pick auto-populate: when the user changes the Service Preset
        // on a service_call node, copy the picked service's endpoint / body /
        // response / headers / method / apiKeyConstant into the node's data
        // alongside the id. Result: the inline fields in the Properties Panel
        // immediately show the service's effective config, and the user can
        // edit any of them as per-node overrides. Clearing the dropdown
        // (picking '') leaves the inline values alone — they're still active
        // until the user explicitly clears them.
        if (
            fieldId === 'service'
            && selectedNode.type === 'service_call'
            && typeof value === 'string'
            && value.length > 0
        ) {
            // OAIY's own models and services (`engine:…`, `voice:…`, "Default picture model" among them) are looked
            // up when the flow runs: nothing of the one they are now is copied in, or the node would keep calling it
            // after the default changed (and carry this computer's address in the saved flow). What an earlier pick
            // copied in goes, so it does not win over them.
            if (/^(engine|voice):/.test(value)) {
                updateNodeData(selectedNode.id, {
                    service: value,
                    endpoint: undefined,
                    method: undefined,
                    headers: undefined,
                    bodyTemplate: undefined,
                    responseType: undefined,
                    responsePath: undefined,
                    model: undefined,
                });
                return;
            }
            const svc = getService(value);
            if (svc) {
                const patch: Record<string, unknown> = { service: value };
                if (svc.endpoint) patch.endpoint = svc.endpoint;
                if (svc.method) patch.method = svc.method;
                if (svc.headers && svc.headers !== '{}') patch.headers = svc.headers;
                if (svc.bodyTemplate) patch.bodyTemplate = svc.bodyTemplate;
                if (svc.responseType) patch.responseType = svc.responseType;
                if (svc.responsePath !== undefined) patch.responsePath = svc.responsePath;
                if (svc.apiKeyConstant) patch.apiKeyConstant = svc.apiKeyConstant;
                // Pull the preset's default model in so the Model field
                // pre-populates with something useful instead of blank.
                // User can override at any time — their override wins
                // via the firstNonEmpty(data.model, preset?.model) check
                // in the service-call compiler.
                if (svc.model) patch.model = svc.model;
                updateNodeData(selectedNode.id, patch);
                return;
            }
        }

        // Model-edit sync into legacy body templates. New presets use
        // `{{model}}` substitution and don't need this — the runtime
        // swaps the placeholder at call time. But many existing
        // services still ship a literal model string in the template
        // (e.g. `"model": "llama3"`). If the user changes the Model
        // field from "llama3" → "llama2", we look for the OLD literal
        // in the template and substitute it in place. Safe no-op when
        // the template uses the placeholder form (the old literal
        // isn't there to replace).
        if (
            fieldId === 'model'
            && selectedNode.type === 'service_call'
            && typeof value === 'string'
        ) {
            const oldModel = (selectedNode.data.model as string | undefined) ?? serviceFallbacks.model as string | undefined;
            const currentTemplate = (selectedNode.data.bodyTemplate as string | undefined) ?? serviceFallbacks.bodyTemplate as string | undefined;
            const patch: Record<string, unknown> = { model: value };
            if (
                oldModel
                && oldModel !== value
                && currentTemplate
                && currentTemplate.includes(`"${oldModel}"`)
            ) {
                // JSON-quoted swap: `"llama3"` → `"llama2"`. Wrapping
                // in quotes anchors the match to a JSON string value
                // and avoids accidentally rewriting an unrelated
                // identical substring elsewhere in the template.
                patch.bodyTemplate = currentTemplate.split(`"${oldModel}"`).join(`"${value}"`);
            }
            updateNodeData(selectedNode.id, patch);
            return;
        }

        updateNodeData(selectedNode.id, { [fieldId]: value });
    };

    // Hide the Service Preset dropdown when there are no services to pick at all — an empty picker is just noise.
    // Count BOTH the user's saved services AND any the OAIY Desktop is currently exposing; otherwise a running
    // companion service is unpickable for a user who hasn't saved one of their own.
    const shown = (definition.properties || []).filter((prop) => {
        if (loopId && loopMode === 'foreach' && prop.id === 'iterations') return false;
        if (prop.id !== 'service') return true;
        return listAllServices().length > 0 || listDesktopServices().length > 0;
    });
    // (the advanced ones its conditions show now, as the card counts them)
    const advancedShown = shown.filter((prop) => prop.advanced && !prop.hidden && shouldShowProperty(prop.showIf, allValues)).length;
    const field = (prop: (typeof shown)[number]) => {
        // Same resolution order as `allValues` above: node override → service fallback → schema default. The fallback
        // is read-only — the user typing anything into the field calls handleFieldChange and stores the new value in
        // node data, which then wins over the fallback on the next render.
        const own = selectedNode.data[prop.id];
        const displayValue = loopId && prop.id === 'loopMode' ? loopMode : own ?? serviceFallbacks[prop.id];
        return (
            <PropertyField
                key={prop.id}
                property={prop}
                value={displayValue}
                onChange={handleFieldChange(prop.id)}
                allValues={allValues}
            />
        );
    };

    return (
        <div className={`oaiy-props flex flex-col ${className}`}>
            {/* Which node: its kind's colour, its kind, its name and its id. The name is the node's own, as its card
                shows it ("Write the picture prompt" over "Service Call"), and is set here; left empty, the card shows
                the kind. An input's or an output's name is also what the flow's inputs and results are called. */}
            <div className="oaiy-props-head">
                <span className={`oaiy-props-swatch ${SWATCH_CLASS[definition.color || 'slate'] ?? SWATCH_CLASS.slate}`} />
                <div className="flex min-w-0 flex-1 flex-col gap-0.5">
                    <span className="oaiy-props-kind">{definition.name}</span>
                    <input
                        type="text"
                        className="oaiy-prop-name"
                        value={typeof selectedNode.data.label === 'string' ? selectedNode.data.label : ''}
                        placeholder={definition.name}
                        onChange={(e) => updateNodeData(selectedNode.id, { label: e.target.value === '' ? undefined : e.target.value })}
                        aria-label="Node name"
                        title="The node's name, as its card shows it"
                        spellCheck={false}
                    />
                    <div className="oaiy-props-id">{selectedNode.id}</div>
                </div>
                {actions}
            </div>

            {/* Why the last run stopped at this step: where "Show step" leads. */}
            {failure && (
                <div role="alert" className="oaiy-note danger oaiy-props-failure">
                    <strong>The last run failed here</strong>
                    <p>{readableError(failure) || 'It did not say why.'}</p>
                    {onShowLog && (
                        <button type="button" className="btn btn-sm" onClick={onShowLog}>
                            Show log
                        </button>
                    )}
                </div>
            )}

            {/* What the node does: its own line, and the help that used to stand on its card in small print. */}
            {(definition.description || CARD_HELP[definition.id]) && (
                <div className="oaiy-props-about" aria-label="About this node">
                    {definition.description && <p>{definition.description}</p>}
                    {(CARD_HELP[definition.id] ?? []).map((words) => <p key={words} className="more">{words}</p>)}
                </div>
            )}

            {/* The node's settings. */}
            <div className="oaiy-props-fields">
                {notice && (
                    <div role="status" className="oaiy-note warn">
                        <p className="m-0">{notice}</p>
                    </div>
                )}
                {(!definition.properties || definition.properties.length === 0) && (
                    <p className="oaiy-help faint">This node has nothing to set.</p>
                )}

                {shown.filter((prop) => !prop.advanced).map(field)}

                {/* Its advanced settings folded away, as on its card: they had stood among the everyday ones (a
                    Custom Headers box right under the AI node's service). */}
                {advancedShown > 0 && (
                    <details className="oaiy-prop-more">
                        <summary>Advanced options ({advancedShown})</summary>
                        <div className="oaiy-props-fields more">
                            {shown.filter((prop) => prop.advanced).map(field)}
                        </div>
                    </details>
                )}
            </div>
        </div>
    );
});

PropertiesPanel.displayName = 'PropertiesPanel';

export default PropertiesPanel;
