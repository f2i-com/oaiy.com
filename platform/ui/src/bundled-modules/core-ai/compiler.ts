/**
 * Core AI Module Compiler
 *
 * Compiles AI/LLM nodes into JavaScript code.
 */

import type { ModuleCompiler, ModuleCompilerContext } from 'oaiy-core/src/module-types';
import { resolveRefsExpr } from 'oaiy-core/src/value-refs';
// Service-preset lookup shared with every compiler (core-service/contract.ts):
// the user's own services shadow built-ins; OAIY Desktop's services and
// OAIY's engine (`engine:llm:<model>`, or `engine:llm` for the chosen one)
// follow. When a service is picked on the AI LLM node, its endpoint / model /
// headers / apiKeyConstant / body template fill in below explicit data.*
// fields, replacing the per-provider hardcoded defaults.
import { engineChatService, resolveNodeService } from '../core-service/contract';

const CoreAICompiler: ModuleCompiler = {
  name: 'AI',

  getNodeTypes() {
    return ['ai_llm'];
  },

  compileNode(nodeType: string, ctx: ModuleCompilerContext): string | null {
    const { node, inputs, outputVar, sanitizedId, skipVarDeclaration, isInLoop, loopStartId, escapeString, sanitizeId, debugEnabled } = ctx;
    const data = node.data;
    const letOrAssign = skipVarDeclaration ? '' : 'let ';
    const debug = debugEnabled ?? false;

    if (nodeType !== 'ai_llm') {
      return null;
    }

    // Get input from connected node or use empty
    // Check multiple possible handle names: 'default', 'input', 'prompt'
    const inputVar = inputs.get('default') || inputs.get('input') || inputs.get('prompt') || 'null';

    // Get image inputs - collect all image_0, image_1, etc. handles
    // Also support legacy 'image' handle for backwards compatibility
    const imageInputCount = Number(data.imageInputCount) || 0;
    const imageVars: string[] = [];

    // Check for legacy 'image' handle first
    const legacyImage = inputs.get('image');
    if (legacyImage) {
      imageVars.push(legacyImage);
    }

    // Collect numbered image inputs
    for (let i = 0; i < imageInputCount; i++) {
      const imageVar = inputs.get(`image_${i}`);
      if (imageVar) {
        imageVars.push(imageVar);
      }
    }

    // Get history input for message history (connected to 'history' handle)
    const historyVar = inputs.get('history') || 'null';

    // Debug: log what inputs the compiler received (only in debug mode)
    if (debug) {
      const inputsDebug = Array.from(inputs.entries()).map(([k, v]) => `${k}=${v}`).join(', ');
      console.log(`[AI Compiler] Node ${node.id}: inputs=[${inputsDebug}], resolved inputVar=${inputVar}, imageVars=[${imageVars.join(', ')}], historyVar=${historyVar}`);
    }

    // Build system prompt with template substitution
    let systemPrompt = escapeString(String(data.systemPrompt || ''));
    let userPrompt = escapeString(String(data.prompt || ''));

    // If inside a loop, add special history variable substitution
    if (isInLoop && loopStartId) {
      const historyStrVar = `${sanitizeId(loopStartId)}_history_str`;
      // Template variable substitution for {{history}}
      systemPrompt = systemPrompt.replace(/\{\{\s*history\s*\}\}/g, `" + ${historyStrVar} + "`);
      userPrompt = userPrompt.replace(/\{\{\s*history\s*\}\}/g, `" + ${historyStrVar} + "`);
    }

    // Extract configuration from node data
    // Fall back to projectSettings defaults if not set on node
    const projectSettings = data.projectSettings as {
      defaultAIEndpoint?: string;
      defaultAIModel?: string;
      defaultAIApiKeyConstant?: string;
      defaultAIServiceId?: string;
    } | undefined;
    // Service preset (registered in Settings → Services). When set, its
    // fields slot in as the source-of-truth for endpoint/model/key/headers,
    // replacing the per-provider hardcoded defaults below. Inline data.*
    // values still override the service so per-node tweaks remain easy.
    // Falls back to project-wide `defaultAIServiceId` (Settings → Providers)
    // so new nodes inherit the user's preferred engine without configuring.
    const presetId = String(data.service || projectSettings?.defaultAIServiceId || '');
    const preset = resolveNodeService(presetId, data) ?? engineChatService(presetId);
    // OAIY's engine: the desktop's `oaiy-engine` provider, which needs no key
    // (the user's OpenAI key must not be sent to it) and speaks plain OpenAI
    // chat — its body template is for the Service Call node only.
    const isEngine = preset?.group === 'engine';
    // A service picked on the node is what it runs on: the provider's fields (Provider, Model, Endpoint, the key) are
    // shown only while Service is blank, and are read only then. Hidden under a service, the ones every node was
    // given when added (Ollama's address and llama3.2) won over the service, and an AI LLM node on OAIY's engine
    // called Ollama, whatever model it showed.
    const own: Record<string, unknown> = String(data.service ?? '').trim() === ''
      ? data
      : { ...data, provider: undefined, endpoint: undefined, model: undefined, apiKeyConstant: undefined, apiKey: undefined };

    const provider = String(own.provider || (preset ? 'custom' : 'oaiy-local'));
    // HuggingFace LLM defaults to local service endpoint with OpenAI-compatible API
    const hfDefaultEndpoint = 'http://127.0.0.1:8774/v1/chat/completions';
    // OAIY Local (plugin-llm) uses a custom URI scheme that the runtime's
    // chat() recognises and dispatches to the `plugin:oaiy-llm|*` Tauri
    // commands instead of an HTTP fetch. No port, no API key.
    const oaiyLocalEndpoint = 'oaiy-llm://local';
    // For providers with a well-known fixed endpoint (huggingface, oaiy-local)
    // the provider-derived default must take precedence over
    // `projectSettings.defaultAIEndpoint` — otherwise a stale project-wide
    // default (e.g. an OpenAI URL configured before the user added an
    // oaiy-local node) silently overrides it and the runtime falls through to
    // HTTP instead of dispatching to the plugin.
    const providerDefaultEndpoint =
      provider === 'huggingface' ? hfDefaultEndpoint :
      provider === 'oaiy-local' ? oaiyLocalEndpoint :
      '';
    // Both may carry VALUE REFERENCES: a graph that lets the operator choose
    // the engine writes the endpoint as ".../providers/{{nodes.ctx.provider}}/…"
    // and the reference is only meaningful once that node has answered. Frozen
    // at compile time it was sent verbatim, and the gateway was asked for a
    // provider literally named "{{nodes.ctx.backgroundProvider}}" — which is
    // how every llm_chat node in a relayed flow failed.
    const endpointRaw = String(
      own.endpoint
        || preset?.endpoint
        || providerDefaultEndpoint
        || projectSettings?.defaultAIEndpoint
        || ''
    );
    const modelRaw = String(
      own.model || preset?.model || projectSettings?.defaultAIModel || ''
    );
    const endpointExpr = `String(${resolveRefsExpr(endpointRaw)} ?? '')`;
    const modelExpr = `String(${resolveRefsExpr(modelRaw)} ?? '')`;
    // Check both apiKeyConstant (constant name) and apiKey (direct value)
    // HuggingFace LLM and OAIY Local don't need an API key (local services).
    const defaultApiKey =
      provider === 'huggingface' || provider === 'oaiy-local' ? '' : 'OPENAI_API_KEY';
    const apiKeyConstant = escapeString(String(
      own.apiKeyConstant
        || own.apiKey
        || preset?.apiKeyConstant
        || (isEngine ? '' : projectSettings?.defaultAIApiKeyConstant || defaultApiKey)
    ));

    const streaming = data.streaming !== false;
    const maxTokens = Number(data.maxTokens) || 0;
    // (a number set, 0 included: 0 was taken for unset and sent as 0.7)
    const temperature = data.temperature !== undefined && data.temperature !== null && data.temperature !== '' && Number.isFinite(Number(data.temperature)) ? Number(data.temperature) : 0.7;
    const responseFormat = escapeString(String(data.responseFormat || 'text'));
    const includeImages = data.includeImages !== false;
    const visionDetail = escapeString(String(data.visionDetail || 'auto'));
    const enableThinking = data.enableThinking === true;
    // mmproj path: needed by the OAIY Local (GGUF) provider when an image
    // input is wired. Without it, runtime.ts errors out before any
    // inference runs. Empty string = let runtime auto-resolve (it scans
    // the model's directory for a companion `mmproj-*.gguf`).
    const mmprojPath = escapeString(String(data.mmprojPath || ''));
    // Video input + frame count for vision LLMs that support video
    // (MiniCPM-V 4.6 etc.). The runtime extracts N evenly-spaced frames
    // from the video and folds them into the image array.
    const videoVar = inputs.get('video') || 'null';
    const videoFrames = Number(data.videoFrames) || 8;

    // Build chunk references from connected nodes
    const chunkRefVar = `_chunk_refs_${sanitizedId}`;

    // chunkRefVar is always a new temporary variable (not the output)
    let code = `
  // --- Node: ${node.id} (ai_llm) ---
  let ${chunkRefVar} = [];`;

    // Security Check: REFUSE to compile if raw API key is detected
    // Raw keys embedded in workflows get exposed when files are shared/exported
    if (apiKeyConstant.match(/^(sk-|anthropic-|gsk_|AIza)/)) {
      throw new Error(
        `[Security Error] Node ${node.id}: Raw API key detected in settings. ` +
        `For security, API keys must be stored in Project Constants (not directly in nodes). ` +
        `Please create a constant like 'OPENAI_API_KEY' in Project Settings and reference it here.`
      );
    }

    // Check for multiple chunk reference inputs
    for (const [handleId, sourceVar] of inputs) {
      if (handleId.startsWith('chunk_ref_')) {
        code += `
  if (${sourceVar} && ${sourceVar}.documentId) {
    ${chunkRefVar}.push(${sourceVar});
  }`;
      }
    }

    // Handle input: if it's an array of chunk references, add them
    code += `
  if (Array.isArray(${inputVar})) {
    for (let _cr of ${inputVar}) {
      if (_cr && _cr.documentId) {
        ${chunkRefVar}.push(_cr);
      }
    }
  } else if (${inputVar} && ${inputVar}.documentId) {
    ${chunkRefVar}.push(${inputVar});
  }`;

    // Generate the AI call
    // If there's a connected input and no static user prompt, use the input as the user prompt
    // Otherwise, append the input to the user prompt
    const hasStaticUserPrompt = userPrompt.trim().length > 0;
    // (an object or a list given as the prompt is sent as its JSON: as text it was "[object Object]")
    const asText = `(typeof ${inputVar} === "object" ? JSON.stringify(${inputVar}) : ("" + ${inputVar}))`;
    const userPromptExpr = hasStaticUserPrompt
      ? `"${userPrompt}" + (${inputVar} ? "\\n\\n" + ${asText} : "")`
      : `${inputVar} ? ${asText} : ""`;

    // Build message history from the history input
    // The history can be a string (newline-separated steps) or an array of messages
    const historyMessagesVar = `_history_messages_${sanitizedId}`;

    // Build the images array expression
    // If there are multiple images, pass them as an array
    // If there's just one, pass it directly for backwards compatibility
    // If none, pass null
    let imagesExpr: string;
    if (imageVars.length === 0) {
      imagesExpr = 'null';
    } else if (imageVars.length === 1) {
      imagesExpr = imageVars[0];
    } else {
      imagesExpr = `[${imageVars.join(', ')}]`;
    }

    const _d = data as Record<string, unknown>;
    // When a service preset is picked AND its bodyTemplate / responsePath /
    // headers are non-trivial, fall through to those so the runtime's
    // custom-template branch handles the request — same code path the
    // 'custom' provider mode uses for inline templates.
    const presetHasBody = !!preset && !isEngine && !!preset.bodyTemplate && preset.bodyTemplate !== '{{inputRaw}}';
    const customBodyTemplate = (_d.customBodyTemplate as string)
      || (presetHasBody ? preset!.bodyTemplate : '');
    const customResponsePath = (_d.customResponsePath as string)
      || (isEngine ? '' : preset?.responsePath ?? '');
    const customHeaders = (_d.customHeaders as string)
      || (preset && preset.headers && preset.headers !== '{}' ? preset.headers : '');

    code += `
  let _user_prompt_${sanitizedId} = ${userPromptExpr};
  let ${historyMessagesVar} = ${historyVar} || "";
  ${letOrAssign}${outputVar} = await AI.chat(
    "${systemPrompt}",
    _user_prompt_${sanitizedId},
    ${imagesExpr},
    ${endpointExpr},
    ${modelExpr},
    "${apiKeyConstant}",
    ${streaming},
    ${maxTokens},
    ${temperature},
    "${responseFormat}",
    ${includeImages},
    "${visionDetail}",
    "${node.id}",
    ${chunkRefVar},
    ${historyMessagesVar},
    0,
    0,
    ${enableThinking},
    "${mmprojPath}",
    ${videoVar},
    ${videoFrames},
    ${JSON.stringify(customBodyTemplate)},
    ${JSON.stringify(customResponsePath)},
    ${JSON.stringify(customHeaders)}
  );
  if (${outputVar} === "__ABORT__") {
    console.log("[Workflow] aborted");
    return workflow_context;
  }
  workflow_context["${node.id}"] = ${outputVar};`;

    return code;
  },
};

export default CoreAICompiler;
