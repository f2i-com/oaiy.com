/**
 * Core Input Module Compiler
 *
 * Compiles input nodes (input_text, input_file, folder_input) into JavaScript code.
 */

import type { ModuleCompiler, ModuleCompilerContext } from 'oaiy-core/src/module-types';

/** The label each input has when it is given none, as its definition says. */
const DEFAULT_LABELS: Record<string, string> = { input_text: 'Input', input_file: 'File', input_video: 'Video' };

type InputStep = { id: string; type?: unknown; data?: Record<string, unknown> };

/**
 * The label a run may give an input's value under: its own, else its definition's, the one its card and the node list
 * show, unless another input of the flow (`steps`) is called that, by its label or its id (what the Desktop lists one
 * with no label by): the value is that one's, and this one's is its own.
 */
export function inputLabel(step: InputStep, steps: readonly InputStep[]): string {
  if (step.data?.label != null) return String(step.data.label);
  const usual = DEFAULT_LABELS[String(step.type)] ?? '';
  const taken = steps.some((s) => s.id !== step.id && String(s.type).startsWith('input_') && (s.id === usual || String(s.data?.label ?? '').trim() === usual));
  return taken ? '' : usual;
}

const CoreInputCompiler: ModuleCompiler = {
  name: 'Input',

  getNodeTypes() {
    return ['input_text', 'input_file', 'input_video', 'input_folder', 'input_audio'];
  },

  compileNode(nodeType: string, ctx: ModuleCompilerContext): string | null {
    const { node, inputs, outputVar, skipVarDeclaration, escapeString } = ctx;
    const data = node.data;
    const letOrAssign = skipVarDeclaration ? '' : 'let ';
    // The value a run was given for this input, by the node's id, then its label (null when none): a
    // file, video, audio or folder input took only its saved value before, so a run given another (through the API,
    // the CLI or the Agent, which list these as the flow's inputs) used the saved one, in silence.
    const label = inputLabel(node, ctx.steps ?? []);
    // (without the space typed after it and with it, as the Desktop and the CLI list it: given so, it was not found)
    const givenLabels = label.trim() ? [...new Set([label.trim(), label])].map((name) => escapeString(name)) : [];
    /** The first of `keys` the run was given a value under, else `otherwise`. */
    const firstGiven = (keys: string[], otherwise: string) => keys.reduceRight((rest, key) => `(__inputs["${key}"] != null ? __inputs["${key}"] : ${rest})`, otherwise);
    const given = firstGiven([node.id, ...givenLabels], 'null');

    let code = `
  // --- Node: ${node.id} (${nodeType}) ---`;

    switch (nodeType) {
      case 'input_text': {
        // Check if there's an input for this node (by id, label, or generic "input" key for subflows)
        // escapeString: the label is user/package-controlled and lands inside a "..." JS
        // string literal below, so escape it (a `"`/`\`/newline would otherwise break the
        // generated code or inject into it — same raw-vs-escaped class as core-service).
        const nodeLabel = escapeString(label.toLowerCase().replace(/\s+/g, '_'));
        const defaultValue = JSON.stringify(data.value || '');

        // Priority order:
        // 1. __inputs["nodeId"] - exact node ID match
        // 2. __inputs["Label"] - the label as written (what the agent's flow tools and the bridge's callers send)
        // 3. __inputs["label"] - label-based match (lowercased, spaces to underscores)
        // 4. __inputs["input"] - generic input key (used when subflow is called with single input)
        // 5. defaultValue - fallback to configured default
        code += `
  ${letOrAssign}${outputVar} = ${firstGiven([node.id, ...givenLabels.filter((name) => name !== nodeLabel), nodeLabel, 'input'], defaultValue)};
  workflow_context["${node.id}"] = ${outputVar};`;
        break;
      }

      case 'input_file': {
        // File input outputs the file content (text or data URL for images)
        // Note: Video handling has been moved to input_video node
        const fileContent = data.content || data.fileContent || data.dataUrl || '';
        const filePath = String(data.filePath || '');
        const fileType = String(data.fileType || '');

        // The content a run was given for this input (text, or a picture as a data URL or its address), or the file
        // whose path it was given (`readGiven`, asked only of what may be a path: a picture is megabytes to pass over),
        // else the node's own: what it holds, or the file it names, read now.
        code += `
  ${letOrAssign}${outputVar} = ${given};`;
        // (not in a flow another flow runs: there it is a step's value, a page's words or a model's, and those name no
        // file for a flow to read)
        if (!ctx.isSubflow) {
          code += `
  if (typeof ${outputVar} === 'string' && ${outputVar}.length <= 4096 && /^\\s*"?([a-zA-Z]:)?[\\\\/]/.test(${outputVar})) {
    ${outputVar} = await FileSystem.readGiven(${outputVar}, "${node.id}");
  }`;
        }
        code += `
  if (${outputVar} == null) {`;

        if (fileContent) {
          // Content already embedded (e.g., small file drag & drop)
          code += `
    ${outputVar} = ${JSON.stringify(fileContent)};
    console.log("[InputFile] (${node.id}) embedded content, length:", ${outputVar}.length);`;
        } else if (filePath) {
          // Only file path available - read file at runtime via FileSystem
          const escapedPath = escapeString(filePath);
          const isImage = fileType === 'image_ref' || fileType === 'image' ||
            /\.(png|jpg|jpeg|gif|webp|bmp|svg)$/i.test(filePath);

          if (isImage) {
            // Image file: read as base64, convert to data URL
            const ext = filePath.toLowerCase().split('.').pop() || 'png';
            const mimeMap: Record<string, string> = {
              png: 'image/png', jpg: 'image/jpeg', jpeg: 'image/jpeg',
              gif: 'image/gif', webp: 'image/webp', bmp: 'image/bmp', svg: 'image/svg+xml',
            };
            const mime = mimeMap[ext] || 'image/png';
            code += `
    console.log("[InputFile] (${node.id}) reading image file: ${escapedPath}");
    ${outputVar} = await FileSystem.readFile("${escapedPath}", "base64", "${node.id}");
    console.log("[InputFile] (${node.id}) read result:", ${outputVar} ? "loaded " + ${outputVar}.length + " chars" : "null/empty");
    if (${outputVar} && !${outputVar}.startsWith("data:")) {
      ${outputVar} = "data:${mime};base64," + ${outputVar};
    }`;
          } else {
            // Text/other file: read as text
            code += `
    console.log("[InputFile] (${node.id}) reading text file: ${escapedPath}");
    ${outputVar} = await FileSystem.readFile("${escapedPath}", "text", "${node.id}");
    console.log("[InputFile] (${node.id}) read result:", ${outputVar} ? "loaded " + ${outputVar}.length + " chars" : "null/empty");`;
          }
        } else {
          // No content and no path - empty
          code += `
    ${outputVar} = "";
    console.log("[InputFile] (${node.id}) no file path or content configured");`;
        }
        code += `
  }
  workflow_context["${node.id}"] = ${outputVar};`;
        break;
      }

      case 'input_video': {
        // Video input outputs the file path for processing by downstream nodes
        const videoPath = data.filePath || '';
        // (a path or address a run was given for it first)
        code += `
  ${letOrAssign}${outputVar} = ${given} ?? ${JSON.stringify(videoPath)};
  workflow_context["${node.id}"] = ${outputVar};`;
        break;
      }

      case 'input_folder': {
        // Folder input with file listing
        const path = escapeString(String(data.path || ''));
        // (not unless asked: the step's card and definition say so, and no host ever looked in them)
        const recursive = data.recursive === true;
        const includePatterns = escapeString(String(data.includePatterns || '*'));
        const maxFiles = Number(data.maxFiles) || 1000;
        // input_folder.json declares a `path` input described as "Optional
        // dynamic path from another node", and InputFolderNode renders the
        // handle — but this only ever used the static data.path, so connecting
        // anything to that handle did nothing at all. Prefer the wire when it is
        // connected and fall back to the configured value.
        const pathInput = inputs.get('path') || inputs.get('default');
        // (then a folder a run was given for it, then the configured one)
        const pathExpr = pathInput ? `(${pathInput} ?? ${given} ?? "${path}")` : `(${given} ?? "${path}")`;

        code += `
  ${letOrAssign}${outputVar} = await FileSystem.listFolder(${pathExpr}, ${recursive}, "${includePatterns}", ${maxFiles}, "${node.id}");
  if (${outputVar} === "__ABORT__") {
    console.log("[Workflow] aborted");
    return workflow_context;
  }
  workflow_context["${node.id}"] = ${outputVar};`;
        break;
      }

      case 'input_audio': {
        // Audio input outputs the file path for audio mixing
        const audioPath = data.filePath || '';
        // (a path or address a run was given for it first)
        code += `
  ${letOrAssign}${outputVar} = ${given} ?? ${JSON.stringify(audioPath)};
  workflow_context["${node.id}"] = ${outputVar};`;
        break;
      }

      default:
        return null; // Unknown node type, let main compiler handle it
    }

    return code;
  },
};

export default CoreInputCompiler;
