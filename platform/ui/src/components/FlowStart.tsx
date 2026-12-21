import { useState } from 'react';
import { ArrowRight, Braces, FileOutput, FolderOpen, Plus, Sparkles, Type } from 'lucide-react';
import type { WorkflowGraph } from 'oaiy-core';

// A functional example even without Desktop, a provider, or a key. Use
// normal editable nodes so changing the name on the canvas still works.
function greeting(name: string, stacked: boolean): WorkflowGraph {
  const position = (step: number) => stacked ? { x: 0, y: step * 190 } : { x: step * 350, y: 0 };
  return {
    nodes: [
      { id: 'name', type: 'input_text', position: position(0), data: { label: 'Name', value: name } },
      { id: 'greeting', type: 'template', position: position(1),
        data: { label: 'Greeting', inputCount: 1, inputNames: ['name'], template: 'Hello, {{name}}!' } },
      { id: 'message', type: 'output', position: position(2), data: { label: 'Message' } },
    ],
    edges: [
      { id: 'e-name', source: 'name', sourceHandle: 'text', target: 'greeting', targetHandle: 'input' },
      { id: 'e-message', source: 'greeting', sourceHandle: 'result', target: 'message', targetHandle: 'result' },
    ],
  };
}

export default function FlowStart({ onTrySample, onNewFlow, onSetup, onShowFlows }: {
  onTrySample: (graph: WorkflowGraph) => void;
  onNewFlow: () => void;
  onSetup: () => void;
  onShowFlows?: () => void;
}) {
  const [name, setName] = useState('Ada');
  const sampleName = name.trim() || 'Ada';
  return (
    <div className="oaiy-start bg-dotgrid">
      <form onSubmit={(event) => {
        event.preventDefault();
        onTrySample(greeting(sampleName, event.currentTarget.clientWidth < 540));
      }}>
        <h2>Build a flow</h2>
        <p>Try a name below. Open the example and press <strong>Run</strong> to see it work.</p>
        <div className="oaiy-start-nodes">
          <label>
            <span><Type size={15} /> Text input</span>
            <input
              className="oaiy-input"
              aria-label="Name for the example"
              value={name}
              onFocus={(event) => event.currentTarget.select()}
              onChange={(event) => setName(event.target.value)}
              placeholder="Ada"
              maxLength={60}
              autoComplete="off"
            />
          </label>
          <div>
            <span><Braces size={15} /> Template</span>
            <code>{'Hello, {{name}}!'}</code>
          </div>
          <div>
            <span><FileOutput size={15} /> Output</span>
            <output title={`Hello, ${sampleName}!`}>Hello, {sampleName}!</output>
          </div>
        </div>
        <button type="submit" className="btn btn-primary">Open example flow <ArrowRight size={15} /></button>
        <div className="oaiy-start-actions">
          {onShowFlows && <button type="button" className="btn" onClick={onShowFlows}><FolderOpen size={15} /> Your flows</button>}
          <button type="button" className="btn" onClick={onNewFlow}><Plus size={15} /> Blank flow</button>
          <button type="button" className="btn" onClick={onSetup}><Sparkles size={15} /> Set up an AI flow</button>
        </div>
      </form>
    </div>
  );
}
