import { ExternalLink, Plug } from 'lucide-react';
import { API_BASE, openExternal } from './api';
import { CopyButton } from './RunParts';

const DOCS = 'https://github.com/f2i-com/oaiy.com/blob/main/docs/ORCHESTRATION.md#connect-an-app';

/** How an app is connected: the address, and where the docs are. */
export default function OrchestrationConnect() {
  const address = `${API_BASE}/api/orchestration`;
  return (
    <section className="service-section">
      <h3 className="section-title">
        <Plug size={17} aria-hidden />
        Connect an app
      </h3>
      <p className="form-hint">
        A SoftN app, a web page or a program asks OAIY at <code>{address}</code>. It needs no key: you approve it here, and it gets a pass that ends by itself.
      </p>
      <div className="banner-actions">
        <CopyButton value={address} label="Copy the address" text="Copy the address" />
        <button type="button" className="btn-tiny" onClick={() => openExternal(DOCS)}>
          How to connect an app <ExternalLink size={12} aria-hidden />
        </button>
      </div>
    </section>
  );
}
