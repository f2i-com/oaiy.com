import { Download, ExternalLink } from 'lucide-react';
import { openExternal } from './api';
import { hostOS, type HostOS } from './platform';
import './aokie-downloads.css';

// Only the desktop supplies these links. A plugin or imported manifest
// cannot redirect a user to a download of its own choosing.
const release = 'v0.0.10-managed-beta';
const releases = 'https://github.com/f2i-com/aokie.com/releases';
const builds = {
  windows: ['Windows x64', 'windows'],
  macos: ['Apple silicon', 'macos-arm64'],
  linux: ['Linux x86_64', 'linux-x86_64'],
} as const;

export function AokieDownloads({ os = hostOS() }: { os?: HostOS }) {
  const build = os === 'other' ? null : builds[os];
  return (
    <div className="aokie-downloads">
      {build && (
        <button type="button" className="btn btn-small btn-primary"
          onClick={() => openExternal(`${releases}/download/${release}/aokie-plugin-${build[1]}-${release}.zip`)}>
          <Download size={14} aria-hidden /> Get Aokie for {build[0]}
        </button>
      )}
      <button type="button" className="btn btn-small" onClick={() => openExternal(`${releases}/tag/${release}`)}>
        All downloads <ExternalLink size={13} aria-hidden />
      </button>
      <button type="button" className="btn btn-small" onClick={() => openExternal('https://aokie.com/#faq')}>
        Hardware guide <ExternalLink size={13} aria-hidden />
      </button>
    </div>
  );
}
