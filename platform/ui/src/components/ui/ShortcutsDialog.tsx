import { Keyboard } from 'lucide-react';
import { shortcutGroups } from '../../lib/shortcuts';
import Dialog from './Dialog';

/** The editor's keys and mouse (lib/shortcuts.ts), from its Help menu or by pressing "?". */
export default function ShortcutsDialog({ open, onClose }: { open: boolean; onClose: () => void }) {
  return (
    <Dialog open={open} onClose={onClose} title="Keyboard shortcuts" icon={<Keyboard size={16} />} size="md" testId="shortcuts-dialog">
      {shortcutGroups().map((group) => (
        <section key={group.title} className="oaiy-shortcuts">
          <h3>{group.title}</h3>
          <dl>
            {group.keys.map(({ keys, does }) => (
              <div key={keys}>
                <dt><kbd>{keys}</kbd></dt>
                <dd>{does}</dd>
              </div>
            ))}
          </dl>
        </section>
      ))}
    </Dialog>
  );
}
