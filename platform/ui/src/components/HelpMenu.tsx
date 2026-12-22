import { useRef, useState } from 'react';
import { HelpCircle, Keyboard, Sparkles } from 'lucide-react';
import Menu, { MenuItem } from './ui/Menu';

/**
 * The editor's Help: the welcome guide, and the keys. (They were one button that opened the guide, with some of the keys
 * in its tooltip, which a touch screen never shows.)
 */
export default function HelpMenu({ onOpenWizard, onOpenShortcuts }: { onOpenWizard: () => void; onOpenShortcuts: () => void }) {
  const buttonRef = useRef<HTMLButtonElement>(null);
  const [open, setOpen] = useState(false);
  return (
    <>
      <button
        ref={buttonRef}
        type="button"
        onClick={() => setOpen((o) => !o)}
        className={`oaiy-icon-btn${open ? ' on' : ''}`}
        aria-label="Help"
        aria-haspopup="menu"
        aria-expanded={open}
        title="Help: the welcome guide and the keyboard shortcuts"
      >
        <HelpCircle size={16} />
      </button>
      <Menu open={open} onClose={() => setOpen(false)} anchor={buttonRef.current} label="Help">
        <MenuItem icon={<Sparkles size={15} />} label="Welcome guide…" hint="Sets up a first service and a flow to start from" onSelect={onOpenWizard} />
        <MenuItem icon={<Keyboard size={15} />} label="Keyboard shortcuts…" hint="Or press ?" onSelect={onOpenShortcuts} />
      </Menu>
    </>
  );
}
