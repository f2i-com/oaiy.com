import { ShieldAlert } from 'lucide-react';
import { useTrustFlow } from '../../hooks/useTrustFlow';
import type { Restriction } from '../../lib/restricted';

/**
 * Beside an imported flow's name: that it runs restricted, and the way to trust it (lib/restricted.ts). A component of
 * its own because it asks before it does (`useConfirmDialog`), and OAIYApp renders that provider and sits above it.
 */
export default function RestrictedChip({ restriction, flowName, onTrust, onOpenFlow }: {
  restriction: Restriction;
  flowName: string;
  onTrust: () => void;
  /** Opens the flow this one uses, the one to trust. */
  onOpenFlow: (flowId: string) => void;
}) {
  const askTrust = useTrustFlow();
  const face = (
    <>
      <ShieldAlert size={12} />
      <span className="long">Imported: restricted</span>
      <span className="short" aria-hidden="true">Restricted</span>
    </>
  );
  if (restriction.why === 'project') {
    return (
      <em
        className="oaiy-chip restricted"
        aria-label="Imported: restricted"
        title="This project was imported from outside: its flows run without code or your saved keys. To trust one, export this project, make a new one, and bring the file in with Import flows (all in the Projects menu): each flow can then be trusted by itself."
      >
        {face}
      </em>
    );
  }
  const uses = restriction.why === 'uses' ? restriction.flow : null;
  return (
    <button
      type="button"
      className="oaiy-chip restricted"
      aria-label="Imported: restricted"
      title={
        uses
          ? `This flow uses “${uses.name}”, which came from outside, so it runs without code or your saved keys. Open “${uses.name}” to look through it and trust it.`
          : 'This flow came from outside, so it runs without code or your saved keys. Look through it, then click here to trust it.'
      }
      onClick={() => (uses ? onOpenFlow(uses.id) : void askTrust({ name: flowName }, onTrust))}
    >
      {face}
    </button>
  );
}
