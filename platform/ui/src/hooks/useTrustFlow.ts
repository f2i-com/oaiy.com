import { useCallback } from 'react';
import type { Flow } from 'oaiy-core';
import { inOaiyWindow } from '../lib/oaiyWindow';
import { trustQuestion } from '../lib/restricted';
import { useConfirmDialog } from './useConfirmDialog';

/** Asks the person whether to trust one imported flow, saying what that allows; `onTrust` runs only on their yes. */
export function useTrustFlow(): (flow: Pick<Flow, 'name'>, onTrust: () => void) => Promise<void> {
  const confirm = useConfirmDialog();
  return useCallback(
    async (flow, onTrust) => {
      if (!(await confirm({ ...trustQuestion(flow.name, inOaiyWindow()), cancelLabel: 'Keep it restricted', variant: 'warning' }))) return;
      onTrust();
      // (the mark or the message it was asked from goes, and the focus with it: the editor has it then, for its keys)
      requestAnimationFrame(() => document.querySelector<HTMLElement>('.oaiy-builder')?.focus());
    },
    [confirm],
  );
}
