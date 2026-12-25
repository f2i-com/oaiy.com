/** Both the Agent and the provider directory connect to the same local Fermion server. */
export const NEUTRINO_PROVIDER = {
  id: 'fermion-neutrino-2',
  name: 'Neutrino-2 (Fermion)',
  model: 'neutrino-2',
  baseUrl: 'http://127.0.0.1:18112/v1',
  key: 'optional',
  help: 'For managed downloads, open Engines → Get models. To connect a separate server, run “fermion serve neutrino-2 --port 18112”. A key is only needed with --api-key. OAIY reuses your saved key.',
} as const;
