import { Loader2 } from 'lucide-react';

/** App starts the editor automatically. Stay quiet on a fast load. */
export default function SplashScreen() {
  return (
    <div className="fixed inset-0 flex items-center justify-center gap-2 bg-surface-primary text-content-secondary" role="status">
      <Loader2 size={16} className="animate-spin text-accent" aria-hidden="true" />
      Loading Flows…
    </div>
  );
}
