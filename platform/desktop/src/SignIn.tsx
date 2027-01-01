import { useEffect, useId, useRef, useState, useSyncExternalStore, type FormEvent, type ReactNode } from 'react';
import { Loader2, LogOut } from 'lucide-react';
import { confirmPassword, declineConfirm, findOut, makeOwner, serverState, signIn, signInByLink, signOut, watchServerState } from './serverPage';
import './signin.css';

const useServerState = () => useSyncExternalStore(watchServerState, serverState);

/** What a form does, whether it is at it, and what went wrong the last time. */
function useTry(act: () => Promise<void>): [boolean, string | null, (e: FormEvent) => void] {
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState<string | null>(null);
  const submit = (e: FormEvent) => {
    e.preventDefault();
    setBusy(true);
    setProblem(null);
    act().catch((e: unknown) => setProblem(e instanceof Error ? e.message : String(e))).finally(() => setBusy(false));
  };
  return [busy, problem, submit];
}

function Field({ label, hint, ...input }: { label: string; hint?: ReactNode } & React.InputHTMLAttributes<HTMLInputElement>) {
  const id = useId();
  return (
    <div className="signin-field">
      <label htmlFor={id}>{label}</label>
      <input id={id} aria-describedby={hint ? `${id}-hint` : undefined} required {...input} />
      {hint && <p id={`${id}-hint`}>{hint}</p>}
    </div>
  );
}

function Problem({ children }: { children: string | null }) {
  return children ? <p className="signin-problem" role="alert">{children}</p> : null;
}

function Login() {
  const [password, setPassword] = useState('');
  const [remember, setRemember] = useState(false);
  const [busy, problem, submit] = useTry(() => signIn(password, remember));
  return (
    <form onSubmit={submit}>
      <h1>Sign in to OAIY</h1>
      <Field label="Password" type="password" autoComplete="current-password" autoFocus value={password} onChange={(e) => setPassword(e.target.value)} />
      <label className="signin-remember">
        <input type="checkbox" checked={remember} onChange={(e) => setRemember(e.target.checked)} /> Stay signed in on this browser
      </label>
      <Problem>{problem}</Problem>
      <button className="btn btn-primary" disabled={busy}>{busy ? 'Signing in…' : 'Sign in'}</button>
      <p className="signin-note">Forgot it? On the server, run <code>oaiy-server auth reset-password --generate</code>.</p>
    </form>
  );
}

function FirstOwner() {
  const [code, setCode] = useState('');
  const [password, setPassword] = useState('');
  const [again, setAgain] = useState('');
  const [busy, problem, submit] = useTry(async () => {
    if (password !== again) throw new Error('The two passwords are not the same.');
    await makeOwner(code.trim(), password);
  });
  return (
    <form onSubmit={submit}>
      <h1>Set up this OAIY server</h1>
      <Field label="Setup code" autoComplete="one-time-code" autoFocus spellCheck={false} value={code} onChange={(e) => setCode(e.target.value)}
        hint={<>On the server, run <code>oaiy-server auth setup-code</code>.</>} />
      <Field label="Choose a password" type="password" autoComplete="new-password" minLength={16} maxLength={128} value={password} onChange={(e) => setPassword(e.target.value)}
        hint="At least 16 characters. Five or six unrelated words work well." />
      <Field label="The same password again" type="password" autoComplete="new-password" value={again} onChange={(e) => setAgain(e.target.value)} />
      <Problem>{problem}</Problem>
      <button className="btn btn-primary" disabled={busy}>{busy ? 'Setting up…' : 'Set up'}</button>
    </form>
  );
}

/** A sign-in link's code is after the `#`, which a browser sends to nobody: taken out of the address at once. */
function takeLink(): string | null {
  if (window.location.pathname !== '/auth/link') return null;
  const code = window.location.hash.slice(1);
  window.history.replaceState(null, '', '/');
  return code || null;
}

/** The dashboard once the owner is signed in, and until then the way in. */
export default function SignedIn({ children }: { children: ReactNode }) {
  const { standing, confirming } = useServerState();
  const [linkProblem, setLinkProblem] = useState<string | null>(null);
  const began = useRef(false);
  useEffect(() => {
    if (began.current) return;
    began.current = true;
    const link = takeLink();
    if (!link) return void findOut();
    signInByLink(link).catch((e: unknown) => {
      setLinkProblem(e instanceof Error ? e.message : String(e));
      void findOut();
    });
  }, []);
  useEffect(() => {
    if (standing !== 'unreachable') return;
    const again = window.setInterval(() => void findOut(), 3000);
    return () => window.clearInterval(again);
  }, [standing]);

  if (standing === 'signed-in') {
    return (
      <>
        {children}
        {confirming && <Confirm />}
        <button type="button" className="btn btn-ghost signout" onClick={() => void signOut()}><LogOut size={14} aria-hidden /> Sign out</button>
      </>
    );
  }
  return (
    <main className="signin">
      <div className="signin-box">
        <img src="/favicon.svg" alt="" width={44} height={44} />
        <Problem>{linkProblem}</Problem>
        {standing === 'signed-out' && <Login />}
        {standing === 'new' && <FirstOwner />}
        {(standing === 'asking' || standing === 'unreachable') && (
          <p role="status" className="signin-wait">
            <Loader2 size={16} className="spin" aria-hidden /> {standing === 'asking' ? 'Opening OAIY…' : 'The server isn’t answering. Trying again…'}
          </p>
        )}
      </div>
    </main>
  );
}

function Confirm() {
  const box = useRef<HTMLDialogElement>(null);
  const [password, setPassword] = useState('');
  const [busy, problem, submit] = useTry(() => confirmPassword(password));
  useEffect(() => box.current?.showModal(), []);
  return (
    <dialog ref={box} className="signin-confirm" aria-labelledby="confirm-title" onCancel={(e) => { e.preventDefault(); declineConfirm(); }}>
      <form onSubmit={submit}>
        <h2 id="confirm-title">Enter your password to continue</h2>
        <p>This change needs it again. You won’t be asked for the next 10 minutes.</p>
        <Field label="Password" type="password" autoComplete="current-password" autoFocus value={password} onChange={(e) => setPassword(e.target.value)} />
        <Problem>{problem}</Problem>
        <div className="signin-actions">
          <button type="button" className="btn btn-secondary" onClick={declineConfirm}>Cancel</button>
          <button className="btn btn-primary" disabled={busy}>{busy ? 'Checking…' : 'Continue'}</button>
        </div>
      </form>
    </dialog>
  );
}
