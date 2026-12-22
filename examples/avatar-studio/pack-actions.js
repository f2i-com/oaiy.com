/**
 * What Avatar Studio does with the jobs that make packs and with saved packs, apart from the page itself, so it is
 * tested without one.
 */

export const isUnfinished = (job) => job?.status === "queued" || job?.status === "running";

/** `125` as "2 min 05 s". */
export function formatElapsed(seconds) {
  const s = Math.max(0, Math.floor(Number(seconds) || 0));
  return s < 60 ? `${s} s` : `${Math.floor(s / 60)} min ${String(s % 60).padStart(2, "0")} s`;
}

/** The job being made now, or the one that waits longest; null where there is none (or the plugin cannot say). */
export async function unfinishedPackJob(transport) {
  const jobs = await transport.listPackJobs().catch(() => null);
  const open = Array.isArray(jobs?.data) ? jobs.data.filter(isUnfinished) : [];
  // (the plugin lists the newest first)
  return open.find((j) => j.status === "running") || open.at(-1) || null;
}

/** What `asked` answers, or an error once it has said nothing for `ms`. */
function answerWithin(ms, asked) {
  let timer = null;
  const late = new Promise((_, no) => { timer = setTimeout(() => no(new Error("no answer")), ms); });
  return Promise.race([asked, late]).finally(() => clearTimeout(timer));
}

/**
 * Follow a pack job until it ends, and return it as it ended (completed, failed or cancelled). A check that fails, or
 * has no answer in `patience` ms, is tried again for `retryFor` ms: the job goes on in the plugin while a laptop sleeps
 * or the gateway restarts. Throws, with `lost` set, where the job's end cannot be learned.
 */
export async function followPackJob(transport, job, {
  onProgress = () => {},
  onReconnecting = () => {},
  every = 1200,
  retryFor = 30_000,
  patience = 15_000,
  sleep = (ms) => new Promise((r) => setTimeout(r, ms)),
  now = Date.now,
} = {}) {
  const lost = (message) => Object.assign(new Error(message), { lost: true });
  let failingSince = null;
  while (isUnfinished(job)) {
    if (failingSince === null) onProgress(job);
    else onReconnecting(job);
    await sleep(every);
    try {
      job = await answerWithin(patience, transport.getPackJob(job.id));
      failingSince = null;
    } catch (err) {
      if (err.status === 401 || err.status === 403) throw lost(`OAIY refused to say how the avatar is going: ${err.message}`);
      // (a 404 is the plugin's, which no longer has the job, or the gateway's while the plugin is away)
      if (err.status === 404) {
        const jobs = await answerWithin(patience, transport.listPackJobs()).catch(() => null);
        if (Array.isArray(jobs?.data) && !jobs.data.some((j) => j.id === job.id)) {
          throw lost("The Avatar plugin restarted before the avatar was finished. Create it again.");
        }
      }
      failingSince ??= now();
      if (now() - failingSince >= retryFor) {
        throw lost("OAIY stopped answering. The avatar may still be in the making: press Connect to look again.");
      }
    }
  }
  return job;
}

/**
 * Make `button` act only when it is pressed twice: the first press asks (`ask`) for `wait` ms, the second acts. For what
 * cannot be undone, without a dialog (the SoftN sandbox has none). The second click of a double click is not an answer,
 * nor is a held Enter, which clicks again and again.
 */
export function confirmByPressingTwice(button, act, { ask = "Delete?", wait = 4000 } = {}) {
  const text = button.textContent;
  const label = button.getAttribute("aria-label") || text;
  let timer = null;
  const rest = () => {
    clearTimeout(timer);
    timer = null;
    button.textContent = text;
    button.setAttribute("aria-label", label);
    button.classList.remove("danger");
  };
  button.addEventListener("keydown", (e) => {
    // (Enter alone: a held Tab goes on to the next button)
    if (e?.repeat && e.key === "Enter") e.preventDefault?.();
  });
  button.addEventListener("click", async (e) => {
    if (typeof e?.stopPropagation === "function") e.stopPropagation();
    if (timer === null) {
      timer = setTimeout(rest, wait);
      button.textContent = ask;
      button.setAttribute("aria-label", `${label}: press again to confirm`);
      button.classList.add("danger");
      return;
    }
    if (e?.detail > 1) return;
    rest();
    button.disabled = true;
    try {
      await act();
    } finally {
      button.disabled = false;
    }
  });
}
