// The release builds the headless server WITH the web login and the AI engines, CI tests that build, and the systemd unit does not restart a
// server that its own configuration refused.
//
//   node scripts/check-release.mjs          from platform/desktop (check-access.mjs runs it first)
//
// oaiy-server's startup rules (design 4.5.5) make a lan install need an owner login and a proxied one need the sign-in, and
// both are the `web` feature: a build without it says "this build has no web login" and cannot serve either. The release
// workflow built the headless server with `--no-default-features` alone, so what it shipped could not be put on a network.
// The engines are the `engines` feature: without it the server carries their programs and never starts them.
// This fails when `.github/workflows/release.yml` builds `oaiy-server` without `--features web,engines`, when the release evidence
// does not say so, or when `ci.yml` does not run the tests of that configuration.
//
// It reads text and runs nothing: no cargo, no network, no socket.

import fs from 'node:fs';
import path from 'node:path';
import process from 'node:process';
import { fileURLToPath } from 'node:url';

/** The features named on a command line: `--features web`, `--features=web`, `--features "gui,web"`, `-F web`. */
function featuresOf(command) {
  const out = [];
  for (const m of command.matchAll(/(?:--features|-F)(?:=|\s+)(?:"([^"]*)"|'([^']*)'|(\S+))/g)) {
    out.push(...(m[1] ?? m[2] ?? m[3]).split(/[,\s]+/).filter(Boolean));
  }
  return out;
}

/** The features the server that ships has, and what it is without each. */
const SHIPS = [
  ['web', 'a lan or a proxied install needs the web login, and would say so and stop'],
  ['engines', 'it would carry the AI engines and never start them'],
];

/** What is wrong with the two workflows, each as a line; none means they hold. */
export function problemsOf({ release, ci, unit }) {
  const problems = [];
  // The step that builds the server: from its name to the next step, its `run:` line or block.
  const step = /-\s+name:\s*Build the headless server\b[\s\S]*?(?=\n\s*-\s+name:|$)/.exec(release);
  if (!step) {
    problems.push('release.yml has no step named "Build the headless server"');
  } else {
    const run = /\brun:\s*(?:[|>][-+]?\s*\n)?([\s\S]*)/.exec(step[0]);
    const command = run ? run[1].split('\n').filter((l) => /cargo\s+build/.test(l)).join(' ') : '';
    if (!/cargo\s+build\b/.test(command) || !/--bin[ =]oaiy-server\b/.test(command)) {
      problems.push(`the step "Build the headless server" does not run \`cargo build ... --bin oaiy-server\` (${command.trim() || 'no cargo build in it'})`);
    } else {
      for (const [feature, why] of SHIPS) {
        if (!featuresOf(command).includes(feature)) {
          problems.push(`release.yml builds the headless server without the ${feature} feature (${command.trim()}): ${why}. Add \`--features web,engines\``);
        }
      }
    }
  }
  // The other builds of it (ARM64's own job).
  for (const line of release.split('\n').filter((l) => /cargo\s+build\b.*--bin[ =]oaiy-server\b/.test(l) && !step?.[0].includes(l))) {
    const lacks = SHIPS.map(([f]) => f).filter((f) => !featuresOf(line).includes(f));
    if (lacks.length) problems.push(`release.yml builds a headless server without ${lacks.join(' and ')} (${line.trim()})`);
  }
  // The evidence that goes out with the release says how the headless server was built.
  const evidence = /headless:\s*\[([^\]]*)\]/.exec(release);
  if (!evidence) problems.push('release.yml records no features for the headless server in the release evidence');
  else {
    for (const [feature] of SHIPS) {
      if (!new RegExp(`\\b${feature}\\b`).test(evidence[1])) problems.push(`the release evidence says the headless server has the features ${evidence[1].trim()}, without ${feature}`);
    }
  }
  // CI runs the tests of the configuration that ships.
  const tests = ci.split('\n').filter((l) => /cargo\s+test\b/.test(l));
  if (!tests.some((l) => /--no-default-features/.test(l) && SHIPS.every(([f]) => featuresOf(l).includes(f)))) {
    problems.push('ci.yml does not run `cargo test --no-default-features --features web,engines`: the headless server that ships is not tested');
  }
  // The unit that ships does not restart a server that its own configuration refused (exit 78, EX_CONFIG): the comments of
  // oaiy-server.rs and of `auth::exposure` say so, and without these lines the unit restarted it every 3 seconds.
  if (unit !== undefined) {
    const lines = unit.split('\n').map((l) => l.trim()).filter((l) => l && !l.startsWith('#'));
    if (!lines.includes('RestartPreventExitStatus=78')) {
      problems.push('oaiy-server.service does not say RestartPreventExitStatus=78: a server whose configuration is refused (exit 78) is restarted every RestartSec');
    }
    if (!lines.some((l) => /^ExecStartPre=\S*oaiy-server\s+check\s*$/.test(l))) {
      problems.push('oaiy-server.service does not run `oaiy-server check` before the server (ExecStartPre=), which lists every rule that is broken');
    }
    if (!lines.some((l) => /^StartLimitBurst=\d+$/.test(l)) || !lines.some((l) => /^StartLimitIntervalSec=\d+$/.test(l))) {
      problems.push('oaiy-server.service has no StartLimitBurst= and StartLimitIntervalSec=: a failing ExecStartPre (which RestartPreventExitStatus= does not cover) is restarted for ever');
    }
    // They are read in [Unit] from systemd 230: the unit says so where an operator on an older one reads it.
    if (!/systemd 230/.test(unit)) {
      problems.push('oaiy-server.service does not say that StartLimit* in [Unit] requires systemd 230 or newer');
    }
  }
  return problems;
}

/** The workflows and the systemd unit of this repository. */
export function readWorkflows(root) {
  const read = (...parts) => fs.readFileSync(path.join(root, ...parts), 'utf8');
  return {
    release: read('.github', 'workflows', 'release.yml'),
    ci: read('.github', 'workflows', 'ci.yml'),
    unit: read('platform', 'desktop', 'systemd', 'oaiy-server.service'),
  };
}

const here = path.dirname(fileURLToPath(import.meta.url));
if (process.argv[1] && path.resolve(process.argv[1]) === path.resolve(fileURLToPath(import.meta.url))) {
  const root = path.resolve(here, '..', '..', '..');
  let problems;
  try {
    problems = problemsOf(readWorkflows(root));
  } catch (e) {
    problems = [`cannot read the workflows under ${root}: ${e.message}`];
  }
  if (problems.length) {
    console.error('check-release: the release does not build and test what the startup rules need:\n  ' + problems.join('\n  '));
    process.exit(1);
  }
  console.log('check-release: ok. The headless server is built with --features web,engines, CI tests that build, and the unit does not restart exit 78.');
}
