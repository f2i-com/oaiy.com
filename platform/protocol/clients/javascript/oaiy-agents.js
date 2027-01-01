/**
 * OAIY's orchestration, for an app: put questions to AI models through OAIY, which chooses the model for each. The app says
 * what the work is (`work`: everyday, quick, careful or look for questions, picture or edit for pictures) and what must stay
 * on this computer (`where: 'local'`). OAIY queues what is asked and does one job after another.
 * The contract is docs/ORCHESTRATION.md. One plain file with nothing to install: a classic script (it makes the global
 * `OaiyAgents`), or `import './oaiy-agents.js'` for the same.
 *
 *   const oaiy = OaiyAgents.softn(softn);             // in a classic SoftN app: in the Agent's preview or on softn.com
 *   const oaiy = OaiyAgents.web(api);                 // in a Container v2 app, with `api` from 'softn:api': the same
 *   const oaiy = OaiyAgents.http();                   // on a page or in a program: this computer's OAIY
 *
 *   await oaiy.connect({
 *     app: { id: 'duel', name: 'Duel' }, purpose: 'Two models play each other.',
 *     agents: [{ id: 'red', wants: { work: 'quick', where: 'local' } }, { id: 'blue' }], budgetUsd: 0.5,
 *     onCode: (code) => show(`Approve this app in OAIY. The code is ${code}.`),
 *   });
 *   const run = await oaiy.openRun({ requestId: 'game-1', appId: 'duel', schemaVersion: 1, agents: [{ id: 'red' }, { id: 'blue' }] });
 *   const d = await run.decide({ requestId: 't1-red', stepId: 't1', agentId: 'red', stateVersion: 0, allowedActions: [{ name: 'wait' }] });
 *   if (d.status === 'decided' && legal(state, d)) { state = apply(state, d); await run.commit(d, 1, OaiyAgents.hash(state)); }
 *   else if (d.status === 'decided') await run.reject(d);
 *
 *   // with an agent let in for `wants: { work: 'picture' }`:
 *   const made = await run.picture({ requestId: 'p1', agentId: 'painter', prompt: 'a lighthouse in ink', size: '1024x1024' }, { onWait: (q) => show(q) });
 *   if (made.status === 'decided') image.src = await run.pictureUrl(made.pictures[0].id);
 *
 * The app keeps the rules: a decision is a proposal until the app has checked it against its state and committed it.
 */
var OaiyAgents = (function () {
  'use strict';

  var API = '/api/orchestration';
  /** How long an answer is waited for at a time, in seconds: under the time a SoftN app's host gives a call. */
  var WAIT = 15;
  /** The same where the app shows its place in the queue: how often it hears of it. */
  var WAIT_SHOWN = 2;
  var LOOK_MS = 1500;
  var TRIES = 3;

  function sleep(ms) {
    return new Promise(function (done) { setTimeout(done, ms); });
  }

  /** What was refused, as an Error with the API's `code`, the HTTP `status`, and whatever else it said. */
  function refusal(status, error) {
    var said = error && typeof error === 'object' ? error : { message: error };
    var problem = new Error(said.message || 'OAIY answered ' + status);
    Object.keys(said).forEach(function (key) { if (key !== 'message') problem[key] = said[key]; });
    problem.code = said.code || 'failed';
    problem.status = status;
    return problem;
  }

  /**
   * The `{status, body}` of an HTTP answer. What was turned down in words of another kind than the API's (by something that
   * stands before OAIY, or an older OAIY) is a refusal all the same: asked again, it would be turned down again.
   */
  async function read(reply) {
    var text = await reply.text();
    try {
      return { status: reply.status, body: text ? JSON.parse(text) : null };
    } catch (page) {
      if (reply.status < 400 || reply.status >= 500) throw page;
      return { status: reply.status, body: { error: { message: text } } };
    }
  }

  /** `send(method, path, body, token)` gives `{status, body}`, or throws where nothing answered. */
  function connection(send) {
    async function call(method, path, body) {
      // (a question to the person is not known by a name: put again, it would ask them twice)
      var tries = method === 'POST' && path === '/requests' ? 1 : TRIES;
      for (var tried = 1; ; tried++) {
        var reply;
        try {
          reply = await send(method, path, body, self.token);
        } catch (lost) {
          // Every other call may be repeated: OAIY knows it by its requestId and answers it again, without paying again.
          if (tried === tries) throw refusal(0, { code: 'not_reached', message: 'OAIY could not be reached: ' + (lost && lost.message || lost) });
          await sleep(LOOK_MS);
          continue;
        }
        if (reply.status >= 200 && reply.status < 300) return reply.body;
        throw refusal(reply.status, reply.body && reply.body.error);
      }
    }

    function runOf(opened) {
      var id = opened.runId;
      var at = '/runs/' + encodeURIComponent(id);
      function asked(requestId) { return at + '/decisions/' + encodeURIComponent(requestId); }
      /** Wait for the end of what was asked as `requestId`, which stands as `d`. */
      async function ended(requestId, d, options) {
        var tell = options && options.onWait;
        while (d.status === 'queued' || d.status === 'running') {
          if (tell) tell(d.status === 'queued' ? d.queue || { ahead: 0, paused: false } : null);
          d = await call('GET', asked(requestId) + '?waitSeconds=' + (tell ? WAIT_SHOWN : WAIT));
        }
        return d;
      }
      async function ask(path, body, options) {
        var wait = options && options.wait === false ? 0 : options && options.onWait ? WAIT_SHOWN : WAIT;
        var d = await call('POST', at + path + '?waitSeconds=' + wait, body);
        return wait ? ended(body.requestId, d, options) : d;
      }
      return {
        id: id,
        /** What it was opened with: its agents, the deadline, the budget. */
        opened: opened,
        /** Where it stands: its budget, its state's version, and every decision so far. */
        look: function () { return call('GET', at); },
        /**
         * Ask an agent, and wait for the end of it: `status` is `decided` (with `action` and `arguments`), `failed` or
         * `cancelled` (with `error`), and `model.answered` is the model OAIY sent it to. It throws where the question itself is
         * refused, such as `over_budget`. `images` shows the agent pictures: `data:` URLs, or ids of pictures made in this run.
         *
         * `options.onWait` is told `{ahead, paused}` while it waits in OAIY's queue and `null` once a model has it;
         * `options.wait: false` leaves it in the queue and returns at once (`wait` has the end of it).
         */
        decide: function (question, options) { return ask('/decisions', question, options); },
        /**
         * Have an agent make pictures (`prompt`, `size`, `count`), or change those in `images`; waited for as `decide` is. Once it
         * is `decided`, `pictures` has the `id`, `type`, `width` and `height` of each.
         */
        picture: function (wanted, options) { return ask('/pictures', wanted, options); },
        /** A picture that was made in this run, as a `data:` URL. OAIY keeps it for a day. */
        pictureUrl: async function (id) { return (await call('GET', at + '/pictures/' + encodeURIComponent(id) + '?as=url')).url; },
        /** The end of a question or picture that was asked for as `requestId`. */
        wait: async function (requestId, options) { return ended(requestId, await call('GET', asked(requestId)), options); },
        /** Take one back, out of the queue or while it is answered. The others go on. */
        withdraw: function (requestId) { return call('POST', asked(requestId) + '/cancel', {}); },
        /** The app put `decision` into effect: its state is now at `stateVersion`, with this hash. */
        commit: function (decision, stateVersion, stateHash) {
          return call('POST', at + '/commits', { requestId: decision.requestId, outcome: 'committed', stateVersion: stateVersion, stateHash: stateHash });
        },
        /** The app's rules turned `decision` down: nothing changed, and the agent may be asked again at that step. */
        reject: function (decision) {
          return call('POST', at + '/commits', { requestId: decision.requestId, outcome: 'rejected' });
        },
        /** Stop what waits and what is being asked, and end the run. What a company had begun may still be charged. */
        cancel: function () { return call('POST', at + '/cancel', {}); },
        /** What was committed, in order, without what is private between the agents (with it: `{private: true}`). */
        replay: function (options) { return call('GET', at + '/replay' + (options && options.private ? '?audience=app' : '')); },
      };
    }

    var self = {
      /**
       * Ask the person to let the app in, and wait for their answer. A session that is still there is used again, if its
       * agents are the same and what they want is. `onCode` is given the code to show beside it.
       */
      connect: async function (asked) {
        // (an agent that must stay on this computer from now on is not let in as one that need not)
        function of(agents) {
          return agents.map(function (a) { var w = a.wants || a; return [a.id, w.work || 'everyday', w.where || 'any'].join(' '); }).sort().join();
        }
        try {
          var had = await call('GET', '/session');
          if (!asked.resumeRun && of(had.agents) === of(asked.agents)) return had;
        } catch (none) {
          if (none.status !== 401 && none.status !== 403) throw none;
        }
        var question = { schemaVersion: 1 };
        ['app', 'purpose', 'agents', 'budgetUsd', 'hours', 'resumeRun'].forEach(function (key) { if (asked[key] !== undefined) question[key] = asked[key]; });
        var ask = await call('POST', '/requests', question);
        if (asked.onCode) asked.onCode(ask.code);
        for (;;) {
          await sleep(LOOK_MS);
          var said;
          try {
            said = await call('GET', '/requests/' + encodeURIComponent(ask.requestId));
          } catch (gone) {
            throw gone.status === 404 ? refusal(404, { code: 'expired', message: 'nobody answered in OAIY' }) : gone;
          }
          if (said.status === 'denied') throw refusal(403, { code: 'denied', message: 'the person did not let this app in' });
          if (said.status === 'approved') {
            if (said.token) self.token = said.token;
            return call('GET', '/session');
          }
        }
      },
      /** The session's token, where the app holds it itself: to give as `token` to connect with later in the session. */
      token: undefined,
      /** What the app may use and has spent. */
      session: function () { return call('GET', '/session'); },
      openRun: async function (run) { return runOf(await call('POST', '/runs', run)); },
      /** Go on with an earlier run: one of this session's, or the one it was let in with (`resumeRun`). */
      resumeRun: async function (id) { return runOf(await call('POST', '/runs/' + encodeURIComponent(id) + '/resume', {})); },
      /** Give the session up: its token is worth nothing after. */
      end: function () { return call('POST', '/session/end', {}); },
    };
    return self;
  }

  /** Asks the OAIY at `options.origin`, or this computer's, with `options.fetch` or the page's own. */
  function over(options) {
    var origin = options.origin === undefined ? 'http://127.0.0.1:17972' : options.origin;
    var ask = options.fetch || function (url, init) { return fetch(url, init); };
    return async function (method, path, body, token) {
      var headers = { 'content-type': 'application/json' };
      if (token) headers.authorization = 'Bearer ' + token;
      return read(await ask(origin + API + path, { method: method, headers: headers, body: body === undefined ? undefined : JSON.stringify(body) }));
    };
  }

  /** OAIY over HTTP: this computer's, or `origin`. A page is let in for its own address alone. */
  function http(options) {
    var self = connection(over(options || {}));
    self.token = options && options.token;
    return self;
  }

  /**
   * OAIY for a SoftN app. In the Agent's preview the app's host asks OAIY and holds the token (`through`). Opened anywhere
   * else, such as on softn.com, nobody there answers for OAIY (`through` gives null), and the app asks this computer's OAIY
   * itself, with `fetchThere`. Its permission.json names that:
   * `{"permissions": {"net": {"enabled": true, "allowed_hosts": ["127.0.0.1"], "allow_http": true}}}`.
   */
  function either(through, fetchThere, options) {
    var given = options || {};
    var direct = over({ origin: given.origin, fetch: function (url, init) {
      return fetchThere(url, init).catch(function (lost) {
        var why = String(lost && lost.message || lost);
        throw /failed to fetch|networkerror|load failed/i.test(why) ? new Error('OAIY is not running on this computer, or the browser does not let this site reach it') : lost;
      });
    } });
    var way = null;
    var self = connection(async function (method, path, body, token) {
      if (way === direct) return direct(method, path, body, token);
      var reply = await through(method, path, body).catch(function (why) {
        // (what SoftN says of an app that nothing stands behind)
        if (/no connected backend/i.test(why.message)) return null;
        throw why;
      });
      // (a server of the app's own may answer there instead: OAIY tells of the agents, or says why not with a code)
      var said = reply && reply.body;
      if (!way && reply && (reply.status === 404 || !(said && (Array.isArray(said.agents) || said.error && said.error.code)))) reply = null;
      if (!reply && way) throw new Error('the app\'s host gave no answer');
      way = reply ? through : direct;
      return reply || direct(method, path, body, token);
    });
    self.token = given.token;
    return self;
  }

  /** For a classic SoftN app: `host` is its global `softn`. */
  function softn(host, options) {
    function call(ask) {
      return new Promise(function (done, lost) {
        ask(function (reply) {
          if (reply && !reply.error) done(reply);
          else lost(new Error(reply && reply.error ? String(reply.error) : 'the host gave no answer'));
        });
      });
    }
    return either(function (method, path, body) {
      return call(function (answer) { host.backend.call('oaiyAgents', { method: method, path: path, body: body === undefined ? null : body }, answer); })
        .then(function (reply) { return reply.result || null; });
    }, function (url, init) {
      return call(function (answer) { host.net.fetch(url, init, answer); })
        .then(function (reply) { return { status: reply.status, text: function () { return Promise.resolve(reply.body); } }; });
    }, options);
  }

  /** For a Container v2 app: `api` is what it imports from 'softn:api'. */
  function web(api, options) {
    return either(async function (method, path, body) {
      var reply = await api.fetch(API + path, { method: method, headers: { 'content-type': 'application/json' }, body: body === undefined ? undefined : JSON.stringify(body) });
      try { return await read(reply); } catch (page) { return null; }
    }, function (url, init) { return fetch(url, init); }, options);
  }

  /**
   * Play a run again from its `replay` and nothing else: `apply(state, step)` gives the next state (the app's own rules),
   * and each state's hash is held against the one kept. `same` is whether all of them agreed, `at` the first that did not.
   */
  async function play(replay, start, apply, hashOf) {
    var state = start;
    for (var i = 0; i < replay.steps.length; i++) {
      var step = replay.steps[i];
      state = await apply(state, step);
      if (step.after.stateHash && (await (hashOf || hash)(state)) !== step.after.stateHash) return { state: state, same: false, at: step.requestId };
    }
    return { state: state, same: true, at: null };
  }

  /** `value` as JSON with its keys in order, so that equal states are equal texts. */
  function canonical(value) {
    if (value === null || typeof value !== 'object') return JSON.stringify(value) || 'null';
    if (Array.isArray(value)) return '[' + value.map(canonical).join(',') + ']';
    return '{' + Object.keys(value).sort().filter(function (key) { return value[key] !== undefined; })
      .map(function (key) { return JSON.stringify(key) + ':' + canonical(value[key]); }).join(',') + '}';
  }

  /** SHA-256 of `value`'s canonical JSON, in hex: the same in a browser, in Node and in SoftN's engine. */
  function hash(value) {
    var text = encodeURIComponent(canonical(value));
    var bytes = [];
    for (var i = 0; i < text.length; i++) {
      if (text[i] === '%') { bytes.push(parseInt(text.slice(i + 1, i + 3), 16)); i += 2; } else bytes.push(text.charCodeAt(i));
    }
    var bits = bytes.length * 8;
    bytes.push(0x80);
    while (bytes.length % 64 !== 56) bytes.push(0);
    for (var shift = 56; shift >= 0; shift -= 8) bytes.push(Math.floor(bits / Math.pow(2, shift)) & 255);
    // The constants are the first bits of the fractions of the roots of the first primes, as the standard defines them.
    var h = [], k = [], w = [];
    for (var n = 2; k.length < 64; n++) {
      var prime = true;
      for (var f = 2; f * f <= n; f++) if (n % f === 0) { prime = false; break; }
      if (!prime) continue;
      if (h.length < 8) h.push(fraction(Math.pow(n, 1 / 2)));
      k.push(fraction(Math.pow(n, 1 / 3)));
    }
    for (var at = 0; at < bytes.length; at += 64) {
      for (var t = 0; t < 64; t++) {
        if (t < 16) w[t] = (bytes[at + t * 4] << 24) | (bytes[at + t * 4 + 1] << 16) | (bytes[at + t * 4 + 2] << 8) | bytes[at + t * 4 + 3];
        else w[t] = (w[t - 16] + (turn(w[t - 15], 7) ^ turn(w[t - 15], 18) ^ (w[t - 15] >>> 3)) + w[t - 7] + (turn(w[t - 2], 17) ^ turn(w[t - 2], 19) ^ (w[t - 2] >>> 10))) | 0;
      }
      var s = h.slice();
      for (t = 0; t < 64; t++) {
        var one = (s[7] + (turn(s[4], 6) ^ turn(s[4], 11) ^ turn(s[4], 25)) + ((s[4] & s[5]) ^ (~s[4] & s[6])) + k[t] + w[t]) | 0;
        var two = ((turn(s[0], 2) ^ turn(s[0], 13) ^ turn(s[0], 22)) + ((s[0] & s[1]) ^ (s[0] & s[2]) ^ (s[1] & s[2]))) | 0;
        s = [(one + two) | 0, s[0], s[1], s[2], (s[3] + one) | 0, s[4], s[5], s[6]];
      }
      for (t = 0; t < 8; t++) h[t] = (h[t] + s[t]) | 0;
    }
    return h.map(function (word) { return ('0000000' + (word >>> 0).toString(16)).slice(-8); }).join('');
  }
  function fraction(root) { return ((root - Math.floor(root)) * 4294967296) | 0; }
  function turn(word, by) { return (word >>> by) | (word << (32 - by)); }

  return { http: http, softn: softn, web: web, play: play, hash: hash, canonical: canonical };
})();
if (typeof globalThis !== 'undefined') globalThis.OaiyAgents = OaiyAgents;
