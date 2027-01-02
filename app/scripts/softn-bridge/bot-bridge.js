/*
 * OAIY's bridge inside the SoftN preview frame (installed next to the
 * hosted runtime's index.html by scripts/softn-bridge/install.mjs, and loaded
 * before the runtime's own scripts).
 *
 * It lets OAIY see and try the running app the way a person would:
 *   - errors the app raises while it runs (uncaught errors, rejected
 *     promises, console.error; console.warn as warnings) go to the parent
 *     page, so the agent sees them and the person can ask for a fix;
 *   - "inspect" describes what the page shows as text: headings, text,
 *     buttons, inputs with their values, checkboxes, links, images, canvases;
 *   - "act" clicks, fills, selects and presses keys, then describes the page;
 *   - "backend" waits until an app's own backend has answered what the page asked
 *     of it as it opened;
 *   - "screenshot" renders what the page shows to a PNG (with modern-screenshot,
 *     loaded beside this as bot-capture.js), at the frame's own size or the
 *     whole page.
 *
 * The frame is sandboxed with an opaque origin, so this reaches nothing of
 * OAIY's: it only posts messages to its parent, which treats them as
 * data from the app.
 */
(() => {
  'use strict';
  const parentWindow = window.parent;
  if (!parentWindow || parentWindow === window) return;
  let bridgeToken = null;
  const post = (message) => {
    try {
      parentWindow.postMessage(
        bridgeToken ? { __oaiyAgent: true, __oaiyToken: bridgeToken, ...message } : { __oaiyAgent: true, ...message },
        '*',
      );
    } catch {
      /* the parent went away */
    }
  };

  // --- localStorage ---------------------------------------------------------------
  // The frame has an opaque origin, so the browser's localStorage throws on every touch, and SoftN's runtime refused
  // every write the app's script made (to the script, ZIPP's bare "host bridge call failed": a snake game saving its
  // best score failed at every step, and the model could not see why). A store of its own stands in, before the
  // runtime's scripts run: kept by OAIY while it is open (bot:storage), as a web page's is, and given back to the next
  // frame of the same app (bot:storage-init). A frame that has a store of its own keeps it.
  (() => {
    try {
      const own = window.localStorage;
      own.setItem('__bot_probe__', '1');
      own.removeItem('__bot_probe__');
      return;
    } catch {
      /* none here: the stand-in below */
    }
    let data = new Map();
    const save = () => post({ type: 'bot:storage', store: Object.fromEntries(data) });
    const store = {
      get length() {
        return data.size;
      },
      key: (i) => (Number.isInteger(i) && i >= 0 && i < data.size ? [...data.keys()][i] : null),
      getItem: (key) => (data.has(String(key)) ? data.get(String(key)) : null),
      setItem: (key, value) => {
        data.set(String(key), String(value));
        save();
      },
      removeItem: (key) => {
        if (data.delete(String(key))) save();
      },
      clear: () => {
        data = new Map();
        save();
      },
    };
    try {
      Object.defineProperty(window, 'localStorage', { configurable: true, enumerable: true, get: () => store });
    } catch {
      return;
    }
    window.addEventListener('message', (event) => {
      const message = event.data;
      if (event.source !== parentWindow || !message || message.__oaiyAgent !== true || message.type !== 'bot:storage-init') return;
      if (!message.store || typeof message.store !== 'object') return;
      // (what the app wrote since the frame opened stays: the store kept is the older)
      for (const [key, value] of Object.entries(message.store)) {
        if (typeof value === 'string' && !data.has(key)) data.set(key, value);
      }
    });
  })();

  // --- scrolling ----------------------------------------------------------------
  // A SoftN app taller than the preview scrolls in it: SoftN's App fills the window with its overflow hidden, so
  // what lay past the window's bottom was cut off and could not be reached. Its own layout is kept (its height the
  // window's), only what overflows it scrolls, with SoftN's own scroll bars; an app as it is exported keeps SoftN's.
  const scrolling = document.createElement('style');
  scrolling.setAttribute('data-oaiy-agent-scrolling', '');
  scrolling.textContent = '.softn-app { overflow: auto !important; }';
  (document.head || document.documentElement).appendChild(scrolling);

  // --- the app's backend --------------------------------------------------------
  // An app with a backend (PHP, JavaScript, …) runs it in a worker of the runtime's, and its page is empty until that
  // has started and answered: a check that looked before then called the app good, and an action's result showed the
  // page as it was before the click. What is asked of the worker and answered is counted here. An answer of 500 or
  // more is a fault of the app's, and nothing else says so where the page shows a message of its own, or none.
  const backend = { started: null, ready: false, asked: 0, answered: 0, waiting: new Map(), changed: 0 };
  const NativeWorker = window.Worker;
  if (typeof NativeWorker === 'function') {
    const heard = (message) => {
      if (!message || typeof message !== 'object') return;
      if (message.type === 'ready') backend.ready = true;
      const request = message.type === 'response' ? backend.waiting.get(message.reqId) : null;
      if (request) {
        backend.waiting.delete(message.reqId);
        backend.answered++;
      }
      if (request || message.type === 'ready') backend.changed = performance.now();
      if (!request || !(message.status >= 500)) return;
      let body = '';
      try {
        body = clean(new TextDecoder().decode(message.bodyBytes)).slice(0, 600);
      } catch {
        /* no words of its own */
      }
      // (the runtime reports itself what stopped a PHP backend, in the same words: it is not said twice. An error of the
      // page's own, which could not read such an answer, is another matter.)
      setTimeout(() => {
        const words = squeezed(body).slice(0, 60);
        if (words.length < 12 || !saidLately.slice(request.said).some((text) => text.includes(words))) report('error', `The app's backend answered ${message.status} to ${request.method} ${request.path}${body ? `: ${body}` : ''}`);
      }, 50);
    };
    window.Worker = class Worker extends NativeWorker {
      constructor(url, options) {
        super(url, options);
        if (!/^softn-backend/.test((options && options.name) || '')) return;
        Object.assign(backend, { started: this, ready: false, asked: 0, answered: 0, changed: performance.now() });
        backend.waiting.clear();
        // (a backend that was replaced may still be answering, and the new one counts its requests from 1 too)
        this.addEventListener('message', (event) => this === backend.started && heard(event.data));
        this.addEventListener('error', () => this === backend.started && backend.waiting.clear());
      }
      postMessage(message, ...rest) {
        super.postMessage(message, ...rest);
        if (this !== backend.started || !message || message.type !== 'fetch') return;
        backend.asked++;
        backend.waiting.set(message.reqId, { method: message.method, path: message.path, said: saidLately.length, at: performance.now() });
      }
      terminate() {
        super.terminate();
        if (this === backend.started) Object.assign(backend, { started: null, waiting: new Map() });
      }
    };
  }
  /**
   * Once the backend has answered all it was asked, and is asked nothing more for a moment, or `most` ms are over: then
   * what it still owes the page, in words ('' otherwise).
   */
  const backendAnswered = async (most) => {
    const until = performance.now() + most;
    const first = [...backend.waiting.keys()];
    const before = backend.answered;
    while (backend.started && performance.now() < until) {
      // (the runtime gives a request up after 30 s, and says nothing of it here)
      for (const [id, request] of backend.waiting) if (performance.now() - request.at > 30_000) backend.waiting.delete(id);
      // (a page that asks again and again, for news, is never quiet: a dozen answers are enough)
      if (backend.answered - before >= 12 && !first.some((id) => backend.waiting.has(id))) return '';
      // (a page asks its first question a moment after the backend is ready)
      if (backend.ready && !backend.waiting.size && performance.now() - backend.changed > (backend.asked ? 100 : 400)) return '';
      await new Promise((resolve) => setTimeout(resolve, 25));
    }
    if (!backend.started) return '';
    if (!backend.ready) return 'has not started yet';
    // (what was asked only just now is not late: a page that asks again and again always has such a one)
    const late = [...backend.waiting.values()].filter((request) => performance.now() - request.at > Math.min(most / 2, 1000));
    const asked = [...new Set(late.map((request) => `${request.method} ${request.path}`))];
    return asked.length ? `has not answered ${asked.slice(0, 4).join(', ')}${asked.length > 4 ? ` and ${asked.length - 4} more` : ''} yet` : '';
  };

  // --- errors -----------------------------------------------------------------
  const format = (value) => {
    if (value instanceof Error) return `${value.name}: ${value.message}${value.stack ? `\n${value.stack.split('\n').slice(1, 4).join('\n')}` : ''}`;
    if (typeof value === 'string') return value;
    try {
      return JSON.stringify(value);
    } catch {
      return String(value);
    }
  };
  // Browser noise that is not the app's fault.
  const BENIGN = /ResizeObserver loop|Download the React DevTools|\[vite\]|AudioContext was not allowed to start/i;
  let reported = 0;
  /** What has been reported, for telling a fault that has two reporters. */
  const saidLately = [];
  const squeezed = (text) => text.replace(/\s+/g, ' ').trim();
  const report = (level, message) => {
    const text = String(message).slice(0, 2000);
    if (!text || BENIGN.test(text) || reported > 200) return;
    reported++;
    saidLately.push(squeezed(text));
    post({ type: 'bot:problem', level, message: text, at: Date.now() });
  };
  window.addEventListener('error', (event) => {
    const where = event.filename ? ` (${event.filename.split('/').pop()}:${event.lineno}:${event.colno})` : '';
    report('error', event.error ? format(event.error) : `${event.message}${where}`);
  });
  window.addEventListener('unhandledrejection', (event) => report('error', `Unhandled promise rejection: ${format(event.reason)}`));
  for (const [method, level] of [['error', 'error'], ['warn', 'warning']]) {
    const original = console[method];
    console[method] = function (...args) {
      report(level, args.map(format).join(' '));
      return original.apply(this, args);
    };
  }

  // --- SoftN v2 container ShadowRoot tracking (private to this closure) --------
  // SoftN v2 Web Containers draw the app inside a closed ShadowRoot on `[data-softn-box]`
  // (`[data-softn-docroot]` -> `[data-softn-viewport]`, or `[data-softn-extension-viewport]`
  // for sibling ZIPP runtime extensions). Tracking the outer ShadowRoot inside this private
  // WeakMap lets OAIY's inspect/act/screenshot bridge see and test Container v2 & extension apps
  // without ever exposing the shadow root on window or weakening container isolation.
  const containerRoots = new WeakMap();
  let lastBox = null;
  const isTopLevelBox = (el) => {
    try {
      const root = el.getRootNode?.();
      if (root === document) return true;
      const host = root && root.host;
      return Boolean(host && host.getRootNode?.() === document);
    } catch {
      return false;
    }
  };
  /**
   * The fields the browser refused in the action under way, with its reasons. It tells a person in a bubble by the
   * field and sends nothing: a price of 1.50 in a number field that takes whole numbers looked, in an action's
   * result, like a button that does nothing.
   */
  let refused = [];
  let asking = 0;
  const refuses = (event) => {
    if (!asking) refused.push(`"${labelOf(event.target)}": ${event.target.validationMessage}`);
  };
  // (a page that only asks whether its fields are right, as it does to grey out its button, is told by the same event)
  for (const kind of [HTMLFormElement, HTMLInputElement, HTMLSelectElement, HTMLTextAreaElement]) {
    const { checkValidity } = kind.prototype;
    kind.prototype.checkValidity = function () {
      asking++;
      try {
        return checkValidity.call(this);
      } finally {
        asking--;
      }
    };
  }
  document.addEventListener('invalid', refuses, true);
  const nativeAttachShadow = Element.prototype.attachShadow;
  if (typeof nativeAttachShadow === 'function') {
    Element.prototype.attachShadow = function (init) {
      const sr = nativeAttachShadow.call(this, init);
      try {
        if (this && this.hasAttribute && this.hasAttribute('data-softn-box')) {
          containerRoots.set(this, sr);
          sr.addEventListener('invalid', refuses, true);
          // Keep `lastBox` pointing at the outer container when nested `<softn-app>` widgets mount inside it.
          if (!lastBox || !lastBox.isConnected || isTopLevelBox(this)) lastBox = this;
        }
      } catch {
        /* ignore */
      }
      return sr;
    };
  }
  const activeShadow = () => {
    if (lastBox && lastBox.isConnected) return containerRoots.get(lastBox) || null;
    const box = document.querySelector('[data-softn-box]');
    return box ? containerRoots.get(box) || null : null;
  };
  const pageRoot = () => {
    const sr = activeShadow();
    if (!sr) return document.body;
    return sr.querySelector('[data-softn-viewport]')
      || sr.querySelector('[data-softn-extension-viewport]')
      || sr.querySelector('[data-softn-docroot]')
      || sr;
  };
  const queryRoot = () => activeShadow() || document;

  // --- describing the page ----------------------------------------------------
  const hidden = (el) => {
    for (let node = el; node && node.nodeType === 1; node = node.parentElement) {
      if (node.hidden || node.getAttribute('aria-hidden') === 'true') return true;
      const style = getComputedStyle(node);
      if (style.display === 'none' || style.visibility === 'hidden') return true;
    }
    return false;
  };
  const clean = (text) => String(text || '').replace(/\s+/g, ' ').trim();
  // A label's own words: a select inside it is not named by its options ("Status OpenPaid"), nor a text area by what it holds.
  const wordsOf = (label) => {
    if (!label.querySelector('select, textarea')) return clean(label.textContent);
    const copy = label.cloneNode(true);
    for (const control of copy.querySelectorAll('select, textarea')) control.remove();
    return clean(copy.textContent);
  };
  const named = (el) => clean((el.getAttribute('aria-labelledby') || '').split(/\s+/).filter(Boolean).map((id) => queryRoot().querySelector(`#${CSS.escape(id)}`)?.textContent || '').join(' '));
  const labelOf = (el) => {
    const aria = clean(el.getAttribute('aria-label')) || named(el);
    if (aria) return aria;
    const label = (el.id && queryRoot().querySelector(`label[for="${CSS.escape(el.id)}"]`)) || el.closest('label');
    const words = label ? wordsOf(label) : '';
    if (words) return words;
    // (the input of a list that can be typed in is named on the box round it)
    const box = el.tagName === 'INPUT' ? el.closest(COMBOBOX) : null;
    const boxed = box ? clean(box.getAttribute('aria-label')) || named(box) : '';
    if (boxed) return boxed;
    if (el.type === 'checkbox' || el.type === 'radio') {
      const words = clean(el.getAttribute('title')) || beside(el);
      if (words) return words;
    }
    // A field drawn round its input names the group they are in, not the input (SoftN's `<Field label="Name">`). Where
    // the group holds more than that one control ("Filters" round a search box and its button), or only says its name
    // to a screen reader, what the input says of itself comes first.
    const group = /^(INPUT|TEXTAREA|SELECT)$/.test(el.tagName) || isListbox(el) ? el.closest('[role="group"]') : null;
    const inside = group ? [...group.querySelectorAll(`${CONTROL}, ${COMBOBOX}`)].filter((c) => c.type !== 'hidden') : [];
    if (inside.filter((c) => /^(INPUT|TEXTAREA|SELECT)$/.test(c.tagName) || isListbox(c)).length !== 1) return ownName(el);
    const field = named(group);
    return (inside.length === 1 && field) || ownName(el) || field || clean(group.getAttribute('aria-label'));
  };
  /** A box to tick that has no label: the words in its row, as a person reads it. (A to-do list whose boxes were all
   * called "" could not be ticked here, and Ajax rewrote an app that worked.) */
  const beside = (el) => {
    for (let row = el.parentElement, up = 0; row && up < 4; row = row.parentElement, up++) {
      if (row === pageRoot() || row.tagName === 'BODY' || row.querySelectorAll('input[type="checkbox"], input[type="radio"]').length > 1 || row.querySelector('h1, h2, h3')) return '';
      const copy = row.cloneNode(true);
      for (const other of copy.querySelectorAll('button, input, select, textarea, [role="button"], script, style')) other.remove();
      const words = clean(copy.textContent);
      if (words) return words.length <= 120 ? words : '';
    }
    return '';
  };
  /** What an input says of itself, where nothing labels it. */
  const ownName = (el) => clean(el.getAttribute('placeholder') || el.getAttribute('name') || el.getAttribute('title') || '');
  // A select drawn by the app's components, which opens a list of options (SoftN's `<Select>`). One that is typed in is
  // an input, or has one inside it, and is described as that.
  const COMBOBOX = '[role="combobox"]:not(input)';
  const isListbox = (el) => el.matches(COMBOBOX) && !el.isContentEditable && !el.querySelector('input:not([type="hidden"]), textarea, [contenteditable="true"]');
  const isControl = (el) => el.matches(CONTROL) || isListbox(el);
  const CONTROL = `button, a[href], input, textarea, select, [role="button"], [role="checkbox"], [role="switch"], [role="tab"], [role="slider"], [contenteditable="true"]`;
  // An element the page listens to clicks on. The web page preview, whose pages run on Zipp, keeps track of each
  // element's listeners. A SoftN app's are React's, which listens at the root itself and keeps an element's handlers
  // with the element (`__reactProps$…`): a `<Text @click=…>` is a span no selector tells from any other, and an app
  // whose "Sound on" and "Restart" were such was described without them and could not be clicked.
  const CLICK_TYPES = ['click', 'pointerdown', 'mousedown', 'pointerup', 'mouseup', 'touchstart'];
  const CLICK_PROPS = ['onClick', 'onPointerDown', 'onMouseDown', 'onPointerUp', 'onMouseUp', 'onTouchStart'];
  let reactProps = null;
  const propsOf = (el) => {
    if (!reactProps) reactProps = Object.keys(el).find((k) => k.startsWith('__reactProps$')) || null;
    return reactProps ? el[reactProps] : null;
  };
  const clickable = (el) => {
    const types = window.__oaiyAgentListening && window.__oaiyAgentListening.get(el);
    if (types && CLICK_TYPES.some((t) => types.has(t))) return true;
    const props = propsOf(el);
    if (!!props && CLICK_PROPS.some((p) => typeof props[p] === 'function')) return true;
    // In SoftN v2 containers, HostDomPatcher delegates events at [data-softn-docroot];
    // detect custom clickable elements via onclick/tabindex or top-level cursor:pointer.
    if (activeShadow()) {
      if (el.hasAttribute('onclick') || el.getAttribute('tabindex') !== null) return true;
      const style = getComputedStyle(el);
      if (style.cursor === 'pointer' && (!el.parentElement || getComputedStyle(el.parentElement).cursor !== 'pointer')) return true;
    }
    return false;
  };
  const describeControl = (el) => {
    const tag = el.tagName.toLowerCase();
    const role = el.getAttribute('role');
    // (a box for the answer is not one to type in: a converter's "Miles" was filled in, and its own answer went over it)
    const disabled = el.disabled || el.getAttribute('aria-disabled') === 'true' ? ' (disabled)' : el.readOnly === true && el.type !== 'checkbox' && el.type !== 'radio' ? ' (read-only)' : '';
    if (tag === 'input') {
      const type = (el.getAttribute('type') || 'text').toLowerCase();
      if (type === 'checkbox' || type === 'radio') return `[${el.checked ? 'x' : ' '}] ${type} "${labelOf(el)}"${disabled}`;
      if (type === 'button' || type === 'submit') return `[button "${clean(el.value) || labelOf(el)}"]${disabled}`;
      if (type === 'range') return `[slider "${labelOf(el)}" = ${el.value} (${el.min || 0}–${el.max || 100})]${disabled}`;
      if (type === 'hidden') return '';
      return `[${type} input "${labelOf(el)}" = "${el.value}"]${disabled}`;
    }
    if (tag === 'textarea') return `[text area "${labelOf(el)}" = "${el.value.slice(0, 200)}"]${disabled}`;
    if (tag === 'select') {
      const options = [...el.options].map((o) => clean(o.textContent)).slice(0, 12);
      // One that takes several choices says every one chosen (only the first was said, so a second could not be checked).
      if (el.multiple) {
        const chosen = [...el.selectedOptions].map((o) => `"${clean(o.textContent)}"`);
        return `[multi-select "${labelOf(el)}" = ${chosen.length ? chosen.join(', ') : 'none chosen'} options: ${options.join(' | ')}]${disabled}`;
      }
      return `[select "${labelOf(el)}" = "${clean(el.selectedOptions[0]?.textContent)}" options: ${options.join(' | ')}]${disabled}`;
    }
    if (isListbox(el)) return `[select "${labelOf(el)}" = "${clean(el.textContent)}"${el.getAttribute('aria-expanded') === 'true' ? ' (open)' : ''}]${disabled}`;
    if (tag === 'a') return `[link "${clean(el.textContent) || labelOf(el)}"]`;
    if (role === 'checkbox' || role === 'switch') return `[${el.getAttribute('aria-checked') === 'true' ? 'x' : ' '}] ${role} "${clean(el.textContent) || labelOf(el)}"${disabled}`;
    if (role === 'tab') return `[tab "${clean(el.textContent)}"${el.getAttribute('aria-selected') === 'true' ? ' (selected)' : ''}]`;
    if (role === 'slider') return `[slider "${labelOf(el)}" = ${el.getAttribute('aria-valuenow')}]`;
    if (el.isContentEditable) return `[editable "${labelOf(el)}" = "${clean(el.textContent).slice(0, 200)}"]`;
    // A row of "✕" buttons is told apart by what each is called.
    const text = clean(el.textContent);
    const name = clean(el.getAttribute('aria-label'));
    return `[button "${text || labelOf(el)}"${text && name && name !== text ? ` named "${name}"` : ''}]${disabled}`;
  };
  const describe = () => {
    const lines = [];
    let chars = 0;
    // (the same line again is counted, not left out: an app that wrote each row's words twice looked right here, and of
    // two things called the same on a list there was one)
    let last = '';
    let times = 1;
    const push = (line) => {
      if (!line || chars > 12_000) return;
      if (last === line) {
        lines[lines.length - 1] = `${line}   (×${++times}, one after another)`;
        return;
      }
      [last, times] = [line, 1];
      lines.push(line);
      chars += line.length + 1;
    };
    const walk = (node) => {
      if (chars > 12_000) return;
      if (node.nodeType === 3) {
        const text = clean(node.textContent);
        if (text) push(text.length > 300 ? `${text.slice(0, 300)}…` : text);
        return;
      }
      if (node.nodeType !== 1) return;
      const el = node;
      const tag = el.tagName.toLowerCase();
      if (tag === 'script' || tag === 'style' || tag === 'noscript' || tag === 'template') return;
      if (hidden(el)) return;
      if (/^h[1-6]$/.test(tag)) return push(`${'#'.repeat(Number(tag[1]))} ${clean(el.textContent)}`);
      if (isControl(el)) return push(describeControl(el));
      if (clickable(el)) {
        const text = clean(el.textContent);
        if (text.length <= 80 && ![...el.querySelectorAll(`${CONTROL}, ${COMBOBOX}`)].some(isControl)) return push(`[clickable "${text || labelOf(el) || tag}"]`);
      }
      if (tag === 'img') return push(`[image "${clean(el.getAttribute('alt')) || el.getAttribute('src')?.split('/').pop() || ''}" ${el.naturalWidth}×${el.naturalHeight}]`);
      if (tag === 'canvas') return push(`[canvas ${el.width}×${el.height}]`);
      if (tag === 'video' || tag === 'audio') return push(`[${tag}${el.paused ? ' paused' : ' playing'}]`);
      if (tag === 'svg') {
        const title = el.querySelector('title');
        return push(`[graphic${title ? ` "${clean(title.textContent)}"` : ''}]`);
      }
      for (const child of el.childNodes) walk(child);
    };
    const rootNode = pageRoot();
    if (rootNode) {
      if (rootNode.nodeType === 11) {
        for (const child of rootNode.childNodes) walk(child);
      } else {
        walk(rootNode);
      }
    }
    return lines.length ? lines.join('\n') : '(the page shows nothing)';
  };

  // --- acting on the page -----------------------------------------------------
  const MOST_ACTIONS = 20;
  const HOLD_MOST = 8_000;
  let holdLeft = HOLD_MOST;
  const candidates = (selector, withClickable) => {
    const rootNode = pageRoot();
    if (!rootNode) return [];
    const all = [...rootNode.querySelectorAll(selector)];
    if (withClickable) for (const el of rootNode.querySelectorAll('*')) if (!all.includes(el) && clickable(el)) all.push(el);
    return all.filter((el) => !hidden(el));
  };
  /** The controls a CSS selector names, as who wrote the page's code calls them ("#add", "button[type=submit]"). */
  const chosen = (target, all) => {
    if (!/[#.[>:]/.test(target)) return [];
    try {
      return [...new Set([...pageRoot().querySelectorAll(target)].map((el) => all.find((c) => c === el) || all.find((c) => c.contains(el))).filter(Boolean))];
    } catch {
      return [];
    }
  };
  /** Of controls with one name, those in what is around `el` (its form, its row), looked for outwards: none of them is nearer. */
  const nearest = (el, list) => {
    for (let around = el.form ?? el.parentElement; around; around = around.parentElement) {
      const there = list.filter((one) => around.contains(one));
      if (there.length) return there;
    }
    return list;
  };
  const find = (target, selector, nth, withClickable = false, near = null) => {
    const want = clean(target).toLowerCase();
    const all = candidates(selector, withClickable);
    const shownAs = new Map();
    const texts = all.map((el) => {
      const text = clean(el.tagName === 'INPUT' ? (!/^(checkbox|radio)$/.test(el.type) && el.value) || labelOf(el) : el.textContent || labelOf(el));
      const label = labelOf(el);
      // (named as the page's description names it: a field by its label, anything else by its text)
      shownAs.set(el, /^(INPUT|TEXTAREA|SELECT)$/.test(el.tagName) || isListbox(el) ? label || text : text || label);
      return [el, text.toLowerCase(), label.toLowerCase(), ownName(el).toLowerCase()];
    });
    const called = (is) => texts.filter(([, t, l]) => is(t) || is(l)).map(([el]) => el);
    const exact = called((name) => name === want);
    const partial = called((name) => name.includes(want));
    // The innermost of what matches: an element that holds another match is that match's surroundings (a board that
    // takes clicks, with the button asked for inside it).
    // (An input with a label is found by its placeholder or its name too, where nothing is called that.)
    const matched = exact.length ? exact : partial.length ? partial : texts.filter(([, , , own]) => own && own === want).map(([el]) => el);
    const inner = matched.filter((el) => !matched.some((other) => other !== el && el.contains(other)));
    // (a label that belongs to no field takes no click: the control it names does)
    const live = inner.filter((el) => el.tagName !== 'LABEL' || el.control);
    // (what is clicked by a name that a field and a button share is the button: of a box "Guess" beside a button
    // "Guess", the box was clicked, and the game was said to do nothing)
    const typedIn = (el) => (el.tagName === 'LABEL' ? el.control : el)?.matches(KEEPS_TEXT);
    const pressed = withClickable ? live.filter((el) => !typedIn(el)) : live;
    const list = pressed.length ? pressed : live.length ? live : inner.length ? inner : chosen(target, all);
    // (a box to tick is called by the words beside it: what is called that itself comes first, but for text that can be
    // typed in, which a click is seldom for)
    const last = (el) => (/^(checkbox|radio)$/.test(el.type) && !el.labels?.length && !el.getAttribute('aria-label') ? 1 : withClickable && el.isContentEditable ? 2 : 0);
    list.sort((a, b) => last(a) - last(b));
    // ("Miles" filled and "Convert" clicked is the Convert of that form, as a person means it: the first of two was
    // clicked, the other form's, which then only asked for its own field)
    if (near?.isConnected && nth === undefined && list.length > 1) list.splice(0, list.length, ...nearest(near, list));
    const at = Math.max(1, Math.floor(Number(nth)) || 1);
    // (one match and an "nth" past it: that one. A model counts the page's lines or its controls, where nth counts
    // what matches, and was told nothing matched a button that was there)
    const el = list.length === 1 ? list[0] : list[at - 1];
    if (!el) {
      if (list.length) throw new Error(`"${target}" matches ${list.length} controls: "nth" is 1 to ${list.length}, not ${at}`);
      const names = [...new Set(all.map((el) => shownAs.get(el)).filter((n) => n && n.length <= 80))].slice(0, 30);
      const there = names.map((n) => `"${n.slice(0, 40)}"`).join(', ') || 'nothing';
      // (shown, and not a control: text that looks like a button and has nothing behind it is said to be that)
      const rootNode = pageRoot();
      // (a control of that name the page has hidden: an app that hides its button too soon was told the word is only text)
      const away = rootNode && [...rootNode.querySelectorAll('button, input, select, textarea, a[href], [role="button"]')].find((el) => hidden(el) && el.type !== 'hidden' && [el.textContent, el.tagName === 'INPUT' && /^(submit|button|reset)$/.test(el.type) ? el.value : '', labelOf(el)].some((name) => clean(name).toLowerCase() === want));
      if (away) throw new Error(`"${target}" is there, but the page has hidden it, so a person cannot use it now. What can be used: ${there}.`);
      const shown = withClickable && rootNode && [...rootNode.querySelectorAll('*')].some((el) => el.children.length === 0 && !hidden(el) && clean(el.textContent).toLowerCase().includes(want));
      if (shown) throw new Error(`"${target}" is on the page as text, but nothing takes a click there. What can be clicked: ${there}.`);
      throw new Error(`nothing matches "${target}". On the page: ${there}`);
    }
    return el;
  };
  /**
   * Put the focus on a control, or on none. Chrome gives none to a frame no person has clicked in, and tells of it only
   * in the window that has the keyboard, which is the chat's while the agent works: the page is told here then, and the
   * control is remembered. (An app that kept a field as it was left did nothing when the agent used it.)
   */
  let heldBy = null;
  const focused = () => {
    const now = queryRoot().activeElement;
    return now && now !== document.body ? now : heldBy?.isConnected ? heldBy : null;
  };
  const focusOn = (el) => {
    const was = focused();
    if (was === el) return;
    let told = false;
    const hear = () => { told = true; };
    const at = el || was;
    const first = el ? 'focus' : 'blur';
    at.addEventListener(first, hear, true);
    if (el) el.focus({ preventScroll: true });
    else was.blur();
    at.removeEventListener(first, hear, true);
    heldBy = told ? null : el;
    if (told) return;
    const tell = (on, type, other) => on.dispatchEvent(new FocusEvent(type, { bubbles: type.startsWith('focus') && type !== 'focus', composed: true, relatedTarget: other }));
    if (was) for (const type of ['blur', 'focusout']) tell(was, type, el);
    if (el) for (const type of ['focus', 'focusin']) tell(el, type, was);
  };
  const setValue = (el, value) => {
    const proto = el.tagName === 'TEXTAREA' ? HTMLTextAreaElement.prototype : el.tagName === 'SELECT' ? HTMLSelectElement.prototype : HTMLInputElement.prototype;
    const setter = Object.getOwnPropertyDescriptor(proto, 'value')?.set;
    focusOn(el);
    if (setter) setter.call(el, value);
    else el.value = value;
    el.dispatchEvent(new Event('input', { bubbles: true, composed: true }));
    el.dispatchEvent(new Event('change', { bubbles: true, composed: true }));
  };
  /** A click as a person's: the pointer's and the mouse's own events come before it. */
  const press = (el) => {
    for (const type of ['pointerdown', 'mousedown', 'pointerup', 'mouseup']) {
      const taken = !el.dispatchEvent(new (type.startsWith('pointer') ? PointerEvent : MouseEvent)(type, { bubbles: true, cancelable: true, composed: true }));
      // (the button pressed has the focus from here, unless the page keeps it where it is)
      if (type === 'mousedown' && !taken) {
        const takes = el.closest('input, textarea, select, button, a[href], [tabindex], [contenteditable="true"]');
        if (!takes?.matches(':disabled')) focusOn(takes || null);
      }
    }
    el.click();
  };
  /**
   * A button that is greyed out takes no focus, and the field that had it loses it. Where the page lets go of the button
   * then, a person's press goes through: so it is given a moment for that first (its scripts answer a little later).
   */
  const leaveField = async (el) => {
    const field = el.matches(':disabled') && focused();
    if (!field?.matches?.('input, textarea, select, [contenteditable]')) return;
    focusOn(null);
    for (let i = 0; i < 6 && el.matches(':disabled'); i++) await new Promise((resolve) => setTimeout(resolve, 25));
  };
  /**
   * A box or a choice that is "filled" is ticked or chosen, as a person would: its `value` was written over, which shows
   * nowhere and chose nothing ({"fill": "action", "value": "out"} of an In and an Out).
   */
  const pick = (el, value) => {
    const said = clean(String(value ?? '')).toLowerCase();
    const called = (one) => [labelOf(one), one.value].map((name) => clean(name).toLowerCase());
    const group = el.name ? [...queryRoot().querySelectorAll(`input[type="${el.type}"]`)].filter((one) => one.name === el.name && one.form === el.form) : [el];
    const no = /^(?:false|off|no|0|unchecked|unticked)$/.test(said);
    const one = group.find((g) => called(g).includes(said)) ?? (/^(?:|true|on|yes|1|checked|ticked|x)$/.test(said) || (no && el.type === 'checkbox') ? el : null);
    if (!one) throw new Error(`"${el.name || labelOf(el)}" has no choice "${value}": ${group.length > 1 ? `its choices are ${group.map((g) => `"${labelOf(g) || g.value}"`).join(', ')}` : 'it is a box to tick, so click it'}`);
    lastUsed = one;
    if (one.checked === (no && one === el && !called(el).includes(said))) press(one);
    return `${el.type === 'radio' ? 'chose' : one.checked ? 'ticked' : 'unticked'} "${labelOf(one) || one.value}"`;
  };
  /** Choose in a select the app's components draw: open it, and press the options asked for. */
  const chooseIn = async (el, value) => {
    const name = labelOf(el);
    const isOff = (what) => what.getAttribute('aria-disabled') === 'true' || what.disabled === true;
    const lists = () => [...queryRoot().querySelectorAll('[role="listbox"]')].filter((l) => !hidden(l));
    const before = lists();
    if (el.getAttribute('aria-expanded') !== 'true') press(el);
    let list = null;
    for (let i = 0; i < 20 && !list; i++) {
      await new Promise((resolve) => setTimeout(resolve, 50));
      const own = el.getAttribute('aria-controls') || el.getAttribute('aria-owns');
      list = lists().find((l) => l.id === own) || lists().find((l) => !before.includes(l)) || (el.getAttribute('aria-expanded') === 'true' && lists()[0]) || null;
    }
    if (!list) throw new Error(`"${name}" did not open: ${isOff(el) ? 'it is disabled' : 'it shows no options'}`);
    const options = () => [...list.querySelectorAll('[role="option"]')];
    const many = list.getAttribute('aria-multiselectable') === 'true';
    const wanted = Array.isArray(value) ? value : [value];
    // (closed again, with a moment for the page to do it before it is described)
    const shut = async () => {
      for (let i = 0; i < 10 && el.getAttribute('aria-expanded') === 'true'; i++) await new Promise((resolve) => setTimeout(resolve, 40));
    };
    const close = async () => {
      if (el.getAttribute('aria-expanded') !== 'true') return;
      press(el);
      await shut();
    };
    const texts = options().map((o) => clean(o.textContent));
    const refuse = async (why) => {
      await close();
      throw new Error(why);
    };
    const the = `its options: ${texts.join(' | ')}`;
    if (value === undefined || value === null) await refuse(`"${name}" was opened, and nothing chosen: give "value" one of ${the}`);
    if (!many && wanted.length !== 1) await refuse(`"${name}" takes one choice: give "value" one option, not a list of ${wanted.length}`);
    for (const v of wanted) {
      const option = options().find((o) => clean(o.textContent).toLowerCase() === clean(String(v)).toLowerCase());
      if (!option) await refuse(`"${name}" has no option "${v}"; ${the}`);
      if (isOff(option)) await refuse(`"${name}" does not let "${v}" be chosen: it is disabled; ${the}`);
    }
    const want = wanted.map((v) => clean(String(v)).toLowerCase());
    // (Each press may draw the list again: its options are looked up afresh.)
    for (const text of texts) {
      const option = options().find((o) => clean(o.textContent) === text);
      const on = want.includes(text.toLowerCase());
      if (!option || (many ? (option.getAttribute('aria-selected') === 'true') === on : !on)) continue;
      press(option);
      await new Promise((resolve) => setTimeout(resolve, 40));
      if (!many) break;
    }
    // (one that takes a single choice closes by itself: pressed before it had, it would open again)
    if (!many) await shut();
    await close();
    return wanted.length ? `chose ${texts.filter((t) => want.includes(t.toLowerCase())).map((t) => `"${t}"`).join(', ')} in "${name}"` : `chose nothing in "${name}"`;
  };
  /**
   * What was last filled, chosen, clicked or given the focus by the page: where a person's next key goes. A browser
   * gives a field in this frame the focus only once the person has been in the frame, and the agent works while they
   * are elsewhere.
   */
  let lastUsed = null;
  const { focus, blur } = HTMLElement.prototype;
  HTMLElement.prototype.focus = function (options) {
    lastUsed = this;
    return focus.call(this, options);
  };
  HTMLElement.prototype.blur = function () {
    if (lastUsed === this) lastUsed = null;
    return blur.call(this);
  };
  const keyTarget = () => {
    const sr = activeShadow();
    const focused = (sr && sr.activeElement) || (document.activeElement && document.activeElement !== document.body && !(sr && document.activeElement === lastBox) ? document.activeElement : null);
    // (a key pressed with nothing in focus is the page's, and the runtime passes that on to the app. A start button that
    // hides or greys itself out as it is clicked loses the focus: the game hears the next key, not the button.)
    const there = (el) => el && el.isConnected && !el.matches(':disabled') && el.getClientRects().length > 0 && getComputedStyle(el).visibility !== 'hidden';
    if (there(focused)) return focused;
    // (a field to catch keys with is hidden from readers, "aria-hidden", and still takes them)
    return there(lastUsed) && (lastUsed.isContentEditable || lastUsed.matches('input, textarea, select, button, summary, a[href], [tabindex]')) ? lastUsed : document.body;
  };
  const BUTTON = 'button, summary, input[type="button"], input[type="submit"], input[type="reset"], input[type="image"]';
  /** Enter in a field of a classic app or a plain page: what a browser does with it. (A web app's runtime does this itself.) */
  const enterIn = (field) => {
    const form = field.form;
    if (!form || /^(?:file|color)$/.test(field.type)) return;
    // (`form.elements` leaves out a button that is a picture)
    const its = [...form.getRootNode().querySelectorAll('input, button')].filter((el) => el.form === form);
    const send = its.find((el) => /^(?:submit|image)$/.test(el.type));
    if (send) {
      if (!send.matches(':disabled')) send.click();
    } else if (its.filter((el) => /^(?:text|search|url|tel|email|password|date|month|week|time|datetime-local|number)$/.test(el.type)).length <= 1) form.requestSubmit?.();
  };
  /** What a click puts the caret in, and changes nothing else. */
  const KEEPS_TEXT = 'textarea, select, [contenteditable="true"], input:not([type="checkbox"], [type="radio"], [type="button"], [type="submit"], [type="reset"], [type="image"])';
  const KEY_CODES = { Enter: 13, Escape: 27, Tab: 9, Backspace: 8, Delete: 46, Shift: 16, Control: 17, Alt: 18, ArrowLeft: 37, ArrowUp: 38, ArrowRight: 39, ArrowDown: 40, Home: 36, End: 35, PageUp: 33, PageDown: 34 };
  const OTHER_KEYS = { space: ' ', spacebar: ' ', return: 'Enter', esc: 'Escape', del: 'Delete', ctrl: 'Control', cmd: 'Meta', command: 'Meta', option: 'Alt', left: 'ArrowLeft', up: 'ArrowUp', right: 'ArrowRight', down: 'ArrowDown' };
  const MORE_KEYS = ['Insert', 'CapsLock', 'Meta', 'ContextMenu', 'Pause', ...Array.from({ length: 12 }, (_, i) => `F${i + 1}`)];
  /** A key as the browser names it, from what it was called ("enter", "Esc", "KeyW"). A word that is no key is a mistake: "pressed amount" was said, and nothing done. */
  const keyOf = (said) => {
    if ([...said].length === 1) return said;
    const plain = said.toLowerCase().replace(/[\s_-]+/g, '');
    const key = OTHER_KEYS[plain] ?? [...Object.keys(KEY_CODES), ...MORE_KEYS].find((k) => k.toLowerCase() === plain) ?? /^(?:key([a-z])|digit(\d))$/.exec(plain)?.slice(1).find(Boolean);
    if (!key) throw new Error(`"${said}" is no key of the keyboard: keys are such as "Enter", "Escape", "ArrowLeft", "Space" or "a". To press a button of the page: {"click": "its words"}; to write in a field: {"fill": "its label", "value": "…"}`);
    return key;
  };
  /** The key's place on the keyboard, which games read. */
  const codeOf = (key) => (key === ' ' ? 'Space' : /^[a-z]$/i.test(key) ? `Key${key.toUpperCase()}` : /^\d$/.test(key) ? `Digit${key}` : key);
  const act = async (action) => {
    // `times`: the click or the key press again and again (50 at most), a moment between them for the page to
    // take each; a list of the same action over and over is what a model without it writes, and may not stop writing.
    const times = Math.min(Math.max(Math.floor(Number(action.times)) || 1, 1), 50);
    const again = times > 1 ? ` ${times} times` : '';
    const moment = () => new Promise((resolve) => setTimeout(resolve, 40));
    if (typeof action.click === 'string') {
      const el = find(action.click, `${CONTROL}, ${COMBOBOX}, label, [onclick], [tabindex]`, action.nth, true, lastUsed?.matches?.(`${KEEPS_TEXT}, select`) ? lastUsed : null);
      lastUsed = el;
      el.scrollIntoView?.({ block: 'center' });
      const boxes = () => [...pageRoot().querySelectorAll('input[type="checkbox"]')];
      const box = el.tagName === 'LABEL' ? el.control : el;
      const place = times === 1 && box?.type === 'checkbox' ? boxes().indexOf(box) : -1;
      const [was, many] = [place >= 0 && box.checked, place >= 0 && boxes().length];
      for (let i = 0; i < times; i++) {
        if (i) await moment();
        await leaveField(el);
        press(el);
      }
      // (a list drawn again from what is kept, with a box that is not: it counted, and looked as if it had not)
      let forgot = '';
      if (place >= 0) {
        await moment();
        const now = boxes();
        if (!box.isConnected && now.length === many && now[place].checked === was) forgot = ` (the page drew that box again ${was ? 'still ticked' : 'without its tick'}: it has to be drawn from what is kept of its entry, checked where that is)`;
      }
      return `clicked ${describeControl(el) || `"${action.click}"`}${again}${forgot}`;
    }
    const FIELDS = 'input, textarea, [contenteditable="true"]';
    const LISTS = `select, ${COMBOBOX}`;
    /** Whether `target` is not among these controls and is among those: a list "filled", a field "selected" from. */
    const isOther = (target, these, those) => {
      try {
        find(target, these, action.nth);
        return false;
      } catch {
        try {
          return !!find(target, those, action.nth);
        } catch {
          return false;
        }
      }
    };
    if (typeof action.fill === 'string' && isOther(action.fill, FIELDS, LISTS)) action = { select: action.fill, value: action.value, nth: action.nth };
    else if (typeof action.select === 'string' && !Array.isArray(action.value) && isOther(action.select, LISTS, FIELDS)) action = { fill: action.select, value: action.value, nth: action.nth };
    if (typeof action.fill === 'string') {
      let el = find(action.fill, FIELDS, action.nth);
      // (words are for a field that takes them: one without a label, opened on a row to change "Meditate", was passed
      // over for the box to tick that is called "Meditate")
      if (el.type === 'checkbox' && !/^(?:|true|false|on|off|yes|no|0|1|x|(?:un)?(?:checked|ticked))$/i.test(clean(String(action.value ?? '')))) {
        try {
          el = find(action.fill, 'textarea, [contenteditable="true"], input:not([type="checkbox"], [type="radio"])', action.nth);
        } catch { /* (no such field: what is said of the box is right) */ }
      }
      if (el.readOnly === true) throw new Error(`"${labelOf(el) || action.fill}" is read-only: the page writes in it, and a person cannot. If it opens something to choose from, click it.`);
      if (/^(?:radio|checkbox)$/.test(el.type)) return pick(el, action.value);
      lastUsed = el;
      if (el.isContentEditable) {
        focusOn(el);
        el.textContent = String(action.value ?? '');
        el.dispatchEvent(new Event('input', { bubbles: true, composed: true }));
      } else setValue(el, String(action.value ?? ''));
      return `filled "${labelOf(el) || action.fill}" with "${action.value ?? ''}"`;
    }
    if (typeof action.select === 'string') {
      const el = find(action.select, LISTS, action.nth);
      lastUsed = el;
      if (el.tagName !== 'SELECT') return chooseIn(el, action.value);
      const optionFor = (value) => {
        const option = [...el.options].find((o) => clean(o.textContent).toLowerCase() === String(value).toLowerCase() || o.value === String(value));
        if (!option) throw new Error(`"${labelOf(el)}" has no option "${value}"; its options: ${[...el.options].map((o) => clean(o.textContent)).join(' | ')}`);
        return option;
      };
      // `value` as a list: the options chosen in a select that takes several (exactly those; an empty list, none).
      const wanted = Array.isArray(action.value) ? action.value : [action.value];
      if (el.multiple) {
        const chosen = wanted.map(optionFor);
        focusOn(el);
        for (const option of el.options) option.selected = chosen.includes(option);
        el.dispatchEvent(new Event('input', { bubbles: true, composed: true }));
        el.dispatchEvent(new Event('change', { bubbles: true, composed: true }));
        return chosen.length ? `chose ${chosen.map((o) => `"${clean(o.textContent)}"`).join(', ')} in "${labelOf(el)}"` : `chose nothing in "${labelOf(el)}"`;
      }
      if (wanted.length !== 1) throw new Error(`"${labelOf(el)}" takes one choice: give "value" one option, not a list of ${wanted.length} (a list is for a select that takes several)`);
      const option = optionFor(wanted[0]);
      setValue(el, option.value);
      return `chose "${clean(option.textContent)}" in "${labelOf(el)}"`;
    }
    if (typeof action.key === 'string') {
      // ("Control+Enter": the key, with those held)
      const parts = action.key.length > 1 ? action.key.split('+').filter(Boolean) : [action.key];
      const key = keyOf(parts.pop() ?? '+');
      const held = parts.map(keyOf);
      // (`keyCode` and `keypress` are old, and much code still asks them for Enter)
      const keyCode = KEY_CODES[key] ?? (/^[a-z0-9 ]$/i.test(key) ? key.toUpperCase().charCodeAt(0) : 0);
      const init = { key, code: codeOf(key), keyCode, ctrlKey: held.includes('Control'), shiftKey: held.includes('Shift'), altKey: held.includes('Alt'), metaKey: held.includes('Meta'), bubbles: true, cancelable: true, composed: true };
      // `hold`: the key kept down that long (ms) before it is let go, as a game that moves while a key is down reads
      // it: down and up in one instant is no time held, and nothing moves. A call's holds are HOLD_MOST in all: a
      // model that saw a game not do what it wanted asked for 20 s, 60 s, 120 s, a call after another (each 44 s
      // of the agent's time, 24 of them), and the result said the hold it got, not that it was cut.
      const asked = Math.max(Number(action.hold) || 0, 0);
      const hold = Math.min(asked, holdLeft / times);
      holdLeft -= hold * times;
      for (let i = 0; i < times; i++) {
        if (i) await moment();
        // (looked for each time: a button that starts the game and goes is there for the first press alone)
        const target = keyTarget();
        const char = key === 'Enter' ? 13 : key.length === 1 ? key.charCodeAt(0) : 0;
        const taken = !target.dispatchEvent(new KeyboardEvent('keydown', init))
          || (char > 0 && !target.dispatchEvent(new KeyboardEvent('keypress', { ...init, keyCode: char, charCode: char })));
        // What a browser does with a key nobody took: a key made here does none of it by itself.
        if (key === 'Enter' && !taken) {
          if (target.matches(`${BUTTON}, a[href]`)) target.click();
          else if (target.tagName === 'INPUT' && !activeShadow()) enterIn(target);
        }
        if (hold) await new Promise((resolve) => setTimeout(resolve, hold));
        const now = keyTarget();
        const kept = !now.dispatchEvent(new KeyboardEvent('keyup', init));
        if (key === ' ' && !taken && !kept && now === target && target.matches(`${BUTTON}, input[type="checkbox"], input[type="radio"]`)) target.click();
      }
      const cut = asked > hold + 1 ? ` (${Math.round(asked)} ms asked: a call holds keys ${HOLD_MOST / 1000} s at most in all; a few hundred ms moves a game a step or two)` : '';
      return `pressed ${action.key}${again}${hold ? `, held ${Math.round(hold)} ms${times > 1 ? ' each' : ''}` : ''}${cut}`;
    }
    if (typeof action.wait === 'number') {
      await new Promise((resolve) => setTimeout(resolve, Math.min(Math.max(action.wait, 0), 10_000)));
      return `waited ${action.wait} ms`;
    }
    throw new Error(`unknown action ${JSON.stringify(action)}: use {click}, {fill, value}, {select, value} (value a list where the select takes several), {key} (with times or hold) or {wait}`);
  };
  // A frame off screen gets no animation frames, so a timer also ends the wait.
  const settle = () =>
    new Promise((resolve) => {
      let done = false;
      const finish = () => {
        if (done) return;
        done = true;
        setTimeout(resolve, 250);
      };
      requestAnimationFrame(finish);
      setTimeout(finish, 100);
    });

  // --- WebGL ------------------------------------------------------------------
  // A WebGL canvas keeps its picture only until the frame is shown, so the
  // screenshot (which reads canvases as images) would find it blank. Every
  // WebGL context here keeps its drawing buffer instead: three.js (SoftN's
  // Scene3D) always asks for preserveDrawingBuffer: false, so it is forced,
  // not just defaulted. It costs a little speed, which a preview can spare.
  const getContext = HTMLCanvasElement.prototype.getContext;
  HTMLCanvasElement.prototype.getContext = function (type, attributes, ...rest) {
    if (type === 'webgl' || type === 'webgl2' || type === 'experimental-webgl') attributes = { ...(attributes && typeof attributes === 'object' ? attributes : {}), preserveDrawingBuffer: true };
    return getContext.call(this, type, attributes, ...rest);
  };

  // --- bytes the page already holds ---------------------------------------------
  // The SoftN runtime's CSP lets fetch() reach only the runtime's own folder, so
  // a 3D model from the app's assets (a data: URL) and the textures inside a GLB
  // (blob: URLs three.js makes and then fetches) would be refused. Those bytes
  // are already in the frame: fetch() answers them here, without the network.
  const blobs = new Map();
  const createObjectURL = URL.createObjectURL;
  const revokeObjectURL = URL.revokeObjectURL;
  URL.createObjectURL = function (object) {
    const url = createObjectURL.call(URL, object);
    if (object instanceof Blob) blobs.set(url, object);
    return url;
  };
  URL.revokeObjectURL = function (url) {
    blobs.delete(String(url));
    return revokeObjectURL.call(URL, url);
  };
  /** A data: URL's bytes as a response, as fetch() would give them. */
  const dataResponse = (url) => {
    const comma = url.indexOf(',');
    if (comma < 0) throw new TypeError('Failed to fetch: malformed data: URL');
    const meta = url.slice(5, comma);
    const body = url.slice(comma + 1);
    let bytes;
    if (/;base64$/i.test(meta)) {
      const binary = atob(decodeURIComponent(body));
      bytes = new Uint8Array(binary.length);
      for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
    } else bytes = new TextEncoder().encode(decodeURIComponent(body));
    return new Response(bytes, { status: 200, headers: { 'content-type': meta.replace(/;base64$/i, '') || 'text/plain;charset=US-ASCII' } });
  };
  const nativeFetch = window.fetch;
  window.fetch = function (input, init) {
    const url = typeof input === 'string' ? input : input instanceof URL ? input.href : input && typeof input.url === 'string' ? input.url : '';
    if (blobs.has(url)) {
      const blob = blobs.get(url);
      return Promise.resolve(new Response(blob, { status: 200, headers: { 'content-type': blob.type || 'application/octet-stream' } }));
    }
    if (/^data:/i.test(url)) {
      try {
        return Promise.resolve(dataResponse(url));
      } catch (error) {
        return Promise.reject(error);
      }
    }
    return nativeFetch.call(this, input, init);
  };

  // --- screenshots ------------------------------------------------------------
  const MAX_PAGE_HEIGHT = 12_000;
  const MOST_DRAWS = 5;
  const opaque = (color) => color && color !== 'transparent' && !/rgba\([^)]*,\s*0\)$/.test(color);
  const syncLiveControlsAndCanvases = (origRoot, cloneRoot) => {
    const origInputs = origRoot.querySelectorAll('input, textarea, select');
    const cloneInputs = cloneRoot.querySelectorAll('input, textarea, select');
    for (let i = 0; i < Math.min(origInputs.length, cloneInputs.length); i++) {
      const o = origInputs[i];
      const c = cloneInputs[i];
      if (o.tagName === 'TEXTAREA') {
        c.value = o.value;
        c.textContent = o.value;
      } else if (o.tagName === 'SELECT') {
        for (let j = 0; j < Math.min(o.options.length, c.options.length); j++) {
          if (o.options[j].selected) c.options[j].setAttribute('selected', '');
          else c.options[j].removeAttribute('selected');
        }
      } else if (o.type === 'checkbox' || o.type === 'radio') {
        c.checked = o.checked;
        if (o.checked) c.setAttribute('checked', '');
        else c.removeAttribute('checked');
      } else {
        c.value = o.value;
        c.setAttribute('value', o.value);
      }
    }
    const origCanvases = origRoot.querySelectorAll('canvas');
    const cloneCanvases = cloneRoot.querySelectorAll('canvas');
    for (let i = 0; i < Math.min(origCanvases.length, cloneCanvases.length); i++) {
      const o = origCanvases[i];
      const c = cloneCanvases[i];
      if (!o.width || !o.height) continue;
      c.width = o.width;
      c.height = o.height;
      try {
        c.getContext('2d')?.drawImage(o, 0, 0);
      } catch {
        /* tainted or empty canvas */
      }
    }
  };
  const shoot = async (fullPage) => {
    const lib = window.modernScreenshot;
    if (!lib) throw new Error('the screenshot library is not installed here (run npm install, then reload OAIY)');
    const sr = activeShadow();
    const root = document.documentElement;
    const width = window.innerWidth;
    let captureTarget = root;
    let mirror = null;
    let pageHeight;
    let scrollY;
    let background;
    if (sr) {
      const docRoot = sr.querySelector('[data-softn-docroot]') || sr.querySelector('[data-softn-extension-viewport]') || sr;
      const viewport = sr.querySelector('[data-softn-viewport]') || sr.querySelector('[data-softn-extension-viewport]') || docRoot;
      scrollY = Math.round(viewport.scrollTop || docRoot.scrollTop || window.scrollY || 0);
      pageHeight = Math.max(viewport.scrollHeight || 0, docRoot.scrollHeight || 0, window.innerHeight);
      const height = fullPage ? Math.min(pageHeight, MAX_PAGE_HEIGHT) : Math.min(pageHeight, scrollY + window.innerHeight);
      background = [
        viewport.nodeType === 1 && getComputedStyle(viewport).backgroundColor,
        docRoot.nodeType === 1 && getComputedStyle(docRoot).backgroundColor,
        document.body && getComputedStyle(document.body).backgroundColor,
        getComputedStyle(root).backgroundColor,
      ].find(opaque) || '#ffffff';
      // Mirror the closed container ShadowRoot into a temporary light-DOM container so
      // modern-screenshot renders all shadow styles, controls, and canvases accurately.
      mirror = document.createElement('div');
      mirror.setAttribute('data-bot-capture-mirror', '');
      mirror.setAttribute('style', `position: fixed; left: 0; top: 0; width: ${width}px; height: ${height}px; overflow: hidden; pointer-events: none; z-index: -1; background: ${background};`);
      for (const child of sr.childNodes) {
        if (child.nodeType === 1 && child.tagName === 'STYLE') {
          const st = document.createElement('style');
          st.textContent = (child.textContent || '').replace(/:host\b/g, '[data-bot-capture-mirror]');
          mirror.appendChild(st);
        } else if (child.nodeType === 1 && child.tagName === 'LINK' && child.getAttribute('rel') === 'stylesheet') {
          mirror.appendChild(child.cloneNode(true));
        }
      }
      if (docRoot.nodeType === 1) {
        const cloned = docRoot.cloneNode(true);
        for (const st of cloned.querySelectorAll('style')) {
          st.textContent = (st.textContent || '').replace(/:host\b/g, '[data-bot-capture-mirror]');
        }
        if (fullPage) {
          cloned.style.height = 'auto';
          cloned.style.maxHeight = 'none';
          cloned.style.overflow = 'visible';
          const vp = cloned.querySelector('[data-softn-viewport]');
          if (vp) {
            vp.style.height = 'auto';
            vp.style.maxHeight = 'none';
            vp.style.overflow = 'visible';
          }
        }
        syncLiveControlsAndCanvases(docRoot, cloned);
        mirror.appendChild(cloned);
      }
      document.body.appendChild(mirror);
      captureTarget = mirror;
    } else {
      scrollY = Math.round(window.scrollY);
      pageHeight = Math.max(root.scrollHeight, document.body ? document.body.scrollHeight : 0, window.innerHeight);
      background = [document.body && getComputedStyle(document.body).backgroundColor, getComputedStyle(root).backgroundColor].find(opaque) || '#ffffff';
    }
    const height = fullPage ? Math.min(pageHeight, MAX_PAGE_HEIGHT) : Math.min(pageHeight, scrollY + window.innerHeight);
    // The library learns each element's default style from a blank iframe it
    // makes; in this sandboxed frame that iframe would be another origin, so it
    // gets a shadow root instead, where browser defaults apply and the page's
    // stylesheets do not.
    const host = document.createElement('div');
    host.setAttribute('style', 'all: initial; position: fixed; left: -10000px; top: 0; visibility: hidden; pointer-events: none;');
    const blank = host.attachShadow({ mode: 'closed' }).appendChild(document.createElement('div'));
    blank.setAttribute('style', 'all: initial;');
    root.appendChild(host);
    const sandbox = {
      contentWindow: {
        document: { createElement: (n) => document.createElement(n), createElementNS: (ns, n) => document.createElementNS(ns, n), body: blank },
        getComputedStyle: (el, pseudo) => getComputedStyle(el, pseudo),
      },
      remove: () => {},
    };
    let whole;
    try {
      const context = await lib.createContext(captureTarget, { width, height, scale: 1, backgroundColor: background, timeout: 15_000, filter: (node) => node !== host && (mirror ? true : node !== mirror) });
      context.sandbox = sandbox;
      // In WebKit and Firefox the library draws the picture again for each image the page holds, 100 ms and more
      // apart (a picture's own images show only on a later draw there), and it counts every element with a
      // gradient as one. A game board of 400 cells with gradients was 400 draws and two minutes, which the preview
      // does not wait for: "did not answer within 60 s", every time, in OAIY's own window. A few draws show the images.
      let draws = 0;
      Object.defineProperty(context, 'drawImageCount', { configurable: true, get: () => Math.min(draws, MOST_DRAWS), set: (n) => (draws = n) });
      whole = await lib.domToCanvas(context);
      lib.destroyContext(context);
    } finally {
      host.remove();
      if (mirror) mirror.remove();
    }
    let canvas = whole;
    if (!fullPage) {
      canvas = document.createElement('canvas');
      canvas.width = width;
      canvas.height = window.innerHeight;
      const ctx = canvas.getContext('2d');
      ctx.fillStyle = background;
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      ctx.drawImage(whole, 0, -scrollY);
    }
    const blob = await new Promise((resolve, reject) => canvas.toBlob((b) => (b ? resolve(b) : reject(new Error('the page could not be drawn'))), 'image/png'));
    return { png: await blob.arrayBuffer(), width: canvas.width, height: canvas.height, pageHeight, scrollY, cut: fullPage && pageHeight > MAX_PAGE_HEIGHT };
  };

  window.addEventListener('message', async (event) => {
    const data = event.data;
    if (event.source !== parentWindow || !data) return;
    if (data.type === 'webpage:init' && typeof data.bridgeToken === 'string' && data.bridgeToken && !bridgeToken) {
      bridgeToken = data.bridgeToken;
      post({ type: 'bot:bridge' });
      return;
    }
    if (data.__oaiyAgent !== true || typeof data.id !== 'number') return;
    if (bridgeToken && data.__oaiyToken !== bridgeToken) return;
    let result;
    const done = [];
    try {
      if (data.type === 'bot:inspect') {
        result = { ok: true, page: describe() };
      } else if (data.type === 'bot:act') {
        // (20 actions a call, and said where there were more: the rest were dropped without a word, and a model
        // that saw nothing come of them wrote them again)
        const actions = Array.isArray(data.actions) ? data.actions : [];
        holdLeft = HOLD_MOST;
        // (a call waits for the backend this long in all, ms: an app may ask it something without end)
        let patience = 8000;
        // (a press that came to nothing is said to have: a Delete button with nothing behind it was pressed over and over)
        const pressed = (action) => typeof action.click === 'string' && !lastUsed?.matches?.(KEEPS_TEXT) && !pageRoot()?.querySelector('canvas, softn-scene3d, video, audio');
        for (const action of actions.slice(0, MOST_ACTIONS)) {
          const asked = backend.asked;
          refused = [];
          // (a press that changes how the page looks, such as its colours, has done something)
          const now = () => `${describe()}\n${activeShadow()?.innerHTML ?? document.documentElement.outerHTML}`;
          const before = typeof action.click === 'string' ? now() : '';
          const came = () => {
            if (!refused.length && pressed(action) && now() === before) done[done.length - 1] += ', and nothing on the page changed';
          };
          done.push(await act(action));
          await settle();
          if (refused.length && (action.click || action.key)) done[done.length - 1] += `, but the browser did not send the form. ${[...new Set(refused)].join(' ')}`;
          // (what the page shows of an action follows its backend's answer)
          if (backend.asked === asked && !backend.waiting.size) {
            came();
            continue;
          }
          const from = performance.now();
          const unanswered = await backendAnswered(patience);
          patience -= performance.now() - from;
          await settle();
          if (unanswered) done[done.length - 1] += `, but the app's backend ${unanswered}: the page is as it was before that`;
          else came();
        }
        if (actions.length > MOST_ACTIONS) done.push(`the other ${actions.length - MOST_ACTIONS} actions were not run (${MOST_ACTIONS} a call at most; "times" repeats one)`);
        result = { ok: true, done, page: describe() };
      } else if (data.type === 'bot:backend') {
        for (let i = 0; i < 40 && !backend.started; i++) await new Promise((resolve) => setTimeout(resolve, 25));
        result = { ok: true, page: '', unanswered: await backendAnswered(8000) };
      } else if (data.type === 'bot:screenshot') {
        result = { ok: true, page: '', shot: await shoot(data.fullPage === true) };
      } else {
        result = { ok: false, error: `unknown request ${data.type}` };
      }
    } catch (error) {
      result = { ok: false, error: error instanceof Error ? error.message : String(error), done, page: describe() };
    }
    post({ type: 'bot:reply', id: data.id, result });
  });
  post({ type: 'bot:bridge' });
})();
