// What the Agent sees of a page, and where on it things are. Runs in a world of its own beside the page's scripts
// (browser.rs), which can neither read it nor change it. `oaiyPage.run(what, args)` answers with plain data.
(() => {
  const refs = new Map();
  const known = new WeakMap();
  let next = 1;
  const refOf = (el) => {
    let ref = known.get(el);
    if (!ref) {
      ref = `e${next++}`;
      known.set(el, ref);
      refs.set(ref, new WeakRef(el));
    }
    return ref;
  };

  const squeeze = (s) => (s || '').replace(/[\s\u00a0\u200b]+/g, ' ').trim();
  const cut = (s, n) => (s.length > n ? `${s.slice(0, n - 1)}…` : s);
  const title = () => cut(squeeze(String(document.title)), 300);
  const address = () => cut(location.href, 4000);
  const quoted = (s, n = 100) => `"${cut(squeeze(s), n).replace(/"/g, "'")}"`;
  const SKIP = new Set(['SCRIPT', 'STYLE', 'NOSCRIPT', 'TEMPLATE', 'SVG', 'HEAD', 'META', 'LINK', 'OBJECT', 'EMBED', 'CANVAS', 'AUDIO', 'VIDEO']);
  const INLINE = /^(inline|contents|ruby)/;

  const shown = (el, style) => {
    if (style.display === 'none' || style.visibility === 'hidden' || style.visibility === 'collapse') return false;
    if (Number(style.opacity) === 0 && el.tagName !== 'INPUT') return false;
    if (style.display === 'contents') return true;
    // (text put out of sight for a reader that is no person)
    const box = el.getBoundingClientRect();
    if (box.width <= 1 && box.height <= 1 && style.overflow !== 'visible') return false;
    return !(box.right < -2000 || box.bottom + scrollY < -2000 || parseFloat(style.textIndent) < -900);
  };

  const ROLES = new Set(['button', 'link', 'tab', 'menuitem', 'menuitemcheckbox', 'menuitemradio', 'checkbox', 'radio', 'switch', 'option', 'combobox', 'textbox', 'searchbox', 'slider', 'spinbutton', 'treeitem']);
  /** What `el` is to someone using the page, or null where it is only text. */
  const roleOf = (el, style) => {
    const given = (el.getAttribute('role') || '').split(' ')[0];
    if (ROLES.has(given)) return given;
    switch (el.tagName) {
      case 'A': return el.hasAttribute('href') ? 'link' : null;
      case 'BUTTON': case 'SUMMARY': return 'button';
      case 'SELECT': return 'combobox';
      case 'TEXTAREA': return 'textbox';
      case 'INPUT':
        switch (el.type) {
          case 'hidden': return null;
          case 'button': case 'submit': case 'reset': case 'image': return 'button';
          case 'checkbox': return 'checkbox';
          case 'radio': return 'radio';
          case 'range': return 'slider';
          case 'search': return 'searchbox';
          case 'file': return 'file box';
          default: return 'textbox';
        }
      default:
    }
    if (el.isContentEditable && !el.parentElement?.isContentEditable) return 'textbox';
    // (made clickable by a script alone: it has the hand, and what holds it does not)
    if (style.cursor === 'pointer' && el.parentElement && getComputedStyle(el.parentElement).cursor !== 'pointer' && !el.querySelector('a[href],button,input,select,textarea') && squeeze(el.innerText).length <= 120 && el.tagName !== 'LABEL') return 'button';
    return null;
  };

  /** A label's own words, without those of the box in it. */
  const wordsOf = (label) => {
    let said = '';
    const add = (n) => {
      if (n.nodeType === Node.TEXT_NODE) said += n.data;
      else if (n.nodeType === Node.ELEMENT_NODE && !/^(SELECT|TEXTAREA|INPUT|SCRIPT|STYLE)$/.test(n.tagName)) for (const c of n.childNodes) add(c);
      said += n.nodeType === Node.ELEMENT_NODE ? ' ' : '';
    };
    add(label);
    return said;
  };
  const byIds = (el, ids) => ids.split(/\s+/).map((id) => el.getRootNode().getElementById?.(id)?.innerText || '').join(' ');
  const nameOf = (el) => {
    const labelled = el.getAttribute('aria-labelledby');
    const own = el.tagName === 'INPUT' && /^(button|submit|reset)$/.test(el.type) ? el.value || el.type : '';
    const box = /^(INPUT|SELECT|TEXTAREA)$/.test(el.tagName) || el.isContentEditable;
    return squeeze(
      (labelled && byIds(el, labelled)) ||
        el.getAttribute('aria-label') ||
        own ||
        (box && squeeze([...(el.labels || [])].map(wordsOf).join(' '))) ||
        (!box && el.innerText) ||
        el.getAttribute('alt') || el.querySelector?.('img[alt]')?.alt || el.getAttribute('placeholder') || el.getAttribute('title') || (box && el.name) || '',
    );
  };
  /** What a box is called, by whoever made the page and on it: `cardNumber` and `card_number` are both "card number". */
  const calledBy = (el) => `${`${el.getAttribute('name') || ''} ${el.id}`.replace(/([a-z])([A-Z])/g, '$1 $2').replace(/[^\p{L}\p{N}]+/gu, ' ')} ${cut(nameOf(el), 60)} ${cut(squeeze(el.getAttribute('placeholder')), 60)}`;
  const CODE = /pass ?(word|code|phrase|wort|wd)|\bpwd|kennwort|contrase[nñ]a|mot de passe|\bsenha|wachtwoord|\bpin\b(?! ?code)|\b(one ?time|verification|security|sign ?in|log ?in|authentication|auth|2fa|sms) ?(code|pin)\b|\botp\b/i;
  const CARD = /\b(card|cc|credit|debit) ?(number|num|no|nr)\b|\bcvv2?\b|\bcvc2?\b|\bcsc\b|\biban\b/i;
  /** Why the Agent does not write in `el`, or ''. */
  const secret = (el) => {
    if (el?.tagName !== 'INPUT') return '';
    const auto = el.autocomplete || '';
    if (el.type === 'file') return 'a file';
    if (el.type === 'password' || /password|one-time-code/.test(auto)) return CARD.test(calledBy(el)) ? "a payment card's details" : 'a password or sign-in code';
    if (/\bcc-/.test(auto)) return "a payment card's details";
    if (!/^(text|tel|number)$/.test(el.type)) return '';
    const called = calledBy(el);
    return CARD.test(called) ? "a payment card's details" : CODE.test(called) ? 'a password or sign-in code' : '';
  };
  const NEVER = (why) => `this box is for ${why}, which the Agent never fills: that is the person's to do`;
  const valueOf = (el) => {
    if (el.tagName === 'SELECT') return [...el.selectedOptions].map((o) => squeeze(o.label)).join(', ');
    if (el.tagName === 'INPUT' || el.tagName === 'TEXTAREA') return secret(el) ? (el.value ? '(filled)' : '') : el.value;
    return el.isContentEditable ? squeeze(el.innerText) : '';
  };
  /** Where a link goes, in short: the path alone on this site. Not said where it is long (it is clicked, or the page read for it). */
  const goesTo = (el) => {
    if (!/^https?:/.test(el.href || '')) return '';
    const url = new URL(el.href);
    const to = url.origin === location.origin ? url.pathname + url.search + url.hash : url.href;
    return to.length <= 80 ? ` to ${to}` : '';
  };
  const control = (el, role) => {
    const states = [];
    if (role === 'checkbox' || role === 'radio' || role === 'switch') states.push(el.checked || el.getAttribute('aria-checked') === 'true' ? 'checked' : 'not checked');
    if (el.disabled || el.getAttribute('aria-disabled') === 'true') states.push('disabled');
    if (el.required || el.getAttribute('aria-required') === 'true') states.push('required');
    if (el.getAttribute('aria-expanded')) states.push(el.getAttribute('aria-expanded') === 'true' ? 'open' : 'closed');
    if (el.getAttribute('aria-selected') === 'true' || (el.getAttribute('aria-current') || 'false') !== 'false') states.push('selected');
    if (el.validationMessage && el.value) states.push(`wrong: ${cut(squeeze(el.validationMessage), 80)}`);
    let line = `- ${role} ${quoted(nameOf(el))} [ref=${refOf(el)}]`;
    if (role === 'link') line += goesTo(el);
    if (/^(textbox|searchbox|combobox|slider|spinbutton)$/.test(role)) line += ` value=${quoted(valueOf(el))}`;
    if (role === 'file box' || secret(el)) states.push('yours to fill');
    if (states.length) line += ` (${states.join(', ')})`;
    if (el.tagName === 'SELECT') {
      const options = [...el.options].map((o) => squeeze(o.label)).filter(Boolean);
      line += ` options: ${options.slice(0, 15).map((o) => quoted(o, 50)).join(', ')}${options.length > 15 ? `, and ${options.length - 15} more` : ''}`;
    }
    return line;
  };

  // ---- what is drawn over the page for whoever watches

  /** Not the page's: nothing here reads it, and no click lands on it. Made without markup, which some pages forbid. */
  let drawn = null;
  const styled = (el, style) => Object.assign(el.style, style) && el;
  const svg = (tag, attributes, ...children) => {
    const el = document.createElementNS('http://www.w3.org/2000/svg', tag);
    for (const [k, v] of Object.entries(attributes)) el.setAttribute(k, v);
    el.append(...children);
    return el;
  };
  const drawing = () => {
    if (!drawn?.host.isConnected) {
      const host = document.createElement('div');
      host.setAttribute('aria-hidden', 'true');
      host.popover = 'manual';
      host.style.cssText = 'all:initial;display:block;position:fixed;inset:0;width:auto;height:auto;margin:0;padding:0;border:0;background:none;overflow:visible;pointer-events:none;z-index:2147483647';
      const pointer = styled(svg('svg', { width: 52, height: 52, viewBox: '0 0 24 24' }, svg('path', { d: 'M3 2 L3 19.5 L7.6 15.4 L10.6 22 L13.9 20.5 L11 14.1 L17.2 13.9 Z', fill: '#7c3aed', stroke: '#fff', 'stroke-width': 1.5, 'stroke-linejoin': 'round' })), { position: 'absolute', left: '-6px', top: '-4px', filter: 'drop-shadow(0 2px 5px rgba(0,0,0,.45))', visibility: 'hidden' });
      const ring = styled(document.createElement('div'), { position: 'absolute', left: '-28px', top: '-28px', width: '56px', height: '56px', boxSizing: 'border-box', borderRadius: '50%', border: '5px solid #7c3aed', opacity: '0' });
      const marks = document.createElement('div');
      host.attachShadow({ mode: 'closed' }).append(marks, ring, pointer);
      (document.documentElement || document).append(host);
      drawn = { host, pointer, ring, marks, at: null };
    }
    try {
      // (over a dialog that opened since)
      drawn.host.hidePopover();
      drawn.host.showPopover();
    } catch {
      // (a browser without them draws it over all but such a dialog)
    }
    return drawn;
  };
  const still = () => matchMedia('(prefers-reduced-motion: reduce)').matches;
  const pause = (ms) => new Promise((done) => setTimeout(done, ms));
  /** Shown to go from where it was (`from`, on a page it was not on yet) to x and y, and to press there. */
  const point = async ({ x, y, from, press }) => {
    const { pointer, ring, at } = drawing();
    const start = at || from || { x: innerWidth / 2, y: innerHeight / 2 };
    const to = (p) => `translate(${p.x}px, ${p.y}px)`;
    const ms = still() ? 0 : Math.min(600, 180 + Math.hypot(x - start.x, y - start.y) * 0.6);
    pointer.style.visibility = 'visible';
    const go = pointer.animate([{ transform: to(start) }, { transform: to({ x, y }) }], { duration: ms, easing: 'cubic-bezier(.3,.7,.2,1)' });
    pointer.style.transform = to({ x, y });
    // (moved by what its growing does not multiply)
    ring.style.translate = `${x}px ${y}px`;
    drawn.at = { x, y };
    // (a page out of sight does not move: it is not waited for)
    await Promise.race([go.finished.catch(() => null), pause(ms + 100)]);
    if (press && !still()) ring.animate([{ opacity: 1, scale: 0.3 }, { opacity: 0, scale: 1.5 }], { duration: 650, easing: 'ease-out' });
    return {};
  };

  const kids = (node) => (node.shadowRoot ? node.shadowRoot.childNodes : node.tagName === 'SLOT' && node.assignedNodes().length ? node.assignedNodes() : node.childNodes);
  /** An element's place on the whole window, the frames it is in counted. */
  const boxOf = (el) => {
    let { left, top, width, height } = (el.getClientRects()[0] || el.getBoundingClientRect());
    for (let view = el.ownerDocument.defaultView; view && view !== window; view = view.parent) {
      const frame = view.frameElement?.getBoundingClientRect();
      if (!frame) break;
      left += frame.left + view.frameElement.clientLeft;
      top += frame.top + view.frameElement.clientTop;
    }
    return { left, top, width, height };
  };

  /**
   * The page in lines. `reading`: as a document (headings, lists, links with where they go), all of it; otherwise as what
   * can be used (each control with its ref) from the top of the window down, its text in short.
   */
  const walk = (most, reading) => {
    const lines = [];
    let chars = 0;
    let text = '';
    let over = 0;
    let above = 0;
    let named = 0;
    const put = (line) => {
      if (!line) return;
      if (chars + line.length + 1 > most) {
        over++;
        return;
      }
      lines.push(line);
      chars += line.length + 1;
    };
    const flush = (prefix = '') => {
      const said = squeeze(text);
      text = '';
      if (!said || !/[\p{L}\p{N}]/u.test(said)) return;
      put(reading ? prefix + said : prefix.startsWith('#') ? `- heading ${quoted(said, 160)}` : `- text: ${cut(said, 300)}`);
    };
    // (what was scrolled past is not said again, in the window or in the box the page is scrolled in; each part is judged
    // by its own place, as a bar that stays at the top may be held by something that went)
    const pane = reading ? null : paneOf(0, 1);
    const moved = !reading && (scrollY > 0 || pane?.scrollTop > 0);
    const edge = moved && pane ? Math.max(0, boxOf(pane).top) : 0;
    let held = false;
    let past = false;
    let first = null;
    const gone = (node) => {
      const box = boxOf(node);
      return box.height > 0 && box.top + box.height <= (held ? edge : 0);
    };
    const visit = (node, prefix) => {
      if (node.nodeType === Node.TEXT_NODE) {
        // (a label's words are its box's name, and said with it)
        if (past) above += squeeze(node.data) ? 1 : 0;
        else if (!named) text += node.data;
        return;
      }
      if (node.nodeType !== Node.ELEMENT_NODE) return;
      if (node === first) return;
      if (!moved) {
        said(node, prefix);
        return;
      }
      const was = [held, past];
      if (node === pane) held = true;
      if (!INLINE.test(node.ownerDocument.defaultView.getComputedStyle(node).display)) past = gone(node);
      said(node, prefix);
      [held, past] = was;
    };
    const said = (node, prefix) => {
      if (SKIP.has(node.tagName.toUpperCase()) || node === drawn?.host) return;
      if (node.getAttribute('aria-hidden') === 'true' && !node.contains(node.ownerDocument.activeElement)) return;
      const style = node.ownerDocument.defaultView.getComputedStyle(node);
      if (!shown(node, style)) return;
      const inline = INLINE.test(style.display);
      if (node.tagName === 'BR') {
        text += reading ? '\n' : ' ';
        return;
      }
      if (node.tagName === 'IFRAME') {
        flush(prefix);
        let inner = null;
        try {
          inner = node.contentDocument?.body;
        } catch {
          inner = null;
        }
        if (inner) for (const child of inner.childNodes) visit(child, '');
        else if (/^https?:/.test(node.src)) put(`- frame of another site: ${cut(node.src, 200)}`);
        flush();
        return;
      }
      if (node.tagName === 'IMG') {
        if (squeeze(node.alt)) text += ` [picture: ${cut(squeeze(node.alt), 120)}] `;
        return;
      }
      const role = roleOf(node, style);
      if (role && !reading) {
        if (moved && gone(node)) {
          above++;
          return;
        }
        flush(prefix);
        put(control(node, role));
        return;
      }
      const box = !reading && node.tagName === 'LABEL' ? node.control : null;
      if (box) {
        flush(prefix);
        const its = box.ownerDocument.defaultView.getComputedStyle(box);
        // (the box itself may be out of sight, and the label drawn as one)
        if (!shown(box, its) && roleOf(box, its)) put(control(box, roleOf(box, its)));
        named++;
        for (const child of kids(node)) visit(child, '');
        named--;
        return;
      }
      if (reading && node.tagName === 'A' && /^https?:/.test(node.href) && squeeze(node.innerText)) {
        text += ` [${squeeze(node.innerText).replace(/[[\]]/g, '')}](${node.href}) `;
        return;
      }
      if (reading && /^(BUTTON|SELECT|TEXTAREA|INPUT)$/.test(node.tagName)) return;
      if (reading && node.tagName === 'PRE') {
        flush(prefix);
        put(`\`\`\`\n${node.innerText.replace(/\n+$/, '')}\n\`\`\``);
        return;
      }
      if (reading && node.tagName === 'TR') {
        flush(prefix);
        put([...node.cells].map((c) => squeeze(c.innerText)).join(' | '));
        return;
      }
      const heading = /^H([1-6])$/.exec(node.tagName);
      const mine = heading ? `${'#'.repeat(Number(heading[1]))} ` : node.tagName === 'LI' ? '- ' : node.tagName === 'BLOCKQUOTE' ? '> ' : prefix;
      if (!inline) flush(prefix);
      for (const child of kids(node)) visit(child, inline ? prefix : mine);
      if (!inline) flush(mine);
      else if (style.display !== 'contents') text += ' ';
    };
    // (what lies over the page is dealt with before the page is)
    const dialog = reading ? null : onTop();
    if (dialog) {
      put('- over the page:');
      visit(dialog, '');
      flush();
      put('- the page under it:');
      first = dialog;
    }
    if (document.body) for (const child of kids(document.body)) visit(child, '');
    flush();
    return { lines, over, above };
  };

  const everything = (root = document, out = []) => {
    for (const el of root.querySelectorAll('*')) {
      out.push(el);
      if (el.shadowRoot) everything(el.shadowRoot, out);
      if (isFrame(el) && inside(el)) everything(inside(el), out);
    }
    return out;
  };

  /** The words beside a control, which tell it from others of its name: its row's, or its part's. */
  const besides = (el, name) => {
    for (let at = el.parentElement, n = 0; at && n < 6; at = at.parentElement, n++) {
      const words = squeeze(at.innerText);
      if (words.length > 200) break;
      if (words.length > name.length + 2) return ` (in ${quoted(words, 80)})`;
    }
    return '';
  };

  /** The element a target names: its ref ("e12", "@e12", "[ref=e12]"), a CSS selector, or a control's own words. */
  const find = (target) => {
    const asked = squeeze(String(target ?? ''));
    if (!asked) return { error: 'say which one: target is a ref from the page, such as "e12"' };
    const ref = /^\[?(?:@|ref=)?(e\d+)\]?$/.exec(asked)?.[1];
    if (ref) {
      const el = refs.get(ref)?.deref();
      return el?.isConnected ? { el } : { error: `${ref} is not on the page now: look at the page again and use a ref from there` };
    }
    try {
      const el = document.querySelector(asked);
      if (el) return { el };
    } catch {
      // (no selector: the words on it)
    }
    const words = asked.replace(/^["']|["']$/g, '').toLowerCase();
    const named = everything()
      .filter((el) => roleOf(el, getComputedStyle(el)) && shown(el, getComputedStyle(el)))
      .map((el) => ({ el, name: nameOf(el).toLowerCase() }));
    const same = named.filter((n) => n.name === words);
    const near = same.length ? same : named.filter((n) => n.name.includes(words));
    // (a menu's link and the same at the foot of the page are one)
    const to = near[0]?.el.tagName === 'A' ? near[0].el.href : '';
    if (near.length === 1 || (to && near.every((n) => n.el.tagName === 'A' && n.el.href === to && n.name === near[0].name))) return { el: near[0].el };
    if (near.length > 1) return { error: `${near.length} things on the page are called that: ${near.slice(0, 8).map((n) => `${refOf(n.el)} ${quoted(n.name, 50)}${besides(n.el, n.name)}`).join(', ')}. Give the ref of the one you mean` };
    return { error: `nothing on the page is ${quoted(asked)}: look at the page and use a ref from there` };
  };

  // ---- what is sent only when the person said so

  /** `el` or the nearest around it that `selector` names, out of the shadow roots it is in. */
  const around = (el, selector) => {
    for (let at = el; at; at = at.getRootNode().host) {
      const got = at.closest(selector);
      if (got) return got;
    }
    return null;
  };
  /** The document of a frame, where it is this site's (null: another's, which nothing here sees into). */
  const inside = (frame) => {
    try {
      return frame.contentDocument ?? null;
    } catch {
      return null;
    }
  };
  const isFrame = (el) => /^(IFRAME|FRAME|OBJECT|EMBED)$/.test(el?.tagName ?? '');
  const ANOTHERS = 'that is a part of the page from another site (an embedded frame), which cannot be looked into, so the Agent does not use it: open its own address, or leave it to the person';
  /** Where the page's keys go now. */
  const active = () => {
    for (let el = document.activeElement; ; ) {
      const inner = el?.shadowRoot?.activeElement || (isFrame(el) && inside(el)?.activeElement);
      if (!inner) return el;
      el = inner;
    }
  };

  const SEARCH = /(^|[^\p{L}])(search|find|look ?up|go|filter|check (availability|prices?)|buscar?|chercher|rechercher?|recherche|suchen?|finden|cerca|trova|zoek(en)?|pesquisar?|procurar|поиск|найти)(?!\p{L})|搜|検索|검색/iu;
  const searching = (el) => el.type === 'search' || el.enterKeyHint === 'search' || !!around(el, '[role=search],search') || /^(q|query|search|s|keywords?)$/i.test(el.getAttribute('name') || '') || (el.tagName === 'INPUT' && SEARCH.test(nameOf(el)));
  const AUTO = /^(name|given-name|family-name|email|tel|street-address|address-|postal-code|bday|organization|username)/;
  /** Words that say a box is about a person, whatever else its form is for; and those that say so unless it is a search. */
  const SURELY = /(phone|mobile|e ?-?mail|(full|first|last|given|family|your) name|surname|birth|\bdob\b|correo|tel[eé]fono|apellid|courriel|t[eé]l[eé]phone|pr[eé]nom|vorname|nachname|telefon|cognome|sobrenome)/i;
  const LIKELY = /\b(name|address|street|suburb|nombre|direcci[oó]n|nom|adresse|stra(ß|ss)e|nome|indirizzo|endere[cç]o)\b/i;

  /** What a form (or, with none, the page) holds: its filled boxes, its choices and its ticks, in their order. */
  const holds = (form) => {
    const own = form ? Object.getOwnPropertyDescriptor(HTMLFormElement.prototype, 'elements').get.call(form) : [];
    return [...new Set([...everything(form || document), ...own])].flatMap((el) => {
      const said = (value, typed) => [{ el, typed, name: cut(nameOf(el) || el.type || 'text', 60), value: cut(squeeze(value), 300) }];
      if (el.tagName === 'INPUT') {
        if (/^(checkbox|radio)$/.test(el.type)) return el.checked ? said(el.type === 'radio' ? 'chosen' : 'ticked', false) : [];
        if (/^(hidden|submit|image|button|reset|range|color)$/.test(el.type) || !el.value) return [];
        return said(el.type === 'file' ? [...el.files].map((f) => f.name).join(', ') : valueOf(el), !searching(el));
      }
      if (el.tagName === 'TEXTAREA') return el.value ? said(el.value, !searching(el)) : [];
      if (el.tagName === 'SELECT') return el.value && el.selectedIndex > 0 ? said(valueOf(el), false) : [];
      return el.isContentEditable && !el.parentElement?.isContentEditable && squeeze(el.innerText) ? said(el.innerText, !searching(el)) : [];
    });
  };
  const sure = ({ el }) => /^(email|tel|file|password)$/.test(el.type) || el.tagName === 'TEXTAREA' || el.isContentEditable || AUTO.test(el.autocomplete || '') || SURELY.test(calledBy(el));

  const PRESSABLE = ['button', 'link', 'menuitem', 'menuitemcheckbox', 'menuitemradio', 'switch', 'tab', 'option', 'checkbox', 'radio', 'combobox', 'textbox', 'searchbox', 'slider', 'spinbutton', 'treeitem'];
  /** What is a control: not what only holds some, or is a picture on one (`role=main`, `dialog`, `gridcell`, `img`). */
  const CONTROLS = `a,area,button,input,select,textarea,label,summary,option,${PRESSABLE.map((r) => `[role~=${r}]`).join()},[contenteditable],[onclick]`;
  /** What a click at `el` presses: the control it is in, or else what has the hand and so is made one by a script. */
  const pressed = (el) => {
    const at = around(el, CONTROLS);
    if (at) return at.tagName === 'LABEL' && at.control ? at.control : at;
    const hand = (e) => !!e && getComputedStyle(e).cursor === 'pointer';
    let it = el;
    while (hand(it) && hand(it.parentElement)) it = it.parentElement;
    return it;
  };
  /** The form that Enter in the box `at` sends, and the button it is sent by. */
  const byEnter = (at) => {
    const form = at.tagName === 'INPUT' && !/^(button|submit|image|reset)$/.test(at.type) ? at.form || around(at, 'form') : null;
    return { form, button: form ? everything(form).find(isSubmit) : undefined };
  };
  const isSubmit = (el) => (el.tagName === 'BUTTON' && el.type === 'submit') || (el.tagName === 'INPUT' && /^(submit|image)$/.test(el.type));
  /** A link that only goes to its address: one to nowhere ("#", a script) is a button that looks like a link. */
  const isLink = (el) => {
    if (!/^(A|AREA)$/i.test(el.tagName) || !/^https?:/.test(el.href) || el.getAttribute('role') === 'button') return false;
    // ("#" is another address where the page says what its links are from)
    if (/^\s*#?\s*$/.test(el.getAttribute('href') || '')) return false;
    const [to, here] = [new URL(el.href), new URL(el.ownerDocument.URL)];
    return to.hash.length > 1 || to.origin + to.pathname + to.search !== here.origin + here.pathname + here.search;
  };
  const CHOICE = /^(checkbox|radio|switch|tab|option|combobox|listbox|textbox|searchbox|slider|spinbutton|treeitem|gridcell|menuitemcheckbox|menuitemradio)$/;
  /** A control that shows or changes something of the page's own, and sends nothing. */
  const isChoice = (el) =>
    /^(SELECT|TEXTAREA|OPTION|SUMMARY)$/.test(el.tagName) || (el.tagName === 'INPUT' && !/^(submit|image|button)$/.test(el.type)) || (el.tagName === 'BUTTON' && el.type === 'reset') || el.isContentEditable ||
    CHOICE.test((el.getAttribute('role') || '').split(' ')[0]) || (!(isSubmit(el) && el.form) && (/^(true|menu|listbox|tree|grid|dialog)$/.test(el.getAttribute('aria-haspopup') || '') || el.hasAttribute('aria-expanded') || /^([\d+<>‹›«»←→−–-]{1,2})$/.test(nameOf(el))));

  /**
   * What a click on `el` (or `key` pressed in it: 'enter', 'space') would send of the person's, and where; null where it
   * sends nothing of theirs. What only looks like a button sends too, by a script, so what is not plainly something else
   * is taken to send what the page holds. A search is nobody's details, unless there are some in it.
   */
  const sends = (el, key = '') => {
    const at = pressed(el);
    if (isLink(at)) return null;
    const typing = key === 'enter' && (/^(INPUT|TEXTAREA)$/.test(at.tagName) ? !/^(button|submit|image|reset)$/.test(at.type) : at.isContentEditable);
    if (!typing && isChoice(at)) return null;
    const form = at.form || around(at, 'form');
    const button = !typing ? at : form ? everything(form).find(isSubmit) : null;
    // (a button outside every form is not one's that has its own in sight to send it)
    const sentByItself = (el) => {
      const own = el.form || around(el, 'form');
      return !!own && everything(own).some((b) => isSubmit(b) && shown(b, getComputedStyle(b)));
    };
    const held = form ? holds(form) : holds(null).filter((h) => !sentByItself(h.el));
    const typed = held.filter((h) => h.typed);
    const query = (form && ((form.getAttribute('method') || '').toLowerCase() === 'get' || around(form, '[role=search],search'))) || (button && SEARCH.test(nameOf(button)));
    const plainly = typing || isSubmit(at);
    if (!typed.some((h) => sure(h) || (!query && (plainly || LIKELY.test(calledBy(h.el)))))) return null;
    const page = at.ownerDocument;
    let to = location.host;
    try {
      const action = (button && isSubmit(button) && button.getAttribute('formaction')) || form?.getAttribute('action');
      const url = action ? new URL(action, page.baseURI) : new URL(page.URL);
      to = url.host || (/^about:/.test(url.protocol) ? to : url.href);
    } catch {
      // (no address of its own: the page's)
    }
    return { to: cut(to, 200), page: title(), button: typing ? (byEnter(at).button ? cut(nameOf(byEnter(at).button), 80) : '') : cut(nameOf(at) || squeeze(at.innerText), 80), fields: held.slice(0, 40).map(({ name, value }) => ({ name, value })), more: Math.max(0, held.length - 40) };
  };

  /**
   * The words on a button that does something in the person's name: it buys, sends, shares, deletes, or changes what is
   * theirs. The first are such words only where the button begins with them ("Order history" and "View post" are not).
   */
  const ACTS = new RegExp(`^[^\\p{L}]*((yes|ok|now|please)[^\\p{L}]+)*(${[
    'buy|order(?! (by|details|history|number|status|summary|tracking))|check ?out|proceed to (payment|check ?out)|complete (my |your |the )?(booking|order|payment|purchase)|pay|purchase|place( (my|your|the))? (order|bid)|book|reserve|donate|bid|transfer|withdraw|send|submit|upload|post|publish|share|reply|comment|(re)?tweet|repost|like|vote|rsvp|apply (now|for)|register|sign up|create (an |my |your )?account|accept (the |this )?(offer|invitation|invite|request|terms)|delete|remove|erase|discard|trash|archive|cancel (my |your |the )?(order|subscription|plan|booking|reservation|membership|account|payment)|(un)?subscribe|(un)?follow|block|report|approve|confirm|authori[sz]e|allow|grant|invite|save|update|merge|deploy|deactivate|disable|install|(log|sign) ?out|turn (on|off)|make (public|private)|close (account|issue|pull request)',
  ].join('|')})(?!\\p{L})|(?<!\\p{L})(${[
    'buy|pay|purchase|donate|check ?out now|place (my |your |the |an? )?(order|bid)|delete|remove|erase|discard|trash|unsubscribe|deactivate|send|submit|publish|transfer|withdraw|confirm|authori[sz]e|(log|sign) ?out|(cancel|close) (my |your |the |this )?(order|subscription|plan|booking|reservation|membership|account|payment)',
    'kaufen|bestellen|bezahlen|zahlungspflichtig|senden|absenden|abschicken|l[oö]schen|entfernen|ver[oö]ffentlichen|teilen|speichern|best[aä]tigen|abmelden|k[uü]ndigen',
    'acheter|commander|payer|envoyer|supprimer|publier|partager|enregistrer|confirmer|valider|r[eé]silier|se d[eé](sabonner|connecter)',
    'comprar|pagar|pedir|enviar|eliminar|borrar|publicar|compartir|guardar|confirmar|cerrar sesi[oó]n|excluir|apagar|compartilhar|salvar|finalizar',
    'acquista|compra|paga|ordina|invia|elimina|pubblica|condividi|salva|conferma|esci|kopen|betalen|verzenden|versturen|verwijderen|plaatsen|delen|opslaan|bevestigen|uitloggen',
    'купить|заказать|оплатить|отправить|удалить|опубликовать|поделиться|сохранить|подтвердить|выйти',
  ].join('|')})(?!\\p{L})|购买|購買|下单|支付|付款|发送|發送|提交|删除|刪除|发布|發佈|分享|保存|儲存|确认|確認|購入|注文|支払|送信|削除|投稿|共有|ログアウト|구매|주문|결제|보내기|전송|삭제|게시|공유|저장|확인|로그아웃`, 'iu');
  /** The same of a link, most of which only go to a page that says more. */
  const LINK_ACTS = /^\W*((place (my |your |the )?order|send|submit|publish|pay|purchase|complete (my |your |the )?(order|purchase|payment))( now)?( ?[$€£¥]? ?[\d.,]+( ?[a-z]{3}| ?[€£¥])?)?\W*$|(delete|remove|unsubscribe|(log|sign) ?out|confirm|approve|deactivate|(buy|pay|order|cancel) now|abmelden|l[oö]schen|supprimer|se d[eé]connecter|eliminar|cerrar sesi[oó]n|excluir|sair|elimina|esci|verwijderen|uitloggen)(?!\p{L}))/iu;
  /** A link that a script makes more than one. */
  const DOES = '[data-method],[data-remote],[data-confirm],[onclick],[hx-post],[hx-put],[hx-patch],[hx-delete]';
  /** Filters, and a site's question about cookies, as the whole of what a button says: nothing of the person's. */
  const MILD = /^\W*((accept|allow|reject|refuse|decline|deny|manage|save|confirm)( (all|only|and|close|necessary|essential|non-essential|optional|required|selected|our|the|my))* cookies?( (settings|preferences|choices|only))?|(apply|clear|reset|remove|save|update)( (all|these|the|my|this))* filters?)\W*$/i;
  /**
   * What a click on `el` would do in the person's name on a site where they are signed in, as far as the page lets it be
   * known: by the words on it, and by a form that is sent to be kept (POST). Null where nothing says so.
   */
  const acts = (el) => {
    const at = pressed(el);
    // (an icon may have the words)
    const called = (e) => nameOf(e) || squeeze(e.innerText) || squeeze(e.querySelector?.('[aria-label]')?.getAttribute('aria-label') || e.querySelector?.('[title]')?.getAttribute('title') || e.querySelector?.('svg title')?.textContent);
    const whole = called(at);
    // (what is pressed inside it, where that says something else: "Delete" on a row that is a control itself)
    const within = [];
    for (let e = el, i = 0; e && e !== at && i < 12; e = e.parentElement || e.getRootNode().host, i++) {
      for (const said of [called(e), squeeze(e.getAttribute('title'))]) if (said && said.length <= 80 && said !== whole) within.push(said);
    }
    const all = [whole, squeeze(at.getAttribute('title'))].filter(Boolean);
    const says = (words, some = whole.length <= 80 ? [...all, ...within] : [...within, ...all]) => some.find((n) => n.length <= 400 && words.test(n) && !MILD.test(n));
    const turns = at.getAttribute('role') === 'switch';
    const link = isLink(at);
    const choice = !turns && !link && isChoice(at);
    const form = at.form || around(at, 'form');
    const kept = !choice && isSubmit(at) && !!form && (at.getAttribute('formmethod') || form.getAttribute('method') || '').toLowerCase() === 'post' && !around(form, '[role=search],search') && (!SEARCH.test(whole) || /^\W*go(?!\p{L})/iu.test(whole));
    const word = choice ? says(ACTS, within) : link ? says(LINK_ACTS) ?? (at.matches(DOES) ? says(ACTS) : undefined) : says(ACTS);
    if (!turns && !kept && word === undefined) return null;
    const name = cut((word ?? whole) || (turns ? 'a switch with no name' : 'a button with no words'), 80);
    const held = form && !link ? holds(form) : [];
    return inName(name, held);
  };
  /** What the person is asked about before it is done: `theirs` where the browser is their own. */
  const judge = (el, key, theirs) => {
    const sent = sends(el, key);
    if (sent || !theirs) return sent;
    const { form, button } = key === 'enter' ? byEnter(pressed(el)) : {};
    if (button) return acts(button);
    if (form && (form.getAttribute('method') || '').toLowerCase() === 'post' && !around(form, '[role=search],search')) return inName('', holds(form));
    return acts(el);
  };
  const inName = (button, held, more = {}) => ({ to: cut(location.host, 200), page: title(), button, fields: held.slice(0, 40).map(({ name, value }) => ({ name, value })), more: Math.max(0, held.length - 40), act: true, ...more });
  /** What was judged last: the same is to be there as it is pressed. */
  let aimed = null;
  /** `hit` judged as what a click at a place presses, and where it leads, where it is a link. */
  const judged = (hit, theirs) => {
    const at = pressed(hit);
    aimed = { at: new WeakRef(at), tag: at.tagName, name: nameOf(at) };
    return { sends: judge(hit, '', theirs), ...(isLink(at) ? { leads: cut(at.href, 4000) } : {}) };
  };
  const SAVES = 'this saves a file on the computer, which is the person\'s to do';
  /** Why `el` is not clicked at all, or ''. */
  const never = (el) => (isFrame(el) && !inside(el) ? ANOTHERS : around(el, 'a[download]') ? SAVES : around(el, 'input')?.type === 'file' ? 'choosing a file is the person\'s to do' : '');

  /** The page's results, where it is a search engine's: each a heading that leads to another site, and the words by it. */
  const results = (titles = 'h2,h3,[role=heading]') => {
    const behind = (a) => {
      const url = new URL(a.href, location.href);
      const given = /(^|\.)google\./.test(url.hostname) && url.pathname === '/url' ? url.searchParams.get('q') || url.searchParams.get('url') : /(^|\.)duckduckgo\.com$/.test(url.hostname) ? url.searchParams.get('uddg') : null;
      const coded = /(^|\.)bing\.com$/.test(url.hostname) && /^a1/.test(url.searchParams.get('u') || '') ? atob(url.searchParams.get('u').slice(2).replace(/-/g, '+').replace(/_/g, '/')) : null;
      return new URL(given || coded || url.href);
    };
    // (what is far down a page has no shown text yet where the page puts off drawing it)
    const words = (el) => squeeze(el.innerText) || squeeze(el.textContent);
    const hits = [];
    const seen = new Set();
    for (const a of document.querySelectorAll('a[href]')) {
      const head = a.querySelector(titles) || a.closest(titles);
      if (!head || !/^https?:/.test(a.href) || !words(head) || a.closest('[data-text-ad],#tads,#tadsb,#bottomads,.b_ad,.result--ad,[data-testid=ad]')) continue;
      let to;
      try {
        to = behind(a);
      } catch {
        continue;
      }
      const url = to.href.replace(/#.*$/, '');
      if (to.host === location.host || !/^https?:$/.test(to.protocol) || seen.has(url)) continue;
      seen.add(url);
      let box = a;
      while (box.parentElement && box.parentElement !== document.body && box.parentElement.querySelectorAll(titles).length <= 1) box = box.parentElement;
      const name = words(head);
      hits.push({ title: cut(name, 200), url, text: cut(squeeze(words(box).replace(name, '')), 400) });
      if (hits.length === 10) break;
    }
    // (an engine whose titles are no headings)
    return hits.length || titles === '[class*=title i]' ? hits : results('[class*=title i]');
  };

  const deepest = (x, y) => {
    let el = document.elementFromPoint(x, y);
    for (let i = 0; el && i < 20; i++) {
      const box = el.getBoundingClientRect();
      let inner = null;
      if (el.shadowRoot) inner = el.shadowRoot.elementFromPoint(x, y);
      else if (isFrame(el) && inside(el)) {
        x -= box.left + el.clientLeft;
        y -= box.top + el.clientTop;
        inner = inside(el).elementFromPoint(x, y);
      }
      if (!inner || inner === el) return el;
      el = inner;
    }
    return el;
  };

  /** How far the page is scrolled, whatever it is enlarged to; `inner`: the box in it that is scrolled in its place. */
  const scrolled = () => {
    const at = visualViewport;
    return { left: at ? at.pageLeft - at.offsetLeft : scrollX, top: at ? at.pageTop - at.offsetTop : scrollY, inner: Math.round(paneOf(0, 1)?.scrollTop ?? 0) };
  };

  /** How far `el` can still be scrolled that way (`x`, `y`: -1, 0 or 1). */
  const room = (el, x, y) => {
    if (x) return x < 0 ? el.scrollLeft : el.scrollWidth - el.clientWidth - el.scrollLeft;
    return y < 0 ? el.scrollTop : el.scrollHeight - el.clientHeight - el.scrollTop;
  };
  /** Whether `el` is a box with more in it than it shows, which the person can scroll that way. */
  const scrolls = (el, x) => {
    if (el.clientHeight < 60 || el.clientWidth < 60 || (x ? el.scrollWidth - el.clientWidth : el.scrollHeight - el.clientHeight) <= 4) return false;
    const style = getComputedStyle(el);
    return /^(auto|scroll|overlay)$/.test(x ? style.overflowX : style.overflowY);
  };
  const root = () => document.scrollingElement || document.documentElement;
  /** Whether the window itself is scrolled by who uses the page: not where the page holds it still (under a dialog, say). */
  const windowScrolls = (x) => {
    const over = (el) => (el ? getComputedStyle(el)[x ? 'overflowX' : 'overflowY'] : 'visible');
    const its = over(document.documentElement);
    return !/hidden|clip/.test(its === 'visible' ? over(document.body) : its) && (x ? root().scrollWidth - innerWidth : root().scrollHeight - innerHeight) > 4;
  };
  /**
   * The box the page is scrolled in, where that is not the window: mail, a chat and most apps hold the window still and
   * scroll a part of it. It is the biggest in sight, and not one that lies under something else. Null: the window.
   */
  function paneOf(x, y) {
    if (windowScrolls(x) && (x ? root().scrollWidth - innerWidth : root().scrollHeight - innerHeight) > 60) return null;
    let best = null;
    let most = innerWidth * innerHeight * 0.08;
    for (const el of everything()) {
      if (el === root() || !scrolls(el, x)) continue;
      const box = boxOf(el);
      const [left, top] = [Math.max(0, box.left), Math.max(0, box.top)];
      const [width, height] = [Math.min(innerWidth, box.left + box.width) - left, Math.min(innerHeight, box.top + box.height) - top];
      if (width <= 0 || height <= 0 || width * height <= most) continue;
      if (!holdsIt(el, deepest(left + width / 2, top + height / 2))) continue;
      best = el;
      most = width * height;
    }
    return best;
  }
  /** The dialog or notice that lies over the page now. */
  const onTop = () => {
    for (const el of everything().reverse()) {
      if (!(el.tagName === 'DIALOG' && el.open) && !/^(alert)?dialog$/.test(el.getAttribute('role') || '') && el.getAttribute('aria-modal') !== 'true') continue;
      if (!shown(el, getComputedStyle(el))) continue;
      // (its own box may be as good as nothing, where what it shows is placed by itself)
      const box = boxOf([el, ...el.querySelectorAll('*')].find((n) => { const b = n.getBoundingClientRect(); return b.width > 40 && b.height > 20; }) || el);
      const [x, y] = [Math.max(1, Math.min(innerWidth - 2, box.left + box.width / 2)), Math.max(1, Math.min(innerHeight - 2, box.top + box.height / 2))];
      if (holdsIt(el, deepest(x, y))) return el;
    }
    return null;
  };
  /** Whether `el` is `at` or around it, out of the shadow roots and frames it is in. */
  const holdsIt = (el, at) => {
    for (let n = at; n; n = n.parentNode || n.host || n.defaultView?.frameElement) if (n === el) return true;
    return false;
  };
  /** How much there is above and below what is in sight, in the window or the box the page is scrolled in. */
  const beyond = () => {
    const box = paneOf(0, 1);
    const below = windowScrolls(0) || !box ? root().scrollHeight - innerHeight - scrollY : 0;
    return { above: Math.round(Math.max(0, scrollY) + (box?.scrollTop ?? 0)), down: Math.max(0, Math.round(below + (box ? room(box, 0, 1) : 0))) };
  };

  const actions = {
    state: () => ({ ready: document.readyState, url: address(), title: title(), size: document.getElementsByTagName('*').length }),
    look: ({ most }) => {
      const { lines, over, above } = walk(most, false);
      return { url: address(), title: title(), lines, over, above, down: beyond().down };
    },
    read: ({ most }) => {
      const { lines, over } = walk(most, true);
      return { url: address(), title: title(), lines, over };
    },
    find: ({ text }) => {
      const words = squeeze(text).toLowerCase();
      const { lines } = walk(2_000_000, true);
      const at = lines.flatMap((l, i) => (l.toLowerCase().includes(words) ? [i] : []));
      return { url: address(), title: title(), count: at.length, lines: at.slice(0, 8).map((i) => lines.slice(Math.max(0, i - 1), i + 2).map((l) => cut(l, 500)).join('\n')) };
    },
    /** Where to click for `target`, in the middle of the window. */
    aim: ({ target, theirs }) => {
      const { el, error } = find(target);
      if (error) return { error };
      if (el.disabled || el.getAttribute('aria-disabled') === 'true') return { error: `${quoted(nameOf(el))} is disabled: something else on the page comes first` };
      el.scrollIntoView({ block: 'center', inline: 'center', behavior: 'instant' });
      const box = boxOf(el);
      if (!box.width || !box.height || (el.labels?.length && !shown(el, getComputedStyle(el)))) {
        // (drawn by something else: a hidden checkbox under its label)
        const label = el.labels?.[0];
        if (!label) return { error: `${quoted(nameOf(el))} is not shown on the page now` };
        const b = boxOf(label);
        const [x, y] = [b.left + b.width / 2, b.top + b.height / 2];
        return { x, y, ...judged(deepest(x, y) || label, theirs) };
      }
      const x = Math.min(Math.max(box.left + box.width / 2, 1), innerWidth - 2);
      const y = Math.min(Math.max(box.top + box.height / 2, 1), innerHeight - 2);
      const hit = deepest(x, y);
      const mine = hit && (el.contains(hit) || hit.contains(el) || el.shadowRoot?.contains(hit) || [...(el.labels || [])].some((l) => l.contains(hit)));
      if (hit && !mine) return { error: `${quoted(nameOf(el))} is covered by ${hit.tagName.toLowerCase()} ${quoted(nameOf(hit) || hit.innerText, 80)} [ref=${refOf(hit)}]: deal with that first (a notice to close, say)` };
      const no = never(hit || el);
      if (no) return { error: no };
      // (what is under the pointer is what is clicked, whatever was named)
      return { x, y, ...judged(hit || el, theirs) };
    },
    /** What is at a place in the window, `x` and `y` as parts of its width and height: where the model saw it on a picture, with the page scrolled to `left` and `top`. */
    spot: ({ x: across, y: down, left, top, inner, theirs }) => {
      const now = scrolled();
      if (Math.abs(now.left - left) > 3 || Math.abs(now.top - top) > 3 || Math.abs(now.inner - inner) > 3) return { error: 'the page has moved since that picture was taken: take another, and give the place on that one' };
      const x = Math.min(Math.max(across * innerWidth, 1), innerWidth - 2);
      const y = Math.min(Math.max(down * innerHeight, 1), innerHeight - 2);
      const hit = deepest(x, y);
      if (!hit) return { error: 'there is nothing of the page there' };
      const no = never(hit);
      if (no) return { error: no };
      const at = pressed(hit);
      const role = roleOf(at, getComputedStyle(at));
      return { x, y, hit: cut(role ? `${role} ${quoted(nameOf(at), 80)}` : squeeze(hit.innerText) ? `the words ${quoted(hit.innerText, 80)}` : 'a part of the page with no words', 140), ...judged(hit, theirs) };
    },
    /** What is at the place that was judged, now that the pointer is there: a page sees it come, and may put something else under it. */
    again: ({ x, y, theirs }) => {
      const hit = deepest(x, y);
      const at = hit && pressed(hit);
      const was = aimed?.at.deref();
      if (!at || !aimed || (at !== was && !(aimed.name && aimed.tag === at.tagName && aimed.name === nameOf(at)))) return { error: 'the page changed under the pointer, so nothing was pressed: look at it again' };
      const no = never(hit);
      if (no) return { error: no };
      const form = theirs && isSubmit(at) ? at.form || around(at, 'form') : null;
      // (sent where it is, and not in a tab of its own, whose first page is asked for before it can be looked at)
      for (const [el, name] of [[form, 'target'], [form && at, 'formtarget']]) if (el?.hasAttribute(name)) el.setAttribute(name, '_self');
      return { sends: judge(hit, '', theirs) };
    },
    point,
    /** The window as it is about to be pictured: without the pointer, and with the ref of each control on it (`marks`). */
    view: ({ marks }) => {
      if (drawn) drawn.pointer.style.visibility = drawn.ring.style.visibility = 'hidden';
      const said = [];
      if (marks) {
        const layer = drawing();
        for (const el of everything()) {
          if (said.length >= 120) break;
          const style = getComputedStyle(el);
          const role = roleOf(el, style);
          if (!role || !shown(el, style)) continue;
          const box = boxOf(el);
          const [x, y] = [box.left + box.width / 2, box.top + box.height / 2];
          if (box.width < 4 || box.height < 4 || x < 0 || y < 0 || x > innerWidth || y > innerHeight) continue;
          const hit = deepest(x, y);
          if (!hit || !(el.contains(hit) || hit.contains(el) || el.shadowRoot?.contains(hit))) continue;
          const frame = styled(document.createElement('div'), { position: 'absolute', left: `${box.left}px`, top: `${box.top}px`, width: `${box.width}px`, height: `${box.height}px`, boxSizing: 'border-box', border: '2px solid #d4006a' });
          const tag = styled(document.createElement('div'), { position: 'absolute', left: `${Math.max(0, box.left)}px`, top: `${Math.max(0, box.top - 9)}px`, padding: '0 3px', background: '#ffe600', color: '#000', font: 'bold 12px/15px Arial, sans-serif', borderRadius: '3px', border: '1px solid #000' });
          tag.textContent = refOf(el);
          layer.marks.append(frame, tag);
          said.push(control(el, role));
        }
      }
      return { width: innerWidth, height: innerHeight, ...scrolled(), ...beyond(), ratio: devicePixelRatio, marks: said };
    },
    viewed: () => {
      drawn?.marks.replaceChildren();
      if (drawn?.at) drawn.pointer.style.visibility = drawn.ring.style.visibility = 'visible';
      return {};
    },
    results: () => ({ url: address(), title: title(), hits: results(), text: cut(squeeze(document.body?.innerText), 300) }),
    /** Whether what has the page's focus is still the box `ref` that was made ready, and may be typed in: a page may move it. */
    typing: ({ ref }) => {
      const at = active();
      if (isFrame(at) && !inside(at)) return { error: ANOTHERS };
      const why = secret(at);
      if (why) return { error: NEVER(why) };
      const box = refs.get(ref)?.deref();
      return box && at && (box === at || box.contains(at) || at.contains(box)) && at !== at.ownerDocument.body ? {} : { error: 'the page moved to another box as it was about to be typed in: look at it again' };
    },
    /** `target` made ready to be typed in, its text selected; or chosen, where it is a list. */
    ready: ({ target, text }) => {
      const { el: found, error } = find(target);
      if (error) return { error };
      const el = found.tagName === 'LABEL' && found.control ? found.control : found;
      const why = secret(el);
      if (why) return { error: NEVER(why) };
      if (el.disabled || el.readOnly) return { error: `${quoted(nameOf(el))} cannot be changed now` };
      el.scrollIntoView({ block: 'center', behavior: 'instant' });
      const told = () => {
        el.dispatchEvent(new Event('input', { bubbles: true }));
        el.dispatchEvent(new Event('change', { bubbles: true }));
      };
      if (el.tagName === 'SELECT') {
        const words = squeeze(text).toLowerCase();
        const options = [...el.options];
        const pick = options.find((o) => squeeze(o.label).toLowerCase() === words) || options.find((o) => o.value.toLowerCase() === words) || options.find((o) => words && squeeze(o.label).toLowerCase().includes(words));
        if (!pick) return { error: `it has no ${quoted(text)}: it has ${options.slice(0, 30).map((o) => quoted(o.label, 50)).join(', ')}` };
        el.value = pick.value;
        told();
        return { done: true, ref: refOf(el), value: squeeze(pick.label) };
      }
      if (el.tagName === 'INPUT' && /^(checkbox|radio|button|submit|reset|image)$/.test(el.type)) return { error: `${quoted(nameOf(el))} is a ${roleOf(el, getComputedStyle(el))}: click it` };
      if (el.tagName === 'INPUT' && /^(date|time|datetime-local|month|week|color|range|number)$/.test(el.type)) {
        // (these take a value, and not the keys of one)
        Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set.call(el, text);
        told();
        return el.value || !text ? { done: true, ref: refOf(el), value: el.value } : { error: `it does not take ${quoted(text)}: a ${el.type} is written as ${{ date: '2027-01-31', time: '14:30', 'datetime-local': '2027-01-31T14:30', month: '2027-01', week: '2027-W05', color: '#aabbcc' }[el.type] || 'a number'}` };
      }
      if (!/^(INPUT|TEXTAREA)$/.test(el.tagName) && !el.isContentEditable) return { error: `${quoted(nameOf(el))} is not a box to type in` };
      el.focus();
      // (a page may move who types to another box)
      const other = secret(active());
      if (other) return { error: NEVER(other) };
      if (el.select) el.select();
      else getSelection().selectAllChildren(el);
      return { done: false, ref: refOf(el) };
    },
    value: ({ target }) => {
      const { el } = find(target);
      return { value: el ? cut(valueOf(el), 2000) : '' };
    },
    /**
     * What a key would send, pressed where the page's focus is (or in `target`, focused): `key` is 'enter', 'space' or '',
     * `writes` whether it changes a box's text, and `command` its name where a site may take it as a command outside one.
     */
    key: ({ target, key, writes, command, theirs }) => {
      if (target) {
        const { el, error } = find(target);
        if (error) return { error };
        el.focus();
        const at = active();
        if (at !== el && !el.contains(at) && !el.shadowRoot?.contains(at) && el.control !== at) return { error: `${quoted(nameOf(el) || el.tagName.toLowerCase())} takes no keys: click it, or press the key without a target` };
      }
      const at = active();
      if (isFrame(at) && !inside(at)) return { error: ANOTHERS };
      const why = writes ? secret(at) : '';
      if (why) return { error: NEVER(why) };
      const box = at && (/^(INPUT|TEXTAREA|SELECT)$/.test(at.tagName) || at.isContentEditable);
      if (theirs && command && !box) return { sends: inName(command, [], { key: true }) };
      return { sends: key && at && at !== at.ownerDocument.body ? judge(at, key, theirs) : null };
    },
    /**
     * Scrolls what holds `target`, or else the page: its window, and where that goes no further the box in it that does.
     * (Most of what is in sight where how far is not said: what was at its edge is still in it.)
     */
    scroll: ({ x, y, by, target }) => {
      let box = null;
      if (target) {
        const { el, error } = find(target);
        if (error) return { error };
        for (box = el; box && !(box !== root() && scrolls(box, x) && room(box, x, y) > 1); ) box = box.parentElement || box.getRootNode().host || box.ownerDocument.defaultView?.frameElement || null;
      } else if (!windowScrolls(x) || room(root(), x, y) <= 1) box = paneOf(x, y);
      const at = box || root();
      const was = [at.scrollLeft, at.scrollTop];
      at.scrollBy({ left: x * (by ?? (box ? box.clientWidth : innerWidth) * 0.85), top: y * (by ?? (box ? box.clientHeight : innerHeight) * 0.85), behavior: 'instant' });
      return { moved: Math.round(Math.abs(at.scrollLeft - was[0]) + Math.abs(at.scrollTop - was[1])) };
    },
    has: ({ text }) => ({ has: squeeze(document.body?.innerText).toLowerCase().includes(squeeze(text).toLowerCase()) }),
  };
  globalThis.oaiyPage = { run: (what, args) => actions[what](args) };
  return true;
})();
