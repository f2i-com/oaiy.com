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
    const visit = (node, prefix) => {
      if (node.nodeType === Node.TEXT_NODE) {
        // (a label's words are its box's name, and said with it)
        if (!named) text += node.data;
        return;
      }
      if (node.nodeType !== Node.ELEMENT_NODE || SKIP.has(node.tagName.toUpperCase())) return;
      if (node.getAttribute('aria-hidden') === 'true' && !node.contains(node.ownerDocument.activeElement)) return;
      const style = node.ownerDocument.defaultView.getComputedStyle(node);
      if (!shown(node, style)) return;
      const inline = INLINE.test(style.display);
      if (!reading && scrollY > 0 && !inline && node.childElementCount === 0) {
        const box = boxOf(node);
        if (box.top + box.height < 0) {
          above++;
          return;
        }
      }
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
    if (near.length === 1) return { el: near[0].el };
    if (near.length > 1) return { error: `${near.length} things on the page are called that: ${near.slice(0, 6).map((n) => `${refOf(n.el)} ${quoted(n.name, 50)}`).join(', ')}` };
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
    CHOICE.test((el.getAttribute('role') || '').split(' ')[0]) || (!isSubmit(el) && (/^(true|menu|listbox|tree|grid|dialog)$/.test(el.getAttribute('aria-haspopup') || '') || el.hasAttribute('aria-expanded') || /^([\d+<>‹›«»←→−–-]{1,2})$/.test(nameOf(el))));

  /**
   * What a click on `el` (or `key` pressed in it: 'enter', 'space') would send of the person's, and where; null where it
   * sends nothing of theirs. What only looks like a button sends too, by a script, so what is not plainly something else
   * is taken to send what the page holds. A search is nobody's details, unless there are some in it.
   */
  const sends = (el, key = '') => {
    let at = around(el, 'a,area,button,input,select,textarea,label,summary,option,[role],[contenteditable],[onclick]') || el;
    if (at.tagName === 'LABEL' && at.control) at = at.control;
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
    return { to: cut(to, 200), page: title(), button: typing ? '' : cut(nameOf(at) || squeeze(at.innerText), 80), fields: held.slice(0, 40).map(({ name, value }) => ({ name, value })), more: Math.max(0, held.length - 40) };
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

  const actions = {
    state: () => ({ ready: document.readyState, url: address(), title: title(), size: document.getElementsByTagName('*').length }),
    look: ({ most }) => {
      const { lines, over, above } = walk(most, false);
      return { url: address(), title: title(), lines, over, above, down: Math.max(0, Math.round(document.documentElement.scrollHeight - innerHeight - scrollY)) };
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
    aim: ({ target }) => {
      const { el, error } = find(target);
      if (error) return { error };
      if (el.disabled || el.getAttribute('aria-disabled') === 'true') return { error: `${quoted(nameOf(el))} is disabled: something else on the page comes first` };
      if (el.type === 'file') return { error: 'choosing a file is the person\'s to do' };
      el.scrollIntoView({ block: 'center', inline: 'center', behavior: 'instant' });
      const box = boxOf(el);
      if (!box.width || !box.height || (el.labels?.length && !shown(el, getComputedStyle(el)))) {
        // (drawn by something else: a hidden checkbox under its label)
        const label = el.labels?.[0];
        if (!label) return { error: `${quoted(nameOf(el))} is not shown on the page now` };
        const b = boxOf(label);
        const [x, y] = [b.left + b.width / 2, b.top + b.height / 2];
        return { x, y, sends: sends(deepest(x, y) || label) };
      }
      const x = Math.min(Math.max(box.left + box.width / 2, 1), innerWidth - 2);
      const y = Math.min(Math.max(box.top + box.height / 2, 1), innerHeight - 2);
      const hit = deepest(x, y);
      const mine = hit && (el.contains(hit) || hit.contains(el) || el.shadowRoot?.contains(hit) || [...(el.labels || [])].some((l) => l.contains(hit)));
      if (hit && !mine) return { error: `${quoted(nameOf(el))} is covered by ${hit.tagName.toLowerCase()} ${quoted(nameOf(hit) || hit.innerText, 80)} [ref=${refOf(hit)}]: deal with that first (a notice to close, say)` };
      if (isFrame(hit) && !inside(hit)) return { error: ANOTHERS };
      // (what is under the pointer is what is clicked, whatever was named)
      return { x, y, sends: sends(hit || el) };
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
    /** What a key would send, pressed where the page's focus is (or in `target`, focused): `key` is 'enter', 'space' or '', and `writes` whether it changes a box's text. */
    key: ({ target, key, writes }) => {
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
      return { sends: key && at && at !== at.ownerDocument.body ? sends(at, key) : null };
    },
    scroll: ({ x, y }) => {
      scrollBy({ left: x, top: y, behavior: 'instant' });
      return {};
    },
    has: ({ text }) => ({ has: squeeze(document.body?.innerText).toLowerCase().includes(squeeze(text).toLowerCase()) }),
  };
  globalThis.oaiyPage = { run: (what, args) => actions[what](args) };
  return true;
})();
