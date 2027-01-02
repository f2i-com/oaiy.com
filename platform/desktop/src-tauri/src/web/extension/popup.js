// The toolbar's window: joined to OAIY with the code it shows, a tab handed over, and the Agent stopped.
const main = document.getElementById('main');
const states = { on: 'Connected', waiting: 'Looking for OAIY…', paused: 'Paused', off: 'Not set up' };

const ask = (what, more = {}) => chrome.runtime.sendMessage({ ask: what, ...more });
const el = (tag, props = {}, ...children) => {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
};
const button = (label, act, first = false) => el('button', { type: 'button', textContent: label, className: first ? 'first' : '', onclick: act });

async function act(what, more) {
  for (const b of document.querySelectorAll('button')) b.disabled = true;
  draw(await ask(what, more));
}

function draw(now) {
  const error = document.getElementById('error');
  error.hidden = !now?.error;
  error.textContent = now?.error ?? '';
  for (const b of document.querySelectorAll('button')) b.disabled = false;
  if (!now || now.error) return;
  const state = document.getElementById('state');
  state.textContent = states[now.state] ?? '';
  state.className = now.state;
  if (!now.set) return setUp();
  const parts = [];
  if (now.state === 'waiting') {
    const old = now.why && now.why !== 'another';
    parts.push(el('p', { textContent: old ? 'OAIY answered, but this code is no longer its own. Get a new one in OAIY and connect again.' : now.why ? 'Another browser is connected to OAIY now. Pause or disconnect it there first.' : 'Open OAIY on this computer, and check that its browser is set to My Chrome (Settings → Agent).' }));
    parts.push(old ? button('Enter a new code', setUp, true) : button('Try again', () => act('again'), true));
  } else if (now.state === 'paused') {
    parts.push(el('p', { textContent: 'The Agent cannot use this browser now.' }), button('Let it again', () => act('pause', { on: false }), true));
  } else {
    if (now.working) parts.push(el('p', { textContent: `The Agent has ${now.working === 1 ? 'a tab' : `${now.working} tabs`} here.` }), button('Stop the Agent', () => act('stop'), true));
    else parts.push(el('p', { textContent: 'Ask the Agent in OAIY to open a website. It works in a window of its own.' }));
    if (now.tab && !now.tab.its) {
      parts.push(el('div', { className: 'tab', textContent: now.tab.title, title: now.tab.title }));
      const hand = button(now.tab.handed ? 'Handed over: take it back' : 'Hand this tab to the Agent', () => act('hand', { tab: now.tab.id }), !now.working && !now.tab.handed);
      hand.disabled = !now.tab.can;
      parts.push(hand);
      if (now.tab.handed) parts.push(el('p', { textContent: 'Now ask the Agent in OAIY about it: “Look at the tab I handed you”.' }));
    }
  }
  parts.push(el('div', { className: 'row' }, ...(now.paused ? [] : [button('Pause', () => act('pause', { on: true }))]), button('Disconnect', () => act('forget'))));
  main.replaceChildren(...parts);
}

function setUp() {
  const code = el('input', { type: 'text', autocomplete: 'off', spellcheck: false, placeholder: 'oaiy-…' });
  const form = el('form', { onsubmit: (e) => (e.preventDefault(), void act('code', { code: code.value })) }, el('label', {}, 'Code from OAIY', code));
  const go = el('button', { type: 'submit', className: 'first', textContent: 'Connect' });
  form.append(go);
  form.style.display = 'grid';
  form.style.gap = '10px';
  main.replaceChildren(el('ol', {}, el('li', { textContent: 'In OAIY, open Settings → Agent → Looking things up.' }), el('li', { textContent: 'Choose My Chrome and copy the code.' }), el('li', { textContent: 'Paste it here.' })), form);
  code.focus();
}

chrome.runtime.onMessage.addListener((m) => void (m?.changed && !document.querySelector('form') && ask('state').then(draw)));
void ask('state').then(draw);
