// The line to OAIY on this computer: who is at the other end is proven both ways before a word is taken from it. The
// code the person pasted here is known to OAIY and to this browser alone, and never crosses the line itself: each side
// shows that it has it, over numbers the other made up for this one connection.

/** Where OAIY listens: the first that is free as it starts (chrome.rs has the same list). */
export const PORTS = [17971, 17961, 17951];

const bytes = (text) => Uint8Array.from(atob(text.replace(/-/g, '+').replace(/_/g, '/')), (c) => c.charCodeAt(0));
const text = (b) => btoa(String.fromCharCode(...new Uint8Array(b))).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');

/** The secret in a code as OAIY shows it, or null where it is none: "oaiy-" and 32 bytes. */
export function secretOf(code) {
  const given = /^oaiy-([A-Za-z0-9_-]{43})$/.exec(String(code ?? '').replace(/\s+/g, ''));
  return given ? given[1] : null;
}

/** `port` is in it, so that what stands on one port cannot pass what is said on to the other. */
export async function proof(secret, who, port, first, second) {
  const key = await crypto.subtle.importKey('raw', bytes(secret), { name: 'HMAC', hash: 'SHA-256' }, false, ['sign']);
  return text(await crypto.subtle.sign('HMAC', key, new TextEncoder().encode(`${who}\n${port}\n${first}\n${second}`)));
}

const same = (a, b) => {
  if (typeof a !== 'string' || a.length !== b.length) return false;
  let differ = 0;
  for (let i = 0; i < a.length; i++) differ |= a.charCodeAt(i) ^ b.charCodeAt(i);
  return differ === 0;
};

/**
 * A line to OAIY at `port`, once each side has shown the other that it has `secret`. Resolves with the open socket and
 * what OAIY said of itself; rejects with `wrong: true` where something there does not have it.
 */
export function connect(port, secret, about) {
  return new Promise((resolve, reject) => {
    const mine = text(crypto.getRandomValues(new Uint8Array(32)));
    const socket = new WebSocket(`ws://127.0.0.1:${port}/`);
    const fail = (why, wrong = false) => {
      clearTimeout(late);
      socket.onmessage = socket.onclose = socket.onerror = null;
      socket.close();
      reject(Object.assign(new Error(why), { wrong }));
    };
    const late = setTimeout(() => fail('no answer'), 5000);
    socket.onerror = socket.onclose = () => fail('not there');
    socket.onopen = () => socket.send(JSON.stringify({ hello: 1, nonce: mine, ...about }));
    let shown = false;
    socket.onmessage = async (event) => {
      let said;
      try {
        said = JSON.parse(event.data);
      } catch {
        return fail('not OAIY');
      }
      if (said.refused) return fail(String(said.refused), true);
      if (!shown) {
        if (typeof said.nonce !== 'string' || !same(said.proof, await proof(secret, 'oaiy', port, mine, said.nonce))) return fail('it does not have the code', true);
        shown = true;
        socket.send(JSON.stringify({ proof: await proof(secret, 'chrome', port, said.nonce, mine) }));
        return;
      }
      if (said.ready !== true) return fail('not OAIY');
      clearTimeout(late);
      socket.onmessage = socket.onclose = socket.onerror = null;
      resolve({ socket, said });
    };
  });
}
