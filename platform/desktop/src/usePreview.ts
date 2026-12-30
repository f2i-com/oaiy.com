import { useCallback, useEffect, useRef, useState } from 'react';

/**
 * Plays one spoken sample at a time. `speaking` is what is being made or said (the caller's own word for it), until it
 * has been said, is stopped, or another takes its place.
 */
export function usePreview(onFail: (e: unknown) => void) {
  const [speaking, setSpeaking] = useState<string | null>(null);
  const player = useRef<HTMLAudioElement | null>(null);
  // (counted up by each new sample, by a stop and by leaving the page: an answer that is not the last one's is dropped)
  const seq = useRef(0);
  const fail = useRef(onFail);
  fail.current = onFail;

  const silence = useCallback(() => {
    seq.current += 1;
    player.current?.pause();
    player.current = null;
  }, []);
  useEffect(() => silence, [silence]);

  const stop = useCallback(() => {
    silence();
    setSpeaking(null);
  }, [silence]);

  const hear = useCallback(async (what: string, make: () => Promise<Blob>) => {
    silence();
    const mine = seq.current;
    setSpeaking(what);
    let url: string | null = null;
    let audio: HTMLAudioElement | null = null;
    // The clip let go, once.
    const done = () => {
      if (url) URL.revokeObjectURL(url);
      url = null;
      if (player.current === audio) player.current = null;
      if (mine === seq.current) setSpeaking(null);
    };
    try {
      const blob = await make();
      if (mine !== seq.current) return;
      url = URL.createObjectURL(blob);
      audio = new Audio(url);
      player.current = audio;
      for (const ev of ['ended', 'pause', 'error']) audio.addEventListener(ev, done, { once: true });
      await audio.play();
    } catch (e) {
      const last = mine === seq.current;
      done();
      if (last) fail.current(e);
    }
  }, [silence]);

  return { speaking, hear, stop };
}
