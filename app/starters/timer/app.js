import { timer, clock } from './timer.js';

// What is particular to this app. timer.js does the rest, and needs no change: it counts, pauses, goes on from where it
// was paused, sets back, and keeps all of it. The buttons are in index.html: start (Start, Pause, Continue) and reset.
timer({
  // A name of this app's own, to keep it under.
  key: 'tea-timer',
  // What is timed, one after the other: what each is called, and how many seconds it takes. The fields of the form by
  // their names. For a stopwatch, which counts up and has laps, leave `stages` and `rounds` out.
  stages: ({ minutes }) => [{ name: 'Brewing', seconds: minutes * 60 }],
  // How often it goes through them: 1 is once, 0 is on and on until it is paused.
  rounds: 1,
  // What is said when all of it is over.
  over: 'Your tea is ready',
  // Shown below it, a line for each: finished.Brewing is how often that stage came to its end, today.Brewing how often
  // today. Also there: round, laps, elapsed (seconds), and clock(seconds), which writes them as 01:05.
  summary: ({ finished }) => [`Cups made: ${finished.Brewing ?? 0}`],
});
