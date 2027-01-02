import { calculator, round, money, today, daysBetween } from './calculator.js';

// What is particular to this app. calculator.js does the rest, and needs no change: it reads the form in index.html and
// shows the answer, when the button is pressed and as the fields change after that.
calculator({
  // The fields by their names: a number field as a number (null where it is empty), any other as its text.
  // Also there: money(amount), today(), daysBetween(from, to) for date fields.
  // What is given back is shown, a line for each. What cannot be worked out is said the same way.
  answer: ({ distance, hours }) => {
    if (hours === 0) return ['It took some time: put in more than 0 hours.'];
    return [`${round(distance / hours)} km/h`, `${round((hours * 60) / distance)} minutes for each kilometre`];
  },
});
