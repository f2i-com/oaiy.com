// orbit: how far out it is drawn; size: its radius on the page; turn: how fast it goes round.
var PLANETS = [
  { name: "Mercury", orbit: 0.17, size: 4,  turn: 1.60, at: 0.6, light: "#e9dccb", dark: "#6e6259", day: "176 days", year: "88 days", far: "58 million km", about: "The smallest planet, and the fastest around the Sun." },
  { name: "Venus",   orbit: 0.25, size: 7,  turn: 1.17, at: 2.5, light: "#ffe6ae", dark: "#a8662a", day: "117 days", year: "225 days", far: "108 million km", about: "Hotter than Mercury, under a thick blanket of cloud." },
  { name: "Earth",   orbit: 0.34, size: 8,  turn: 1.00, at: 5.5, light: "#9ed8ff", dark: "#1c4a9c", day: "24 hours", year: "365 days", far: "150 million km", about: "Home. The only world known to have oceans on its surface." },
  { name: "Mars",    orbit: 0.43, size: 6,  turn: 0.81, at: 3.7, light: "#ffb184", dark: "#8c341c", day: "24.7 hours", year: "687 days", far: "228 million km", about: "A cold desert with the tallest volcano in the solar system." },
  { name: "Jupiter", orbit: 0.58, size: 20, turn: 0.44, at: 0.95, light: "#ffe3c0", dark: "#8f5936", bands: true, day: "9.9 hours", year: "12 years", far: "778 million km", about: "More than twice as heavy as all the other planets together." },
  { name: "Saturn",  orbit: 0.74, size: 17, turn: 0.32, at: 5.75, light: "#fff0c4", dark: "#a07a3c", bands: true, ring: true, day: "10.7 hours", year: "29 years", far: "1.4 billion km", about: "Its rings are mostly ice, and in places only ten metres thick." },
  { name: "Uranus",  orbit: 0.87, size: 11, turn: 0.23, at: 3.25, light: "#d3fbfa", dark: "#3b8b98", day: "17 hours", year: "84 years", far: "2.9 billion km", about: "It lies on its side, so each pole has 42 years of daylight." },
  { name: "Neptune", orbit: 1.00, size: 11, turn: 0.18, at: 2.35, light: "#a9c6ff", dark: "#24369f", day: "16 hours", year: "165 years", far: "4.5 billion km", about: "The windiest world, with gusts over 2,000 km/h." }
];
