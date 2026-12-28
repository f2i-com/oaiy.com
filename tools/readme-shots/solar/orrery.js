var sky = document.getElementById("sky");
var ink = sky.getContext("2d");
var chosen = 5, clock = 0, last = 0, stars = [], width = 0, height = 0;

function resize() {
  var sharp = window.devicePixelRatio || 1;
  width = window.innerWidth;
  height = window.innerHeight;
  sky.width = width * sharp;
  sky.height = height * sharp;
  ink.setTransform(sharp, 0, 0, sharp, 0, 0);
  stars = [];
  for (var i = 0; i < 130; i++) stars.push([Math.random() * width, Math.random() * height, Math.random() * 1.1 + 0.3, Math.random() * 0.7 + 0.15]);
}

function disc(x, y, r, fill) {
  ink.beginPath();
  ink.arc(x, y, r, 0, Math.PI * 2);
  ink.fillStyle = fill;
  ink.fill();
}

function ring(x, y, r, from, to) {
  ink.lineWidth = r * 0.42;
  ink.strokeStyle = "rgba(240, 214, 160, .75)";
  ink.beginPath();
  ink.ellipse(x, y, r * 1.85, r * 0.56, -0.28, from, to);
  ink.stroke();
}

function planet(p, x, y, sunX, sunY) {
  var r = p.size, away = Math.hypot(sunX - x, sunY - y) || 1;
  if (p.ring) ring(x, y, r, Math.PI, Math.PI * 2);
  var shade = ink.createRadialGradient(x + (sunX - x) / away * r * 0.55, y + (sunY - y) / away * r * 0.55, r * 0.1, x, y, r * 1.1);
  shade.addColorStop(0, p.light);
  shade.addColorStop(1, p.dark);
  disc(x, y, r, shade);
  if (p.bands) {
    ink.save();
    ink.beginPath();
    ink.arc(x, y, r, 0, Math.PI * 2);
    ink.clip();
    ink.strokeStyle = "rgba(110, 60, 25, .28)";
    ink.lineWidth = r * 0.16;
    for (var b = -0.6; b < 0.9; b += 0.42) {
      ink.beginPath();
      ink.ellipse(x, y + b * r, r * 1.1, r * 0.2, -0.18, 0, Math.PI);
      ink.stroke();
    }
    ink.restore();
  }
  if (p.ring) ring(x, y, r, 0, Math.PI);
}

function draw(now) {
  var speed = Number(document.getElementById("speed").value);
  clock += Math.min(now - last, 60) * 0.00022 * speed;
  last = now;
  ink.clearRect(0, 0, width, height);
  stars.forEach(function (s) { disc(s[0], s[1], s[2], "rgba(255, 255, 255, " + s[3] + ")"); });

  var sunX = width * 0.5, sunY = height * 0.38, wide = Math.min(width * 0.46, height * 0.95), flat = 0.36;
  var glow = ink.createRadialGradient(sunX, sunY, 4, sunX, sunY, 120);
  glow.addColorStop(0, "rgba(255, 214, 130, .95)");
  glow.addColorStop(0.2, "rgba(255, 160, 70, .42)");
  glow.addColorStop(1, "rgba(255, 120, 60, 0)");

  var placed = PLANETS.map(function (p, i) {
    var turn = p.at + clock * p.turn;
    return { p: p, i: i, x: sunX + Math.cos(turn) * p.orbit * wide, y: sunY + Math.sin(turn) * p.orbit * wide * flat };
  });
  PLANETS.forEach(function (p, i) {
    ink.beginPath();
    ink.ellipse(sunX, sunY, p.orbit * wide, p.orbit * wide * flat, 0, 0, Math.PI * 2);
    ink.strokeStyle = i === chosen ? "rgba(255, 198, 107, .8)" : "rgba(170, 176, 230, .2)";
    ink.lineWidth = i === chosen ? 1.5 : 1;
    ink.stroke();
  });
  placed.sort(function (a, b) { return a.y - b.y; });
  var sunDrawn = false;
  placed.concat([null]).forEach(function (at) {
    if (!sunDrawn && (!at || at.y > sunY)) {
      disc(sunX, sunY, 120, glow);
      disc(sunX, sunY, 21, "#fff1c9");
      sunDrawn = true;
    }
    if (!at) return;
    planet(at.p, at.x, at.y, sunX, sunY);
  });
  requestAnimationFrame(draw);
}

function choose(i) {
  chosen = i;
  var p = PLANETS[i];
  ["name", "about", "day", "year", "far"].forEach(function (key) { document.getElementById(key).textContent = p[key]; });
  document.querySelectorAll("nav button").forEach(function (b, n) { b.className = n === i ? "on" : ""; });
}

PLANETS.forEach(function (p, i) {
  var button = document.createElement("button");
  button.textContent = p.name;
  button.addEventListener("click", function () { choose(i); });
  document.getElementById("planets").appendChild(button);
});
window.addEventListener("resize", resize);
resize();
choose(chosen);
requestAnimationFrame(draw);
