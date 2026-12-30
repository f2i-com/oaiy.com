// Two AI agents play rock paper scissors through OAIY (docs/ORCHESTRATION.md). The models only propose a hand: the rules,
// the score and what is shown are here.
const HANDS = ["rock", "paper", "scissors"]
const ROUNDS = 5
const TIPS = { red: "Open with paper: most players start with rock.", blue: "Do not repeat a hand that just won." }

let players = [{ id: "red", label: "Red", model: "" }, { id: "blue", label: "Blue", model: "" }]
let game = { rounds: [], wins: { red: 0, blue: 0 }, pending: {} }
let status = "Press Play. OAIY asks you first, and chooses a model for each player."
let cost = ""
let busy = false
let finished = false
let oaiy = null
let run = null
let games = 0

function fresh() {
  return { rounds: [], wins: { red: 0, blue: 0 }, pending: {} }
}

// The rules: the state after a player shows its hand, or null where it may not. A round is scored once both have shown.
function apply(state, d) {
  if (d.action !== "show" || state.pending[d.agentId] || state.rounds.length >= ROUNDS) return null
  const pending = Object.assign({}, state.pending)
  pending[d.agentId] = d.arguments.hand
  if (!pending.red || !pending.blue) return { rounds: state.rounds, wins: state.wins, pending: pending }
  const ahead = (HANDS.indexOf(pending.red) - HANDS.indexOf(pending.blue) + 3) % 3
  const winner = ahead === 0 ? "" : ahead === 1 ? "red" : "blue"
  const wins = Object.assign({}, state.wins)
  if (winner) wins[winner] = wins[winner] + 1
  const n = state.rounds.length + 1
  const text = "Round " + n + ": Red shows " + pending.red + ", Blue shows " + pending.blue + ". " + (winner === "red" ? "Red wins." : winner === "blue" ? "Blue wins." : "A draw.")
  return { rounds: state.rounds.concat([{ n: n, red: pending.red, blue: pending.blue, winner: winner, text: text }]), wins: wins, pending: {} }
}

// What one player is asked: what both may know (the rounds played), and its own tip, which OAIY holds from the other.
function question(id, n, version) {
  const events = game.rounds.map((r) => ({ id: "round-" + r.n, data: { round: r.n, red: r.red, blue: r.blue, winner: r.winner || "draw" } }))
  return {
    requestId: "round-" + n + "-" + id, stepId: "round-" + n, agentId: id, stateVersion: version,
    visibleEvents: [{ id: "tip-" + id, to: [id], data: { tip: TIPS[id] } }].concat(events),
    observation: { round: n, of: ROUNDS },
    allowedActions: [{ name: "show", description: "Show your hand.", arguments: { hand: { type: "string", enum: HANDS } } }],
  }
}

async function play() {
  busy = true
  finished = false
  game = fresh()
  try {
    if (!oaiy) oaiy = OaiyAgents.softn(softn)
    status = "Asking OAIY…"
    await oaiy.connect({
      app: { id: "rock-paper-scissors", name: "Rock paper scissors" }, purpose: "Two models play rock paper scissors.",
      agents: [{ id: "red", label: "Red", wants: { where: "local" } }, { id: "blue", label: "Blue" }], budgetUsd: 0.05, hours: 1,
      onCode: (code) => { status = "Approve this app in OAIY. The code there must be " + code + "." },
    })
    games = games + 1
    run = await oaiy.openRun({
      requestId: "game-" + Date.now() + "-" + games, appId: "rock-paper-scissors", schemaVersion: 1,
      agents: players.map((p) => ({ id: p.id, instructions: "You play rock paper scissors as " + p.label + ". Win as many rounds as you can." })),
    })
    let version = 0
    for (let n = 1; n <= ROUNDS; n++) {
      status = "Round " + n + " of " + ROUNDS + ": both are thinking…"
      // Both are asked at once, on the same state.
      const both = await Promise.all(players.map((p) => run.decide(question(p.id, n, version))))
      for (const d of both) {
        if (d.status !== "decided") throw d.error || new Error("the round was stopped")
        // Which model played is OAIY's to choose, round by round.
        const by = d.model.answered + { local: ", on this computer", network: ", on your network", cloud: ", from a company" }[d.model.where]
        players = players.map((p) => (p.id === d.agentId ? { id: p.id, label: p.label, model: by } : p))
        const next = apply(game, d)
        if (!next) { await run.reject(d); throw new Error("the rules do not allow that") }
        version = version + 1
        await run.commit(d, version, OaiyAgents.hash(next))
        game = next
      }
    }
    const now = await run.look()
    cost = "This game cost $" + now.budget.spentUsd + "."
    status = "Finished."
    finished = true
  } catch (problem) {
    status = "It stopped: " + problem.message
  }
  busy = false
}

// The same game from OAIY's record alone: no model is asked, and every state must have the hash it had.
async function watchAgain() {
  busy = true
  try {
    const played = await OaiyAgents.play(await run.replay(), fresh(), apply)
    game = played.state
    status = played.same ? "Played again from the record: the same game, and no model was asked." : "The record does not match these rules at " + played.at + "."
  } catch (problem) {
    status = "It could not be played again: " + problem.message
  }
  busy = false
}

async function stop() {
  if (run) await run.cancel()
}
