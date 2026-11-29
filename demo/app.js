"use strict";

const byId = id => document.getElementById(id);
const sides = ["dqn", "fixed"];
const cards = {};
const policies = byId("policies");
for (const side of sides) {
  const card = byId("policy-template").content.firstElementChild.cloneNode(true);
  card.dataset.side = side;
  const fields = {};
  for (const el of card.querySelectorAll("[data-field]")) fields[el.dataset.field] = el;
  const title = side === "dqn" ? "DQN" : "Fixed spread";
  fields.title.textContent = title;
  fields.detail.textContent = side === "dqn" ? "Trained quoting policy" : "2 ticks on each side";
  for (const [key, label] of [["quotes", "Bid, ask, mid and fills"], ["inventory", "Inventory"], ["pnl", "PnL"]]) {
    fields[key].setAttribute("aria-label", title + ": " + label + " by decision");
  }
  cards[side] = fields;
  policies.append(card);
}

let episode = null;
let decision = 0;
let timer = null;
let loading = true;
let generation = 0;
let request = null;
let cumulative = {};

function stopClock() {
  clearInterval(timer);
  timer = null;
}

function drawCharts() {
  if (episode) {
    for (const side of sides) window.drawPolicyCharts(cards[side], episode, decision, side);
  }
}

function render() {
  const limit = episode ? episode.horizon : 200;
  const end = !!episode && decision === limit;
  const running = timer !== null;
  byId("status").textContent = loading ? "Loading" : !episode ? "Unavailable" : end ? "Complete" : running ? "Playing" : "Paused";
  byId("status").dataset.playing = String(running);
  byId("play-text").textContent = running ? "Pause" : end ? "Replay" : "Play";
  byId("play-icon").textContent = running ? "Ⅱ" : "▶";
  byId("play").disabled = byId("timeline").disabled = byId("restart").disabled = loading || !episode;
  byId("step").disabled = loading || !episode || end;
  byId("count").textContent = decision + " / " + limit;
  byId("timeline").max = limit;
  byId("timeline").value = decision;
  if (!episode) return;

  const frame = decision ? episode.frames[decision - 1] : null;
  byId("quote-mid").textContent = (frame ? frame.mid_before : episode.initial_mid).toFixed(4);
  byId("close-mid").textContent = (frame ? frame.mid_after : episode.initial_mid).toFixed(4);
  byId("incoming-buys").textContent = frame ? frame.buy_orders : "—";
  byId("incoming-sells").textContent = frame ? frame.sell_orders : "—";
  for (const side of sides) {
    const el = cards[side];
    const quote = frame && frame[side];
    el.bid.textContent = quote ? quote.bid.toFixed(4) : "—";
    el.ask.textContent = quote ? quote.ask.toFixed(4) : "—";
    el.bidTicks.textContent = quote ? ticks(quote.bid_ticks) + " below mid" : "Awaiting quote";
    el.askTicks.textContent = quote ? ticks(quote.ask_ticks) + " above mid" : "Awaiting quote";
    el.bought.textContent = quote ? quote.bought : 0;
    el.sold.textContent = quote ? quote.sold : 0;
    el.qValue.textContent = quote && quote.inventory > 0 ? "+" + quote.inventory : quote ? quote.inventory : 0;
    el.pValue.textContent = (quote ? quote.pnl : 0).toFixed(4);
    el.pnlLabel.textContent = end ? "Liquidated PnL" : "Mark-to-market PnL";
    el.fillsTotal.textContent = cumulative[side][decision];
    el.fee.textContent = (quote ? quote.liquidation_cost : 0).toFixed(2);
  }
  drawCharts();
}

function ticks(value) {
  return value + (value === 1 ? " tick" : " ticks");
}

function play() {
  if (loading || !episode) return;
  stopClock();
  if (decision === episode.horizon) decision = 0;
  timer = setInterval(() => {
    decision += 1;
    if (decision >= episode.horizon) stopClock();
    render();
  }, 1000 / Number(byId("speed").value));
  render();
}

async function loadMarket(seed) {
  const version = ++generation;
  if (request) request.abort();
  request = new AbortController();
  stopClock();
  loading = true;
  byId("error").hidden = true;
  render();
  try {
    const url = seed === undefined ? "/api/episode" : "/api/episode?seed=" + encodeURIComponent(seed);
    const response = await fetch(url, {signal: request.signal});
    if (!response.ok) throw new Error("The local server could not generate this market.");
    const data = await response.json();
    if (version !== generation) return;
    episode = data;
    decision = 0;
    cumulative = {};
    for (const side of sides) {
      const counts = [0];
      for (const f of data.frames) counts.push(counts[counts.length - 1] + f[side].bought + f[side].sold);
      cumulative[side] = counts;
    }
    byId("seed").value = data.seed;
    byId("active-seed").textContent = "#" + data.seed;
    cards.dqn.detail.textContent = "Training seed " + data.training_seed;
    loading = false;
    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) render();
    else play();
  } catch (err) {
    if (version !== generation) return;
    if (episode) byId("seed").value = episode.seed;
    byId("error").textContent = "Could not load the market. Check the seed and that the demo command is still running.";
    byId("error").hidden = false;
    loading = false;
    render();
  }
}

byId("seed-form").addEventListener("submit", e => {
  e.preventDefault();
  const input = byId("seed");
  if (input.reportValidity()) loadMarket(input.valueAsNumber);
});
byId("play").addEventListener("click", () => {
  if (timer === null) play();
  else { stopClock(); render(); }
});
byId("step").addEventListener("click", () => {
  stopClock();
  decision = Math.min(episode.horizon, decision + 1);
  render();
});
byId("restart").addEventListener("click", () => {
  stopClock();
  decision = 0;
  render();
});
byId("timeline").addEventListener("input", () => {
  stopClock();
  decision = Number(byId("timeline").value);
  render();
});
byId("speed").addEventListener("change", () => { if (timer !== null) play(); });
new ResizeObserver(drawCharts).observe(policies);
loadMarket();
