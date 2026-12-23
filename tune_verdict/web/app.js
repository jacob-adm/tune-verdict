// SPDX-License-Identifier: Apache-2.0
// The verdict board. Every value from the server goes into the page as text (textContent) or as
// an SVG attribute; nothing is parsed as HTML.
"use strict";

const SVGNS = "http://www.w3.org/2000/svg";
const SLOTS = 8;          // categorical colours, given in a fixed order; later runs are grey
const POLL_MS = 2000;
const slots = new Map();  // folder -> slot, first seen first, so a run keeps its colour
let state = null;
let show = "val";
let focus = null;         // folder whose line is highlighted

const $ = (id) => document.getElementById(id);

function node(tag, attrs = {}, text) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, String(v));
  if (text !== undefined) n.textContent = String(text);
  return n;
}

function svg(tag, attrs = {}, text) {
  const n = document.createElementNS(SVGNS, tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, String(v));
  if (text !== undefined) n.textContent = String(text);
  return n;
}

function colour(folder) {
  if (!slots.has(folder)) slots.set(folder, slots.size);
  const slot = slots.get(folder);
  return slot < SLOTS ? `var(--series-${slot + 1})` : "var(--other)";
}

const missing = (x) => x === null || x === undefined;
const fixed = (x, d = 3) => (missing(x) ? "-" : Number(x).toFixed(d));
const whole = (x) => (missing(x) ? "-" : Math.round(x).toLocaleString("en-US"));
const percent = (x) => `${(100 * x).toFixed(1)}%`;
const pvalue = (p) => (p < 0.0001 ? "p<0.0001" : `p=${p.toFixed(4)}`);

function niceTicks(lo, hi, count) {
  const step0 = (hi - lo) / count;
  const mag = 10 ** Math.floor(Math.log10(step0));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= step0) || step0;
  const out = [];
  for (let t = Math.ceil(lo / step) * step; t <= hi + step / 1e6; t += step) out.push(+t.toPrecision(12));
  return out;
}

const tip = $("tip");

function showTip(event, lines) {
  tip.replaceChildren(...lines.map(([text, value, col, strong]) => {
    const row = node("div", { class: strong ? "row strong" : "row" });
    if (col) {
      const dot = node("span", { class: "dot" });
      dot.style.background = col;
      row.append(dot);
    }
    row.append(node("span", {}, text));
    if (value !== undefined) row.append(node("span", { class: "num" }, value));
    return row;
  }));
  tip.hidden = false;
  const x = Math.min(event.clientX + 14, window.innerWidth - tip.offsetWidth - 8);
  const y = Math.min(event.clientY + 14, window.innerHeight - tip.offsetHeight - 8);
  tip.style.left = `${x}px`;
  tip.style.top = `${y}px`;
}

function hideTip() { tip.hidden = true; }

function statusText(run) {
  if (run.status === "training") return run.base ? "scoring" : "training";
  if (run.status === "stopped") return `stopped at ${run.iteration}`;
  if (run.status === "done" && run.base) return "scored";
  return run.status;
}

function renderHeader() {
  $("folder").textContent = state.folder;
  document.title = `${state.folder} - tune-verdict`;
  const runs = state.runs.filter((r) => !r.base);
  const count = (s) => runs.filter((r) => r.status === s).length;
  const parts = [`${count("done")} of ${runs.length} runs done`];
  if (count("stopped")) parts.push(`${count("stopped")} stopped by the alarm`);
  if (count("failed")) parts.push(`${count("failed")} failed`);
  let text = `${parts.join(", ")}.`;
  const busy = state.runs.filter((r) => r.status === "training");
  if (state.finished) text = `Sweep finished: ${text}`;
  else if (busy.length) text = `${busy.map((r) => (r.base ? "Base" : r.run)).join(", ")} ${statusText(busy[0])}. ${text}`;
  $("status").textContent = text;
}

function renderVerdict() {
  const v = state.verdict;
  $("so-far").hidden = !v || state.final;
  const chart = $("intervals");
  if (!v) {
    $("reason").textContent = state.verdict_error
      || "No verdict yet: it needs two finished runs, or one and the base.";
    $("recommended").replaceChildren();
    $("notes").replaceChildren();
    $("intervals-caption").textContent = "";
    chart.replaceChildren();
    chart.setAttribute("height", 0);
    return;
  }
  $("reason").textContent = v.reason;
  $("recommended").replaceChildren(node("span", { class: "secondary" }, "Recommended: "),
    node("strong", {}, v.recommended));
  $("notes").replaceChildren(...v.notes.map((n) => node("li", {}, n)));
  drawIntervals(v);
}

function drawIntervals(v) {
  const el = $("intervals");
  const byRun = new Map(state.runs.map((r) => [r.run, r]));
  const rows = [...v.runs].sort((a, b) => b.score - a.score || a.run.localeCompare(b.run));
  const W = el.clientWidth || 900;
  const rowH = 30, top = 28, bottom = 26;
  const H = top + rows.length * rowH + bottom;
  const left = Math.min(220, W * 0.3), right = Math.min(230, W * 0.3), plotW = W - left - right;
  const passFail = v.scores === "pass/fail";
  let lo = 0, hi = 1;
  if (!passFail) {
    const vals = rows.flatMap((r) => r.interval).concat(v.base ? v.base.interval : []);
    const pad = (Math.max(...vals) - Math.min(...vals)) * 0.08 || 1;
    lo = Math.min(...vals) - pad;
    hi = Math.max(...vals) + pad;
  }
  const x = (s) => left + ((s - lo) / (hi - lo)) * plotW;
  const parts = [];
  for (const t of passFail ? [0, 0.25, 0.5, 0.75, 1] : niceTicks(lo, hi, 5)) {
    parts.push(svg("line", { class: "gridline", x1: x(t), x2: x(t), y1: top - 4, y2: H - bottom + 4 }));
    parts.push(svg("text", { class: "label", x: x(t), y: H - 6, "text-anchor": "middle" },
      passFail ? `${Math.round(t * 100)}%` : +t.toPrecision(3)));
  }
  if (v.base) {
    const [b0, b1] = v.base.interval;
    const band = svg("rect", { x: x(b0), y: top - 4, width: Math.max(1, x(b1) - x(b0)), height: H - top - bottom + 8 });
    band.style.fill = "var(--base-band)";
    const mid = svg("line", { class: "crosshair", x1: x(v.base.score), x2: x(v.base.score), y1: top - 4, y2: H - bottom + 4 });
    const label = svg("text", { class: "label", x: x(v.base.score), y: top - 10, "text-anchor": "middle" },
      `base ${passFail ? percent(v.base.score) : fixed(v.base.score)}`);
    parts.unshift(band);
    parts.push(mid, label);
  }
  rows.forEach((r, i) => {
    const cy = top + i * rowH + rowH / 2;
    const run = byRun.get(r.run);
    const col = colour(run ? run.folder : r.run);
    const name = r.run.length > 30 ? `${r.run.slice(0, 29)}…` : r.run;
    parts.push(svg("text", { class: "run-label", x: left - 12, y: cy + 4, "text-anchor": "end" }, name));
    const bar = svg("line", { x1: x(r.interval[0]), x2: x(r.interval[1]), y1: cy, y2: cy, "stroke-width": 2, "stroke-linecap": "round" });
    bar.style.stroke = col;
    const dot = svg("circle", { cx: x(r.score), cy, r: 5, "stroke-width": 2 });
    dot.style.fill = col;
    dot.style.stroke = "var(--surface-1)";
    const versus = r.vs_base ? `, ${r.vs_base.result === "same" ? "same as" : `${r.vs_base.result} than`} base` : "";
    parts.push(bar, dot, svg("text", { class: "label", x: left + plotW + 14, y: cy + 4 }, `${r.status}${versus}`));
    const hit = svg("rect", { x: 0, y: cy - rowH / 2, width: W, height: rowH, fill: "transparent" });
    hit.addEventListener("mousemove", (e) => showTip(e, intervalTip(r, run, col, passFail)));
    hit.addEventListener("mouseleave", hideTip);
    parts.push(hit);
  });
  el.setAttribute("viewBox", `0 0 ${W} ${H}`);
  el.setAttribute("height", H);
  el.replaceChildren(...parts);
  $("intervals-caption").textContent = passFail
    ? `Dot: share of the ${v.items} eval items right. Bar: its 95% interval. Grey band: the base's interval, dashed line its score.`
    : `Dot: mean score over ${v.items} eval items. Bar: its 95% interval. Grey band: the base's interval.`;
}

function intervalTip(r, run, col, passFail) {
  const lines = [[r.run, undefined, col, true]];
  if (passFail && run && run.items) lines.push(["Right", `${run.right} of ${run.items}`]);
  lines.push(["Score", passFail ? percent(r.score) : fixed(r.score)]);
  lines.push(["95% interval", r.interval.map((s) => (passFail ? percent(s) : fixed(s))).join(" to ")]);
  lines.push(["Against the best", r.vs_best ? `${r.status} (${pvalue(r.vs_best.p)})` : "best"]);
  if (r.vs_base) lines.push(["Against the base", `${r.vs_base.result} (${pvalue(r.vs_base.p)})`]);
  if (!missing(r.cost)) lines.push(["Cost", whole(r.cost)]);
  return lines;
}

function versus(t, key) {
  if (key === "vs_best" && t.status === "best") return "best";
  const c = t[key];
  const noise = c.p_seeds >= c.p_items ? "seed noise" : "item noise";
  return `${key === "vs_best" ? t.status : c.result} (${pvalue(c.p)}, ${noise})`;
}

function renderSettings() {
  const v = state.verdict;
  const s = v ? v.settings : null;
  $("settings-section").hidden = !s;
  if (!s) {
    $("seeds").replaceChildren();
    return;
  }
  const passFail = v.scores === "pass/fail";
  const score = (x) => (passFail ? percent(x) : fixed(x));
  $("settings-reason").textContent = s.reason;
  $("settings-notes").replaceChildren(...s.notes.map((n) => node("li", {}, n)));
  $("settings").tBodies[0].replaceChildren(...s.rows.map((t) => {
    const lost = (t.stopped || []).length;
    const cells = [t.setting, `${t.runs.length + lost}${lost ? ` (${lost} stopped)` : ""}`, score(t.score),
      `${score(t.spread[0])} to ${score(t.spread[1])}`,
      versus(t, "vs_best"), missing(t.cost) ? "-" : whole(t.cost), t.vs_base ? versus(t, "vs_base") : "-"];
    const tr = node("tr");
    tr.append(...cells.map((c, i) => node("td", [1, 2, 3, 5].includes(i) ? { class: "num" } : {}, c)));
    return tr;
  }));
  drawSeeds(v, s);
}

function drawSeeds(v, s) {
  const el = $("seeds");
  const runScore = new Map(v.runs.map((r) => [r.run, r.score]));
  const rows = [...s.rows].sort((a, b) => b.score - a.score || a.setting.localeCompare(b.setting));
  const W = el.clientWidth || 900;
  const rowH = 30, top = 28, bottom = 26;
  const H = top + rows.length * rowH + bottom;
  const left = Math.min(300, W * 0.36), right = Math.min(190, W * 0.22), plotW = W - left - right;
  const passFail = v.scores === "pass/fail";
  const score = (x) => (passFail ? percent(x) : fixed(x));
  let lo = 0, hi = 1;
  if (!passFail) {
    const vals = v.runs.map((r) => r.score).concat(v.base ? v.base.interval : []);
    const pad = (Math.max(...vals) - Math.min(...vals)) * 0.08 || 1;
    lo = Math.min(...vals) - pad;
    hi = Math.max(...vals) + pad;
  }
  const x = (t) => left + ((t - lo) / (hi - lo)) * plotW;
  const parts = [];
  for (const t of passFail ? [0, 0.25, 0.5, 0.75, 1] : niceTicks(lo, hi, 5)) {
    parts.push(svg("line", { class: "gridline", x1: x(t), x2: x(t), y1: top - 4, y2: H - bottom + 4 }));
    parts.push(svg("text", { class: "label", x: x(t), y: H - 6, "text-anchor": "middle" },
      passFail ? `${Math.round(t * 100)}%` : +t.toPrecision(3)));
  }
  if (v.base) {
    const [b0, b1] = v.base.interval;
    const band = svg("rect", { x: x(b0), y: top - 4, width: Math.max(1, x(b1) - x(b0)), height: H - top - bottom + 8 });
    band.style.fill = "var(--base-band)";
    parts.unshift(band);
    parts.push(svg("line", { class: "crosshair", x1: x(v.base.score), x2: x(v.base.score), y1: top - 4, y2: H - bottom + 4 }),
      svg("text", { class: "label", x: x(v.base.score), y: top - 10, "text-anchor": "middle" }, `base ${score(v.base.score)}`));
  }
  const dots = [];
  rows.forEach((t, i) => {
    const cy = top + i * rowH + rowH / 2;
    const name = t.setting.length > 46 ? `${t.setting.slice(0, 45)}…` : t.setting;
    parts.push(svg("text", { class: "run-label", x: left - 12, y: cy + 4, "text-anchor": "end" }, name),
      svg("line", { class: "spread", x1: x(t.spread[0]), x2: x(t.spread[1]), y1: cy, y2: cy }),
      svg("line", { class: "mean-tick", x1: x(t.score), x2: x(t.score), y1: cy - 9, y2: cy + 9 }));
    const versusBase = t.vs_base ? `, ${t.vs_base.result === "same" ? "same as" : `${t.vs_base.result} than`} base` : "";
    parts.push(svg("text", { class: "label", x: left + plotW + 14, y: cy + 4 }, `${t.status}${versusBase}`));
    const hit = svg("rect", { x: 0, y: cy - rowH / 2, width: W, height: rowH, fill: "transparent" });
    hit.addEventListener("mousemove", (e) => showTip(e, settingTip(t, score)));
    hit.addEventListener("mouseleave", hideTip);
    parts.push(hit);
    t.runs.forEach((run, j) => {
      const dot = svg("circle", { cx: x(runScore.get(run)), cy, r: 5, "stroke-width": 2 });
      dot.style.fill = "var(--series-1)";
      dot.style.stroke = "var(--surface-1)";
      const target = svg("circle", { cx: x(runScore.get(run)), cy, r: 10, fill: "transparent" });
      target.addEventListener("mousemove", (e) => showTip(e, [[run, undefined, "var(--series-1)", true],
        ["Setting", t.setting], ["Seed", t.seeds[j]], ["Score", score(runScore.get(run))]]));
      target.addEventListener("mouseleave", hideTip);
      dots.push(dot, target);
    });
    // A stopped seed counts as every item wrong (pass/fail only): a cross at 0, as on the loss chart.
    if (passFail) (t.stopped || []).forEach((h) => {
      const cx = x(0);
      for (const [dx, dy] of [[1, 1], [1, -1]]) {
        const l = svg("line", { x1: cx - 5 * dx, y1: cy - 5 * dy, x2: cx + 5 * dx, y2: cy + 5 * dy, "stroke-width": 2.5, "stroke-linecap": "round" });
        l.style.stroke = "var(--series-1)";
        dots.push(l);
      }
      const target = svg("circle", { cx, cy, r: 10, fill: "transparent" });
      target.addEventListener("mousemove", (e) => showTip(e, [[h.run, undefined, "var(--series-1)", true],
        ["Setting", t.setting], ["Seed", h.seed], ["Stopped", "by the blow-up alarm, counted as 0%"]]));
      target.addEventListener("mouseleave", hideTip);
      dots.push(target);
    });
  });
  el.setAttribute("viewBox", `0 0 ${W} ${H}`);
  el.setAttribute("height", H);
  el.replaceChildren(...parts, ...dots);
  $("seeds-caption").textContent = `Dot: one run, that is one seed, ${passFail
    ? `its share of the ${v.items} eval items right` : `its mean score over ${v.items} eval items`}. `
    + "Tick: the setting's mean over its seeds. Line: the lowest to the highest seed."
    + (passFail && s.rows.some((t) => (t.stopped || []).length) ? " Cross: a seed the blow-up alarm stopped, counted as every item wrong." : "")
    + (v.base ? " Grey band: the base's interval, dashed line its score." : "");
}

function settingTip(t, score) {
  const lost = (t.stopped || []).length;
  const lines = [[t.setting, undefined, undefined, true], ["Seeds", `${t.runs.length + lost}${lost ? ` (${lost} stopped)` : ""}`],
    ["Mean", score(t.score)], ["Spread", `${score(t.spread[0])} to ${score(t.spread[1])}`],
    ["Against the best", versus(t, "vs_best")]];
  if (t.vs_base) lines.push(["Against the base", versus(t, "vs_base")]);
  if (!missing(t.cost)) lines.push(["Cost", whole(t.cost)]);
  return lines;
}

function lossTicks(lmin, lmax) {
  const ticks = [];
  for (let d = Math.floor(lmin); d <= Math.ceil(lmax); d++) {
    for (const m of [1, 2, 5]) {
      const t = m * 10 ** d;
      if (Math.log10(t) >= lmin && Math.log10(t) <= lmax) ticks.push(t);
    }
  }
  return ticks;
}

function drawLoss() {
  const el = $("loss");
  const W = el.clientWidth || 900;
  const series = state.runs.filter((r) => !r.base)
    .map((r) => ({ run: r, pts: (r[show] || []).filter((p) => !missing(p[1]) && p[1] > 0) }))
    .filter((s) => s.pts.length);
  if (!series.length) {
    el.setAttribute("viewBox", `0 0 ${W} 30`);
    el.setAttribute("height", 30);
    el.replaceChildren(svg("text", { class: "label", x: 0, y: 18 },
      show === "val" ? "No validation loss yet." : "No training loss yet."));
    return;
  }
  const labelled = series.length <= 4;
  const H = 320, m = { l: 48, r: labelled ? 150 : 16, t: 10, b: 28 };
  const all = series.flatMap((s) => s.pts);
  const xMax = Math.max(1, ...all.map((p) => p[0]));
  const lmin = Math.log10(Math.min(...all.map((p) => p[1]))) - 0.05;
  const lmax = Math.log10(Math.max(...all.map((p) => p[1]))) + 0.05;
  const x = (it) => m.l + (it / xMax) * (W - m.l - m.r);
  const y = (v) => m.t + ((lmax - Math.log10(v)) / (lmax - lmin)) * (H - m.t - m.b);
  const parts = [];
  for (const t of lossTicks(lmin, lmax)) {
    parts.push(svg("line", { class: "gridline", x1: m.l, x2: W - m.r, y1: y(t), y2: y(t) }));
    parts.push(svg("text", { class: "label", x: m.l - 8, y: y(t) + 4, "text-anchor": "end" }, +t.toPrecision(2)));
  }
  for (const t of niceTicks(0, xMax, 6)) {
    parts.push(svg("text", { class: "label", x: x(t), y: H - 6, "text-anchor": "middle" }, t));
  }
  const labels = [];
  for (const s of series) {
    const col = colour(s.run.folder);
    const g = svg("g", { "data-folder": s.run.folder });
    const path = svg("path", { class: "line", d: `M${s.pts.map((p) => `${x(p[0]).toFixed(1)},${y(p[1]).toFixed(1)}`).join("L")}` });
    path.style.stroke = col;
    g.append(path);
    if (show === "val") {
      for (const p of s.pts) {
        const c = svg("circle", { cx: x(p[0]), cy: y(p[1]), r: 4, "stroke-width": 2 });
        c.style.fill = col;
        c.style.stroke = "var(--surface-1)";
        g.append(c);
      }
    }
    const last = s.pts[s.pts.length - 1];
    if (s.run.status === "stopped") {
      const cx = x(last[0]), cy = y(last[1]);
      for (const [dx, dy] of [[1, 1], [1, -1]]) {
        const l = svg("line", { x1: cx - 6 * dx, y1: cy - 6 * dy, x2: cx + 6 * dx, y2: cy + 6 * dy, "stroke-width": 2.5, "stroke-linecap": "round" });
        l.style.stroke = col;
        g.append(l);
      }
    }
    if (labelled) labels.push({ y: y(last[1]), x: x(last[0]), text: s.run.run, g });
    parts.push(g);
  }
  labels.sort((a, b) => a.y - b.y);
  labels.forEach((l, i) => { if (i && l.y - labels[i - 1].y < 15) l.y = labels[i - 1].y + 15; });
  const floor = H - m.b - 4;
  for (let i = labels.length - 1; i >= 0; i--) {
    const limit = i === labels.length - 1 ? floor : labels[i + 1].y - 15;
    labels[i].y = Math.min(labels[i].y, limit);
  }
  for (const l of labels) {
    l.g.append(svg("text", { class: "run-label", x: W - m.r + 10, y: l.y + 4 }, l.text));
  }
  const cross = svg("line", { class: "crosshair", y1: m.t, y2: H - m.b, visibility: "hidden" });
  const hit = svg("rect", { x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b, fill: "transparent" });
  hit.addEventListener("mousemove", (e) => {
    const box = el.getBoundingClientRect();
    const px = ((e.clientX - box.left) / box.width) * W;
    const it = ((px - m.l) / (W - m.l - m.r)) * xMax;
    const near = all.reduce((best, p) => (Math.abs(p[0] - it) < Math.abs(best - it) ? p[0] : best), all[0][0]);
    cross.setAttribute("x1", x(near));
    cross.setAttribute("x2", x(near));
    cross.setAttribute("visibility", "visible");
    const rows = series.map((s) => [s, s.pts.find((p) => p[0] === near)]).filter(([, p]) => p)
      .sort((a, b) => a[1][1] - b[1][1])
      .map(([s, p]) => [s.run.run, fixed(p[1]), colour(s.run.folder), s.run.folder === focus]);
    showTip(e, [[`Iteration ${near}`, undefined, undefined, true], ...rows]);
  });
  hit.addEventListener("mouseleave", () => { cross.setAttribute("visibility", "hidden"); hideTip(); });
  parts.push(cross, hit);
  el.setAttribute("viewBox", `0 0 ${W} ${H}`);
  el.setAttribute("height", H);
  el.replaceChildren(...parts);
  applyFocus();
}

function applyFocus(folder = focus) {
  for (const g of $("loss").querySelectorAll("g[data-folder]")) {
    g.classList.toggle("faded", Boolean(folder) && g.dataset.folder !== folder);
  }
  for (const b of $("legend").querySelectorAll("button")) {
    b.classList.toggle("dim", Boolean(folder) && b.dataset.folder !== folder);
    b.setAttribute("aria-pressed", String(b.dataset.folder === focus));
  }
}

function renderLegend() {
  const items = state.runs.filter((r) => !r.base).map((r) => {
    const swatch = node("span", { class: "swatch" });
    swatch.style.background = colour(r.folder);
    const button = node("button", { type: "button", "data-folder": r.folder, "aria-pressed": "false" });
    button.append(swatch, node("span", {}, r.run));
    button.addEventListener("click", () => { focus = focus === r.folder ? null : r.folder; applyFocus(); });
    button.addEventListener("mouseenter", () => applyFocus(r.folder));
    button.addEventListener("mouseleave", () => applyFocus());
    return node("li").appendChild(button).parentNode;
  });
  $("legend").replaceChildren(...items);
  applyFocus();
}

function knobText(key, value) {
  return `${key.replace(/_/g, " ")} ${value}`;
}

function renderRuns() {
  const trained = state.runs.filter((r) => !r.base);
  const has = (r, k) => Boolean(r.knobs) && Object.prototype.hasOwnProperty.call(r.knobs, k);
  const keys = [...new Set(trained.flatMap((r) => Object.keys(r.knobs || {})))];
  // A run still training has its knobs from job.json, without the scale run.json adds.
  const varies = (k) => new Set(trained.filter((r) => has(r, k)).map((r) => JSON.stringify(r.knobs[k]))).size > 1;
  const differ = keys.filter(varies);
  const same = keys.filter((k) => !varies(k));
  const continuous = state.verdict && state.verdict.scores === "continuous";
  const rows = state.runs.map((r) => {
    const name = node("td");
    if (!r.base) {
      const dot = node("span", { class: "swatch" });
      dot.style.background = colour(r.folder);
      name.append(dot);
    }
    name.append(document.createTextNode(r.base ? `${r.run} (base)` : r.run));
    const lastVal = (r.val || []).filter((p) => !missing(p[1])).pop();
    const right = r.status !== "done" ? "-"
      : continuous ? fixed(r.right / r.items) : `${r.right} of ${r.items}`;
    const knobs = r.base ? "untuned"
      : differ.filter((k) => has(r, k)).map((k) => knobText(k, r.knobs[k])).join(", ");
    const cells = [statusText(r), knobs, right,
      fixed(missing(r.val_loss) && lastVal ? lastVal[1] : r.val_loss),
      r.base ? "-" : whole(r.cost), fixed(r.seconds, 1), r.reason || ""];
    const tr = node("tr");
    tr.append(name, ...cells.map((c, i) => node("td", i >= 2 && i <= 5 ? { class: "num" } : {}, c)));
    return tr;
  });
  $("runs").tBodies[0].replaceChildren(...rows);
  $("same-knobs").textContent = same.length && trained.length > 1
    ? `Same for every run: ${same.map((k) => knobText(k, trained.find((r) => has(r, k)).knobs[k])).join(", ")}.` : "";
}

function render() {
  state.runs.filter((r) => !r.base).forEach((r) => colour(r.folder));
  renderHeader();
  renderVerdict();
  renderSettings();
  renderLegend();
  drawLoss();
  renderRuns();
}

async function refresh() {
  try {
    const response = await fetch("/api/state", { cache: "no-store" });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    state = await response.json();
    render();
    if (!state.finished) setTimeout(refresh, POLL_MS);
  } catch (err) {
    $("status").textContent = `Cannot reach the board (${err.message}); trying again.`;
    setTimeout(refresh, POLL_MS * 3);
  }
}

for (const button of document.querySelectorAll(".controls button")) {
  button.addEventListener("click", () => {
    show = button.dataset.show;
    for (const b of document.querySelectorAll(".controls button")) {
      b.setAttribute("aria-pressed", String(b === button));
    }
    if (state) drawLoss();
  });
}

let resizing = null;
window.addEventListener("resize", () => {
  clearTimeout(resizing);
  resizing = setTimeout(() => { if (state) { renderVerdict(); renderSettings(); drawLoss(); } }, 150);
});

refresh();
