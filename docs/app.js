// One published snapshot supplies every panel. Local runs can update it between trials.
"use strict";
const $ = id => document.getElementById(id);
const local = ["127.0.0.1", "localhost", "[::1]"].includes(location.hostname);
const finite = Number.isFinite;
const number = (v, n = 3) => finite(v) ? (v || 0).toLocaleString("en-US", {maximumFractionDigits:n}) : "—";
const percent = v => finite(v) ? number(100 * v, 1) + "%" : "—";
const signed = (v, n = 3) => (v > 0 ? "+" : "") + number(v, n);
const show = (id, value) => { $(id).hidden = !value; };
const put = (id, value) => { $(id).textContent = value; };

// Keep the archived video and expose the lower reset ID when rounding broke a median tie.
function showTiedStart(id, clip) {
  if (!Number.isInteger(clip.protocol_start) || clip.protocol_start === clip.start) return;
  const start = clip.protocol_start;
  $(id).append(" Rounding favored this clip over an equally central start. ");
  const link = node($(id), "a", "Replay start "+String(start).padStart(3,"0")+" under the protocol tie rule.");
  link.href = "replay.html?"+new URLSearchParams({clip:clip.name, set:"replicate", start});
}
const pair = xy => Array.isArray(xy) && xy.length === 2 && xy.every(finite);
const pathOK = points => Array.isArray(points) && points.length && points.every(pair);
const app = {layer:0, unit:0, frame:0, signal:27, timer:null, example:null, units:null};
const labels = {actor:"Original policy", zero:"Zero commands", random:"Random commands", shuffled:"Shuffled goal"};

// Keep file contents in text nodes and attributes with fixed names.
function node(parent, tag, content) {
  const child = document.createElement(tag);
  if (content !== undefined) child.textContent = content;
  parent.append(child);
  return child;
}

function svg(parent, name, attrs, content) {
  const child = document.createElementNS("http://www.w3.org/2000/svg", name);
  for (const [key, value] of Object.entries(attrs)) child.setAttribute(key, value);
  if (content !== undefined) child.textContent = content;
  parent.append(child);
  return child;
}

function chart(id, w, h, title) {
  const div = $(id);
  div.replaceChildren();
  // A fixed viewBox preserves the same x and y scale when the map resizes.
  // https://developer.mozilla.org/en-US/docs/Web/SVG/Reference/Attribute/viewBox
  const root = svg(div, "svg", {viewBox:"0 0 " + w + " " + h, role:"img", "aria-label":title});
  svg(root, "title", {}, title);
  return root;
}

function line(root, x1, y1, x2, y2, stroke, width = 1) {
  return svg(root, "line", {x1, y1, x2, y2, stroke, "stroke-width":width});
}

function poly(root, points, stroke, width = 3, dash = "") {
  svg(root, "polyline", {
    points:points.map(p => p.join(",")).join(" "), fill:"none", stroke,
    "stroke-linecap":"round", "stroke-linejoin":"round", "stroke-width":width, "stroke-dasharray":dash
  });
}

// Fit all paths together in simulator coordinates. The marker ring is a symbol,
// distinct from the filled disk that shows the physical 0.20 arrival radius.
function ground(id, original, goal, frame, edited = [], random = [], donor = null, extent = []) {
  const all = [...original, ...edited, ...random, goal];
  all.push(...extent);
  if (pair(donor)) all.push(donor);
  const bounds = [0, 1].map(d => {
    const values = all.map(p => p[d]);
    return [Math.min(...values), Math.max(...values)];
  });
  const [[xmin, xmax], [ymin, ymax]] = bounds;
  const scale = Math.min(404 / Math.max(xmax - xmin, .55), 215 / Math.max(ymax - ymin, .55));
  const X = x => 268 + scale * (x - (xmin + xmax) / 2);
  const Y = y => 142 - scale * (y - (ymin + ymax) / 2);
  const plot = ([x, y]) => [X(x), Y(y)];
  const root = chart(id, 500, 300, edited.length ? "Paired paths with a shared start" :
    "Original path. Position " + original[frame].map(x => number(x)).join(", ") +
    ". Target " + goal.map(x => number(x)).join(", "));
  const axis = {fill:"#b8d3d4", "font-size":15, "font-family":"monospace"};
  const base = 10 ** Math.floor(Math.log10(80 / scale));
  const tick = base * [1, 2, 5, 10].find(d => d * base * scale >= 80);
  for (let k = Math.ceil(((xmin + xmax) / 2 - 222 / scale) / tick); X(k * tick) <= 490; k++) {
    const x = X(k * tick);
    line(root, x, 12, x, 272, "#30535b");
    svg(root, "text", {...axis, x, y:291, "text-anchor":"middle"}, number(k * tick, 4));
  }
  for (let k = Math.ceil(((ymin + ymax) / 2 - 130 / scale) / tick); Y(k * tick) >= 12; k++) {
    const y = Y(k * tick);
    line(root, 46, y, 490, y, "#30535b");
    svg(root, "text", {...axis, x:39, y:y + 5, "text-anchor":"end"}, number(k * tick, 4));
  }
  function target(xy, color) {
    const [cx, cy] = plot(xy);
    svg(root, "circle", {cx, cy, r:.2 * scale, fill:color, opacity:.15});
    svg(root, "circle", {cx, cy, r:9, fill:"none", stroke:color, "stroke-width":2.5});
    svg(root, "circle", {cx, cy, r:2.5, fill:color});
  }
  target(goal, "var(--yellow)");
  if (pair(donor)) target(donor, "var(--rose)");
  const points = original.map(plot);
  poly(root, points, "#5e8787", 2);
  poly(root, points.slice(0, frame + 1), "var(--mint)", 4);
  if (random.length) poly(root, random.map(plot), "var(--blue)", 3, "1 5");
  if (edited.length) poly(root, edited.map(plot), "var(--rose)", 3, "8 5");
  svg(root, "rect", {x:points[0][0] - 4, y:points[0][1] - 4, width:8, height:8, fill:"white"});
  const [cx, cy] = points[frame];
  svg(root, "circle", {cx, cy, r:6, fill:"var(--mint)", stroke:"#102f35", "stroke-width":2});
}

// The marks use actual decision numbers, including gaps in the saved sample.
function trace(id, values, description, w, frames=app.example.frames, frame=app.frame, predicted=[]) {
  const lo = Math.min(...values, ...predicted, 0), hi = Math.max(...values, ...predicted, 0);
  const x = i => 49 + (w - 64) * (frames[i] - frames[0]) / (frames.at(-1) - frames[0] || 1);
  const y = v => 124 - 109 * (v - lo) / (hi - lo || 1);
  const root = chart(id, w, 156, description + " from " + number(Math.min(...values)) +
    " to " + number(Math.max(...values)) + " across recorded decisions");
  const axis = {"font-size":13, "font-family":"monospace", fill:"#50676b", "text-anchor":"end"};
  for (const v of new Set([lo, hi])) {
    line(root, x(0), y(v), w - 15, y(v), "#e0e8e4");
    svg(root, "text", {...axis, x:43, y:y(v) + 4}, number(v, 2));
  }
  if (lo < 0 && hi > 0) line(root, x(0), y(0), w - 15, y(0), "#99aaa3");
  for (const i of new Set([0, values.length - 1])) {
    svg(root, "text", {...axis, x:x(i), y:147, "text-anchor":"middle"}, frames[i]);
  }
  poly(root, values.map((value, i) => [x(i), y(value)]), "#007464", 2.7);
  if (predicted.length) poly(root,predicted.map((v,i)=>[x(i),y(v)]),"#ad481c",2.3,"6 4");
  line(root, x(frame), 10, x(frame), 130, "#c35a1d", 1.5);
  svg(root, "circle", {cx:x(frame), cy:y(values[frame]), r:5, fill:"#c35a1d", stroke:"white"});
}

function bar(parent, label, value, motor) {
  const item = node(parent, "div");
  item.className = "bar";
  node(item, "span", label);
  const fill = node(node(item, "i"), "b");
  const offset = motor ? 50 + Math.min(value, 0) * 50 : 0;
  fill.style.left = offset + "%";
  fill.style.width = Math.abs(value) * (motor ? 50 : 100) + "%";
  if (value < 0) fill.style.background = "#c65c25";
  node(item, "strong", motor ? signed(value, 2) : percent(value));
}

function selectUnit(index, focus = false) {
  app.unit = Math.max(0, Math.min(255, index));
  $("layer").value = app.layer;
  $("unit").value = app.unit;
  if (app.example) renderUnit();
  syncRecord();
  if (focus) $("matrix").children[app.unit].focus();
}

// rules.statistics gives each discovery trip equal weight. Keep the layer-major
// order, including all constant units. The pilot trace uses separate observations.
function setupInventory(items) {
  const ready = Array.isArray(items) && items.length === 1024 && items.every((r, i) =>
    r?.layer === Math.floor(i / 256) && r.unit === i % 256 && [r.positive, r.mean, r.std].every(finite));
  app.inventory = ready ? items : null;
  for (const id of ["inventory", "inventory-nav", "rule-link"]) show(id, ready);
  if (!ready) return;
  const descriptions = items.filter(r => r.description?.trim()).length;
  put("inventory-count", number(items.length) + " neurons · " + number(descriptions) +
    (descriptions === 1 ? " description" : " descriptions"));
  filterRecords();
}

function filterRecords() {
  const layer = $("browse-layer").value;
  const query = $("find-unit").value.trim().toLowerCase();
  const options = document.createDocumentFragment();
  app.inventory.forEach((r, i) => {
    if (layer !== "" && r.layer !== Number(layer)) return;
    const id = r.layer + ":" + r.unit;
    const match = /^\d+$/.test(query) ? r.unit === Number(query) :
        /^\d+:\d+$/.test(query) ? id === query : [r.rule, r.description, r.formula].some(s => s?.toLowerCase().includes(query));
    if (!query || match) options.append(new Option("Layer " + r.layer + " · Unit " + r.unit, i));
  });
  const choice = $("browse-unit");
  choice.replaceChildren(options);
  const any = choice.length > 0;
  choice.disabled = !any;
  show("unit-record", any);
  show("trace-link", any && app.example);
  if (!any) {
    put("matches", "No matches. Try another layer or clear the search.");
    $("browse-prev").disabled = $("browse-next").disabled = true;
    return;
  }
  choice.value = app.layer * 256 + app.unit;
  chooseRecord(Math.max(0, choice.selectedIndex));
}

function chooseRecord(position) {
  const record = app.inventory[$("browse-unit").options[position].value];
  app.layer = record.layer;
  selectUnit(record.unit);
}

function resetSearch() {
  $("find-unit").value = $("browse-layer").value = "";
  filterRecords();
}

// Keep small signed shifts visible. Fixed decimal rounding can falsely show zero.
const precise = value => value === 0 ? "0" : String(Number(value.toPrecision(5)));
const shiftText = v => (v > 0 ? "+" : "") + precise(v) + " units";

function syncRecord() {
  if (!app.inventory) return;
  const choice = $("browse-unit");
  const i = app.layer * 256 + app.unit;
  choice.value = i;
  // Selecting a square outside the filter restores the complete inventory.
  if (choice.selectedIndex < 0) return resetSearch();
  const r = app.inventory[i];
  $("browse-prev").disabled = choice.selectedIndex === 0;
  $("browse-next").disabled = choice.selectedIndex === choice.length - 1;
  put("matches", number(choice.selectedIndex + 1) + " of " + number(choice.length) + " · Ordered by layer and unit");
  put("record-id", "L" + r.layer + " · U" + r.unit);
  const p = Math.min(1, Math.max(0, r.positive));
  $("frequency").value = p;
  put("positive", p < 1 && p > .99999 ? ">99.999%" : precise(100 * p) + "%");
  put("mean", precise(r.mean));
  put("std", precise(r.std));
  put("constant", r.std === 0 ? constantNote("ant-sb3",r) : "");
  put("unit-rule", r.rule || "No fitted rule available.");
  put("unit-description", r.description?.trim() || "No description available for this neuron.");
  show("swap-details", finite(r.swap) || finite(r.control));
  show("swap-line", finite(r.swap));
  show("control-line", finite(r.control));
  put("shift-value", finite(r.swap) ? shiftText(r.swap) : "");
  put("control-value", finite(r.control) ? shiftText(r.control) : "");
  show("test-line", finite(r.test_swap));
  put("test-shift", finite(r.test_swap) ? shiftText(r.test_swap) : "");
  show("test-candidate", finite(r.test_swap));
  put("test-candidate", typeof r.candidate === "boolean" ?
    "Preselected candidate · steering criteria " + (r.candidate ? "met" : "unmet") + "." :
    "Exploratory unit. The confirmatory steering criteria apply only to preselected candidates.");
  show("unit-symbolic", Boolean(r.formula));
  put("unit-symbolic", "Short formula · " + (r.formula || ""));
  show("unit-skill", "test_skill" in r || "test_variable" in r);
  put("unit-skill", finite(r.test_skill) ?
    "Held-out tree skill " + precise(r.test_skill) + ". Zero matches predicting the discovery mean." :
    "test_variable" in r ? "Excluded from H1. On the new sample this unit " +
      (r.test_variable ? "varied." : "remained constant.") : "The per-unit score has zero denominator.");
  show("unit-accuracy", Boolean(r.language));
  if (r.language) {
    const m = r.language;
    put("unit-accuracy", "Gemma accuracy " + percent(m.accuracy) + " vs " + percent(m.shuffled_accuracy) +
      " shuffled · " + m.ties + " ties, " + m.valid + " valid predictions. " +
      (app.calibration ? "Per-neuron scores are descriptive." : "Calibration failed. Evidence is inconclusive."));
  }
}

function renderUnit() {
  const {layer, unit, frame, example:e} = app;
  const start = layer * 256;
  const peak = app.peaks[layer];
  put("unit-region", "Layer " + layer + " · Unit " + unit);
  put("peak", number(peak));
  Array.from($("matrix").children).forEach((btn, i) => {
    const v = e.h[frame][start + i];
    const fraction = peak ? v / peak : 0;
    btn.style.background = "rgb(" + [234 - 234 * fraction, 243 - 146 * fraction,
      241 - 158 * fraction].map(Math.round).join(",") + ")";
    btn.title = "Unit " + i + " · " + number(v, 5);
    btn.setAttribute("aria-label", btn.title);
    btn.setAttribute("aria-pressed", i === unit);
    btn.tabIndex = i === unit ? 0 : -1;
  });
  const activity = e.h.map(row => row[start + unit]);
  put("activation", number(activity[frame], 4));
  put("unit-stats", "Positive in " + activity.filter(x => x > 0).length + " of " +
    activity.length + " samples. Peak " + number(Math.max(...activity), 4) + ".");
  trace("neuron-chart", activity, "Neuron activation", 250);
  const detail = app.units?.[layer + ":" + unit];
  const box = $("unit-detail");
  box.replaceChildren();
  if (detail?.rule) node(box, "p", "Fitted rule · " + detail.rule);
  if (detail?.explanation) node(box, "p", "Model description · " + detail.explanation);
  show("unit-detail", box.childElementCount > 0);
  $("prev").disabled = unit === 0;
  $("next").disabled = unit === 255;
}

function renderSignal() {
  const values = app.example.obs.map(row => row[app.signal]);
  put("signal-value", number(values[app.frame], 4));
  trace("signal-chart", values, $("signal").selectedOptions[0].text, 420);
}

function renderFrame(i) {
  const e = app.example;
  app.frame = i;
  $("frame").value = i;
  put("frame-count", (i + 1) + " / " + e.frames.length);
  put("decision", "Decision " + e.frames[i]);
  put("distance", number(Math.hypot(e.xy[i][0] - e.goal[0], e.xy[i][1] - e.goal[1]), 2) + " to target");
  ground("map", e.xy, e.goal, i);
  renderUnit();
  renderSignal();
  $("motors").replaceChildren();
  if (e.action?.[i]?.length === 8) {
    e.action[i].forEach((v, j) => bar($("motors"), e.motors[j], v, true));
  } else put("motors", "No action recorded at this frame.");
}

function pause() {
  clearInterval(app.timer);
  app.timer = null;
  put("play", "Play");
}

function setupExplorer(e, units) {
  const valid = e?.frames?.length && pathOK(e.xy) && pair(e.goal) && e.names?.length === 29 &&
    e.motors?.length === 8 && e.frames.every((t, i) => finite(t) && pair(e.xy[i]) &&
      e.h?.[i]?.length === 1024 && e.obs?.[i]?.length === 29);
  show("explorer", valid);
  show("architecture", !valid);
  if (!valid) { pause(); app.example = null; return; }
  const same = app.example?.id === e.id && app.example?.frames?.length === e.frames.length;
  app.example = e;
  app.units = units;
  app.peaks = [0, 1, 2, 3].map(l => Math.max(...e.h.map(row => Math.max(...row.slice(l * 256, (l + 1) * 256)))));
  put("trip", "Pilot · start " + e.id + " · " + e.frames.length + " samples");
  $("signal").replaceChildren();
  e.names.forEach((name, i) => $("signal").add(new Option(name.replaceAll("_", " "), i)));
  $("signal").value = app.signal;
  $("frame").max = e.frames.length - 1;
  $("play").disabled = $("frame").disabled = e.frames.length < 2;
  // Open on the last sample with the complete path visible. Never auto-play.
  if (!same) pause();
  renderFrame(same ? app.frame : e.frames.length - 1);
}

function bindControls() {
  for (let l = 0; l < 4; l++) {
    $("layer").add(new Option(l, l));
    $("browse-layer").add(new Option(l, l));
  }
  $("browse-layer").onchange = filterRecords;
  $("find-unit").oninput = filterRecords;
  $("browse-unit").onchange = e => chooseRecord(e.target.selectedIndex);
  $("browse-prev").onclick = () => chooseRecord($("browse-unit").selectedIndex - 1);
  $("browse-next").onclick = () => chooseRecord($("browse-unit").selectedIndex + 1);
  $("clear-search").onclick = resetSearch;
  $("rule-link").onclick = syncRecord;
  const moves = {ArrowLeft:-1, ArrowRight:1, ArrowUp:-16, ArrowDown:16};
  for (let i = 0; i < 256; i++) {
    const button = node($("matrix"), "button");
    button.type = "button";
    button.onclick = () => selectUnit(i);
    button.onkeydown = event => {
      if (Object.hasOwn(moves, event.key)) {
        event.preventDefault();
        selectUnit(i + moves[event.key], true);
      }
    };
  }
  $("layer").onchange = e => { app.layer = Number(e.target.value); selectUnit(app.unit); };
  $("unit").onchange = e => selectUnit(Number.isInteger(e.target.valueAsNumber) ? e.target.valueAsNumber : app.unit);
  $("prev").onclick = () => selectUnit(app.unit - 1);
  $("next").onclick = () => selectUnit(app.unit + 1);
  $("signal").onchange = e => { app.signal = Number(e.target.value); renderSignal(); };
  $("frame").oninput = e => { pause(); renderFrame(e.target.valueAsNumber); };
  $("play").onclick = () => {
    if (app.timer) { pause(); return; }
    const last = app.example.frames.length - 1;
    if (app.frame === last) renderFrame(0);
    put("play", "Pause");
    app.timer = setInterval(() => {
      renderFrame(app.frame + 1);
      if (app.frame === last) pause();
    }, 350);
  };
}

// Count first hits from the independently checked trip records. The headline
// always shows the complete horizon even when an early decision is selected.
function setupArrivals(data) {
  const split = $("arrival-split"), slider = $("arrival-step");
  const ready = Boolean(data.test?.complete && data.test.audit?.steps);
  split.options[0].disabled = !ready;
  if (!ready) split.value = "pilot";
  else if (!split.dataset.ready) {
    split.value = "test";
    split.dataset.ready = "1";
  }
  split.onchange = () => {
    const test = split.value === "test";
    renderPilot(test ? data.test : data.pilot, test);
    show("arrival-detail", test);
    if (!test) return;
    const {steps} = data.test.audit;
    const tally = $("arrival-tally");
    tally.replaceChildren();
    for (const [arm, label] of Object.entries(labels)) {
      const box = node(tally, "div", label);
      node(box, "output").id = "arrival-" + arm;
      const graph = svg(box, "svg", {viewBox:"0 0 236 126", role:"img",
        "aria-label":label + ", fraction that arrived by each decision"});
      svg(graph, "path", {d:"M10 10H226M10 55H226M10 100H226", stroke:"#bfd0cc"});
      // Held-out first hits are sorted. Each hit steps up by one full-start weight.
      const path = steps[arm].map((t, i) =>
        "H" + (10 + .216*t) + "V" + (100 - 90*(i+1)/data.test.starts)).join("");
      svg(graph, "path", {d:"M10 100" + path + "H226", stroke:"#007464", "stroke-width":2.5, fill:"none"});
      svg(graph, "line", {id:"cursor-" + arm, class:"cursor", y1:6, y2:104, stroke:"#bb5109", "stroke-width":2});
      for (const [x, label, align] of [[10,"0","start"], [118,"500","middle"], [226,"1000","end"]]) {
        svg(graph, "text", {x, y:120, "text-anchor":align, "font-size":13, fill:"#38565b"}, label);
      }
    }
    slider.oninput = () => {
      put("arrival-number", slider.value);
      for (const [arm, times] of Object.entries(steps)) {
        const hits = times.filter(t => t <= Number(slider.value)).length;
        put("arrival-" + arm, hits + " / " + data.test.starts);
        for (const side of ["x1", "x2"]) $("cursor-" + arm).setAttribute(side, 10 + .216 * Number(slider.value));
      }
    };
    slider.oninput();
  };
  split.onchange();
}

function renderPilot(p, test) {
  const rows = Object.keys(labels).filter(k => finite(p?.success?.[k]));
  show("pilot", rows.length > 0);
  if (!rows.length) return;
  put("pilot-count", p.starts + " starts");
  put("arrival-note", test ?
    "The goal-use check " + (p.competent ? "passed" : "failed") +
    ". We resampled starts in pairs. Reuse of shuffled goals makes the interval approximate." :
    "These engineering trials check the setup. The formal test uses separate starts.");
  $("success").replaceChildren();
  for (const key of rows) bar($("success"), labels[key], p.success[key], false);
  put("gain", finite(p.gain) ? signed(p.gain * 100, 1) + " pp" : "Pending");
  put("gain-ci", pair(p.ci) ? "Paired 95% interval from " + signed(p.ci[0] * 100, 1) +
    " to " + signed(p.ci[1] * 100, 1) + " percentage points." : "");
  const values = p.metrics?.actor;
  put("pilot-stats", values && finite(values.steps) && finite(values.unhealthy) ?
    "Original policy · " + number(values.steps, 1) + " decisions on average, with " +
    percent(values.unhealthy) + " of trips outside the simulator’s healthy range at least once." : "");
}

function renderPair(e) {
  const valid = pathOK(e?.original) && pathOK(e?.edited) && pair(e?.goal);
  show("paired", valid);
  if (!valid) return;
  const random = pathOK(e.random) ? e.random : [];
  put("paired-id", "Layer " + e.layer + " · Unit " + e.unit);
  $("paired-legend").replaceChildren();
  const entries = {start:"Start", actual:"Original", edited:"One swap", goal:"Target"};
  if (random.length) entries.random = "Random control";
  if (pair(e.donor)) entries.donor = "Other target";
  for (const [key, label] of Object.entries(entries)) node($("paired-legend"), "span", label).className = "key " + key;
  ground("paired-map", e.original, e.goal, e.original.length - 1, e.edited, random, e.donor);
  put("paired-note", "One paired trial in simulator units. Paths can overlap. A shift toward the other goal on this trial alone cannot establish a reliable steering effect.");
}

// Compare the native skill with every bank on a common scale. This slider is
// descriptive. Changing banks cannot alter the prespecified aggregate result.
function showFits(result) {
  show("fit-summary", Boolean(result?.reproduction));
  if (!result?.reproduction) return;
  const rows = result.layer_scores, [lo, hi] = result.ci;
  const decision = lo > 0 ? "supported" : hi <= 0 ? "contradicted" : "inconclusive";
  put("skill-gap", "The registered prediction was " + decision + ". Mean skill difference " +
    signed(result.delta, 5) + ", paired 95% interval [" + signed(lo, 5) + ", " + signed(hi, 5) +
    "]. The lower bound " + (lo > .02 ? "exceeds" : "does not exceed") + " the 0.02 practical margin.");
  const slider = $("rotation"), grid = $("basis-grid");
  slider.max = result.rotations - 1;
  grid.replaceChildren();
  const left = Math.min(0, ...rows.flat()), right = Math.max(.001, ...rows.flat());
  const x = value => 12 + 224 * (value - left) / (right - left);
  rows.forEach(([native, ...mixed], layer) => {
    const box = node(grid, "div");
    node(box, "strong", "Layer " + layer);
    const graph = svg(box, "svg", {viewBox:"0 0 248 97", role:"img",
      "aria-label":"Native and rotated prediction scores for layer " + layer});
    svg(graph, "path", {d:"M12 66H236", stroke:"#91aaa5"});
    for (const [pos, value, anchor] of [[12,left,"start"], [236,right,"end"]]) {
      svg(graph, "text", {x:pos, y:87, "text-anchor":anchor, fill:"#38565b", "font-size":13}, value.toFixed(3));
    }
    // Vertical positions separate overlapping points and carry no measured value.
    mixed.forEach((value,i) => svg(graph, "circle",
      {cx:x(value), cy:16 + 6*(i%7), r:3.3, opacity:.58, fill:"#56717c"}));
    svg(graph, "path", {d:"M"+ x(native)+" 7l7 7-7 7-7-7z", fill:"#007464"});
    svg(graph, "circle", {id:"ring-"+layer, fill:"none", stroke:"#bd4906", r:6, "stroke-width":3});
    for (const [name,value,id] of [["Native",native,"native"],["All rotations",mixed.reduce((a,b)=>a+b)/mixed.length,"mean"],
        ["Selected",mixed[0],"mix"]]) {
      const line=node(box,"div");
      line.className="row";
      node(line,"span",name);
      node(line,"output",value.toFixed(5)).id=id+"-"+layer;
    }
  });
  slider.oninput = () => {
    const index = Number(slider.value);
    put("bank-number", (index + 1) + " of " + result.rotations);
    rows.forEach((scores, layer) => {
      const value = scores[1+index];
      put("mix-"+layer, value.toFixed(5));
      $("ring-"+layer).setAttribute("cx", x(value));
      $("ring-"+layer).setAttribute("cy",16+6*(index%7));
    });
  };
  slider.oninput();
}

// Share one horizontal scale between the reference line, each point and its interval.
const signed5 = v => Math.abs(v)<.000005 ? "0.00000" : (v>0?"+":"") + v.toFixed(5);
function signedInterval(grid,id,label,[m,a,b],lo,hi) {
  const x = value => 14 + (value-lo)*272/(hi-lo);
  const box=node(grid,"div");
  const name=node(box,"div");
  node(name,"strong",label);
  const text=signed5(m)+" ["+signed5(a)+", "+signed5(b)+"]";
  const graph=svg(box,"svg",{viewBox:"0 0 300 44",role:"img","aria-label":label+" "+text});
  svg(graph,"path",{d:"M14 13H286",stroke:"#b1c9c4"});
  svg(graph,"path",{d:"M"+x(0)+" 2v22",stroke:"#597373","stroke-width":1.5});
  const colour=m<-.000005?"#b64d1a":Math.abs(m)<.000005?"#52636f":"#007464";
  svg(graph,"path",{d:"M"+x(a)+" 13H"+x(b),stroke:colour,"stroke-width":4});
  svg(graph,"circle",{cx:x(m),cy:13,r:5,fill:colour});
  for (const [pos,v,anchor] of [[14,lo,"start"],[286,hi,"end"]]) {
    svg(graph,"text",{x:pos,y:39,"font-size":12,fill:"#38565b","text-anchor":anchor},v.toFixed(2));
  }
  node(box,"output",text).id=id;
  return name;
}

function showPolicies(data) {
  const series=data.transfer?.filter(r=>r.primary) || [];
  show("policies",series.length && data.rules);
  if (!series.length || !data.rules) return;
  const rows=[{key:"ant",name:"GoalReachAnt",primary:data.rules,secondary:data.secondary?.comparisons}];
  for(const entry of series) {
    const meta=data.ledger.transfer.find(x=>x.key===entry.key);
    rows.push({...entry,name:meta.name.endsWith(meta.algorithm)?meta.name:meta.name+" · "+meta.algorithm});
  }
  const grid=$("policy-plot"), menu=$("policy-family");
  const score=(r,method)=>method==="depth3"?r.primary:r.secondary?.[method];
  const methods=[...menu.options].filter(o=>rows.every(r=>score(r,o.value)));
  for(const option of menu.options) option.disabled=!methods.includes(option);
  if (menu.selectedOptions[0].disabled) menu.value="depth3";
  const all=rows.flatMap(r=>methods.flatMap(o=>{
    const x=score(r,o.value);
    return [x.delta,...x.ci];
  }));
  const lo=Math.floor(Math.min(0,...all)*100)/100, hi=Math.ceil(Math.max(.01,...all)*100)/100;
  menu.onchange=()=>{
    grid.replaceChildren();
    for (const r of rows) {
      const s=score(r,menu.value);
      const name=signedInterval(grid,"policy-"+r.key,r.name,[s.delta,...s.ci],lo,hi);
      node(name,"small","Neuron "+number(s.native,4)+" · Mixed "+number(s.rotated,4));
    }
    const banks=Array.from(new Set(rows.map(r=>score(r,menu.value).rotations)));
    put("policy-note","Rotations per layer for this comparison · "+banks.join(" / ")+". The axis stays fixed as you change prediction rules. "+
      (menu.value==="linear"?"An unconstrained linear fit should give the same total error after rotating the targets.":
        "Each trip contributes equally to the prediction score. Each layer contributes equally to the controller average."));
  };
  menu.onchange();
}

// Display the secondary comparisons together so a different rule family cannot
// silently broaden the conclusion of the original depth-three test.
function showSensitivity(record) {
  show("sensitivity", Boolean(record?.audit?.verified));
  if (!record?.audit?.verified) return;
  const rows = record.audit.layer_intervals;
  const labels = {depth2:"Depth 2", depth3:"Depth 3", depth4:"Depth 4", no_goal:"Hide goal from tree",
    body_frame:"Body coordinates", symbolic:"Short formula", linear:"Linear fit", discovery_mean:"Mean response"};
  const all = Object.values(rows).flatMap(r => [r.overall,...r.layers]).flat();
  const lo = Math.floor(Math.min(0,...all)*100)/100, hi = Math.ceil(Math.max(.01,...all)*100)/100;
  const menu=$("sensitivity-layer"), grid=$("alternative-grid");
  menu.replaceChildren();
  node(menu,"option","All layers").value="overall";
  rows.depth3.layers.forEach((_,i)=>{ node(menu,"option","Layer "+i).value=String(i); });
  put("sensitivity-detail","Each row compares a rule with the same rule fitted to random rotations. We use " +
    record.rotations + " rotations per layer here. The linear rule can use every input, so it should give the same total error under rotation.");
  const random=record.first_layer_random_relu;
  put("random-feature-test","Separate first-layer test · Depth-three trees scored " + random.native.toFixed(5) +
    " for learned neurons and " + random.random.toFixed(5) + " for random rectified features matched on activation frequency. " +
    "Gap " + signed5(random.delta) + " [" + random.ci.map(signed5).join(", ") +
    "]. This changes the input weights. The rotation test keeps the same layer’s information.");
  menu.onchange=()=>{
    grid.replaceChildren();
    for (const [key,label] of Object.entries(labels)) {
      const row=rows[key];
      const value=menu.value==="overall"?row.overall:row.layers[Number(menu.value)];
      signedInterval(grid,"alternative-"+key,label,value,lo,hi);
    }
  };
  menu.onchange();
}

function showCausal(result) {
  const views=result?.paired_paths, candidates=result?.candidates;
  show("causal", Boolean(views?.length && candidates?.length));
  if (!views?.length || !candidates?.length) return;
  const menu=$("swap-unit"), draw=$("swap-draw"), side=$("swap-side"), arm=$("swap-arm"), slider=$("swap-frame");
  menu.replaceChildren();
  draw.replaceChildren();
  candidates.forEach((c,i)=>{node(menu,"option","Layer "+c.layer+" · Unit "+c.unit).value=i;});
  views[0].candidates[0].random.forEach((_,i)=>{node(draw,"option",String(i+1)).value=i;});
  function choose() {
    const c=candidates[+menu.value], view=views[+side.value], sample=view.candidates[+menu.value];
    const original=view.original, edited=sample[arm.value], random=sample.random[+draw.value];
    const status=c.supported ? "criteria met" : "criteria unmet";
    put("swap-outcome", "Steering " + status + " on " + result.starts + " independent starts. The fitted rule predicted the sign of the change with " +
      percent(c.sign_accuracy) + " accuracy versus " + percent(c.shuffled_accuracy) + " for shuffled rules. Both responses were zero on " +
      c.jointly_inactive + " starts.");
    const contrasts=$("swap-contrasts");
    contrasts.replaceChildren();
    for (const [k,name] of [["prediction","Sign accuracy gain"],["d5","Shift toward donor"],["over_peers","Shift minus peers"],["over_random","Shift minus random"]]) {
      const m=c.contrasts[k], box=node(contrasts,"div");
      node(box,"strong",name);
      const fmt=k==="prediction" ? v=>signed(100*v,2)+" pp" : v=>signed(v,7);
      node(box,"output",fmt(m.mean)+" · lower "+fmt(m.lower));
    }
    put("swap-activity","At the first decision the recorded response was "+precise(sample.responses[0])+
        " for this target and "+precise(sample.responses[1])+" for the other goal.");
    const trips=$("swap-trip");
    trips.replaceChildren();
    for (const [title,line] of [["Original",original],["Edited",edited],["Random",random]]) {
      const box=node(trips,"div");
      node(box,"strong",title + (line.hit ? " · reached" : " · timed out") + " at " + line.steps);
      node(box,"output","Shift at step 5 · " + shiftText(line.d5) + ". Step 25 · " + shiftText(line.d25) + ".");
    }
    slider.max=Math.max(original.steps,edited.steps,random.steps);
    slider.value=Math.min(Number(slider.value),Number(slider.max));
    const fixed=[...edited.xy,...random.xy];
    slider.oninput=()=>{
      const t=+slider.value;
      put("swap-now",t);
      ground("swap-map",original.xy,view.goal,Math.min(t,original.steps),edited.xy.slice(0,t+1),
        random.xy.slice(0,t+1),view.donor,fixed);
      const distance=line=>Math.hypot(...line.xy[Math.min(t,line.steps)].map((v,i)=>v-view.goal[i]));
      put("swap-details-all","Distance to target at this decision · original "+number(distance(original),4)+
        ", edited "+number(distance(edited),4)+", random "+number(distance(random),4)+".");
    };
    slider.oninput();
    const group=c.extended[arm.value],delta=group.versus_original;
    put("swap-wide","Across all starts · "+arm.selectedOptions[0].textContent+". Mean absolute change per motor "+
      number(group.action_mae,6)+". Mean torso angle difference at decision 25 or earlier arrival "+
      number(group.angle25,2)+"°. Arrival "+percent(group.hit)+" versus "+percent(c.extended.original.hit)+
      " originally. Paired difference "+signed(100*delta[0],2)+" percentage points ["+
      delta.slice(1).map(v=>signed(v*100,2)).join(", ")+"]. This descriptive 95% interval has no multiplicity adjustment.");
  }
  for (const element of [menu,draw,side,arm]) element.onchange=choose;
  choose();
}

function renderEvidence(data) {
  const {rules:r, language:l, steering:s} = data;
  for (const id of ["rules", "language", "steering"]) $(id).replaceChildren();
  const q = data.ledger?.writer, calibration = data.ledger?.calibration;
  show("coverage", Boolean(q?.count));
  if (q?.count) {
    const total = 2 * data.ledger.inventory;
    put("coverage", number(q.count, 0) + " / " + number(total, 0) + " Qwen replies ↗");
    node($("language"), "strong", "Discovery descriptions");
    node($("language"), "p", number(q.native_valid, 0) + " neurons and " +
      number(q.control_valid, 0) + " controls with all three fields. " +
      number(q.over_budget, 0) + " exceeded 60 words. All responses are retained.");
    if (!l && !calibration) node($("language"), "p", "Blind prediction accuracy is still unmeasured.");
    if (!l && calibration) {
      node($("language"), "p", "Reader calibration " + (calibration.passed ? "passed." :
        "failed. The language evidence is inconclusive."));
      if (data.ledger.judged > 0) node($("language"), "p",
        number(data.ledger.judged, 0) + " of " + number(total, 0) + " blinded panels archived.");
    }
  }
  if (calibration) {
    const a = calibration.accuracy;
    node($("language"), "p", "Synthetic pairs · exact rule " + percent(a.exact) +
      ", reversed " + percent(a.wrong) + ", absent " + percent(a.absent) + ".");
    const followup = data.ledger?.single?.calibration;
    if (followup) node($("language"), "p", "Exploratory one-pair check · exact " +
      percent(followup.accuracy.exact) + ", reversed " + percent(followup.accuracy.wrong) +
      ", absent " + percent(followup.accuracy.absent) + ". The registered decision remains unchanged.");
  }
  if (finite(r?.delta)) {
    node($("rules"), "strong", "Neuron advantage Δ " + signed(r.delta, 4));
    if (pair(r.ci)) node($("rules"), "p", "Paired 95% interval [" + r.ci.map(x => number(x, 4)).join(", ") + "].");
    if (finite(r.native) && finite(r.rotated)) {
      node($("rules"), "p", "Prediction skill · neurons " + number(r.native) +
        ", mixtures " + number(r.rotated) + ". Zero matches a constant prediction.");
    }
  }
  if (l?.stage) node($("language"), "strong", [l.model, l.stage].filter(Boolean).join(" · "));
  const done = l?.completed ?? l?.done, planned = l?.total ?? l?.planned;
  if (finite(done) && finite(planned)) node($("language"), "p", done + " / " + planned + " completed.");
  const calibrated = l?.calibration?.passed ?? l?.calibration;
  if (typeof calibrated === "boolean") {
    node($("language"), "p", calibrated ? "Evaluator calibration passed." : "Calibration failed. The language evidence is inconclusive.");
  }
  // These contrasts are measured in accuracy points. Only the archived analysis
  // decides whether enough pairs were scored and the evaluator was calibrated.
  if (finite(l?.native?.gain)) {
    node($("language"), "strong", "Gain over shuffled descriptions");
    for (const [label, result] of [["Neurons", l.native], ["Mixtures", l.rotated], ["Difference", l.difference]]) {
      if (!finite(result?.gain) || !pair(result.ci95)) continue;
      node($("language"), "p", label + " · " + signed(100 * result.gain, 2) +
        " percentage points, 95% interval [" + result.ci95.map(x => signed(100 * x, 2)).join(", ") +
        "]" + (result.conclusion ? " · " + result.conclusion : "") + ".");
    }
  }
  if (finite(s?.starts)) {
    const phase = {pilot:"Engineering pilot", discovery:"Candidate search", test:"Held-out test"}[s.phase];
    node($("steering"), "strong", [phase, s.complete ? "Completed" : "Partial", s.starts + " starts"].filter(Boolean).join(" · "));
    for (const c of s.candidates || []) {
      const verdict = !s.complete || typeof c.supported !== "boolean" ? "pending" :
        c.supported ? "meets steering criteria" : "steering criteria unmet";
      node($("steering"), "p", "Layer " + c.layer + ", unit " + c.unit +
        (finite(c.d5) ? " · shift " + signed(c.d5, 6) + " units" : "") + " · " + verdict + ".");
    }
  }
  renderPair(s?.example);
}

// Compare the intact held-out sequence to a single no-description request per block.
// Discovery and blind prompts used separate observations. Inputs here are the strings
// shown to Gemma. Values below the questions were never included in the prompt.
function showReader(h2, items) {
  const p=h2?.panel, basis=$("reader-basis"), menu=$("reader-unit"), box=$("reader-questions");
  show("reader",Boolean(p));
  show("open-reader",Boolean(p));
  if (!p) return;
  const n=items.length;
  let j=0;
  box.replaceChildren();
  menu.replaceChildren();
  for (const [i,r] of items.entries()) {
    node(menu,"option","L"+r.layer+" · "+r.unit).value=i;
  }
  put("reader-gate",h2.calibration.passed ?
    "This is a descriptive view of common pairs. All targets stay in the test." :
    "Gemma failed the known-rule check. Individual matches cannot establish that it understood the description.");
  for (let k=0;k<p.absent.length;k++) {
    const btn=node(box,"button");
    btn.type="button";
    btn.onclick=()=>{j=k; update();};
  }
  function update() {
    const mixed=basis.value==="rotated", i=Number(menu.value), idx=i+(mixed?n:0);
    const answers=p.answers[idx], key=p.key[idx], truth=key[j], guess=answers[j];
    const first=Math.floor(j/p.batch)*p.batch;
    const symbol=k=>answers[k]==="?"?"?":key[k]==="T"?"½":key[k]===answers[k]?"✓":"×";
    const target=mixed?p.rotated_text[i]:items[i].description;
    put("reader-desc",target||"No usable description.");
    put("reader-scale",p.placeholder[i] ?
      "Constant in discovery. This coordinate stays in the same slot in both panels. Its scale is one." :
      mixed?"The control mixes varying standardized neurons in this layer. Equal indices in the panels refer to different quantities." :
      "Responses use the neuron’s discovery mean and standard deviation. Zero marks the discovery mean.");
    put("reader-score",percent(p.accuracy[idx])+" across "+answers.length+" pairs");
    for (const [k,b] of Array.from(box.children).entries()) {
      const mark=symbol(k);
      b.dataset.kind={"✓":"correct","×":"miss","½":"tie","?":"invalid"}[mark];
      b.setAttribute("aria-label","Pair "+(k+1)+", choice "+answers[k]+", "+b.dataset.kind);
      b.setAttribute("aria-pressed",j===k);
      b.replaceChildren();
      node(b,"small",k+1);
      node(b,"b",answers[k]+" "+mark);
    }
    put("reader-index","Pair "+(j+1)+" · request "+(1+first/p.batch)+" · position "+(j-first+1));
    put("reader-credit",{"✓":"Correct · 1 point","×":"Incorrect · 0 points","½":"Tie · ½ point","?":"Invalid · 0 points"}[symbol(j)]);
    put("reader-choice",guess);
    put("reader-truth",truth);
    put("reader-absent",p.absent[j]);
    const [a,b]=p.values[idx][j];
    const showValue=v=>String(Number(v.toPrecision(9)));
    put("reader-response","Hidden responses · A "+showValue(a)+"   /   B "+showValue(b)+
      (truth==="T"?". T marks identical values.":". The larger response was "+truth+"."));
    const stats=p[basis.value], audit=h2.audit[basis.value];
    put("reader-summary","Across this panel, Gemma chose A for "+percent(stats.reader[j])+
      " of targets on this pair. A had the higher response for "+percent(stats.actual[j])+
      " when each tie counts as half.");
    put("reader-patterns","Across all pairs, "+percent(audit.same_as_absent)+
      " of targets in this panel gave exactly the sequence seen without a description. "+
      "Each position has a different observation pair, so the sequence alone cannot explain why."+
      (p.limits?" With these choices, the gain over shuffling could be at most "+
        number(100*p.limits[basis.value].bound,3)+" percentage points, even with the most favorable possible answer key.":""));
    for (const [k,id] of ["reader-a","reader-b"].entries()) put(id,(k?"B":"A")+" · trip "+p.starts[j][k]);
    const table=$("reader-fields");
    table.replaceChildren();
    p.fields.forEach((name,k)=>{
      const row=node(table,"tr");
      node(row,"th",name).scope="row";
      for (const side of p.obs[j]) node(row,"td",side[k]);
    });
    const raw=$("reader-raw");
    raw.hidden=!target;
    raw.href="https://github.com/BurnyCoder/reinforcement-learning-locomotion-neuron-interpretability/blob/main/results/ant-sb3/language/judge/"+
      String(idx).padStart(4,"0")+"/"+String(first).padStart(2,"0")+".json";
  }
  $("open-reader").onclick=()=>{
    basis.value="native";
    menu.value=app.layer*256+app.unit;
    update();
  };
  menu.onchange=basis.onchange=update;
  update();
}

// Display each paired interval directly from the saved joint bootstrap.
// The difference between the endpoints of two marginal bands is not a paired interval.
function renderResponse(curves) {
  const phases = Object.keys(curves || {});
  show("response", phases.length);
  if (!phases.length) return;
  const split = $("response-split"), slider = $("response-decision");
  const previousPhase = split.value;
  split.replaceChildren();
  for (const phase of phases) {
    const name = phase === "discovery" ? "Discovery" : "Steering test";
    node(split, "option", name + " · " + curves[phase].starts).value = phase;
  }
  split.value = phases.includes(previousPhase) ? previousPhase : phases.at(-1);
  // Keep the scale fixed when switching between splits or sliding through time.
  const peak = Math.max(.00001, ...Object.values(curves).flatMap(d =>
    [d.pulse, d.held].flatMap(a => [...a.low, ...a.high, ...a.mean].map(Math.abs))));
  const limit = Math.ceil(peak * 200) / 200;
  const x = t => 79 + t * 88, y = v => 124 - v * 102 / limit;
  function draw() {
    const data = curves[split.value], t = +slider.value;
    put("decision-number", t);
    const root = chart("response-plot", 550, 274, "Displacement toward the alternative relative to the original path. Solid green is a one-decision pulse. Dashed orange keeps the goal.");
    svg(root, "rect", {x:x(t)-21,y:7,width:42,height:235,rx:7,fill:"#e5f1ed"});
    for (const v of [-limit,-limit/2,0,limit/2,limit]) {
      line(root,55,y(v),541,y(v),v ? "#bfd2ce" : "#102f35",v ? 1 : 1.8);
      svg(root,"text",{x:51,y:y(v)+5,"text-anchor":"end",fill:"#50676b","font-size":15},number(v,4));
    }
    for (let i=0; i<=5; i++) {
      svg(root,"text",{x:x(i),y:260,"text-anchor":"middle",fill:"#102f35","font-weight":t===i ? 700 : 400,"font-size":18},i);
    }
    for (const [key,color,offset,dash] of [["pulse","#007464",-5,""],["held","#b94318",5,"7 5"]]) {
      const a = data[key], points = a.mean.map((v,i) => [x(i)+offset,y(v)]);
      poly(root,points,color,2.7,dash);
      points.forEach(([cx,cy],i) => {
        line(root,cx,y(a.low[i]),cx,y(a.high[i]),color,1.8);
        for (const p of [a.low[i],a.high[i]]) line(root,cx-4,y(p),cx+4,y(p),color,1.8);
        svg(root,"circle",{cx,cy,r:i===t ? 5.7 : 4.1,fill:color});
      });
    }
    for (const key of ["pulse","held","held_minus_pulse"]) {
      const a = data[key];
      put("effect-"+key, a.mean[t].toFixed(6)+" ["+a.low[t].toFixed(6)+", "+a.high[t].toFixed(6)+"]");
    }
  }
  split.onchange = slider.oninput = draw;
  draw();
}

// The three paths use the same start. A marker always means a real pre-command state.
// The terminal point belongs to the line only. Never extrapolate a terminated control.
function showMotion(key, traces, decision, motors) {
  const hill=key.startsWith("car-"), point=key==="pointmass";
  const color={actor:"#72edc5",zero:"#acbbff",random:"#ff9580"};
  const arms=["random","zero","actor"].filter(a=>traces[a]);
  const root=chart("transfer-motion",470,hill?345:230,"First pilot trial, position by decision");
  function label(x,y,value,fill="#ecf7f5",anchor="start") {
    svg(root,"text",{x,y,fill,"text-anchor":anchor,"font-size":15},value);
  }
  const metric=p=>point?Math.hypot(...p):p[0];
  const values=arms.flatMap(a=>traces[a].xy.map(metric));
  const cap=Math.max(...arms.map(a=>traces[a].frame.at(-1)));
  const threshold=hill ? 0.45 : point ? 0.015 : key==="walker" ? 190*14/30 : null;
  const low=Math.min(0,...values), high=Math.max(low+.00001,threshold||0,...values);
  const time=t=>68+380*t/cap, height=v=>196-124*(v-low)/(high-low);
  label(15,24,point?"Distance from the target":"Horizontal position");
  label(450,24,"t = "+number(decision),"#ffd471","end");
  for (const [i,a] of [...arms].reverse().entries()) {
    const x=16+i*147;
    line(root,x,45,x+18,45,color[a],3);
    label(x+25,50,["Original","Zero","Random"][["actor","zero","random"].indexOf(a)],color[a]);
  }
  for (const v of [low,(low+high)/2,high]) {
    line(root,68,height(v),448,height(v),"#466065");
    label(61,height(v)+5,number(v,3),"#cee0dd","end");
  }
  if (threshold!==null) line(root,68,height(threshold),448,height(threshold),"#ffd471",1.6).setAttribute("stroke-dasharray","5 4");
  line(root,time(decision),62,time(decision),196,"#fff",1.4);
  label(68,218,"0");label(258,218,"Decision","#d5e8e4","middle"); label(448,218,number(cap),"#ecf7f5","end");
  const current=[];
  for (const a of arms) {
    const path=traces[a], j=path.frame.indexOf(decision);
    poly(root,path.xy.map((p,i)=>[time(path.frame[i]),height(metric(p))]),color[a],a==="actor"?2.7:1.9);
    if (j>=0) current.push({a,p:path.xy[j]});
  }
  for (const {a,p} of current) {
    svg(root,"circle",{cx:time(decision),cy:height(metric(p)),r:5.5,fill:color[a],stroke:"#102f35",
        "stroke-width":1.5,"data-arm":a,"data-x":p[0],"data-frame":decision});
  }
  if (hill) {
    // Gym's display geometry, compressed vertically. The position itself comes from the log.
    // https://github.com/openai/gym/blob/v0.21.0/gym/envs/classic_control/continuous_mountain_car.py#L116-L117
    const x=v=>18+434*(v+1.2)/1.8, y=v=>334-75*(.55+.45*Math.sin(3*v));
    const samples=Array.from({length:181},(_,i)=>-1.2+i/100);
    poly(root,samples.map(v=>[x(v),y(v)]),"#d0e6dd",2.4);
    line(root,x(threshold),y(threshold),x(threshold),235,"#ffd471",2);
    svg(root,"path",{d:"M"+x(threshold)+" 235 l18 6 -18 6Z",fill:"#ffd471"});
    for (const {a,p} of current) svg(root,"circle",{cx:x(p[0]),cy:y(p[0])-6,r:6,
        fill:color[a],stroke:"#102f35","stroke-width":1.5});
    label(235,258,"Hill profile","#d5e8e4","middle");
  }
  const pos=current.reverse().map(({a,p})=>labels[a]+" "+number(metric(p),4));
  put("transfer-position",pos.join(" · "));
  put("transfer-motor",motors.length===1?"Push "+signed(motors[0],4):"Motors "+motors.map(v=>signed(v,2)).join(" / "));
  put("transfer-scale","Dots show the same decision. Lines connect sampled states up to each trip’s end. "+
    (hill?"The flag marks the goal position. The car must also have nonnegative velocity. Hill height is schematic.":
     point?"Yellow marks the entry radius. A smaller distance is closer.":key==="walker"?
     "Yellow marks the finish. A fall ends the trip.":"Forward movement has no fixed destination."));
}

// Keep the full set of discovery examples out of the landing-page download.
// Result files are fixed by the policy inventory, never by an arbitrary URL.
// https://developer.mozilla.org/en-US/docs/Web/API/HTMLDetailsElement/toggle_event
const evidenceFiles=new Map();
async function showExamples(s,i) {
  const box=$("field-evidence"), table=$("evidence-table"), id=s.key+"."+i;
  const generation=Symbol();
  app.evidence=generation;
  delete table.dataset.ready;
  show("evidence-body",false);
  show("evidence-timing",false);
  if (!box.open) return;
  $("evidence-status").className="";
  put("evidence-status","Reading the recorded prompt…");
  try {
    if (!evidenceFiles.has(s.key)) {
      evidenceFiles.set(s.key,fetch("./qwen-"+s.key+".json").then(r=>{
        if (!r.ok) throw new Error("Missing discovery examples");
        return r.json();
      }).catch(e=>{evidenceFiles.delete(s.key); throw e;}));
    }
    const data=await evidenceFiles.get(s.key);
    if (generation!==app.evidence || !box.open) return;
    if (data.key!==s.key || data.items.length!==s.rules.length ||
        data.names.join()!==s.names.join()) throw new Error("Inconsistent discovery panel");
    const item=data.items[i], field=$("evidence-input"), tree=item.tree;
    const peak=Math.max(...[...item.response,...(tree||[])].map(Math.abs));
    field.replaceChildren();
    s.names.forEach((v,j)=>{node(field,"option",v).value=j;});
    field.value=s.fields[i][0]?.[0]??0;
    let status=item.constant?
      "The response was constant across the discovery sample. These rows offer no contrast to support a directional rule.":
      item.distinct+" distinct printed responses in "+item.rows.length+" rows."+
      (item.tied?" Some of the low, middle or high groups share a printed value.":"");
    // The rotated controls carry placeholders at excluded coordinates. Only
    // the original neuron has a corresponding full-trajectory activity record.
    if (item.constant && i<s.estimates.native.targets && app.sampling?.[s.key]) {
      let layer=0, unit=i;
      while (unit>=s.widths[layer]) unit-=s.widths[layer++];
      const record=app.sampling[s.key];
      const j=record.units.findIndex(([l,u])=>l===layer && u===unit);
      if (j>=0) {
        status=constantNote(s.key,{layer,unit})+" These prompt rows offer no contrast for a directional rule.";
        const test=record.splits.test;
        const timing=test.timing?.find(t=>t.index===j);
        if (timing) {
          status+=" In the full test, the response differed on "+test.trips[j]+" of "+test.starts+
            " trips, at indices ranging from "+timing.hits[0][0]+" to "+timing.hits.at(-1)[0]+
            ". The grid detected a difference on "+timing.grid+" trips.";
          show("evidence-timing",s.key==="hopper");
        }
      }
    }
    put("evidence-status",status);
    $("evidence-status").classList.toggle("warning",item.tied||item.constant);
    put("evidence-prediction",item.prediction||"No valid prediction was recorded.");
    put("evidence-exceptions",item.exceptions||"No valid exceptions were recorded.");
    put("evidence-tree",tree?
      "The tree uses the original observations before rounding. Qwen saw the rounded inputs and measured responses. We added the tree predictions for comparison.":
      item.constant?"A constant slot has no fitted tree. A zero here is the placeholder used for the prompt.":
      "The tree column is available for varying native neurons. We omit it for rotated coordinates.");
    const scale=tree?"Responses are in standard deviations from the discovery mean.":
      "A rotation mixes standardized responses. A single rotated coordinate need not have unit variance.";
    put("evidence-scale",peak?
      scale+" Bars extend left from zero for negative values and right for positive ones. "+
      (tree?"Green shows the measured response and purple the fitted tree on the same scale. ":"")+
      "Full width on either side is "+peak+".":"All printed responses are zero.");
    $("evidence-link").href="?example="+id+"#rule-fields";
    show("tree-head",Boolean(tree));
    function renderRows() {
      const body=table.tBodies[0];
      body.replaceChildren();
      item.rows.forEach((row,n)=>{
        const tr=node(body,"tr");
        node(tr,"th",n+1).scope="row";
        node(tr,"td",data.obs[row][Number(field.value)]);
        for (const value of tree?[item.response[n],tree[n]]:[item.response[n]]) {
          const out=node(tr,"td",value), half=peak?50*Number(value)/peak:0;
          out.style.setProperty("--start",(50+Math.min(0,half))+"%");
          out.style.setProperty("--span",Math.abs(half)+"%");
        }
      });
    }
    field.onchange=renderRows;
    renderRows();
    show("evidence-body",true);
    table.dataset.ready=id;
  } catch {
    if (generation===app.evidence)
      put("evidence-status","Examples unavailable. Follow the original Qwen exchange above or reopen to retry.");
  }
}

// A hidden-unit command swap in one trip differs from changing Ant's target.
// A field selection is not a prediction by Gemma. Keep this panel independent
// of the reader accuracy, and keep native and rotated lookups in archive order.
function showFields(studies) {
  show("rule-fields",Boolean(studies?.length));
  if (!studies?.length) return;
  const policy=$("field-policy"), basis=$("field-basis"), unit=$("field-unit");
  const previous=policy.value, saved=unit.value;
  policy.replaceChildren();
  for (const s of studies) node(policy,"option",s.label).value=s.key;
  if (studies.some(s=>s.key===previous)) policy.value=previous;
  const link=new URLSearchParams(location.search).get("example")?.match(/^([a-z0-9-]+)\.([0-9]+)$/);
  const target=!previous && link && studies.find(s=>s.key===link[1] && Number(link[2])<s.rules.length);
  const details=$("field-evidence");
  if (target) {
    policy.value=target.key;
    basis.value=Number(link[2])<target.estimates.native.targets?"native":"rotated";
    details.open=true;
  }
  const points=x=>signed(100*x,2)+" pp";
  function display() {
    const s=studies.find(x=>x.key===policy.value), column=basis.value;
    const estimate=s.estimates[column], rotated=column==="rotated";
    const i=Number(unit.value)+(rotated?estimate.targets:0);
    const names=s.fields[i], type=rotated?"Rotated coordinate":"Neuron";
    details.ontoggle=()=>showExamples(s,i);
    showExamples(s,i);
    put("field-header",type+" "+unit.selectedOptions[0].textContent+" · Qwen’s rule");
    put("field-quote",s.rules[i]||"No valid rule was recorded.");
    const list=$("field-directions");
    list.replaceChildren();
    for (const [j,sign] of names) {
      const item=node(list,"li");
      node(item,"code",s.names[j]);
      node(item,"span",sign===0?"No direction":sign>0?"↑ Higher input, higher response":"↓ Higher input, lower response");
    }
    if (!names.length) node(list,"li","No exact input name in this rule.");
    const path=s.key==="ant-sb3"?s.key:"transfer/"+s.key;
    $("field-source").href="https://github.com/BurnyCoder/reinforcement-learning-locomotion-neuron-interpretability/blob/main/results/"+
      path+"/language/write/"+String(i).padStart(4,"0")+".json";
    const chart=$("field-bars");
    chart.replaceChildren();
    for (const [k,label] of [["assigned","Named fields"],["shuffled","Shuffled lists"],["uniform","All fields"]]) {
      const value=s.scores[k][i], row=node(chart,"div");
      node(row,"span",label);
      const bar=node(row,"div");
      bar.className="field-scale";
      node(bar,"i").style.width=(100*value)+"%";
      node(row,"strong",number(100*value,2)+"%");
    }
    put("field-explain","This target’s difference from the shuffled lists is "+
      points(s.scores.assigned[i]-s.scores.shuffled[i])+". Individual scores are descriptive.");
    put("field-aggregate",s.label+" · "+(rotated?"all rotated coordinates":"all neurons")+" · "+
      estimate.named+" of "+estimate.targets+" rules name a field");
    const decision=s.retrospective?"Retrospective check.":s.key==="swimmer"&&!rotated?"Prespecified Swimmer comparison.":"Descriptive comparison.";
    put("field-estimate","Average gain over reassignment "+points(estimate.gain)+
      " (95% interval "+points(estimate.ci95[0])+" to "+points(estimate.ci95[1])+"). "+
      "pp means percentage points. "+decision);
  }
  function choose(initial) {
    const s=studies.find(x=>x.key===policy.value);
    unit.replaceChildren();
    s.widths.forEach((width,layer)=>{
      for (let j=0;j<width;j++) {
        const k=unit.length;
        node(unit,"option","L"+layer+" · "+j).value=k;
      }
    });
    if (initial && previous===policy.value && saved && Number(saved)<unit.length) unit.value=saved;
    if (initial && target) unit.value=Number(link[2])%unit.length;
    display();
  }
  policy.onchange=()=>choose(false);
  basis.onchange=unit.onchange=display;
  choose(true);
}

function showTransfer(data) {
  const rows=data.ledger?.transfer, key=$("transfer-key");
  const play=$("transfer-play");
  function stopReplay() {
    clearInterval(app.transferTimer);
    app.transferTimer=null;
    play.textContent="Play samples";
  }
  show("transfer",rows?.length); show("transfer-nav",rows?.length);
  if (!rows?.length) return;
  const question={
    "car-ars":"An engine pushes a car toward a fixed hilltop. Which responses change its push when the car passes a similar position going the other way?",
    "car-ppo":"The same hill, with a deeper policy. Does the response to velocity survive a second hidden layer?",
    pointmass:"The mass targets the origin. At similar distances from the center, does approaching or moving away change the command?",
    swimmer:"The swimmer moves forward. Compare similar body angles with opposite signs of a joint velocity.",
    hopper:"The hopper moves forward. How does rising versus falling affect a command at a similar pose?",
    walker:"The walker aims for the finish. Compare similar early strides where the feet have different contact with the ground."
  };
  const previous=key.value;
  key.replaceChildren();
  for (const row of rows) node(key,"option",row.name).value=row.key;
  key.value=previous || rows.findLast(r=>r.trials.pilot)?.key || rows[0].key;
  function choose() {
    stopReplay();
    const r=rows.find(v=>v.key===key.value);
    const d=data.transfer.find(v=>v.key===key.value);
    put("transfer-title",r.name.endsWith(r.algorithm)?r.name:r.name+" · "+r.algorithm);
    put("transfer-question",question[r.key]);
    put("transfer-phase",r.phase);
    $("transfer-source").href="https://huggingface.co/"+r.model+"/tree/"+r.revision;
    const shape=$("transfer-architecture"), counts=$("transfer-counts"), trials=$("transfer-trials");
    for (const target of [shape,counts,trials]) target.replaceChildren();
    const activation=["car-ars","pointmass","hopper"].includes(r.key)?"ReLU":"tanh";
    r.architecture.forEach((v,i)=>{
      const box=node(shape,"div");
      node(box,"span",i===0?"Observed state":i===r.architecture.length-1?"Motor output":"Layer "+(i-1));
      node(box,"b",number(v)+(i===0?" inputs":i===r.architecture.length-1?(v===1?" command":" commands"): " "+activation+" units"));
    });
    for (const [label,done,total] of [["Native rules",r.inventory,r.n],["Qwen descriptions",r.writer.count,r.n*2],
      ["Gemma panels",r.judged,r.n*2],["Matched test pairs",r.matches,r.budget]]) {
      const box=node(counts,"div");
      node(box,"span",label);
      node(box,"strong",finite(done)?number(done)+" / "+number(total):"Awaiting test");
      if (finite(done)) {
        const meter=node(box,"progress");
        meter.max=total; meter.value=done; meter.setAttribute("aria-label",label);
      }
    }
    const ref=r.trials.pilot?.metrics.actor.reference;
    put("transfer-reference","The publisher recorded "+number(r.trained_steps)+" training steps. "+
        (ref?"Compared "+number(ref.motors)+" motor values with the reference implementation. Maximum absolute error "+
          ref.max_action_error.toPrecision(3)+".":"The pilot will check the released controller against its reference implementation.")+
        " Language counts include rotated controls and constant placeholders.");
    const forward=["swimmer","hopper"].includes(r.key);
    const conditions=[["Pilot",r.trials.pilot?.metrics.actor],["Zero",r.trials.controls?.metrics.zero],
        ["Random",r.trials.controls?.metrics.random],["Test",r.trials.test?.metrics.actor]];
    for (const [name,v] of conditions) if (v) {
      const box=node(trials,"div");
      node(box,"b",name);
      node(box,"span",forward?"Mean speed "+number(v.speed.mean):number(v.arrived)+" / "+number(v.starts)+" reached");
      if (r.key==="pointmass") {
        node(box,"span","Median first entry "+number(v.first_median,1));
        node(box,"span","Time inside "+percent(v.in_target.mean));
        node(box,"span","Mean closest distance "+number(v.closest.mean,5));
      }
      node(box,"span","Mean return "+number(v.return.mean,2));
      node(box,"span","Mean decisions "+number(v.steps.mean,1));
    }
    let findings=[];
    if (d.primary) findings.push("Tree skill "+number(d.primary.native,5)+" native and "+number(d.primary.rotated,5)+
      " rotated. Difference "+signed(d.primary.delta,5)+" with 95% interval "+d.primary.ci.map(v=>signed(v,5)).join(" to ")+".");
    if (r.calibration) findings.push("Reader calibration "+(r.calibration.passed?"passed.":"failed. Language evidence is inconclusive."));
    if (d.language) findings.push("Assigned descriptions gained "+signed(d.language.native.gain*100,2)+" percentage points over shuffled descriptions.");
    if (finite(d.identical)) findings.push("The two commands were identical in "+percent(d.identical)+" of matched starts. These pairs count as zero shift.");
    put("transfer-scores",findings.join(" "));
    show("transfer-example",d.example);
    show("transfer-replay",d.motion);
    if (!d.example) return;
    const e=d.example, select=$("transfer-unit"), step=$("transfer-step");
    select.replaceChildren();
    r.widths.forEach((width,l)=>{
      for (let j=0;j<width;j++) {
        const id=select.options.length;
        node(select,"option","L"+l+" · U"+j+(d.units[id]?.selected?" · candidate":"")).value=id;
      }
    });
    step.max=e.frame.length-1; step.value=0;
    function update() {
      const index=Number(select.value), k=Number(step.value), u=d.units[index];
      const y=e.hidden.map(v=>v[index]), p=e.pred?.map(v=>v[index]) || [];
      if (d.motion) showMotion(r.key,d.motion,e.frame[k],e.action[k]);
      trace("transfer-plot",y,"Pilot unit activity across sampled decisions",470,e.frame,k,p);
      put("transfer-decision",number(e.frame[k]));
      put("transfer-readout","Response "+number(y[k],6)+(p.length?" · tree prediction "+number(p[k],6):""));
      put("transfer-raw",e.fields.map((name,i)=>name+" "+number(e.obs[k][i],5)).join(" · ")+
        ". Commands "+e.action[k].map(a=>number(a,5)).join(", ")+".");
      put("transfer-words",u?.description?"Qwen 3.5 · "+u.description:u?.description===""?"Invalid description.":"Awaiting the frozen writer inventory.");
      put("transfer-formula",u?"Short formula · "+u.formula:"");
      show("transfer-tree",u); put("transfer-rule",u?.rule || "");
      let note=[];
      if (u?.std===0) note.push(constantNote(r.key,u));
      if (finite(u?.skill)) note.push("Held-out tree skill "+number(u.skill,5)+".");
      if (u?.swap) note.push("The command moved "+signed(u.swap.swap_projection,6)+" along the donor direction. "+
        "Relative to matched peers "+signed(u.swap.over_peers,6)+", relative to random directions "+signed(u.swap.over_random,6)+
        ". A positive projection can still leave the command farther from the donor. It does not measure arrival.");
      put("transfer-effect",note.join(" "));
      put("transfer-reader",u?.language?"Gemma accuracy "+percent(u.language.accuracy)+" versus "+percent(u.language.shuffled_accuracy)+
        " with reassigned descriptions. "+(r.calibration.passed?"":"Reader calibration failed."):"");
      if (u?.language && d.precision_note) {
        $("transfer-reader").append(" Across all targets, "+d.precision_note+" ");
        node($("transfer-reader"),"a","Check the printed pairs").href =
          "https://github.com/BurnyCoder/reinforcement-learning-locomotion-neuron-interpretability/blob/main/reports/reviews/reader-evidence.md#what-the-pointmass-reader-could-see";
      }
    }
    select.onchange=step.oninput=()=>{stopReplay();update();};
    play.onclick=()=>{
      if (app.transferTimer) {stopReplay();return;}
      if (Number(step.value)===Number(step.max)) step.value=0;
      update();
      play.textContent="Pause";
      // Discrete playback visits only recorded sample times. Playback speed is illustrative.
      app.transferTimer=setInterval(()=>{
        step.stepUp();
        update();
        if (Number(step.value)>=Number(step.max)) stopReplay();
      },220);
    };
    update();
  }
  key.onchange=choose;
  choose();
}

function renderStatus(s) {
  show("status", local && s && finite(s.done) && s.planned > 0);
  if (!$("status").hidden) {
    put("status-title", [s.split, s.phase, labels[s.arm] || s.arm].filter(Boolean).join(" · "));
    $("progress").max = s.planned;
    $("progress").value = s.done;
    put("counts", s.done + " / " + s.planned + (finite(s.elapsed) ? " · " + number(s.elapsed, 0) + " s elapsed" : ""));
  }
}

// The two studies keep their original, independent row numbers. Match a README
// link only against the verified names in the current study, never a URL as a file.
// https://developer.mozilla.org/en-US/docs/Web/API/URLSearchParams/get
function initialMovie(movies, fallback) {
  const name=new URLSearchParams(location.search).get("clip");
  const index=movies.findIndex(clip=>clip.name===name);
  return index<0 ? fallback : index;
}

// Each simulation pose occupies two video frames. A finished panel stays on
// its last pose while the others continue. Use each arm's own stop decision.
// https://developer.mozilla.org/en-US/docs/Web/API/HTMLMediaElement/currentTime
function movieClocks(prefix, clip, curves) {
  const video=$(prefix+"-video"), clocks=$(prefix+"-clocks");
  const dt=clip.seconds_per_pose ?? clip.bare_seconds_per_pose;
  const pauseAt=step=>{
    video.pause();
    video.currentTime=step*(clip.frames/clip.poses)/clip.fps;
  };
  // Both frozen protocols use the same warmup in src/sustained/design.py.
  $(prefix+"-start").onclick=()=>pauseAt(4);
  $(prefix+"-release").onclick=()=>pauseAt(clip.still);
  clocks.replaceChildren();
  node(clocks,"p","Jump to each panel’s last pose. Times follow the simulation clock. Playback is at half speed.");
  ["Original","Random","Held neuron"].forEach((label,i)=>{
    const button=node(clocks,"button"), step=clip.decisions[i];
    button.type="button";
    node(button,"strong",label);
    node(button,"span",clip.arrived[i] ? "Arrived" : "Window ended");
    node(button,"b",(step*dt).toFixed(2)+" s");
    button.onclick=()=>pauseAt(step);
  });
  const signals=motorReadout(prefix,clip,dt,pauseAt);
  arrivalTiming(prefix,clip,curves,dt,signals);
}

// Step curves use every start through the common time limit. A movie can end earlier.
// https://developer.mozilla.org/en-US/docs/Web/API/HTMLMediaElement/timeupdate_event
// A command belongs to the pose just before the robot moves. The orange input
// is recorded on its own evolving trajectory, before the neuron is overwritten.
function motorReadout(prefix,clip,dt,jump) {
  const box=$(prefix+"-signals"), data=clip.signals;
  box.replaceChildren();
  box.hidden=!data;
  if (!data) return ()=>{};
  const {before,level,motors,commands,largest,start}=data;
  const n=before.length, at=t=>(t*dt).toFixed(2)+" s";
  const colors=["#007465","#7056a1","#bd4709"];
  box.dataset.clip=clip.name;
  node(box,"h3","Inside the controller · L"+Math.floor(clip.index/256)+" U"+clip.index%256);
  const stack=node(box,"div");
  const phase=node(stack,"strong");
  const plot=node(stack,"div");
  plot.id=prefix+"-response";
  const fig=chart(plot.id,456,204,"Orange robot’s neuron output before replacement and the level used by the policy");
  // A step trace spans one decision. Its right endpoint is the release.
  const ceiling=Math.max(level,...before,1e-6);
  const x=i=>60+364*i/n, y=v=>154-116*v/ceiling;
  for (const v of [0,ceiling/2,ceiling]) {
    line(fig,x(0),y(v),x(n),y(v),"#c4d2cc");
    svg(fig,"text",{x:51,y:y(v)+5,"text-anchor":"end"},v.toFixed(2));
  }
  for(const i of [0,n/2,n])
    svg(fig,"text",{x:x(i),y:184,"text-anchor":"middle"},at(i+start));
  poly(fig,before.flatMap((v,i)=>[[x(i),y(v)],[x(i+1),y(v)]]),"#255667",3);
  line(fig,x(0),y(level),x(n),y(level),colors[2],3).setAttribute("stroke-dasharray","7 4");
  const cursor=line(fig,0,29,0,160,"#192e33",1.5);
  const dots=["#255667",colors[2]].map(fill=>svg(fig,"circle",{r:5,fill,stroke:"white","stroke-width":1.4}));
  const read=node(stack,"p");
  const counts=data.counts;
  if(counts) node(stack,"small","The highlighted motor changed most on "+counts[largest]+" of "+
    counts.reduce((a,b)=>a+b,0)+" starts at the first edited decision.");
  const controls=node(stack,"div");
  controls.className="decision-controls";
  const buttons=["Previous","First","Next"].map(text=>{
    const button=node(controls,"button",text);
    button.type="button";
    return button;
  });
  const table=node(box,"table"), head=node(node(table,"thead"),"tr");
  node(head,"th","Drive");
  ["Teal","Purple","Orange"].forEach((label,j)=>node(head,"th",label).style.color=colors[j]);
  const body=node(table,"tbody");
  const cells=motors.map((name,m)=>{
    const row=node(body,"tr");
    node(row,"th",name.replace("_"," ")).scope="row";
    row.classList.toggle("initial-change",m===largest);
    return colors.map(()=>node(row,"td"));
  });
  node(box,"p","Blue shows what the orange robot computes before each overwrite. The dashed orange line is the value passed on. Commands range from −1 to +1. The highlighted row changed most between orange and teal on the first edited decision. Only that decision starts from the same pose. Later inputs reflect how each body moved.");
  return step=>{
    const i=Math.min(n-1,Math.max(0,step-start));
    box.dataset.decision=i;
    const when=step<start?"Before hold · first command":step>=start+n?"Released · last held command":"Held command "+(i+1)+" of "+n;
    phase.textContent=when+" · "+at(start+i);
    const cx=x(i);
    for(const key of ["x1","x2"]) cursor.setAttribute(key,cx);
    [before[i],level].forEach((v,j)=>{
      dots[j].setAttribute("cx",cx);
      dots[j].setAttribute("cy",y(v));
    });
    read.textContent="Computed "+before[i].toFixed(3)+" → used "+level.toFixed(3);
    cells.forEach((cols,m)=>cols.forEach((cell,j)=>{
      const value=commands[j][i][m];
      cell.textContent=(value>0?"+":"")+value.toFixed(3);
    }));
    buttons[0].disabled=i===0;
    buttons[2].disabled=i===n-1;
    [i-1,0,i+1].forEach((target,b)=>buttons[b].onclick=()=>jump(start+target));
  };
}

function arrivalTiming(prefix,clip,curves,dt,signals) {
  const box=$(prefix+"-timing"), video=$(prefix+"-video");
  video.ontimeupdate=video.onseeked=null;
  box.replaceChildren();
  box.hidden=!curves;
  if (!curves) return;
  box.dataset.clip=clip.name;
  const end=curves.original.counts.length-1, n=curves.original.total;
  const t=step=>(step*dt).toFixed(2)+" s";
  node(box,"h3","How many reached the goal? · "+n+" paired starts");
  const panel=node(box,"div");
  panel.id=prefix+"-arrival-lines";
  const plot=chart(panel.id,480,172,"Fraction reaching the goal by each simulation time");
  const x=i=>52+392*i/end, y=f=>138-122*f;
  svg(plot,"rect",{x:x(4),y:y(1),height:122,width:x(clip.still)-x(4),fill:"#fae8c5"});
  for (const f of [0,.5,1]) {
    line(plot,x(0),y(f),x(end),y(f),"#b5c8c0");
    svg(plot,"text",{x:45,y:y(f)+5,"text-anchor":"end"},percent(f));
  }
  for (const i of [0,clip.still,Math.round(4/dt),end])
    svg(plot,"text",{x:x(i),y:162,"text-anchor":"middle"},number(dt*i,2)+" s");
  const table=node(box,"table"), head=node(node(table,"thead"),"tr");
  node(head,"th","Reached");
  const clock=node(head,"th");
  node(head,"th","By "+t(end));
  node(head,"th","Half by");
  const body=node(table,"tbody"), live=[];
  for (const [key,label,color] of [["original","Original","#007465"],["random","Random","#7056a1"],["full","Held","#bd4709"]]) {
    const {counts,total,half}=curves[key];
    let d="M"+x(0)+" "+y(0);
    for (let i=1;i<=end;i++) if (counts[i]!==counts[i-1])
      d+="H"+x(i)+"V"+y(counts[i]/total);
    svg(plot,"path",{d:d+"H"+x(end),stroke:color,fill:"none","stroke-width":3,
      "stroke-dasharray":key==="random"?"7 4":"none","data-arm":key});
    const row=node(body,"tr");
    row.dataset.arm=key;
    node(row,"th",label).style.color=color;
    const current=node(row,"td");
    node(row,"td",percent(counts[end]/total)).dataset.count=counts[end];
    node(row,"td",half===null?"—":t(half));
    live.push(i=>{
      current.textContent=percent(counts[i]/total);
      current.dataset.count=counts[i];
    });
  }
  node(box,"p","Gold marks the hold. The vertical line follows the video clock. Purple averages all "+
    curves.random.total/n+" directions per start. The video shows one. Misses stay in the totals even when the film ends early.");
  const marker=line(plot,x(0),8,x(0),144,"#102f35",2);
  // Two encoded frames share a pose. Read the actual ratio for each recording.
  video.ontimeupdate=video.onseeked=()=>{
    const i=Math.min(clip.poses-1,Math.floor(video.currentTime*clip.fps*clip.poses/clip.frames+1e-6));
    for (const side of ["x1","x2"]) marker.setAttribute(side,x(i));
    clock.textContent="At "+t(i);
    for (const update of live) update(i);
    signals(i);
    box.dataset.step=i;
  };
  video.ontimeupdate();
}

// The labels reflect signed differences fixed in the prospective intervention study.
// Keep the two angle ranges separate and give both panels the same vertical scale.
// The registered family has a fixed order. Video labels come from the frozen physical channel.
function showPosture(h) {
  const active = Boolean(h?.movies?.length && h.replicate && h.bearings);
  for (const id of ["posture","post-nav"]) show(id,active);
  if (!active) return;
  show("post-highlights", Boolean(h.highlights));
  if (h.highlights) {
    $("post-highlights").href = h.highlights.file;
    $("post-highlights").textContent = `All ${h.highlights.chapters.length} passing edits · ${h.highlights.seconds.toFixed(1)} s ↗`;
  }
  const opts=$("post-options"), player=$("post-video"), compare=$("post-control"), start=$("post-id");
  const raw="https://github.com/BurnyCoder/reinforcement-learning-locomotion-neuron-interpretability/blob/main/results/ant-posture/";
  opts.replaceChildren();
  const notes={
    left:"The initial goal lies to the right in each view. Positive travel is to the left of the initial goal bearing.",
    foot:"The ring tracks the distal tip, including when it passes behind the body. The statistic uses its mean height above the floor.",
    crouch:"The curve follows torso height. A positive effect means that the body rode lower during the hold.",
    lean:"The curve measures the angle of a body axis above the horizontal. Positive effects follow the direction chosen on the screen.",
    spring:"The statistic uses the peak height of the lowest surface of the entire robot. It can change briefly within a stride.",
    hip:"The ring tracks the hip even if hidden. The curve shows the joint angle. The comparison follows the sign chosen in the screen.",
    inversion:"A value of one means that the torso’s up axis points downward. This test measures time inverted. A small difference does not establish a reliable flip."
  };
  function choose(j) {
    const row=h.replicate.outcomes[j], c=row.candidate, clip=h.movies[j], key=c.name;
    const tag="L"+c.layer+" U"+c.unit;
    const scale=key==="inversion" ? 100 : 1;
    const angle=["lean","hip"].includes(key);
    const suffix=angle?"°":key==="inversion"?" pp":" units";
    const format=v=>signed(v*scale,angle?1:3)+suffix;
    [...opts.children].forEach((btn,k)=>btn.setAttribute("aria-pressed",j===k));
    player.pause();
    player.poster="./"+clip.name+".png";
    player.src="./"+clip.name+".mp4";
    player.setAttribute("aria-label",tag+" · "+clip.title+" · original, control and held neuron");
    const high=c.above?"Twice the sampled discovery maximum. This value is artificial. ":c.below?
      "Below the sampled discovery range. ":"Within the sampled discovery range. ";
    put("post-brief",tag+" held at "+number(c.value,3)+". "+high+notes[key]+
      " Start "+String(clip.start).padStart(3,"0")+" changed by "+format(clip.effect)+".");
    showTiedStart("post-brief", clip);
    $("post-mp4").href=player.src;
    $("post-path").href=raw+"replicate/"+String(clip.start).padStart(3,"0")+".npz";
    put("post-unit","Inspect "+tag+" →");
    $("post-unit").onclick=()=>{app.layer=c.layer; selectUnit(c.unit);};
    movieClocks("post",clip,h.timing?.[clip.name]);
    put("post-title",clip.title+" · "+(row.passed?"Met the criteria":"Did not meet the criteria"));
    function refresh() {
      const k=Number(compare.value), phase=k===3?"bearings":"replicate";
      const chosen=h[phase], test=chosen.outcomes[j].tests[k%3], scores=chosen.values.map(v=>v[j][k%3]);
      const cards=$("post-cards");
      cards.replaceChildren();
      function band(name,value,description) {
        const card=node(cards,"div");
        node(card,"b",name);
        node(card,"strong",value);
        node(card,"p",description);
      }
      band("Mean change",format(test.mean),"95% interval "+test.ci.map(format).join(" to "));
      band("Positive direction",percent(test.positive),chosen.n+" paired starts · "+(k===3?"full circle":"goal within ±15° of +x"));
      const sample=chosen.outcomes[j];
      band("Stayed upright and healthy",percent(sample.stable),percent(sample.arms.full.arrival)+" arrived within the window");
      const lo=Math.min(0,...scores,test.threshold), hi=Math.max(0,...scores,test.threshold);
      const pad=Math.max((hi-lo)*.085,.0005);
      const x=i=>84+665*i/(scores.length-1);
      const y=v=>234-202*(v-lo+pad)/(hi-lo+2*pad);
      const plot=chart("post-plot",780,285,"All starts · "+clip.title+" · "+compare.selectedOptions[0].textContent);
      for (const v of [hi,0,lo].filter((v,i,a)=>a.indexOf(v)===i)) {
        line(plot,84,y(v),750,y(v),v===0?"#49656b":"#d4dfdc",1.3);
        if (v===0 || Math.abs(y(v)-y(0))>18)
          svg(plot,"text",{x:76,y:y(v)+5,"text-anchor":"end"},number(v*scale,2));
      }
      svg(plot,"line",{x1:84,x2:750,y1:y(test.threshold),y2:y(test.threshold),stroke:"#ac4c17","stroke-width":2,"stroke-dasharray":"7 4"});
      svg(plot,"text",{x:84,y:19},"Change · "+(angle?"degrees":key==="inversion"?"percentage points":"distance units"));
      svg(plot,"text",{x:412,y:274,"text-anchor":"middle"},"Start");
      for (const i of [0,Math.floor(scores.length/2),scores.length-1]) svg(plot,"text",{x:x(i),y:256,"text-anchor":"middle"},i);
      function select(i) {
        start.value=i;
        for (const point of plot.querySelectorAll("circle")) point.classList.toggle("picked",+point.dataset.reset===i);
        put("post-point","Start "+i+"  ·  "+format(scores[i])+(k!==3 && i===clip.start?"  ·  Movie example":""));
        $("post-record").href=raw+phase+"/"+String(i).padStart(3,"0")+".npz";
        $("post-replay").href="replay.html?"+new URLSearchParams({clip:clip.name,set:phase,start:i});
      }
      scores.forEach((value,i)=>{
        const dot=svg(plot,"circle",{cx:x(i),cy:y(value),r:4.6,fill:k===3?"#63539b":"#007464","data-reset":i});
        svg(dot,"title",{},"Start "+i+" · "+format(value));
        dot.onclick=()=>select(i);
      });
      start.replaceChildren(...scores.map((_,i)=>new Option(String(i).padStart(3,"0"),i)));
      start.onchange=()=>select(+start.value);
      select(k===3?0:clip.start);
      put("post-assessment",k===3?"These additional starts test whether the same signed effect survives changes in goal direction.":
        "Simultaneous lower bound "+format(test.lower)+" against the selected comparator. It "+
        (test.passed?"exceeded":"did not exceed")+" the cutoff of "+format(test.threshold)+
        ". A positive finding requires all three bounds and, except for inversion, at least 90% stability.");
    }
    compare.value=0;
    compare.onchange=refresh;
    refresh();
  }
  h.movies.forEach((clip,i)=>{
    const row=h.replicate.outcomes[i],c=row.candidate;
    const btn=node(opts,"button"); btn.type="button";
    node(btn,"span","L"+c.layer+" U"+c.unit+" / "+(row.passed?"passed":"failed"));
    node(btn,"strong",clip.title);
    const info=node(btn,"span",c.above?"2× max · artificial":c.below?"below minimum":c.level);
    if(c.above || c.below)info.className="artificial";
    btn.onclick=()=>choose(i);
  });
  const first=h.replicate.outcomes.findIndex(r=>r.passed && r.name!=="left" && !r.candidate.above);
  choose(initialMovie(h.movies,Math.max(0,first)));
  if (location.hash==="#posture") $("posture").scrollIntoView();
}

function plotTrials(h, j, clip, suffix) {
  const values = Object.values(h.effects).flat().map(x => x[j + 1]);
  const tick = v => number(v,1);
  const lo = Math.min(0,...values), hi = Math.max(0,...values);
  const padding = Math.max((hi - lo) * .06, .01);
  const y = v => 210 - 178 * (v - lo + padding) / (hi - lo + 2 * padding);
  const sample = $("film-sample"), start = $("film-id");
  const plots = $("film-dots");
  plots.replaceChildren();
  const raw = "https://github.com/BurnyCoder/reinforcement-learning-locomotion-neuron-interpretability/blob/main/results/ant-hold/";
  let active;
  function select() {
    const key = sample.value, i = Number(start.value);
    const [angle,...d] = h.effects[key][i];
    active?.classList.remove("picked");
    active = plots.querySelector('[data-series="'+key+'"][data-reset="'+i+'"]');
    active.classList.add("picked");
    active.parentNode.append(active);
    $("film-observation").href = raw + key + "/" + String(i).padStart(3,"0") + ".npz";
    $("film-replay").href="replay.html?"+new URLSearchParams({clip:clip.name,set:key,start:i});
    put("film-point","Start " + i + "  ·  Goal at " + signed(angle,1) + "°  ·  Change " +
      signed(d[j],2) + suffix + (key==="replicate" && i===clip.start ? "  ·  Shown in the film" : ""));
  }
  function options(i) {
    start.replaceChildren(...h.effects[sample.value].map((_,k) => new Option(String(k).padStart(3,"0"),k)));
    start.value = i;
    select();
  }
  for (const [k,key] of ["replicate","bearings"].entries()) {
    const extent = k ? 180 : 15;
    const color = k ? "#6552a5" : "#007464";
    const host = node(plots,"div");
    host.id = "plot-" + key;
    const title = (k ? "Full circle" : "Narrow sector") + "   /   goal angle";
    const root = chart(host.id,500,252,title);
    svg(root,"text",{x:78,y:18,"font-weight":700,fill:color},title);
    const x = a => 79+194*(1+a/extent);
    for (const v of [hi,0,lo]) {
      line(root,79,y(v),467,y(v), v===0 ? "#426065" : "#d3ddda", v===0 ? 1.5 : 1);
      if (v===0 || Math.abs(y(v)-y(0))>16) {
        svg(root,"text",{x:70,y:y(v)+5,"text-anchor":"end"},tick(v));
      }
    }
    for (const a of [-extent,0,extent]) {
      svg(root,"text",{x:x(a),y:235,"text-anchor":"middle"}, a+"°");
    }
    for (const [i,row] of h.effects[key].entries()) {
      const v = row[j+1];
      const p=svg(root,"circle",{cx:x(row[0]),cy:y(v),r:4.2,fill:color,"data-series":key,"data-reset":i});
      svg(p,"title",{},"Start " + i + " · " + signed(row[0],1) + "° · " + signed(v,2) + suffix);
      p.onclick = () => {sample.value=key; options(i);};
    }
  }
  sample.value="replicate";
  sample.onchange=()=>options(0);
  start.onchange=select;
  options(clip.start);
}

// The movie shows one recipient. The paired plot averages both visits per reset.
function showHopper(d) {
  const clip=d?.movie, player=$("hopper-video");
  show("hopper-film",Boolean(clip));
  if (!clip || player.dataset.digest===clip.digest) return;
  player.dataset.digest=clip.digest;
  player.poster="./hopper-speed.png";
  player.src="./hopper-speed.mp4";
  $("hopper-source").href="https://github.com/BurnyCoder/reinforcement-learning-locomotion-neuron-interpretability/blob/main/"+clip.path;
  put("hopper-intro","Follow the white torso markers against the vertical lines. Teal is the trained policy. Purple spreads the change in one random direction. Orange holds L1 U233 at zero from the first decision. All three lanes show start "+clip.start+" for "+number(d.seconds,2)+" seconds.");
  const unit=$("hopper-unit"), start=$("hopper-start");
  unit.replaceChildren(); start.replaceChildren();
  d.tests.forEach((v,k)=>{ node(unit,"option","L"+v.layer+" U"+v.unit).value=k; });
  for (let i=0;i<d.n;i++) node(start,"option",String(i).padStart(3,"0")).value=i;
  const speeds=Object.values(d.per_start).flat();
  const low=Math.min(0,...speeds), span=Math.max(...speeds)-low;
  function display() {
    const k=unit.value, i=Number(start.value), test=d.tests[k], item=test.contrasts[0];
    const table=$("hopper-table");
    table.replaceChildren();
    table.style.setProperty("--zero",-low/span*100+"%");
    for (const [name,key] of [["Original","original"],["Peer mean","peer-"+k],["Random mean","dense-"+k],["Held at zero","target-"+k]]) {
      const speed=d.per_start[key][i];
      const row=node(table,"div");
      node(row,"span",name);
      const bar=node(node(row,"div"),"i");
      bar.style.left=(Math.min(0,speed)-low)/span*100+"%";
      bar.style.width=Math.abs(speed)/span*100+"%";
      node(row,"strong",speed.toFixed(3));
    }
    put("hopper-single","Start "+i+" · speed change from the original "+signed(d.per_start["target-"+k][i]-d.per_start.original[i],3)+".");
    const reasons=test.contrasts.filter(c=>!c.passed).map(c=>c.label);
    if(test.new_falls) reasons.push("new falls");
    const peers=d.peers[k].filter(p=>p.mean>d.table["target-"+k].speed);
    put("hopper-pooled","All "+d.n+" starts · average change "+signed(item.mean,3)+" (95% interval "+signed(item.ci[0],3)+" to "+signed(item.ci[1],3)+"). "+
      (test.pass?"Passed the speed and fall criteria.":"Did not pass. Unmet conditions include "+reasons.join(", ")+".")+
      " The tests use control averages. "+(peers.length?"Silencing these peers individually gave a higher mean speed than silencing the selected neuron — "+peers.map(p=>"U"+p.unit).join(", ")+".":"No peer beat the selected neuron on average."));
  }
  function reset() { unit.value="1"; start.value=clip.start; display(); }
  unit.onchange=start.onchange=display;
  $("hopper-reset").onclick=reset;
  reset();
  put("hopper-burst","A separate test suppressed L1 U172, a neuron that appeared silent in the saved samples. Suppression at every decision changed a command on "+d.burst.all+" of "+d.n+" starts. Suppression only at the sampling times did so on "+d.burst.grid+".");
}

// The directions and median-nearest movie are fixed by the saved screen and paired test.
function showPointMovie(study) {
  const clip=study?.clip, r=study?.result, player=$("point-video");
  for (const id of ["point-movie","point-nav"]) show(id,Boolean(clip && r));
  if (!clip || !r || player.dataset.digest===clip.digest) return;
  player.dataset.digest=clip.digest;
  player.src="./"+clip.name+".mp4"; player.poster="./"+clip.name+".png";
  $("point-download").href=player.src;
  const raw="https://github.com/BurnyCoder/reinforcement-learning-locomotion-neuron-interpretability/blob/main/";
  $("point-source").href=raw+clip.path;
  $("point-release").onclick=()=>{player.pause(); player.currentTime=clip.release;};
  const angle=r.tests.at(-1), radius=r.tests[0].threshold;
  put("point-intro","Starting from the same position, two edits pull a mass away from its target. The gold circle marks the target. Teal follows the original, purple the first matched random direction and orange the selected edit. The film shows start "+clip.start+", closest to both medians in total. The mean shifts were "+angle.mean.toFixed(1)+"° apart. The joint test "+(r.pass?"passed.":"failed."));
  const arm=$("point-arm"),control=$("point-control"),start=$("point-id");
  arm.replaceChildren(...study.choices.map((c,i)=>new Option("L"+c.layer+" U"+c.unit,i)));
  start.replaceChildren(...r.projection.map((_,i)=>new Option(String(i),i)));
  start.value=clip.start;
  const values=r.projection.flat(), lim=Math.min(0,...values), top=Math.max(radius,...values);
  const x=i=>84+528*i/(r.n-1), y=z=>204-170*(z-lim)/(top-lim);
  $("point-unit").onclick=()=>{
    const key=$("transfer-key"),unit=$("transfer-unit");
    key.value="pointmass"; key.dispatchEvent(new Event("change"));
    unit.value=String(study.choices[Number(arm.value)].index);
    unit.dispatchEvent(new Event("change"));
  };
  function estimate(){
    const j=Number(arm.value),k=Number(control.value),t=r.tests[3*j+k],a=r.arms[j+"-hold"];
    put("point-mean","Average difference "+t.mean.toFixed(4)+" distance units");
    put("point-uncertainty","Paired 95% interval "+t.ci.map(v=>v.toFixed(4)).join(" to ")+". The simultaneous lower bound was "+t.lower.toFixed(4)+
      (t.passed?", above ":", at or below ")+"the cutoff of "+t.threshold.toFixed(4)+".");
    put("point-stability","Inside the target on "+percent(r.initial_in)+" of starts before the edit, "+percent(a.at)+
      " at release and "+percent(a.after)+" after recovery. Leaving the target hurts the original task.");
  }
  function draw(){
    const j=Number(arm.value),host=$("point-plot");
    host.replaceChildren();
    const root=svg(host,"svg",{viewBox:"0 0 640 248",role:"img","aria-label":"Projected shifts by paired start, on a shared scale for both units"});
    for(const level of [lim,top]){
      svg(root,"line",{x1:80,x2:616,y1:y(level),y2:y(level),stroke:"#b3c9c4"});
      svg(root,"text",{x:69,y:y(level)+5,"text-anchor":"end"},level.toFixed(3));
    }
    svg(root,"line",{x1:80,x2:616,y1:y(radius),y2:y(radius),stroke:"#b25516","stroke-width":2,"stroke-dasharray":"6 5"});
    for(const i of [0,Math.floor(r.n/2),r.n-1]) svg(root,"text",{x:x(i),y:235,"text-anchor":"middle"},""+i);
    function pick(){
      const i=Number(start.value);
      root.querySelector(".picked")?.classList.remove("picked");
      const dot=root.querySelector('[data-id="'+i+'"]'); dot.classList.add("picked");root.append(dot);
      put("point-observed",r.projection[i][j].toFixed(4)+" units"+(i===clip.start?" · film example":""));
      $("point-file").href=raw+"results/point-hold/replicate/"+String(i).padStart(3,"0")+".npz";
    }
    r.projection.forEach((v,i)=>{
      const dot=svg(root,"circle",{cx:x(i),cy:y(v[j]),r:3.3,"data-id":i});
      svg(dot,"title",{},"Start "+i+" · "+v[j].toFixed(5));
      dot.onclick=()=>{start.value=i;pick();};
    });
    start.onchange=pick;pick();estimate();
  }
  control.onchange=estimate;arm.onchange=draw;draw();
  if (location.hash==="#point-movie") $("point-movie").scrollIntoView();
}

function showCarMovie(car) {
  const clip=car?.clip, results=car?.controls, player=$("car-video");
  show("car-movie",clip && results?.points);
  if (!clip || !results?.points || player.dataset.digest===clip.sha256["car-ars.mp4"]) return;
  player.dataset.digest=clip.sha256["car-ars.mp4"];
  player.src="./car-ars.mp4"; player.poster="./car-ars.png";
  $("car-mp4").href=player.src;
  const raw="https://github.com/BurnyCoder/reinforcement-learning-locomotion-neuron-interpretability/blob/main/results/car-hold/";
  const trial=i=>String(i).padStart(3,"0")+".npz";
  const [reset,visit]=clip.illustration, [base,random,held]=clip.decisions, u=results.candidate.unit;
  $("car-trials").href=raw+"replay/"+trial(reset);
  put("car-example","Start "+reset+", visit "+(visit+1)+". The original takes "+base+" decisions to reach the flag, "+
    "the first random change takes "+random+" and the car with unit "+u+" held at zero takes "+held+
    ". This delay is closest to the median over individual visits.");
  $("car-flag").onclick=()=>{player.pause(); player.currentTime=2*clip.still/clip.fps;};
  put("car-neuron","Inspect ARS unit "+u+" →");
  $("car-neuron").onclick=()=>{
    const key=$("transfer-key"), unit=$("transfer-unit");
    key.value="car-ars"; key.dispatchEvent(new Event("change"));
    unit.value=String(u); unit.dispatchEvent(new Event("change"));
  };
  const which=$("car-comparator"), start=$("car-id"), rows=results.points;
  start.replaceChildren(...rows.map(([i])=>new Option(String(i),i)));
  start.value=reset;
  const all=rows.flatMap(row=>row.slice(1)), lo=Math.min(0,...all), hi=Math.max(0,...all);
  const x=i=>84+528*i/(results.planned-1), y=v=>207-165*(v-lo)/(hi-lo || 1);
  function draw(){
    const col=which.selectedIndex+1, d=results.delay[which.value];
    put("car-mean",signed(d.mean,2)+" decisions on average");
    const note=col===2?"The size of the change varies by neuron.":col===3?
      "The changes match the size of suppression at each decision until its recording ends. At least one coordinate was beyond its discovery range on "+
      percent(results.outside.random)+" of steps on average.":"";
    put("car-details","Paired 95% interval "+d.ci.map(v=>signed(v,2)).join(" to ")+". The median over "+rows.length+
      " starts is "+signed(d.median,2)+". The car took longer on "+percent(d.positive)+" of starts. "+note);
    const root=chart("car-plot",640,265,"Change in remaining decisions by reset index");
    svg(root,"text",{x:84,y:19,"font-weight":700},"Extra decisions to the flag");
    for (const v of new Set([hi,0,lo])){
      line(root,84,y(v),612,y(v),v===0?"#426065":"#d3ddda",v===0?1.5:1);
      if (!v || Math.abs(y(v)-y(0))>18)
        svg(root,"text",{x:76,y:y(v)+5,"text-anchor":"end"},number(v,1));
    }
    for (const k of [0,1,2,3,4]){
      const i=Math.round((results.planned-1)*k/4);
      svg(root,"text",{x:x(i),y:233,"text-anchor":"middle"},String(i));
    }
    svg(root,"text",{x:348,y:259,"text-anchor":"middle"},"Start index");
    function select(){
      const i=Number(start.value), v=rows.find(row=>row[0]===i)[col];
      root.querySelector(".picked")?.classList.remove("picked");
      const point=root.querySelector('[data-id="'+i+'"]');
      point.classList.add("picked"); root.append(point);
      put("car-point","Mean across both visits "+signed(v,4)+" decisions");
      $("car-file").href=raw+"controls/"+trial(i);
    }
    for (const row of rows){
      const i=row[0];
      const point=svg(root,"circle",{cx:x(i),cy:y(row[col]),r:4,"data-id":i});
      svg(point,"title",{},"Start "+i+" · "+signed(row[col],4));
      point.onclick=()=>{start.value=i;select();};
    }
    start.onchange=select;
    select();
  }
  which.onchange=draw; draw();
  if (location.hash==="#car-movie") $("car-movie").scrollIntoView();
}

// https://developer.mozilla.org/en-US/docs/Web/API/HTMLMediaElement/currentTime
function showFilms(h) {
  const names = ["Rightward shift", "Counterclockwise turn", "Less forward travel"];
  const files = ["ant-sideways","ant-rotation","ant-delay"];
  const active = h?.movies?.length===files.length && h.movies.every((m,j)=>m.name===files[j]);
  for (const id of ["films","film-nav"]) show(id,active);
  const player=$("film-video");
  if (!active || player.dataset.digest===h.movies[0].sha256["ant-sideways.mp4"]) return;
  player.dataset.digest=h.movies[0].sha256["ant-sideways.mp4"];
  const options=$("film-options");
  options.replaceChildren();
  function choose(j) {
    const clip=h.movies[j], result=h.replicate.outcomes[j], c=result.candidate;
    const suffix=j===1 ? "°" : " units";
    const tag="L"+c.layer+" U"+c.unit;
    [...options.children].forEach((b,k) => b.setAttribute("aria-pressed",j===k));
    player.pause();
    player.poster="./"+clip.name+".png";
    player.src="./"+clip.name+".mp4";
    player.setAttribute("aria-label",tag+" · "+names[j]+" in three synchronized Ant simulations");
    $("film-mp4").href=player.src;
    $("film-raw").href="https://github.com/BurnyCoder/reinforcement-learning-locomotion-neuron-interpretability/blob/main/"+clip.path;
    put("film-neuron","Inspect "+tag+" →");
    $("film-neuron").onclick=()=>{app.layer=c.layer; selectUnit(c.unit);};
    movieClocks("film",clip,h.timing?.[clip.name]);
    const seen=["Right relative to the goal direction appears downward on the map.",
      "The arrow tracks the projected torso axis, even when the Ant moves sideways.",
      "The edited Ant stays near the start, then reaches the goal after release."];
    put("film-example","Start "+clip.start+" was among the closest to the median effect. "+seen[j]+
        " Its change at release was "+signed(clip.effect,2)+suffix+
        ". The random control is the first draw. The same goal is used throughout.");
    showTiedStart("film-example", clip);
    const bands=$("film-bands");
    bands.replaceChildren();
    put("film-effect",names[j]+" at release");
    for (const [k,key] of ["replicate","bearings"].entries()) {
      const a=h[key].outcomes[j].arms.full, v=a.effect;
      const b=node(bands,"div");
      node(b,"b",(k ? "All directions" : "Within ±15° of +x")+" · "+h[key].n+" starts");
      node(b,"strong",signed(v.mean,2)+suffix);
      node(b,"p","95% interval "+signed(v.ci[0],2)+" to "+signed(v.ci[1],2));
      node(b,"p",percent(a.arrival)+" arrived · "+percent(a.stable)+" stable through hold");
    }
    plotTrials(h,j,clip,suffix);
    const comparison = result.passed ? "cleared" : "did not clear";
    put("film-limit","The edit "+comparison+" the narrow-sector criteria against the original, matched neurons and random directions. "+
        (j===2 ? "Slowing persisted on average in the full circle. Stability decreased." :
         "In the full circle the interval crossed zero. A consistent direction across goals remains unproven.")+
        " Arrival includes recovery. Intervals describe paired differences across starts.");
  }
  h.replicate.outcomes.forEach(({candidate:c},j)=>{
    const b=node(options,"button");
    b.type="button";
    node(b,"span","L"+c.layer+" U"+c.unit+"   /   hold at "+number(c.value,3));
    node(b,"strong",names[j]);
    b.onclick=()=>choose(j);
  });
  choose(initialMovie(h.movies,0));
  if(location.hash==="#films") $("films").scrollIntoView();
}

// A constant discovery sample may miss a short pulse. Show the complete
// counts on intact trajectories separately from the sample used for scoring.
function constantNote(key,unit) {
  const label="Constant on the discovery sample.";
  const check=app.sampling?.[key];
  if (!check) return label;
  const j=check.units.findIndex(([l,u])=>l===unit.layer && u===unit.unit);
  if (j<0) return label;
  return label+" Frames with a different value in the full recordings · "+
    Object.entries(check.splits).map(([name,s])=>
      name+" "+number(s.different[j],0)+"/"+number(s.frames,0)
    ).join(" · ")+".";
}

function render(data) {
  app.sampling=data.activity_sampling;
  put("stage", data.stage);
  app.calibration = data.language?.calibration?.passed;
  const time = new Date(data.updated);
  put("updated", Number.isFinite(+time) ? "Updated " + time.toLocaleString() : data.updated || "");
  if (!monitorStarted) renderStatus(data.status);
  setupExplorer(data.example, data.units);
  setupInventory(data.inventory);
  setupArrivals(data);
  showFits(data.rules);
  showSensitivity(data.secondary);
  showPolicies(data);
  showCausal(data.steering);
  renderEvidence(data);
  showReader(data.language,data.inventory);
  showFields(data.field_checks);
  renderResponse(data.response_curves);
  showTransfer(data);
  showPosture(data.ledger?.posture);
  showFilms(data.ledger?.holds);
  showCarMovie(data.ledger?.car_hold);
  showPointMovie(data.ledger?.point_hold);
  showHopper(data.hopper_hold);
}

// Private data stays in text nodes. No HTML rendering, clipboard writes or browser storage.
function logText(id, value, follow) {
  const box = $(id);
  if (box.textContent === value) return;
  const atEnd = box.scrollHeight - box.clientHeight - box.scrollTop < 10;
  box.textContent = value;
  if (follow && atEnd) box.scrollTop = box.scrollHeight;
}

function renderMonitor(data) {
  if (data.status) renderStatus(data.status);
  const phases = $("phase-counts");
  phases.replaceChildren();
  show("phase-note",data.counts?.length);
  for (const phase of data.counts || []) {
    const row = node(phases, "div");
    const label = node(row, "div");
    label.className = "row";
    node(label, "span", phase.label);
    node(label, "b", number(phase.done)+" / "+number(phase.planned));
    const meter = node(row, "progress");
    meter.max = phase.planned;
    meter.value = phase.done;
    meter.setAttribute("aria-label", phase.label);
  }
  put("sample-time", data.time ? "Sampled " + new Date(data.time).toLocaleTimeString() : "");
  put("monitor-warning", data.warning || "");
  show("finished-metrics",data.metrics?.length);
  put("finished-metrics",(data.metrics || []).join("  /  "));
  const root = $("resources");
  root.replaceChildren();
  const memory = pair => percent(pair[0] / pair[1]) + " · " +
    pair.map(v => number(v, 1)).join(" / ") + " GiB";
  function stat(label, value) {
    const box = node(root, "div");
    node(box, "span", label);
    node(box, "strong", value);
  }
  if (finite(data.cpu)) stat("CPU utilization", number(data.cpu, 1) + "%");
  if (pair(data.memory)) stat("System RAM in use", memory(data.memory));
  if (!data.gpu?.length) stat("GPU telemetry", "Unavailable");
  for (const gpu of data.gpu || []) {
    stat(gpu.name, number(gpu.utilization, 1) + "%");
    if (pair(gpu.memory)) stat("GPU memory in use", memory(gpu.memory));
  }
  const r = data.request;
  show("exchange", Boolean(r));
  if (r) {
    put("exchange-time", new Date(r.time).toLocaleString() + " · " + r.state);
    logText("request", r.prompt, false);
    logText("answer", r.output || "Waiting for output…", true);
  }
  logText("events", data.log || "No study events recorded yet.", true);
  logText("loading", data.server || "Waiting for a server log. Start llama-server with --log-file logs/llama-server.log to see loading progress here.", true);
}

let monitorStarted = false, frozen = false;
async function pollMonitor() {
  try {
    if (frozen || document.hidden) return;
    const response = await fetch("./monitor.json", {
      headers:{"X-Ant-Monitor":"1"}, cache:"no-store", mode:"same-origin", redirect:"error"
    });
    if (!response.ok) throw new Error("Monitor unavailable");
    const data = await response.json();
    if (!frozen) renderMonitor(data);
  } catch {
    put("monitor-warning", "Local update failed. Displayed readings may be stale. Retrying.");
  } finally {
    setTimeout(pollMonitor, 2000);
  }
}

function startMonitor() {
  monitorStarted = true;
  show("monitor", true);
  $("freeze").onclick = () => {
    frozen = !frozen;
    put("freeze", frozen ? "Resume monitor" : "Pause monitor");
  };
  $("journals").ontoggle = () => {
    if ($("journals").open) for (const id of ["events", "loading"]) $(id).scrollTop = $(id).scrollHeight;
  };
  pollMonitor();
}

// Poll only the local copy. Preserve the last good view across partial writes.
// https://developer.mozilla.org/en-US/docs/Web/API/Fetch_API/Using_Fetch
let previous;
async function refresh() {
  try {
    const response = await fetch("./data.json", {cache:"no-store"});
    if (!response.ok) throw new Error("HTTP " + response.status);
    if (!monitorStarted && location.hostname === "127.0.0.1" &&
        response.headers.get("X-Ant-Monitor") === "1") startMonitor();
    const raw = await response.text();
    if (raw !== previous) {
      const data = JSON.parse(raw);
      if (!data.stage) throw new Error("Missing stage");
      render(data);
      previous = raw;
    }
    put("notice", "");
  } catch (error) {
    if (!previous) put("stage", "Study snapshot unavailable");
    put("notice", previous ? "Refresh failed. Showing the previous snapshot." :
      location.protocol === "file:" ? "Open this directory through a local HTTP server." : "Could not read the saved data.");
    console.warn("Snapshot read failed", error);
  } finally {
    if (local) setTimeout(refresh, 8000);
  }
}
bindControls();
refresh();
