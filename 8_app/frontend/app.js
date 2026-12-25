/* =====================================================================
   TCM-5 Dashboard – Vanilla JavaScript
   Talks to the FastAPI backend only through fetch() + JSON.
   ===================================================================== */
"use strict";

/* ---------- API base URL ----------
   Served by FastAPI itself (http://127.0.0.1:8000) -> same origin, no CORS.
   Opened as a plain file -> falls back to the local backend.
   Override with ?api=http://host:port */
const API_BASE = (
  new URLSearchParams(location.search).get("api") ||
  (location.origin.startsWith("http") ? location.origin : "http://127.0.0.1:8000")
).replace(/\/$/, "");

/* Friendly names for the demo coils (ids come from 7_models/samples.json) */
const SAMPLE_NAMES = {
  healthy_unseen_high_capacity: "Healthy Coil",
  fault_electric_stand3: "Motor Fault (Stand 3)",
  fault_bearing_stand2: "Bearing Fault (Stand 2)",
  fault_workroll_stand4: "Roll Friction (Stand 4)",
  fault_reduction_schedule: "Schedule Fault (whole line)",
  fault_multilabel_cooccurring: "2 Faults Together (Stands 2 & 4)",
};
/* The 3 samples shown as big buttons; the rest go into "More examples" */
const MAIN_SAMPLES = ["healthy_unseen_high_capacity", "fault_electric_stand3", "fault_multilabel_cooccurring"];

/* ---------- Input layout: the 51 fields, in the 3 cards ---------- */
const SPEC_FIELDS = [
  { name: "thickness_entry", label: "Entry thickness", unit: "mm" },
  { name: "thickness_exit",  label: "Exit thickness",  unit: "mm" },
  { name: "width",           label: "Strip width",     unit: "mm" },
  { name: "ys_entry",        label: "Yield strength in",  unit: "MPa" },
  { name: "ys_exit",         label: "Yield strength out", unit: "MPa" },
];

const MILL_ROWS = [
  { prefix: "work_roll_diam",    label: "Work-roll diameter", unit: "mm" },
  { prefix: "work_roll_mileage", label: "Work-roll mileage",  unit: "km" },
  { prefix: "reduction",         label: "Reduction ratio",    unit: "0–1" },
  { prefix: "roll_speed",        label: "Roll speed",         unit: "m/s" },
  { prefix: "force",             label: "Rolling force",      unit: "N" },
  { prefix: "torque",            label: "Roll torque",        unit: "N·m" },
  { prefix: "gap",               label: "Roll gap",           unit: "mm" },
  { prefix: "motor_power",       label: "Motor power",        unit: "kW" },
];

const TENSION_FIELDS = [
  { name: "tension_0", label: "T0 · Entry" },
  { name: "tension_1", label: "T1 · S1→S2" },
  { name: "tension_2", label: "T2 · S2→S3" },
  { name: "tension_3", label: "T3 · S3→S4" },
  { name: "tension_4", label: "T4 · S4→S5" },
  { name: "tension_5", label: "T5 · Exit" },
];

const FAULT_INFO = {
  Reduction: { name: "Reduction schedule anomaly", desc: "Draft distribution across the 5 stands deviates from the normal schedule — affects the whole line." },
  Electric:  { name: "Motor efficiency loss",       desc: "Motor power draw is abnormally high for the delivered torque × speed." },
  Bearing:   { name: "Bearing excess torque",       desc: "Torque rises without a matching increase in rolling force — bearing drag." },
  WorkRoll:  { name: "Work-roll friction increase", desc: "Force, torque and neighbouring tensions shift together — roll-bite friction." },
};
const FAMILY_ORDER = ["Electric", "Bearing", "WorkRoll"];

/* ---------- State ---------- */
const state = {
  samples: [],
  activeSample: null,
  ranges: {},          // feature -> {train_min, train_max}
  thresholds: {},      // label -> threshold
  labels: [],          // ordered label list from /metadata
  online: false,
};

/* ---------- Small helpers ---------- */
const $  = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];
const el = (tag, attrs = {}, ...children) => {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") node.className = v;
    else if (k === "dataset") Object.assign(node.dataset, v);
    else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else node.setAttribute(k, v);
  }
  children.flat().forEach(c => node.append(c instanceof Node ? c : document.createTextNode(c)));
  return node;
};
const allInputs = () => $$("input[data-field]");
const inputFor = name => $(`input[data-field="${name}"]`);
const fmt = (v, d = 3) => (v === null || v === undefined || Number.isNaN(v)) ? "—" : Number(v).toLocaleString("en-US", { maximumFractionDigits: d });
const compact = v => {
  const a = Math.abs(v);
  if (a >= 1e6) return (v / 1e6).toFixed(2) + "M";
  if (a >= 1e3) return (v / 1e3).toFixed(1) + "k";
  return String(Math.round(v * 1000) / 1000);
};
const shortLabel = l => l.replace("Anomaly_", "").replace("WorkRoll", "W-Roll").replace("_", " · S");

function toast(msg, ms = 2600) {
  const t = $("#toast");
  t.textContent = msg;
  t.classList.remove("hidden");
  clearTimeout(toast._t);
  toast._t = setTimeout(() => t.classList.add("hidden"), ms);
}

/* =====================================================================
   1. BUILD THE INPUT CARDS
   ===================================================================== */
function makeInput(name) {
  return el("input", {
    class: "input", type: "text", inputmode: "decimal", spellcheck: "false",
    id: `f_${name}`, name, dataset: { field: name }, placeholder: "—",
  });
}

function buildInputs() {
  // Card 1 – specs
  const spec = $("#specGrid");
  SPEC_FIELDS.forEach(f => {
    spec.append(el("div", { class: "field" },
      el("label", { for: `f_${f.name}` }, el("span", {}, f.label), el("span", { class: "unit" }, f.unit)),
      makeInput(f.name),
    ));
  });

  // Card 2 – 5-stand matrix (8 rows × 5 stands)
  const body = $("#millBody");
  MILL_ROWS.forEach(r => {
    const tr = el("tr", {},
      el("td", { class: "param" }, r.label, el("small", {}, `${r.prefix}_1..5`)),
      el("td", { class: "unit" }, r.unit),
    );
    for (let s = 1; s <= 5; s++) {
      tr.append(el("td", { dataset: { stand: s } }, makeInput(`${r.prefix}_${s}`)));
    }
    body.append(tr);
  });

  // Card 3 – tensions
  const ts = $("#tensionStrip");
  TENSION_FIELDS.forEach(f => {
    ts.append(el("div", { class: "field" },
      el("label", { for: `f_${f.name}` }, f.label),
      makeInput(f.name),
    ));
  });

  allInputs().forEach(inp => inp.addEventListener("input", () => {
    clearFieldError(inp.dataset.field);
    inp.classList.remove("is-out");
    updateFieldCount();
    updateSchematicReadouts();
  }));
}

function applyRangeHints() {
  allInputs().forEach(inp => {
    const r = state.ranges[inp.dataset.field];
    if (r) inp.title = `${inp.dataset.field}\ntraining range: ${fmt(r.train_min, 4)} … ${fmt(r.train_max, 4)}\nmedian: ${fmt(r.train_median, 4)}`;
  });
}

function updateFieldCount() {
  const filled = allInputs().filter(i => i.value.trim() !== "").length;
  $("#fieldCount").textContent = `${filled} / ${allInputs().length}`;
}

/* Read the form -> JSON body.
   Numbers are sent as numbers; anything else is sent as typed so the
   backend (Pydantic) is the single source of truth for validation. */
function readPayload() {
  const body = {};
  allInputs().forEach(inp => {
    const raw = inp.value.trim();
    if (raw === "") return;                         // missing -> backend says "Field is required"
    const n = Number(raw.replace(/,/g, ""));
    body[inp.dataset.field] = Number.isFinite(n) ? n : raw;
  });
  return body;
}

function fillForm(features) {
  allInputs().forEach(inp => {
    inp.classList.remove("is-out");
    const v = features[inp.dataset.field];
    inp.value = (v === undefined || v === null) ? "" : String(v);
  });
  updateFieldCount();
  updateSchematicReadouts();
}

/* =====================================================================
   2. MILL SCHEMATIC (SVG)
   ===================================================================== */
const SVG_NS = "http://www.w3.org/2000/svg";
const STAND_X = [235, 400, 565, 730, 895];
const STRIP_Y = 150;
const svgEl = (tag, attrs = {}) => {
  const n = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
  return n;
};

function roll(cx, cy, r, cls, ccw) {
  const g = svgEl("g", { class: `roll-spin${ccw ? " ccw" : ""}` });
  g.append(svgEl("circle", { cx, cy, r, class: cls }));
  g.append(svgEl("line", { x1: cx - r * 0.65, y1: cy, x2: cx + r * 0.65, y2: cy, class: "svg-roll-mark" }));
  return g;
}

function coil(cx, r) {
  const g = svgEl("g", { class: "roll-spin" });
  g.append(svgEl("circle", { cx, cy: STRIP_Y - r, r, class: "svg-coil" }));
  for (let k = 1; k <= 3; k++) g.append(svgEl("circle", { cx, cy: STRIP_Y - r, r: r - k * 8, class: "svg-coil-ring" }));
  g.append(svgEl("line", { x1: cx, y1: STRIP_Y - r - 8, x2: cx, y2: STRIP_Y - 2 * r + 4, class: "svg-roll-mark" }));
  return g;
}

function buildSchematic() {
  const svg = $("#millSvg");
  svg.innerHTML = "";

  // strip segments, getting thinner after each stand
  const xs = [95, ...STAND_X, 1105];
  for (let i = 0; i < xs.length - 1; i++) {
    const w = 7 - i * 0.9;
    svg.append(svgEl("line", { x1: xs[i], y1: STRIP_Y, x2: xs[i + 1], y2: STRIP_Y, class: "svg-strip", "stroke-width": w }));
    svg.append(svgEl("line", { x1: xs[i], y1: STRIP_Y, x2: xs[i + 1], y2: STRIP_Y, class: "svg-flow", "stroke-width": Math.max(1, w - 4) }));
    // tension tag between elements
    const left = i === 0 ? xs[0] + 12 : xs[i] + 46;
    const right = i === xs.length - 2 ? xs[i + 1] - 18 : xs[i + 1] - 46;
    const mx = (left + right) / 2;
    const t = svgEl("text", { x: mx, y: STRIP_Y + 24, "text-anchor": "middle", class: "svg-tension", id: `tt_${i}` });
    t.textContent = `T${i}`;
    svg.append(t);
  }

  // pay-off and tension reels
  svg.append(coil(60, 44));
  svg.append(coil(1140, 50));
  const lblIn = svgEl("text", { x: 60, y: 210, "text-anchor": "middle", class: "svg-readout" }); lblIn.textContent = "PAY-OFF";
  const lblOut = svgEl("text", { x: 1140, y: 210, "text-anchor": "middle", class: "svg-readout" }); lblOut.textContent = "COILER";
  svg.append(lblIn, lblOut);

  // 5 stands
  STAND_X.forEach((x, i) => {
    const s = i + 1;
    const g = svgEl("g", { class: "stand", id: `stand_${s}` });
    g.append(svgEl("rect", { x: x - 46, y: 46, width: 92, height: 210, rx: 7, class: "svg-housing" }));
    const lbl = svgEl("text", { x, y: 66, "text-anchor": "middle", class: "svg-label" });
    lbl.textContent = `STAND ${s}`;
    g.append(lbl);
    // 4-high: backup / work / strip / work / backup
    g.append(roll(x, STRIP_Y - 54, 28, "svg-roll-backup", true));
    g.append(roll(x, STRIP_Y - 13, 12, "svg-roll-work", false));
    g.append(roll(x, STRIP_Y + 13, 12, "svg-roll-work", true));
    g.append(roll(x, STRIP_Y + 54, 28, "svg-roll-backup", false));
    // live readouts
    const ro = svgEl("text", { x, y: 274, "text-anchor": "middle", class: "svg-readout", id: `ro_${s}` });
    g.append(ro);
    // fault tag
    const tag = svgEl("g", { class: "svg-tag", id: `tag_${s}` });
    tag.append(svgEl("rect", { x: x - 60, y: 8, width: 120, height: 26, rx: 5 }));
    const tt = svgEl("text", { x, y: 25, "text-anchor": "middle" });
    tag.append(tt);
    g.append(tag);
    svg.append(g);
  });
}

function updateSchematicReadouts() {
  const val = n => { const v = Number(inputFor(n)?.value); return Number.isFinite(v) && inputFor(n).value !== "" ? v : null; };
  for (let s = 1; s <= 5; s++) {
    const ro = $(`#ro_${s}`);
    const f = val(`force_${s}`), v = val(`roll_speed_${s}`), p = val(`motor_power_${s}`);
    ro.textContent = "";
    const parts = [["F ", f !== null ? (f / 1e6).toFixed(2) + " MN" : "—"], ["  v ", v !== null ? v.toFixed(2) + " m/s" : "—"]];
    parts.forEach(([k, txt]) => {
      const a = svgEl("tspan"); a.textContent = k;
      const b = svgEl("tspan", { class: "v" }); b.textContent = txt;
      ro.append(a, b);
    });
    const ro2 = $(`#ro2_${s}`) || (() => {
      const t = svgEl("text", { x: STAND_X[s - 1], y: 289, "text-anchor": "middle", class: "svg-readout", id: `ro2_${s}` });
      $(`#stand_${s}`).append(t); return t;
    })();
    ro2.textContent = p !== null ? `P ${Math.round(p).toLocaleString("en-US")} kW` : "P —";
  }
  for (let i = 0; i <= 5; i++) {
    const t = val(`tension_${i}`);
    $(`#tt_${i}`).textContent = t !== null ? `T${i} ${compact(t)}N` : `T${i}`;
  }
}

function setSchematic(result) {
  const svg = $("#millSvg");
  svg.classList.remove("line-fault");
  $("#lineBanner").classList.add("hidden");
  $$("[data-stand-head]").forEach(th => th.classList.remove("th-ok", "th-fault"));
  $$("td[data-stand]").forEach(td => td.classList.remove("col-fault"));

  for (let s = 1; s <= 5; s++) {
    const g = $(`#stand_${s}`);
    g.classList.remove("ok", "fault", "err");
    if (!result) continue;
    if (result === "error") { g.classList.add("err"); continue; }

    const hits = result.detected_faults.filter(d => d.stand === s);
    const th = $(`[data-stand-head="${s}"]`);
    if (hits.length) {
      g.classList.add("fault");
      const TAG = { Electric: "MOTOR", Bearing: "BEARING", WorkRoll: "ROLL FRICTION" };
      $(`#tag_${s} text`).textContent = hits.map(h => TAG[h.fault_type] || h.fault_type.toUpperCase()).join(" + ");
      const w = Math.max(96, 12 + $(`#tag_${s} text`).textContent.length * 7.2);
      const rect = $(`#tag_${s} rect`);
      rect.setAttribute("width", w); rect.setAttribute("x", STAND_X[s - 1] - w / 2);
      th.classList.add("th-fault");
      $$(`td[data-stand="${s}"]`).forEach(td => td.classList.add("col-fault"));
    } else if (!result.line_wide_fault) {
      g.classList.add("ok");
      th.classList.add("th-ok");
    }
  }
  if (result && result !== "error" && result.line_wide_fault) {
    svg.classList.add("line-fault");
    $("#lineBanner").classList.remove("hidden");
  }
  svg.classList.toggle("running", !!result && result !== "error");
}

/* =====================================================================
   3. RESULTS PANEL
   ===================================================================== */
function buildProbBars(labels) {
  const box = $("#probBars");
  box.innerHTML = "";
  const groups = [
    { title: "Whole line · Reduction schedule", items: labels.filter(l => l.fault_type === "Reduction") },
    ...FAMILY_ORDER.map(f => ({ title: FAULT_INFO[f].name, items: labels.filter(l => l.fault_type === f) })),
  ];
  groups.forEach(g => {
    const wrap = el("div", { class: "prob-group" }, el("h4", {}, g.title));
    g.items.forEach(l => {
      const th = el("div", { class: "prob-th", style: `left:${l.threshold * 100}%`, "data-th": `th ${l.threshold}` });
      wrap.append(el("div", { class: "prob-row", id: `pr_${l.label}`, title: `${l.label} · threshold ${l.threshold}` },
        el("span", { class: "prob-name" }, l.stand ? `Stand ${l.stand}` : "Reduction"),
        el("div", { class: "prob-track" }, el("div", { class: "prob-fill" }), th),
        el("span", { class: "prob-val" }, "—"),
      ));
    });
    box.append(wrap);
  });
}

function renderProbabilities(probs) {
  probs.forEach(p => {
    const row = $(`#pr_${p.label}`);
    if (!row) return;
    row.classList.toggle("hit", p.detected);
    row.classList.toggle("near", !p.detected && p.probability >= p.threshold * 0.5);
    $(".prob-fill", row).style.width = `${Math.max(0.6, p.probability * 100)}%`;
    $(".prob-val", row).textContent = `${(p.probability * 100).toFixed(p.probability < 0.01 ? 2 : 1)}%`;
  });
}

function resetProbabilities() {
  $$(".prob-row").forEach(row => {
    row.classList.remove("hit", "near");
    $(".prob-fill", row).style.width = "0";
    $(".prob-val", row).textContent = "—";
  });
}

function setVerdict(kind, title, sub, meta = {}) {
  const v = $("#verdict");
  v.className = `verdict verdict-${kind}`;
  $(".verdict-icon", v).textContent = { idle: "?", ok: "✓", fault: "!", error: "×" }[kind];
  $("#vConfidence").textContent = meta.confidence ?? "—";
  $(".verdict-title", v).textContent = title;
  $(".verdict-sub", v).textContent = sub;
  $("#vLatency").textContent = meta.latency ?? "—";
  $("#vFaults").textContent = meta.faults ?? "—";
  $("#vStands").textContent = meta.stands ?? "—";
}

function renderResult(res) {
  hideErrors();
  const sampleNote = state.activeSample ? ` · sample: ${SAMPLE_NAMES[state.activeSample.id] || state.activeSample.title}` : "";
  const meta = {
    confidence: `${(res.confidence * 100).toFixed(2)}%`,
    latency: `${res.latency_ms} ms`,
    faults: String(res.n_faults),
    stands: res.affected_stands.length ? res.affected_stands.map(s => `S${s}`).join(" ") : (res.line_wide_fault ? "ALL" : "—"),
  };
  if (res.is_faulty) {
    setVerdict("fault", "FAULT DETECTED", `${res.n_faults} active fault${res.n_faults > 1 ? "s" : ""}${sampleNote}`, meta);
  } else {
    setVerdict("ok", "HEALTHY COIL", `No fault found — all 16 checks are below their alarm thresholds${sampleNote}`, meta);
  }

  // detected faults
  const list = $("#detectedList");
  list.innerHTML = "";
  res.detected_faults.forEach(d => {
    const info = FAULT_INFO[d.fault_type];
    list.append(el("li", {},
      el("span", { class: "fault-chip" }, d.stand ? `STAND ${d.stand}` : "LINE"),
      el("div", {}, el("div", { class: "fault-name" }, info.name), el("div", { class: "fault-desc" }, info.desc)),
      el("span", { class: "fault-prob" }, `${(d.probability * 100).toFixed(1)}%`),
    ));
  });
  $("#detectedBox").classList.toggle("hidden", !res.detected_faults.length);

  // out-of-range info
  allInputs().forEach(i => i.classList.remove("is-out"));
  const rl = $("#rangeList");
  rl.innerHTML = "";
  res.out_of_range_warnings.forEach(w => {
    inputFor(w.field)?.classList.add("is-out");
    rl.append(el("li", {}, el("code", {}, w.field), el("span", {}, `${fmt(w.value, 4)}  ∉ [${fmt(w.train_min, 4)} – ${fmt(w.train_max, 4)}]`)));
  });
  $("#rangeCount").textContent = String(res.out_of_range_warnings.length);
  $("#rangeBox").classList.toggle("hidden", !res.out_of_range_warnings.length);

  renderProbabilities(res.probabilities);
  setSchematic(res);
  $("#lastLatency").textContent = `${res.latency_ms} ms`;
  $("#rawJson").textContent = JSON.stringify(res, null, 2);
  logEvent(res.is_faulty ? "fault" : "ok",
    res.is_faulty ? "FAULT" : "HEALTHY",
    res.is_faulty ? res.detected_faults.map(d => shortLabel(d.label)).join(", ") : (state.activeSample?.title || "manual input"),
    `${res.latency_ms} ms`);
}

/* ---------- 422 inline feedback ---------- */
function clearFieldError(name) {
  const inp = inputFor(name);
  if (!inp) return;
  inp.classList.remove("is-invalid");
  inp.removeAttribute("aria-invalid");
  inp.parentElement.querySelector(".cell-error, .field-error")?.remove();
}

function hideErrors() {
  allInputs().forEach(i => clearFieldError(i.dataset.field));
  $("#errorBox").classList.add("hidden");
  $("#netError").classList.add("hidden");
}

function renderValidationErrors(payload) {
  hideErrors();
  allInputs().forEach(i => i.classList.remove("is-out"));
  $("#detectedBox").classList.add("hidden");
  $("#rangeBox").classList.add("hidden");
  resetProbabilities();

  const errors = payload.errors || [];
  const list = $("#errorList");
  list.innerHTML = "";
  errors.forEach((e, k) => {
    const inp = inputFor(e.field);
    if (inp) {
      inp.classList.add("is-invalid");
      inp.setAttribute("aria-invalid", "true");
      const inTable = !!inp.closest("td");
      inp.after(el("span", { class: inTable ? "cell-error" : "field-error" }, e.message));
      if (k === 0) { inp.scrollIntoView({ behavior: "smooth", block: "center" }); }
    }
    list.append(el("li", {
      onclick: () => {
        if (!inp) return;
        inp.scrollIntoView({ behavior: "smooth", block: "center" });
        inp.focus();
        inp.classList.remove("flash"); void inp.offsetWidth; inp.classList.add("flash");
      },
    }, el("code", {}, e.field), el("span", {}, `${e.message}${e.input !== null && e.input !== undefined && e.type !== "value_error" ? `  (got: ${JSON.stringify(e.input)})` : ""}`)));
  });
  $("#errorCount").textContent = `${errors.length} error${errors.length === 1 ? "" : "s"}`;
  $("#errorBox").classList.remove("hidden");

  setVerdict("error", "INPUT REJECTED", "Some values are not valid — fix the fields marked in red (HTTP 422)");
  setSchematic("error");
  $("#rawJson").textContent = JSON.stringify(payload, null, 2);
  logEvent("err", "422", errors.map(e => e.field).join(", "), "");
}

/* ---------- Event log ---------- */
function logEvent(kind, status, desc, ms) {
  const log = $("#eventLog");
  if (log.firstElementChild?.classList.contains("muted")) log.innerHTML = "";
  const t = new Date().toLocaleTimeString("en-GB");
  log.prepend(el("li", {},
    el("span", { class: "t" }, t),
    el("span", { class: `s ${kind}` }, status),
    el("span", { class: "d", title: desc }, desc),
    el("span", { class: "ms" }, ms),
  ));
  while (log.children.length > 30) log.lastElementChild.remove();
}

/* =====================================================================
   4. API CALLS
   ===================================================================== */
async function api(path, options = {}) {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: { "Content-Type": "application/json", Accept: "application/json" },
    ...options,
  });
  let data = null;
  try { data = await res.json(); } catch { /* non-JSON body */ }
  return { ok: res.ok, status: res.status, data };
}

async function checkHealth() {
  const pill = $("#apiStatus");
  try {
    const { ok, data } = await api("/health");
    if (!ok || !data.model_loaded) throw new Error("model not loaded");
    pill.className = "status-pill status-ok";
    $("b", pill).textContent = "API Connected";
    $("#pipelineVersion").textContent = `v${data.model_version} · ${data.n_features} inputs → ${data.n_labels} faults`;
    if (!state.online) { state.online = true; await bootstrapData(); }
  } catch {
    pill.className = "status-pill status-down";
    $("b", pill).textContent = "API Offline";
    state.online = false;
  }
}

async function bootstrapData() {
  try {
    const [meta, samples] = await Promise.all([api("/metadata"), api("/samples")]);
    if (meta.ok) {
      meta.data.features.forEach(f => { state.ranges[f.name] = f; });
      state.labels = meta.data.labels;
      meta.data.labels.forEach(l => { state.thresholds[l.label] = l.threshold; });
      buildProbBars(state.labels);
      applyRangeHints();
    }
    if (samples.ok) {
      state.samples = samples.data.samples;
      renderSampleButtons();
    }
  } catch (e) {
    console.error(e);
  }
}

function renderSampleButtons() {
  const box = $("#sampleButtons");
  box.innerHTML = "";
  const kindOf = s => !s.expected_is_faulty ? "healthy" : (s.true_labels.length > 1 ? "multi" : "faulty");
  const nameOf = s => SAMPLE_NAMES[s.id] || s.title;

  // Big buttons for the 3 main demo coils
  MAIN_SAMPLES.map(id => state.samples.find(s => s.id === id)).filter(Boolean).forEach(s => {
    box.append(el("button", {
      class: `btn sample-btn ${kindOf(s)}`, type: "button",
      title: `${s.title}\n${s.description}`, dataset: { id: s.id },
      onclick: () => loadSample(s.id, true),
    }, el("span", { class: "dot" }), nameOf(s)));
  });

  // Everything else in the "More examples" dropdown
  const sel = $("#moreSamples");
  sel.innerHTML = '<option value="">More examples ▾</option>';
  state.samples.filter(s => !MAIN_SAMPLES.includes(s.id)).forEach(s => {
    sel.append(el("option", { value: s.id }, nameOf(s)));
  });
}

function loadSample(id, autoRun) {
  const s = state.samples.find(x => x.id === id);
  if (!s) return;
  state.activeSample = s;
  $$(".sample-btn").forEach(b => b.classList.toggle("active", b.dataset.id === id));
  $("#moreSamples").value = MAIN_SAMPLES.includes(id) ? "" : id;
  hideErrors();
  fillForm(s.features);
  if (autoRun) runDiagnosis();
}

async function runDiagnosis() {
  const btn = $("#btnRun");
  btn.classList.add("loading");
  btn.disabled = true;
  $("#netError").classList.add("hidden");
  try {
    const { ok, status, data } = await api("/predict", { method: "POST", body: JSON.stringify(readPayload()) });
    if (ok) renderResult(data);
    else if (status === 422) renderValidationErrors(data);
    else throw new Error(`HTTP ${status}: ${data?.detail || "unexpected error"}`);
  } catch (err) {
    const box = $("#netError");
    box.innerHTML = "";
    box.append(el("b", {}, "Cannot reach the backend"), el("p", { class: "small" },
      `${err.message}. Start it from the project folder with: uvicorn main:app --app-dir 8_app/backend --port 8000`));
    box.classList.remove("hidden");
    setVerdict("error", "SERVER NOT REACHABLE", `Could not reach ${API_BASE}/predict`);
    logEvent("err", "NET", err.message, "");
  } finally {
    btn.classList.remove("loading");
    btn.disabled = false;
  }
}

/* Deliberately invalid coil to demonstrate the 422 path live */
function simulateInvalid() {
  const base = state.samples.find(s => !s.expected_is_faulty) || state.samples[0];
  if (base) fillForm(base.features);
  state.activeSample = null;
  $$(".sample-btn").forEach(b => b.classList.remove("active"));
  $("#moreSamples").value = "";
  const entry = Number(inputFor("thickness_entry").value) || 3;
  inputFor("force_3").value = "-100";                         // negative force
  inputFor("thickness_exit").value = String(entry + 0.6);     // exit thicker than entry
  inputFor("reduction_2").value = "1.35";                     // ratio must be < 1
  inputFor("torque_4").value = "abc";                         // not a number
  inputFor("gap_5").value = "";                               // missing field
  updateFieldCount();
  toast("Sending 5 wrong values — the server should reject them (HTTP 422)");
  runDiagnosis();
}

function resetAll() {
  allInputs().forEach(i => { i.value = ""; i.classList.remove("is-out"); });
  state.activeSample = null;
  $$(".sample-btn").forEach(b => b.classList.remove("active"));
  $("#moreSamples").value = "";
  hideErrors();
  $("#detectedBox").classList.add("hidden");
  $("#rangeBox").classList.add("hidden");
  resetProbabilities();
  setSchematic(null);
  setVerdict("idle", "NO RESULT YET", "Pick a sample above, then click Diagnose Coil.");
  $("#rawJson").textContent = "—";
  updateFieldCount();
  updateSchematicReadouts();
}

/* =====================================================================
   5. INIT
   ===================================================================== */

document.addEventListener("DOMContentLoaded", () => {
  buildInputs();
  buildSchematic();
  updateFieldCount();
  updateSchematicReadouts();

  $("#apiBaseLabel").textContent = API_BASE;
  $("#docsLink").href = `${API_BASE}/docs`;

  $("#coilForm").addEventListener("submit", e => { e.preventDefault(); runDiagnosis(); });
  $("#btnInvalid").addEventListener("click", simulateInvalid);
  $("#moreSamples").addEventListener("change", e => { if (e.target.value) loadSample(e.target.value, true); });
  $("#btnReset").addEventListener("click", resetAll);
  $("#btnClearLog").addEventListener("click", () => { $("#eventLog").innerHTML = '<li class="muted small">No diagnoses yet.</li>'; });
  document.addEventListener("keydown", e => { if ((e.ctrlKey || e.metaKey) && e.key === "Enter") runDiagnosis(); });

  checkHealth(); setInterval(checkHealth, 5000);
});
