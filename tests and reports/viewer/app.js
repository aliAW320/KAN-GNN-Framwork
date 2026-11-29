"use strict";

const $ = id => document.getElementById(id);
const collator = new Intl.Collator(undefined, { numeric: true });
const labels = {
  dataset: "Dataset", model_id: "Architecture", preprocessing: "Preprocessing", operator: "Operator",
  message: "Message", update: "Update", decision: "Decision head", basis: "KAN basis", status: "Status",
  metric: "Metric", has_kan: "Uses KAN", test_score: "Test score", validation_score: "Validation score",
  test_std: "Test sample std", parameters: "Parameters", seconds: "Duration (s)", seed: "Seed",
  validation_scored_seeds: "Scored validation seeds", validation_flagged_tasks: "Flagged validation tasks",
  runs_completed: "Completed seeds", runs_expected: "Planned seeds", runs_failed: "Failed seeds",
  scored_seeds: "Scored test seeds", best_epoch: "Best epoch", epochs_executed: "Epochs run",
  effective_hidden_channels: "Effective width", selection_metric: "Selection metric",
  test_valid_tasks: "Valid test tasks", validation_valid_tasks: "Valid validation tasks", device: "Device",
  gpu: "GPU", paper_best_mean: "Paper best", paper_best_model: "Paper model", paper_delta: "Local minus paper",
  epoch_budget: "Epoch budget", batch_size: "Batch size", width: "Configured width", learning_rate: "Learning rate",
  graph_layers: "Graph layers", limit: "Dataset limit", error: "Error",
};
const statusNames = {
  completed: "Completed", partial: "Partial", pending: "Pending", failed: "Failed",
  completed_undefined_metric: "Undefined metric", excluded_no_kan: "Excluded",
};
const facetFields = ["dataset", "status", "metric", "operator", "preprocessing", "message", "update", "decision", "basis"];
const commonColumns = ["dataset", "model_id", "validation_score", "test_score", "status", "operator", "basis"];
const defaultColumns = {
  matrix: [...commonColumns, "parameters", "metric", "runs_completed", "seconds"],
  seed: [...commonColumns, "parameters", "metric", "seed", "best_epoch", "seconds"],
};
const sharedFields = [
  ...commonColumns, "preprocessing", "message", "update", "decision", "metric", "has_kan",
  "parameters", "validation_flagged_tasks", "seconds", "epoch_budget", "width", "batch_size",
  "graph_layers", "learning_rate", "limit",
];
const availableFields = {
  matrix: [...new Set([...sharedFields, "test_std", "runs_completed", "runs_expected", "runs_failed",
    "scored_seeds", "validation_scored_seeds", "paper_best_mean", "paper_best_model", "paper_delta"])],
  seed: [...new Set([...sharedFields, "seed", "best_epoch", "epochs_executed", "effective_hidden_channels",
    "selection_metric", "test_valid_tasks", "validation_valid_tasks", "device", "gpu", "error"])],
};
const scoreFields = new Set(["test_score", "validation_score", "test_std", "paper_best_mean", "paper_delta"]);
const operators = [["eq", "Equals"], ["neq", "Does not equal"], ["contains", "Contains"], ["gte", "At least"], ["lte", "At most"], ["present", "Has a value"], ["missing", "Is missing"]];
const storageKey = "kangnn-benchmark-views-v1";
const pageSize = 30;
const newView = () => ({
  mode: "matrix", query: "", measured: true, facets: {}, logic: "all", rules: [], rankDataset: "",
  minParameters: "", maxParameters: "",
  rankSeeds: "",
  columns: structuredClone(defaultColumns), sort: { field: "dataset", direction: 1 },
});
let view = newView();
let data = null;
let rows = { matrix: [], seed: [] };
let filtered = [];
let page = 0;
let presets = readPresets();
let loadVersion = 0;
let inspectVersion = 0;

function el(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function menu(select, entries, selected) {
  select.replaceChildren(...entries.map(([value, text]) => new Option(text, value)));
  if (entries.some(([value]) => String(value) === String(selected))) select.value = selected;
}

function name(field) {
  return labels[field] || field.replaceAll("_", " ");
}

function experimentName(id) {
  return ({
    gpu_200_epoch_plan: "Legacy GPU sweep (exploratory)",
    gpu_parent_validation_v2: "GPU sweep with fixed holdout",
    diagnostic_512: "512-molecule diagnostic",
    full_sweep: "Earlier sweep plan",
  })[id] || id.replaceAll("_", " ");
}

function display(field, value) {
  if (value === null || value === undefined) return "—";
  if (field === "status") return statusNames[value] || value;
  if (field === "metric") return value === "roc_auc" ? "ROC-AUC" : value === "mae" ? "MAE" : value;
  if (field === "operator") return ({ gcn: "GCN", sage: "GraphSAGE", gat: "GAT", gatv2: "GATv2" })[value] || value;
  if (["basis", "preprocessing", "message", "update", "decision"].includes(field)) {
    return ({ none: "Identity", rbf: "RBF", relu: "ReLU", bspline: "B-spline", mlp: "MLP", kan: "KAN",
      kan1: "KAN × 1", kan2: "KAN × 2", kan4: "KAN × 4" })[value] || value;
  }
  if (typeof value === "boolean") return value ? "Yes" : "No";
  if (typeof value === "number") {
    if (scoreFields.has(field) || field === "loss") return Number(value.toPrecision(5)).toString();
    if (field === "seconds") return value.toLocaleString(undefined, { maximumFractionDigits: 1 });
    return value.toLocaleString(undefined, { maximumSignificantDigits: 9 });
  }
  return String(value);
}

function compare(a, b) {
  if (a == null || b == null) return a == null && b == null ? 0 : a == null ? 1 : -1;
  return typeof a === "number" && typeof b === "number" ? a - b : collator.compare(String(a), String(b));
}

async function api(route, params = {}) {
  const response = await fetch("/api/" + route + "?" + new URLSearchParams(params));
  const json = await response.json();
  if (!response.ok) throw new Error(json.error || "Request failed");
  return json;
}

function readPresets() {
  try {
    const value = JSON.parse(localStorage.getItem(storageKey) || "[]");
    return Array.isArray(value) ? value : [];
  } catch {
    return [];
  }
}

function savePresets() {
  try {
    localStorage.setItem(storageKey, JSON.stringify(presets));
  } catch {
    $("notice").textContent = "Saved views are available for this session. Browser storage is unavailable.";
  }
}

function renderPresets(selected = "") {
  menu($("presets"), [["", "Choose a saved view"], ...presets.map(item => [item.name, item.name])], selected);
  $("delete-preset").hidden = !$("presets").value;
}

async function loadExperiment(experiment, clear = false, background = false) {
  if (!experiment) return;
  const request = ++loadVersion;
  $("refresh").disabled = true;
  if (!background) $("notice").textContent = "Reading saved seed results…";
  try {
    const loaded = await api("experiment", { experiment });
    if (request !== loadVersion) return;
    const unchanged = background && data?.experiment === experiment && data.revision === loaded.revision;
    $("notice").textContent = loaded.warnings.length
      ? `Skipped ${loaded.warnings.length} unreadable seed file(s). Refresh to retry. ${loaded.warnings[0]}`
      : `Last checked at ${new Date().toLocaleTimeString()} · Refreshes every 30 seconds while visible.`;
    if (unchanged) return;
    if (clear) view = newView();
    data = loaded;
    const settings = data.settings;
    const shared = {
      epoch_budget: settings.epochs, width: settings.width, batch_size: settings.batch_size,
      graph_layers: settings.graph_layers, learning_rate: settings.lr, limit: settings.limit,
    };
    rows.matrix = loaded.matrix.map(row => ({ ...shared, ...row }));
    rows.seed = rows.matrix.flatMap(row => row.seeds.map(seed => ({ ...row, ...seed })));
    if (background) {
      renderFacets();
      renderOverview();
    } else {
      renderControls();
    }
    applyFilters(!background);
  } catch (error) {
    if (request !== loadVersion) return;
    if (data) $("experiment").value = data.experiment;
    $("notice").textContent = error.message;
  } finally {
    if (request === loadVersion) $("refresh").disabled = false;
  }
}

function renderControls() {
  if (!data) return;
  $("search").value = view.query;
  $("params-min").value = view.minParameters;
  $("params-max").value = view.maxParameters;
  $("measured").checked = view.measured;
  $("logic").value = view.logic;
  for (const mode of ["matrix", "seed"]) $(mode + "-mode").setAttribute("aria-pressed", view.mode === mode);
  renderFacets();
  renderRules();
  renderColumnPicker();
  renderOverview();
}

function renderOverview() {
  const settings = data.settings;
  const completed = data.progress.reduce((sum, row) => sum + row.completed, 0);
  const planned = data.progress.reduce((sum, row) => sum + row.planned, 0);
  $("experiment-name").textContent = experimentName(data.experiment);
  const compute = data.runtime.gpu || settings.device || "Device unrecorded";
  const coverage = settings.limit == null ? "Full datasets" : `Diagnostic cap ${settings.limit}`;
  $("protocol").textContent = `${coverage} · ${settings.epochs} epochs · ${data.seeds.length} planned seeds · ${compute}`;
  $("totals").textContent = `${completed.toLocaleString()} / ${planned.toLocaleString()} seed runs completed`;
  const latest = data.latest_completed;
  $("latest-completed").textContent = latest
    ? `Latest saved run: ${latest.dataset.toUpperCase()} seed ${latest.seed} at ${new Date(latest.updated_at * 1000).toLocaleTimeString()}`
    : "No completed seed runs yet.";
  $("latest-completed").title = latest?.model_id || "";
  $("coverage").replaceChildren(...data.progress.map(row => {
    const active = (view.facets.dataset || []).includes(row.dataset);
    const button = el("button", undefined, active ? "selected" : "");
    button.setAttribute("aria-pressed", active);
    button.title = `${row.dataset}: ${row.completed} of ${row.planned} planned seed runs completed`;
    const meter = el("meter");
    meter.max = row.planned || 1;
    meter.value = row.completed;
    meter.setAttribute("aria-label", button.title);
    button.append(el("strong", row.dataset),
      el("span", `${row.completed.toLocaleString()} / ${row.planned.toLocaleString()} runs`),
      el("span", `${row.measured.toLocaleString()} scored models`), meter);
    button.onclick = () => {
      view.facets.dataset = active ? [] : [row.dataset];
      view.rankDataset = row.dataset;
      renderFacets();
      renderOverview();
      applyFilters(true);
    };
    return button;
  }));
}

function renderFacets() {
  const previous = new Map([...$("facets").querySelectorAll("details")].map(node => [node.dataset.field, node.open]));
  const fields = view.mode === "seed" ? [...facetFields, "seed"] : facetFields;
  const options = field => field === "seed" ? data.seeds : [...new Set(rows[view.mode].map(row => row[field]))].sort(compare);
  $("facets").replaceChildren(...fields.map(field => {
    const selected = view.facets[field] || [];
    const detail = el("details");
    detail.dataset.field = field;
    detail.open = previous.get(field) ?? ["operator", "basis"].includes(field);
    const title = el("summary", name(field) + (selected.length ? ` (${selected.length})` : ""));
    const choices = el("div", undefined, "choices");
    for (const value of options(field)) {
      const label = el("label", undefined, "check");
      const input = el("input");
      input.type = "checkbox";
      input.checked = selected.includes(value);
      input.onchange = () => {
        const active = new Set(view.facets[field] || []);
        if (input.checked) active.add(value);
        else active.delete(value);
        view.facets[field] = [...active];
        title.textContent = name(field) + (active.size ? ` (${active.size})` : "");
        if (field === "dataset") renderOverview();
        applyFilters(true);
      };
      label.append(input, document.createTextNode(display(field, value)));
      choices.append(label);
    }
    detail.append(title, choices);
    return detail;
  }));
}

function renderRules() {
  const fields = availableFields[view.mode];
  $("rules").replaceChildren(...view.rules.map((rule, index) => {
    const box = el("div", undefined, "rule");
    const field = el("select");
    const operation = el("select");
    const input = el("input");
    const remove = el("button", "Remove rule", "quiet");
    field.setAttribute("aria-label", `Rule ${index + 1} field`);
    operation.setAttribute("aria-label", `Rule ${index + 1} operator`);
    input.setAttribute("aria-label", `Rule ${index + 1} value`);
    menu(field, [...new Set([...fields, rule.field])].map(key => [key, name(key)]), rule.field);
    menu(operation, operators, rule.op);
    input.placeholder = scoreFields.has(rule.field) ? "Decimal value" : "Filter value";
    input.value = rule.value;
    input.hidden = ["missing", "present"].includes(rule.op);
    field.onchange = () => {
      rule.field = field.value;
      input.placeholder = scoreFields.has(rule.field) ? "Decimal value" : "Filter value";
      applyFilters(true);
    };
    operation.onchange = () => {
      rule.op = operation.value;
      input.hidden = ["missing", "present"].includes(rule.op);
      applyFilters(true);
    };
    input.oninput = () => { rule.value = input.value; applyFilters(true); };
    remove.onclick = () => {
      view.rules.splice(index, 1);
      renderRules();
      $("add-rule").focus();
      applyFilters(true);
    };
    box.append(field, operation, input, remove);
    return box;
  }));
}

function ruleMatches(row, rule) {
  const value = row[rule.field];
  if (rule.op === "missing") return value == null;
  if (rule.op === "present") return value != null;
  if (value == null) return false;
  const expected = rule.value.trim().toLowerCase();
  const shown = display(rule.field, value).toLowerCase();
  const raw = String(value).toLowerCase();
  const eq = typeof value === "number" ? value === Number(expected) : raw === expected || shown === expected;
  if (rule.op === "eq") return eq;
  if (rule.op === "neq") return !eq;
  if (rule.op === "contains") return raw.includes(expected) || shown.includes(expected);
  if (rule.op === "gte") return typeof value === "number" && value >= Number(expected);
  if (rule.op === "lte") return typeof value === "number" && value <= Number(expected);
  return false;
}

function applyFilters(resetPage = false) {
  if (!data) return;
  if (resetPage) page = 0;
  const rules = view.rules.filter(rule => availableFields[view.mode].includes(rule.field)
    && (rule.value.trim() || ["missing", "present"].includes(rule.op)));
  const facets = Object.entries(view.facets).filter(([key, values]) => values.length && (key !== "seed" || view.mode === "seed"));
  const query = view.query.trim().toLowerCase();
  const minimum = view.minParameters === "" ? null : Number(view.minParameters);
  const maximum = view.maxParameters === "" ? null : Number(view.maxParameters);
  const hasRange = minimum !== null || maximum !== null;
  const invalidRange = (minimum !== null && (!Number.isSafeInteger(minimum) || minimum < 0))
    || (maximum !== null && (!Number.isSafeInteger(maximum) || maximum < 0))
    || (minimum !== null && maximum !== null && minimum > maximum);
  $("parameter-hint").textContent = invalidRange ? "Enter whole numbers with min no greater than max."
    : hasRange ? "Only results with a recorded count match." : "";
  filtered = rows[view.mode].filter(row => {
    if (view.measured && row.validation_score == null) return false;
    if (invalidRange || (hasRange && (row.parameters == null
      || (minimum !== null && row.parameters < minimum)
      || (maximum !== null && row.parameters > maximum)))) return false;
    if (query && !`${row.dataset} ${row.model_id}`.includes(query)) return false;
    if (!facets.every(([field, values]) => values.includes(row[field]))) return false;
    if (!rules.length) return true;
    return view.logic === "all" ? rules.every(rule => ruleMatches(row, rule)) : rules.some(rule => ruleMatches(row, rule));
  });
  const { field, direction } = view.sort;
  filtered.sort((a, b) => {
    if (scoreFields.has(field) && a.dataset !== b.dataset) return compare(a.dataset, b.dataset);
    return compare(a[field], b[field]) * (a[field] == null || b[field] == null ? 1 : direction)
      || compare(a.model_id, b.model_id) || compare(a.seed, b.seed);
  });
  renderTable();
  renderRanking();
}

function modelButton(row, text = row.model_id) {
  const button = el("button", text, "model-button");
  button.title = row.model_id;
  button.onclick = () => inspect(row);
  return button;
}

function renderRanking() {
  const active = view.facets.dataset || [];
  const choices = data.progress.filter(row => !active.length || active.includes(row.dataset));
  const preferred = choices.find(row => row.dataset === view.rankDataset) ||
    choices.find(row => filtered.some(candidate => candidate.dataset === row.dataset && candidate.validation_score != null)) || choices[0];
  menu($("rank-dataset"), choices.map(row => [row.dataset, row.dataset]), preferred?.dataset);
  const seedChoices = data.seeds.map(seed => [String(seed), `Seed ${seed}`]);
  if (view.mode === "matrix") seedChoices.push(["all", "All planned seeds"]);
  menu($("rank-seeds"), seedChoices, view.rankSeeds);
  const selected = $("rank-seeds").value;
  const expected = selected === "all" ? data.seeds : [Number(selected)];
  const chart = $("ranking");
  const direction = preferred?.metric === "mae" ? 1 : -1;
  const top = filtered.filter(row => row.dataset === preferred?.dataset).flatMap(row => {
    const scores = view.mode === "matrix" ? expected.map(seed =>
      row.seeds.find(record => record.seed === seed)?.validation_score) : [
      row.seed === expected[0] ? row.validation_score : null,
    ];
    if (!scores.length || scores.some(score => !Number.isFinite(score))) return [];
    return [{ ...row, rankScore: scores.reduce((sum, score) => sum + score, 0) / scores.length }];
  }).sort((a, b) => direction * (a.rankScore - b.rankScore)).slice(0, 5);
  const unit = display("metric", preferred?.metric);
  $("ranking-caption").textContent = `Validation ${unit} · ${direction === 1 ? "Lower is better" : "Higher is better"} · ${selected === "all" ? "Requires every planned seed" : `Seed ${selected}`}`;
  if (!top.length) {
    const message = selected === "all"
      ? "No matching configuration has a validation score on every planned seed yet. Choose one seed to see its progress."
      : "No validation scores match these filters for this dataset and seed.";
    chart.replaceChildren(el("p", message, "empty"));
    return;
  }
  const scale = direction === -1 ? 1 : Math.max(...top.map(row => row.rankScore), Number.EPSILON);
  chart.replaceChildren(...top.map(row => {
    const entry = el("div", undefined, "rank-row");
    const track = el("div", undefined, "rank-track");
    const bar = el("div", undefined, "rank-bar");
    bar.style.width = Math.max(0, Math.min(100, row.rankScore / scale * 100)) + "%";
    track.setAttribute("aria-hidden", "true");
    track.append(bar);
    const tag = `${display("operator", row.operator)} / ${display("basis", row.basis)}`;
    const stages = `Pre ${display("preprocessing", row.preprocessing)}, message ${display("message", row.message)}, update ${display("update", row.update)}, head ${display("decision", row.decision)}`;
    const suffix = selected === "all" ? ` / ${expected.length} validation seeds` : ` / Seed ${selected}`;
    const label = el("div");
    label.append(modelButton(row, tag + suffix), el("div", stages, "rank-stages"));
    entry.append(label, track, el("strong", display("validation_score", row.rankScore)));
    return entry;
  }));
}

function renderColumnPicker() {
  $("column-list").replaceChildren(...availableFields[view.mode].map(field => {
    const label = el("label", undefined, "check");
    const input = el("input");
    input.type = "checkbox";
    input.checked = view.columns[view.mode].includes(field);
    input.disabled = field === "model_id";
    input.onchange = () => {
      const columns = view.columns[view.mode];
      view.columns[view.mode] = input.checked ? [...columns, field] : columns.filter(key => key !== field);
      renderTable();
    };
    label.append(input, document.createTextNode(name(field)));
    return label;
  }));
}

function renderTable() {
  const fields = view.columns[view.mode];
  const header = el("tr");
  for (const field of fields) {
    const cell = el("th");
    cell.scope = "col";
    const current = view.sort.field === field;
    cell.setAttribute("aria-sort", current ? (view.sort.direction > 0 ? "ascending" : "descending") : "none");
    const button = el("button", name(field) + (current ? (view.sort.direction > 0 ? " ↑" : " ↓") : ""));
    button.onclick = () => {
      view.sort = { field, direction: current ? -view.sort.direction : 1 };
      applyFilters(true);
      $("thead").querySelectorAll("button")[fields.indexOf(field)].focus();
    };
    cell.append(button);
    header.append(cell);
  }
  $("thead").replaceChildren(header);
  const pages = Math.max(1, Math.ceil(filtered.length / pageSize));
  page = Math.min(pages - 1, page);
  const shown = filtered.slice(page * pageSize, (page + 1) * pageSize);
  $("tbody").replaceChildren(...shown.map(row => {
    const tr = el("tr");
    for (const field of fields) {
      const cell = el("td");
      if (field === "model_id") cell.append(modelButton(row));
      else if (field === "status") cell.append(el("span", display(field, row[field]), "status status-" + row[field]));
      else if (field === "runs_completed") cell.textContent = `${row.runs_completed} / ${row.runs_expected}`;
      else {
        cell.textContent = display(field, row[field]);
        if (scoreFields.has(field)) {
          cell.className = "score-" + row.metric;
          cell.title = display("metric", row.metric);
        }
      }
      tr.append(cell);
    }
    return tr;
  }));
  const total = rows[view.mode].length.toLocaleString();
  const range = shown.length ? `${page * pageSize + 1}–${page * pageSize + shown.length} of ${filtered.length.toLocaleString()} matches`
    : "No matching rows. Clear filters or turn off Scored validation only.";
  const unit = view.mode === "matrix" ? "planned configuration rows" : "saved seed records";
  $("result-count").textContent = `${range} · ${total} ${unit}`;
  $("page-number").textContent = `Page ${page + 1} of ${pages}`;
  $("prev").disabled = page === 0;
  $("next").disabled = page >= pages - 1;
  $("export").disabled = !filtered.length;
}

function table(headings, values) {
  const result = el("table");
  const header = el("tr");
  for (const title of headings) header.append(el("th", title));
  const head = el("thead");
  const body = el("tbody");
  head.append(header);
  for (const row of values) {
    const tr = el("tr");
    for (const value of row) tr.append(el("td", value));
    body.append(tr);
  }
  result.append(head, body);
  const wrapper = el("div", undefined, "detail-table");
  wrapper.append(result);
  return wrapper;
}

function section(title) {
  const result = el("section", undefined, "inspection");
  result.append(el("h3", title));
  return result;
}

function description(entries) {
  const list = el("dl");
  for (const [key, value] of entries) list.append(el("dt", key), el("dd", value));
  return list;
}

function svg(tag, attributes, text) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
  if (text !== undefined) node.textContent = text;
  return node;
}

function historyPlot(history, best, metric) {
  const points = history.filter(row => Number.isFinite(row.validation_score));
  if (!points.length) return el("p", "No defined validation scores were recorded.");
  const start = history[0].epoch, end = history.at(-1).epoch;
  const values = points.map(point => point.validation_score);
  const bottom = Math.min(...values), top = Math.max(...values);
  const x = epoch => start === end ? 355 : 70 + (epoch - start) / (end - start) * 570;
  const y = value => bottom === top ? 76 : 132 - (value - bottom) / (top - bottom) * 112;
  const plot = svg("svg", { viewBox: "0 0 670 162", class: "history", role: "img",
    "aria-label": `Validation ${display("metric", metric)} by epoch. Selected epoch ${best ?? "unknown"}.` });
  for (const value of new Set([bottom, (bottom + top) / 2, top])) {
    const dy = y(value);
    plot.append(svg("line", { x1: 70, x2: 640, y1: dy, y2: dy }),
      svg("text", { x: 65, y: dy + 4, "text-anchor": "end" }, display("test_score", value)));
  }
  for (const epoch of new Set([start, end])) plot.append(svg("text", { x: x(epoch), y: 151, "text-anchor": "middle" }, `Epoch ${epoch}`));
  if (Number.isFinite(best)) plot.append(svg("line", { x1: x(best), x2: x(best), y1: 14, y2: 134, "stroke-dasharray": 4 }));
  let drawing = false;
  const path = history.map(row => {
    if (!Number.isFinite(row.validation_score)) { drawing = false; return ""; }
    const command = drawing ? "L" : "M";
    drawing = true;
    return `${command}${x(row.epoch)},${y(row.validation_score)}`;
  }).join(" ");
  plot.append(svg("path", { d: path, fill: "none", stroke: "#006d68", "stroke-width": 2 }));
  for (const point of points) {
    const dot = svg("circle", { cx: x(point.epoch), cy: y(point.validation_score), r: point.epoch === best ? 5 : 2, fill: point.epoch === best ? "#a24664" : "#006d68" });
    dot.append(svg("title", {}, `Epoch ${point.epoch}: ${display("test_score", point.validation_score)}`));
    plot.append(dot);
  }
  return plot;
}

async function loadSeed(row, seed, target) {
  const current = ++inspectVersion;
  target.replaceChildren(el("p", "Loading saved seed details…"));
  try {
    const record = await api("seed", { experiment: data.experiment, dataset: row.dataset, model: row.model_id, seed });
    if (current !== inspectVersion) return;
    const values = section(`Seed ${seed}`);
    const runtime = record.runtime_environment || {};
    values.append(description([
      ["Status", display("status", record.status === "completed" && record.validation?.score == null ? "completed_undefined_metric" : record.status)],
      ["Test score", record.test?.status === "withheld" ? "Withheld until confirmation" : display("test_score", record.test?.score)],
      ["Validation score", display("validation_score", record.validation?.score)],
      ["Validation loss at best epoch", display("loss", record.validation?.loss)],
      ["Selection metric", display("selection_metric", record.selection_metric)],
      ["Flagged validation tasks", display("validation_flagged_tasks", record.validation?.near_constant_tasks
        ? new Set([...record.validation.near_constant_tasks, ...record.validation.layout_sensitive_tasks]).size : null)],
      ["Best epoch / epochs run", `${record.best_epoch ?? "—"} / ${record.epochs_executed ?? "—"}`],
      ["Duration (s)", display("seconds", record.seconds)],
      ["Trainable parameters", display("parameters", record.parameters)],
      ["Runtime", [runtime.device, runtime.gpu, runtime.torch].filter(Boolean).join(" · ") || "—"],
      ["Checkpoint on disk", record.best_checkpoint || "—"],
    ]));
    if (record.error) values.append(el("p", record.error, "empty"));
    target.replaceChildren(values);
    if (record.history?.length) {
      const history = section("Validation score by epoch");
      history.append(historyPlot(record.history, record.best_epoch, row.metric));
      target.append(history);
    }
    const count = Math.max(record.validation?.per_task?.length || 0, record.test?.per_task?.length || 0);
    if (count) {
      const tasks = section("Target scores");
      tasks.append(table(["Target", "Validation", "Test"], Array.from({ length: count }, (_, index) => [
        record.targets[index] || `Target ${index + 1}`,
        display("validation_score", record.validation?.per_task?.[index]),
        display("test_score", record.test?.per_task?.[index]),
      ])));
      target.append(tasks);
    }
  } catch (error) {
    if (current === inspectVersion) target.replaceChildren(el("p", error.message, "empty"));
  }
}

function inspect(row) {
  $("inspect-dataset").textContent = `${data.experiment} / ${row.dataset} / ${display("metric", row.metric)}`;
  $("inspect-title").textContent = row.model_id;
  const architecture = section("Architecture and coverage");
  const info = data.inventory.find(dataset => dataset.dataset === row.dataset);
  architecture.append(description([
    ...["preprocessing", "operator", "message", "update", "decision", "basis"].map(field => [name(field), display(field, row[field])]),
    ["Completed / planned seeds", `${row.runs_completed} / ${row.runs_expected}`],
    ["Scored seeds", String(row.scored_seeds)],
    ["Trainable parameters", display("parameters", row.parameters)],
    ["Dataset rows / targets", `${info?.rows?.toLocaleString() ?? "—"} / ${info?.tasks ?? "—"}`],
    ["Dataset coverage", data.settings.limit == null ? "Full dataset" : `Diagnostic cap of ${data.settings.limit}`],
  ]));
  const content = $("inspect-content");
  content.replaceChildren(architecture);
  if (row.seeds.length) {
    const chooser = el("label", "Saved seed", "field");
    const select = el("select");
    menu(select, row.seeds.map(item => [item.seed, `Seed ${item.seed} / ${display("status", item.status)}`]), row.seed);
    chooser.append(select);
    const target = el("div", undefined, "inspection");
    content.append(chooser, target);
    select.onchange = () => loadSeed(row, select.value, target);
    loadSeed(row, select.value, target);
  } else content.append(el("p", "This configuration has no saved seed results.", "empty"));
  const paper = section("Published reference scores");
  const references = data.references.filter(ref => ref.dataset === row.dataset && ref.metric === row.metric);
  if (references.length) {
    paper.append(el("p", "Context only. Local features, split IDs, training budgets and target units may differ from the paper."));
    paper.append(table(["Paper model", "Table", "Mean", "Std", "Status"], references.map(ref => [
      ref.paper_model, ref.table, display("test_score", ref.mean), display("test_std", ref.std), ref.status,
    ])));
  } else paper.append(el("p", "No matching supervised paper reference is available."));
  content.append(paper);
  $("inspect").showModal();
}

function exportCsv() {
  const fields = availableFields[view.mode];
  const cell = value => {
    let text = value == null ? "" : String(value);
    if (typeof value === "string" && /^[\s]*[=+@\-]/.test(text)) text = "'" + text;
    return '"' + text.replaceAll('"', '""') + '"';
  };
  const lines = [["experiment", ...fields].join(","), ...filtered.map(row =>
    [data.experiment, ...fields.map(field => row[field])].map(cell).join(","))];
  const url = URL.createObjectURL(new Blob([lines.join("\r\n")], { type: "text/csv;charset=utf-8" }));
  const link = el("a");
  link.href = url;
  link.download = data.experiment + "-" + view.mode + ".csv";
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

$("experiment").onchange = () => { renderPresets(); loadExperiment($("experiment").value, true); };
$("refresh").onclick = () => discover(true);
$("reset").onclick = () => { view = newView(); renderPresets(); renderControls(); applyFilters(true); };
$("search").oninput = () => { view.query = $("search").value; applyFilters(true); };
for (const [id, field] of [["params-min", "minParameters"], ["params-max", "maxParameters"]]) {
  $(id).oninput = () => { view[field] = $(id).value; applyFilters(true); };
}
$("measured").onchange = () => { view.measured = $("measured").checked; applyFilters(true); };
$("logic").onchange = () => { view.logic = $("logic").value; applyFilters(true); };
$("rank-dataset").onchange = () => { view.rankDataset = $("rank-dataset").value; renderRanking(); };
$("rank-seeds").onchange = () => { view.rankSeeds = $("rank-seeds").value; renderRanking(); };
$("add-rule").onclick = () => {
  if (!data) return;
  view.rules.push({ field: "validation_score", op: "gte", value: "" });
  renderRules();
  $("rules").lastElementChild.querySelector("select").focus();
};
for (const mode of ["matrix", "seed"]) $(mode + "-mode").onclick = () => {
  if (!data) return;
  view.mode = mode;
  if (!availableFields[mode].includes(view.sort.field)) view.sort = { field: "dataset", direction: 1 };
  renderControls();
  applyFilters(true);
};
$("prev").onclick = () => { if (page > 0) page--; renderTable(); };
$("next").onclick = () => { page++; renderTable(); };
$("export").onclick = () => { if (filtered.length) exportCsv(); };
$("inspect").onclose = () => { inspectVersion++; };
$("preset-form").onsubmit = event => {
  event.preventDefault();
  const title = $("preset-name").value.trim();
  if (!title || !data) return;
  presets = [...presets.filter(item => item.name !== title),
    { name: title, experiment: data.experiment, view: structuredClone(view) }];
  savePresets();
  renderPresets(title);
  $("preset-name").value = "";
};
$("presets").onchange = async () => {
  const saved = presets.find(item => item.name === $("presets").value);
  $("delete-preset").hidden = !saved;
  if (!saved) return;
  if (data?.experiment !== saved.experiment) {
    if (![...$("experiment").options].some(option => option.value === saved.experiment)) {
      $("notice").textContent = "The experiment for this saved view is not available.";
      return;
    }
    $("experiment").value = saved.experiment;
    await loadExperiment(saved.experiment);
    if (data?.experiment !== saved.experiment) return;
  }
  view = { ...newView(), ...structuredClone(saved.view) };
  renderControls();
  applyFilters(true);
};
$("delete-preset").onclick = () => {
  presets = presets.filter(item => item.name !== $("presets").value);
  savePresets();
  renderPresets();
};

async function discover(refresh = false) {
  try {
    const experiments = await api("experiments");
    if (!experiments.length) {
      $("notice").textContent = "No experiment folders with plan.json were found in the reports directory.";
      return;
    }
    const experiment = refresh && experiments.includes($("experiment").value) ? $("experiment").value
      : ["gpu_parent_validation_v2", "gpu_200_epoch_plan"].find(name => experiments.includes(name)) || experiments[0];
    menu($("experiment"), experiments.map(value => [value, experimentName(value)]), experiment);
    await loadExperiment(experiment, refresh && data?.experiment !== experiment);
  } catch (error) {
    $("notice").textContent = "Could not load reports. " + error.message;
  }
}

renderPresets();
discover();
function refreshVisibleResults() {
  if (!document.hidden && !$("refresh").disabled && data) {
    loadExperiment(data.experiment, false, true);
  }
}
setInterval(refreshVisibleResults, 30_000);
document.addEventListener("visibilitychange", refreshVisibleResults);
window.addEventListener("focus", refreshVisibleResults);
