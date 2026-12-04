// Main thread: worker plumbing, folder loading, tab flow.
import { $, state } from "./state.js";
import { initPlotStyle } from "./plotstyle.js";
import { initBatch, refreshBatch } from "./batch.js";
import { initParamsLoad } from "./paramsload.js";
import { initSave } from "./save.js";
import { initFeedback } from "./feedback.js";
import { currentTab, initTabs, setTabEnabled, showTab } from "./tabs.js";
import { setBusy, withBusy } from "./busy.js";
import { applyKind } from "./kinds.js";
import { initRaw, renderRaw } from "./raw.js";
import { initProcess, initProcessDefaults, initT2dDefaults, processFailed, setProgress, setRunning } from "./process.js";
import { initResults, renderResults } from "./results.js";
import { handleReply } from "./rpc.js";
import { initProvenance, refreshProvenance } from "./provenance.js";
import { initUncertainty, renderUncertainty, resetUncertainty, runUncertainty } from "./uncertainty.js";

// ── worker ────────────────────────────────────────────────────────────────
setBusy("Starting Python (the first visit downloads about 30 MB; later visits are cached)…");
let worker;
const onWorkerMessage = (e) => {
  const m = e.data;
  if (m.type === "status") { $("status").textContent = m.text; if (!state.ready || state.running) setBusy(m.text); }
  else if (m.type === "ready") {
    state.ready = true;
    $("status").textContent = "Python ready.";
    setBusy(null);
    if (state.pending) { sendLoad(state.pending); state.pending = null; }
  } else if (m.type === "loaded") {
    state.result = m.result;
    $("status").textContent = "Python ready.";
    if (state.restoring) {                                   // after Stop: the dataset is back, the form keeps what the user typed
      state.restoring = false;
      setBusy(null);
      const msg = $("process-msg");
      msg.textContent = "Stopped. Python was restarted; your data and settings are still here.";
      msg.className = "message warn"; msg.hidden = false;
      return;
    }
    expandRecords(m.result);
    showResult(m.result);
    const tag = $("dataset-banner-format");
    tag.textContent = m.result.source_format === "tecmag" ? "Tecmag" : "Kea";           // detected from the files, not chosen
    tag.hidden = false;
    updateRecordNav();
    setBusy(null);
    if (currentTab() === "raw" && m.result.supported) withBusy("Drawing the raw-data plots…", renderRaw);      // stepped to another dataset from the Raw data tab
  } else if (m.type === "reply") {
    handleReply(m);
  } else if (m.type === "progress") {
    setProgress(m.done, m.total);
  } else if (m.type === "processed") {
    state.results = m.result;
    setBusy(null);
    setRunning(false, "Done.");
    setTabEnabled("results", true);
    resetUncertainty();
    refreshProvenance();
    showTab("results");
    runUncertainty();                       // MCMC / bootstrap, if requested in Advanced settings (asks first)
  } else if (m.type === "error") {
    $("status").textContent = "Python ready.";
    if (state.running) processFailed(m.text);
    else showMessage("Error: " + m.text, "error");
    setBusy(null);
  }
};

function startWorker() {
  worker = new Worker("worker.js");
  state.worker = worker;
  worker.onmessage = onWorkerMessage;
  worker.postMessage({ type: "init" });
}

// Stop a long solve: the only way to interrupt Python is to start a fresh interpreter, then reload the dataset that was open.
function restartPython() {
  worker.terminate();
  state.ready = false;
  state.restoring = true;
  state.pending = state.lastPayload;                       // sent again as soon as the new Python is ready
  setRunning(false, "");
  setBusy("Stopped. Restarting Python; your data and settings stay…");
  startWorker();
}

startWorker();

function sendLoad(payload) {
  state.lastPayload = { files: Object.fromEntries(Object.entries(payload.files).map(([k, v]) => [k, v.slice(0)])), timestampMs: payload.timestampMs, record: payload.record, sequence: payload.sequence };   // the transfer below empties the originals
  $("status").textContent = "Reading data…";
  setBusy("Reading and phasing the data…");
  worker.postMessage(
    { type: "load", files: payload.files, timestampMs: payload.timestampMs, record: payload.record, sequence: payload.sequence },
    Object.values(payload.files)
  );
}

// ── folder abstraction: Dir = { name, list() -> {files:[{name,getFile}], dirs:[Dir]} } ──
function dirFromHandle(h) {
  return {
    name: h.name, handle: h,
    async list() {
      const files = [], dirs = [];
      for await (const [name, child] of h.entries()) {
        if (child.kind === "file") files.push({ name, getFile: () => child.getFile() });
        else dirs.push(dirFromHandle(child));
      }
      return { files, dirs };
    },
  };
}

function dirFromEntry(entry) {
  return {
    name: entry.name,
    async list() {
      const reader = entry.createReader(), all = [];
      for (;;) {   // readEntries returns results in batches
        const batch = await new Promise((res, rej) => reader.readEntries(res, rej));
        if (!batch.length) break;
        all.push(...batch);
      }
      const files = [], dirs = [];
      for (const c of all) {
        if (c.isFile) files.push({ name: c.name, getFile: () => new Promise((res, rej) => c.file(res, rej)) });
        else dirs.push(dirFromEntry(c));
      }
      return { files, dirs };
    },
  };
}

function dirFromFileList(fileList) {   // <input webkitdirectory> fallback
  const build = (name, items, depth) => {
    const files = [], sub = new Map();
    for (const f of items) {
      const parts = f.webkitRelativePath.split("/").slice(depth + 1);
      if (parts.length === 1) files.push({ name: parts[0], getFile: async () => f });
      else if (!sub.has(parts[0])) sub.set(parts[0], [f]); else sub.get(parts[0]).push(f);
    }
    return {
      name,
      async list() { return { files, dirs: [...sub].map(([n, fs]) => build(n, fs, depth + 1)) }; },
    };
  };
  const arr = [...fileList];
  return build(arr[0].webkitRelativePath.split("/")[0], arr, 0);
}

// A folder of loose files (what dropping or choosing .tnt files gives); no folder handle, so results come as a zip.
function dirFromFiles(name, fileObjects) {
  return { name, async list() { return { files: fileObjects.map((f) => ({ name: f.name, getFile: async () => f })), dirs: [] }; } };
}

const isTnt = (f) => /\.tnt$/i.test(f.name);

// Find every dataset (up to maxDepth below `dir`): each folder that directly contains acqu.par (Kea), and each .tnt file (Tecmag) in a folder that does not.
async function findDatasets(dir, prefix = "", depth = 0, maxDepth = 3) {
  const { files, dirs } = await dir.list();
  const here = [];
  if (files.some((f) => f.name === "acqu.par")) here.push({ label: prefix || dir.name, dir, files });
  else for (const f of files.filter(isTnt)) here.push({ label: (prefix || dir.name) + "/" + f.name, dir, files: [f], tnt: f });
  if (depth < maxDepth) {
    for (const d of dirs) here.push(...await findDatasets(d, (prefix || dir.name) + "/" + d.name, depth + 1, maxDepth));
  }
  return here;
}

const byLabel = (a, b) => a.label.localeCompare(b.label, undefined, { numeric: true });

// ── loading ───────────────────────────────────────────────────────────────
let datasets = [];

// The name of the open dataset: in the Parameters heading and under the tab bar, so it is visible on every tab.
function setDatasetName(text) {
  $("folder-name").textContent = text;
  $("dataset-banner-name").textContent = text;
  $("dataset-banner").hidden = !text;
}

// Arrows on the Raw data tab step through the loaded datasets (the records of an arrayed file, or the datasets of a folder); the one left open is the one the Process tab uses.
function updateRecordNav() {
  const n = datasets.length, i = state.datasetIndex ?? 0;
  $("record-nav").hidden = n < 2;
  if (n < 2) return;
  $("rec-label").textContent = `${i + 1} of ${n}: ${datasets[i].label}`;
  $("rec-prev").disabled = i <= 0;
  $("rec-next").disabled = i >= n - 1;
  $("dataset-select").value = i;
}

function stepDataset(delta) {
  const j = (state.datasetIndex ?? 0) + delta;
  if (j >= 0 && j < datasets.length) openDataset(j);
}
$("rec-prev").addEventListener("click", () => stepDataset(-1));
$("rec-next").addEventListener("click", () => stepDataset(1));

function resetSections() {
  hideMessage();
  setDatasetName("");
  $("params-section").hidden = true;
  state.result = state.results = null;
  state.provenance = null;
  $("prov-details").hidden = true;
  resetUncertainty();
  for (const t of ["raw", "process", "results", "batch"]) setTabEnabled(t, false);
  showTab("load");
}

async function openFolder(dir) {
  resetSections();
  state.dirHandle = dir.handle || null;
  setBusy("Looking for datasets in the folder…");
  try {
    datasets = (await findDatasets(dir)).sort(byLabel);
    state.datasets = datasets;
  } catch (err) {
    setBusy(null);
    return showMessage("Could not read that folder: " + err.message, "error");
  }
  if (!datasets.length) {
    setBusy(null);
    return showMessage("No acqu.par (Kea) or .tnt file (Tecmag) found in that folder or the folders inside it. Is it a data folder?", "warn");
  }
  const sel = $("dataset-select");
  sel.replaceChildren(...datasets.map((d, i) => Object.assign(document.createElement("option"), { value: i, textContent: d.label })));
  $("chooser").hidden = datasets.length === 1;
  await openDataset(0);
}

const DATA_FILES = ["acqu.par", "data.2d", "data.dat", "data2D_Cp.2d", "data2D.dat", "DiffAxis.dat", "T2Axis.dat"];

// The files of one dataset, and when the data were written (the main data file of whichever sequence this is).
async function readDatasetFiles(ds) {
  const files = {}, written = {};
  if (ds.tnt) {                                           // Tecmag: the one .tnt file is the dataset (its experiment date is read from inside it)
    const file = await ds.tnt.getFile();
    return { files: { [ds.tnt.name]: await file.arrayBuffer() }, timestampMs: file.lastModified };
  }
  for (const name of DATA_FILES) {
    const entry = ds.files.find((f) => f.name === name);
    if (!entry) continue;
    const file = await entry.getFile();
    files[name] = await file.arrayBuffer();
    written[name] = file.lastModified;
  }
  let profilesWritten = null;                              // a profiles scan (CPMGFast): <name>.2d next to <name>-position.1d
  for (const pos of ds.files.filter((f) => f.name.endsWith("-position.1d"))) {
    const data = ds.files.find((f) => f.name === pos.name.slice(0, -"-position.1d".length) + ".2d");
    if (!data) continue;
    for (const entry of [pos, data]) {
      const file = await entry.getFile();
      files[entry.name] = await file.arrayBuffer();
      if (entry === data) profilesWritten = file.lastModified;
    }
  }
  const timestampMs = written["data.2d"] ?? written["data2D_Cp.2d"] ?? written["data2D.dat"] ?? written["data.dat"] ?? profilesWritten;
  return { files, timestampMs };
}
state.readDatasetFiles = readDatasetFiles;

async function openDataset(i) {
  const ds = datasets[i];
  if (!ds) return;
  state.datasetIndex = i;
  hideMessage();
  state.results = null;                                    // results belong to the dataset that was processed
  resetUncertainty();
  setTabEnabled("results", false);
  updateRecordNav();
  setBusy("Reading the files from disk…");
  const { files, timestampMs } = await readDatasetFiles(ds);
  setDatasetName(ds.label);
  state.dataDir = ds.dir.handle || null;                 // where "Save to the data folder" writes (only with a real folder handle)
  document.dispatchEvent(new Event("datasetchange"));
  refreshBatch();
  const payload = { files, timestampMs, record: ds.record };
  if (state.ready) sendLoad(payload);
  else { state.pending = payload; $("status").textContent = "Python is still loading; your data will open as soon as it's ready."; }
}

// A Tecmag file with several echo trains (an arrayed CPMG, e.g. one per pulse power) is one dataset per record: once Python has read the file
// (record 1 is open), the dataset list is replaced by one entry per record, named by what the sequence says about each.
function expandRecords(r) {
  const i = state.datasetIndex, ds = datasets[i];
  if (!ds || !ds.tnt || ds.record !== undefined || !r.records || r.records.n < 2) return;
  datasets.splice(i, 1, ...r.records.labels.map((label, k) => ({ ...ds, record: k, label: `${ds.label} · ${label}` })));
  state.datasets = datasets;
  const sel = $("dataset-select");
  sel.replaceChildren(...datasets.map((d, j) => Object.assign(document.createElement("option"), { value: j, textContent: d.label })));
  sel.value = i;
  $("chooser").hidden = false;
  setDatasetName(datasets[i].label);
  updateRecordNav();
  refreshBatch();
}

$("dataset-select").addEventListener("change", (e) => openDataset(+e.target.value));

// ── bundled sample data ("Explore test data") ─────────────────────────────
let samples = [];

async function initSamples() {
  try {
    const r = await fetch("test_data/manifest.json", { cache: "no-store" });
    if (!r.ok) return;
    samples = await r.json();
  } catch { return; }
  if (!samples.length) return;
  const sel = $("sample-select");
  sel.replaceChildren(
    Object.assign(document.createElement("option"), { value: "", textContent: "Choose…" }),
    ...samples.map((s, i) => Object.assign(document.createElement("option"), { value: i, textContent: s.label }))
  );
  $("sample-btn").hidden = false;
}

$("sample-btn").addEventListener("click", () => {
  const p = $("sample-picker");
  p.hidden = !p.hidden;
  if (!p.hidden) $("sample-select").focus();
});

$("sample-select").addEventListener("change", async (e) => {
  if (e.target.value === "") return;
  const s = samples[+e.target.value];
  resetSections();
  $("chooser").hidden = true;
  datasets = state.datasets = [];
  state.dirHandle = state.dataDir = null;
  document.dispatchEvent(new Event("datasetchange"));
  try {
    const tntName = s.files.find((f) => /\.tnt$/i.test(f));
    if (tntName) {
      const r = await fetch(`${s.path}/${tntName}`);
      if (!r.ok) throw new Error(`${tntName}: HTTP ${r.status}`);
      const file = new File([await r.arrayBuffer()], tntName);
      const entry = { name: tntName, getFile: async () => file };
      datasets = state.datasets = [{ label: "sample: " + s.label, dir: { name: "samples" }, files: [entry], tnt: entry }];
      state.dirHandle = state.dataDir = null;
      $("dataset-select").replaceChildren(Object.assign(document.createElement("option"), { value: 0, textContent: datasets[0].label }));
      $("chooser").hidden = true;
      return openDataset(0);
    }
    const files = {};
    for (const name of s.files.filter((f) => f !== "data.1d")) {
      const r = await fetch(`${s.path}/${name}`);
      if (!r.ok) throw new Error(`${name}: HTTP ${r.status}`);
      files[name] = await r.arrayBuffer();
    }
    setDatasetName("sample: " + s.label);
    const payload = { files, timestampMs: null };
    if (state.ready) sendLoad(payload);
    else { state.pending = payload; $("status").textContent = "Python is still loading; the sample will open as soon as it's ready."; }
  } catch (err) {
    showMessage("Could not load the sample data: " + err.message, "error");
  }
});
initSamples();

// ── drop zone ─────────────────────────────────────────────────────────────
const drop = $("drop");
["dragenter", "dragover"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((t) => drop.addEventListener(t, () => drop.classList.remove("over")));
document.addEventListener("dragover", (e) => e.preventDefault());
document.addEventListener("drop", (e) => e.preventDefault());

function openLooseFiles(fileList) {
  const tnts = [...fileList].filter(isTnt);
  if (!tnts.length) return showMessage("Please drop a data folder, or Tecmag .tnt files.", "warn");
  return openFolder(dirFromFiles("dropped files", tnts));
}

drop.addEventListener("drop", async (e) => {
  e.preventDefault();
  const item = e.dataTransfer.items && e.dataTransfer.items[0];
  if (!item) return;
  const asEntry = item.webkitGetAsEntry ? item.webkitGetAsEntry() : null;       // looked up synchronously, before any await
  if (item.kind === "file" && !(asEntry && asEntry.isDirectory)) {                // files, not a folder
    const dropped = [...e.dataTransfer.files];
    if (dropped.length) return openLooseFiles(dropped);
  }
  // Both lookups must start synchronously, before any await.
  const handleP = item.getAsFileSystemHandle ? item.getAsFileSystemHandle() : null;
  const entry = item.webkitGetAsEntry ? item.webkitGetAsEntry() : null;
  try {
    const h = handleP ? await handleP : null;
    if (h && h.kind === "directory") return openFolder(dirFromHandle(h));
    if (entry && entry.isDirectory) return openFolder(dirFromEntry(entry));
  } catch (err) {
    return showMessage("Could not read the dropped item: " + err.message, "error");
  }
  showMessage("Please drop a data folder, or Tecmag .tnt files.", "warn");
});

async function browse() {
  if (window.showDirectoryPicker) {
    try { return openFolder(dirFromHandle(await window.showDirectoryPicker({ mode: "readwrite" }))); }
    catch (err) { if (err.name === "AbortError") return; throw err; }
  }
  const input = Object.assign(document.createElement("input"), { type: "file", webkitdirectory: true });
  input.onchange = () => input.files.length && openFolder(dirFromFileList(input.files));
  input.click();
}
drop.addEventListener("click", browse);
drop.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); browse(); } });

// ── messages ──────────────────────────────────────────────────────────────
function showMessage(text, kind = "") {
  const m = $("message");
  m.textContent = text; m.className = "message " + kind; m.hidden = false;
}
function hideMessage() { $("message").hidden = true; }

// ── a dataset has been read ───────────────────────────────────────────────
function fillTable(table, rows) {
  table.replaceChildren(...rows.map(([k, v]) => {
    const tr = document.createElement("tr");
    for (const t of [k, v]) tr.appendChild(Object.assign(document.createElement("td"), { textContent: t }));
    return tr;
  }));
}

// Some Kea software versions write no `experiment` entry in acqu.par: the sequence is then assumed (CPMG) and can be changed here.
function showSequencePicker(r) {
  const pick = $("sequence-pick");
  pick.hidden = !r.sequence_assumed;
  if (!r.sequence_assumed) return;
  $("sequence-select").replaceChildren(...r.sequence_choices.map((s) => Object.assign(document.createElement("option"), { value: s, textContent: s })));
  $("sequence-select").value = r.params_all.experiment;
}

$("sequence-select").addEventListener("change", (e) => {
  if (!state.lastPayload) return;
  const payload = { ...state.lastPayload, sequence: e.target.value };
  sendLoad(payload);                                       // the dataset is read again under the chosen sequence
});

function showResult(r) {
  refreshBatch();
  fillTable($("params"), r.display.map((x) => [x.label, x.value]));
  fillTable($("params-all"), Object.entries(r.params_all).sort().map(([k, v]) => [k, Array.isArray(v) ? `[${v.join(", ")}]` : String(v)]));
  $("params-section").hidden = false;
  const seq = r.params_all.experiment;
  $("analysis-line").textContent = r.analysis ? `Sequence “${seq}” → ${r.analysis} analysis${r.supported ? "" : " (not available yet)"}` : (seq ? `Sequence “${seq}”: no analysis available` : "");
  showSequencePicker(r);

  if (!r.supported) {
    return showMessage("This dataset cannot be analysed: " + r.reason + ". Its parameters are shown below.", "warn");
  }
  applyKind(r.kind);                                  // the sequence name decides which analysis the page offers
  if (r.warnings && r.warnings.length) showMessage("Check this dataset: " + r.warnings.join(" "), "warn");   // Tecmag: odd time stamp, echo layout notes
  if (r.kind === "t2d") {
    const idx = $("echo-idx");
    idx.max = r.raw.n_echoes - 1;
    idx.value = 0;
    initT2dDefaults(r);
    setTabEnabled("raw", true);
    setTabEnabled("process", true);
    return;
  }
  if (r.kind === "t1") {
    $("t1-amp-box").hidden = !r.raw.has_echoes;       // only data with an echo train per delay (Tecmag) can use the first echo alone
    $("t1-amplitude").value = "sum";
    setTabEnabled("raw", true);
    setTabEnabled("process", true);
    return;
  }
  const idx = $("echo-idx");
  idx.max = r.raw.n_echoes - 1;
  idx.value = 0;
  initProcessDefaults(r.raw);
  setTabEnabled("raw", true);
  setTabEnabled("process", true);
}

// ── tabs ──────────────────────────────────────────────────────────────────
initTabs((name) => {
  $("run-bar").hidden = name !== "process";
  // plots drawn while hidden have no width, so draw on show (with an indicator: big heat maps take a moment)
  if (name === "raw") withBusy("Drawing the raw-data plots…", renderRaw);
  if (name === "results") withBusy("Drawing the results…", renderResults);
});
initRaw();
initProcess();
initFeedback();
initResults();
initUncertainty();
initSave();
initParamsLoad();
initBatch(openDataset);
initPlotStyle(() => { if (state.result) renderRaw(); if (state.results) { renderResults(); renderUncertainty(); } });
$("busy-stop").addEventListener("click", restartPython);
initProvenance();
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => { renderRaw(); renderResults(); });
