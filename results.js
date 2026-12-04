// Results tab: spatial profile and per-position fits (FT mode), decay + fits, fit tables, ILT spectrum.
import { $, state } from "./state.js";
import { baseLayout, CFG, COLORS, ink, fmt, fmtCI as fmtCIplain, fmtCIWith, fmtPair, fmtSci, isOdd, okUnc, pct, sciGroup } from "./plotutil.js";
import { ILT_EQUATION, meDefinitions, meEquation } from "./equations.js";
import { renderT2d } from "./t2dview.js";

const LINKS = {
  RSS: "https://en.wikipedia.org/wiki/Residual_sum_of_squares",
  MSE: "https://en.wikipedia.org/wiki/Mean_squared_error",
  AIC: "https://en.wikipedia.org/wiki/Akaike_information_criterion",
  BIC: "https://en.wikipedia.org/wiki/Bayesian_information_criterion",
  CHI2: "https://en.wikipedia.org/wiki/Reduced_chi-squared_statistic",
  NRMSD: "https://en.wikipedia.org/wiki/Root-mean-square_deviation#Normalization",
};
const link = (text, href) => ({ text, href });
const d1 = (x) => (x === null || x === undefined ? "—" : x.toFixed(1));

// Rows for a (statistic, value, meaning) table; a statistic may be a link object.
function statTable(el, rows) {
  table(el, ["Statistic", "Value", "Meaning"], rows.map(([a, b, c]) => [a, b, c]));
  // table() writes plain text; turn the statistic cells into links where asked
  [...el.querySelectorAll("tr")].slice(1).forEach((tr, i) => {
    const stat = rows[i][3];
    if (stat) {
      const td = tr.firstChild;
      td.replaceChildren(Object.assign(document.createElement("a"), { textContent: rows[i][0], href: stat, target: "_blank", rel: "noopener noreferrer" }));
    }
  });
}

// headers: strings, or {text, href} for a link to an explanation
function table(el, headers, rows) {
  const mk = (tag, text) => Object.assign(document.createElement(tag), { textContent: text });
  const head = document.createElement("tr");
  headers.forEach((h) => {
    const th = mk("th", typeof h === "string" ? h : "");
    if (typeof h !== "string") {
      const a = Object.assign(document.createElement("a"), { textContent: h.text, href: h.href, target: "_blank", rel: "noopener noreferrer", title: "Open an explanation (new tab)" });
      th.appendChild(a);
    }
    head.appendChild(th);
  });
  el.replaceChildren(head, ...rows.map((r) => {
    const tr = document.createElement("tr");
    r.forEach((c) => tr.appendChild(mk("td", c)));
    return tr;
  }));
}

// error-bar arrays: missing or absurd (undetermined) uncertainties are not drawn
const bars = (se, v) => se.map((x, i) => (okUnc(v[i], x) ? x : 0));
// y-range from the typical values, so a few wildly large fits cannot squash the rest. Values within OUTLIER_FACTOR x the 90th percentile of |value|
// are typical; the axis covers those (with 0 and some headroom). Returns null when nothing is an outlier (leave autorange alone), else {range, outliers: [{i, k, v}]}.
const OUTLIER_FACTOR = 3;
function robustRange(rows) {
  const all = [];
  rows.forEach((row, k) => row.forEach((v, i) => { if (v !== null && Number.isFinite(v)) all.push({ i, k, v }); }));
  if (all.length < 8) return null;
  const mags = all.map((p) => Math.abs(p.v)).sort((a, b) => a - b);
  const ref = mags[Math.floor(0.9 * (mags.length - 1))];
  if (!(ref > 0)) return null;
  const typical = all.filter((p) => Math.abs(p.v) <= OUTLIER_FACTOR * ref), outliers = all.filter((p) => Math.abs(p.v) > OUTLIER_FACTOR * ref);
  if (!outliers.length) return null;
  const lo = Math.min(0, ...typical.map((p) => p.v)), hi = Math.max(0, ...typical.map((p) => p.v)), pad = 0.1 * (hi - lo || ref);
  return { range: [lo < 0 ? lo - pad : 0, hi + pad], outliers };
}
// triangles on the edge of the plot for the points that are off the scale (hover shows the true value), one trace for the lot
function offScaleTrace(rr, z, nameOf, colors) {
  const [lo, hi] = rr.range;
  return { x: rr.outliers.map((p) => z[p.i]), y: rr.outliers.map((p) => (p.v > 0 ? hi - 0.03 * (hi - lo) : lo + 0.03 * (hi - lo))), mode: "markers", showlegend: false,
    marker: { symbol: rr.outliers.map((p) => (p.v > 0 ? "triangle-up" : "triangle-down")), size: 9, color: rr.outliers.map((p) => colors[p.k % colors.length]), line: { width: 1, color: "#000" } },
    text: rr.outliers.map((p) => `${nameOf(p.k)} = ${fmtSci(p.v)} (off scale)`), hovertemplate: "%{text}<extra></extra>" };
}
const T2_AXIS = (linear) => (linear ? { type: "linear", tickformat: ".1e" } : { type: "log", tickformat: ".0e" });

// ── FT: profile and echo map ──────────────────────────────────────────────
function renderFt(r) {
  let rrp = null;
  $("ft-results").hidden = !r.ft;
  if (!r.ft) return;
  const f = r.ft, [w0, w1] = f.window, [v0, v1] = f.view || f.window;           // window: what is analysed; view: what is drawn (a profiles scan shows every measured position)
  const nuc = f.nucleus === "19F" ? "¹⁹F" : "¹H";
  $("ft-stats").textContent = f.profiles
    ? `CPMG at each of ${f.nfft} lift positions, step ${fmt(f.zf_step_um)} µm. z = 0 at the greatest depth of the scan (${fmt(f.z_origin_depth_um)} µm); +z is towards the magnet. ` +
      `Every measured position is shown; the ${f.n_positions_kept} with signal ≥ ${fmt(f.min_signal_pct)}% of the profile maximum are fitted (they span ${fmt(w0)} to ${fmt(w1)} µm).`
    : `${nuc} (γ/2π = ${f.gamma_mhz_per_t} MHz/T), G = ${f.G} T/m, zero-fill ×2^${f.zero_fill} → ${f.nfft} points, ` +
      `echo centre at point ${f.center_point}. Window ${fmt(w0)} to ${fmt(w1)} µm${f.window_auto ? " (automatic: profile > 10% of max)" : ""}.`;
  const base = baseLayout("Spatial profile", "z (µm)", "|Σ echoes| (arb.)");
  const prof = [{ x: f.z_um, y: f.profile, mode: "lines", name: "Σ echoes", line: { color: COLORS.blue } }];
  const mep = r.spatial && r.spatial.multiexp;
  if (f.profiles && mep) {                                                  // the T2-independent amount at each position: the fitted amplitude at t = 0, on its own axis
    prof.push({ x: mep.z_um, y: mep.total_amplitude, yaxis: "y2", mode: "lines+markers", name: "fitted amplitude (t = 0)", line: { color: COLORS.orange }, marker: { size: 6, color: COLORS.orange } });
    rrp = $("sp-hide-outliers").checked ? robustRange([mep.total_amplitude]) : null;      // a few unstable fits must not squash the axis (same rule as the spatial plots)
    if (rrp) prof.push({ ...offScaleTrace(rrp, mep.z_um, () => "fitted amplitude", [COLORS.orange]), yaxis: "y2" });
  }
  Plotly.react("plot-profile", prof, {
    ...base, showlegend: !!(f.profiles && mep),
    ...(f.profiles && mep ? { yaxis2: { overlaying: "y", side: "right", title: { text: "fitted amplitude (arb.)", font: { color: COLORS.orange } }, rangemode: "tozero", showgrid: false, ...(rrp ? { range: rrp.range, autorange: false } : {}) }, legend: { orientation: "h", y: -0.25 } } : {}),
    xaxis: f.profiles ? base.xaxis : { ...base.xaxis, range: [v0, v1] },    // the window set on the Process tab (a profiles scan: autorange, every position is in the data)
    shapes: [{ type: "rect", xref: "x", yref: "paper", x0: w0, x1: w1, y0: 0, y1: 1, fillcolor: COLORS.orange, opacity: 0.18, line: { width: 0 } }],
  }, CFG);
  const t = r.decay.t, h = f.heat;
  const base2 = baseLayout(f.profiles ? "Echo magnitude at each position" : "Echo magnitude after FT", "Echo time (s)", "z (µm)");
  Plotly.react("plot-ftmap", [{ type: "heatmap", z: h.mag, x: h.echo_idx.map((i) => t[i]), y: h.z_um, colorscale: "Viridis", colorbar: { title: "|S|" }, zsmooth: false }],
    { ...base2, yaxis: f.profiles ? { ...base2.yaxis, autorange: "reversed" } : { ...base2.yaxis, range: [v1, v0] } }, CFG);            // +z points down, toward the magnet
  $("ftmap-note").textContent = f.profiles ? `${f.nfft} lift positions, Δz = ${fmt(f.zf_step_um)} µm; + z is down.`
    : `Full zero-filled grid (${f.nfft} points, Δz = ${fmt(f.zf_step_um)} µm); natural resolution ${fmt(f.resolution_um)} µm; + z is down.`;
}

// ── FT: fits at every z position ──────────────────────────────────────────
function renderSpatial(r) {
  const sp = r.spatial;
  $("spatial-results").hidden = !sp;
  if (!sp) return;
  const f = r.ft, linear = $("sp-linear").checked;
  const [w0, w1] = f.window;
  // every spatial plot uses the window chosen on the Process tab (a profiles scan: the whole scan)
  const zl = (title, yt, extra = {}) => {
    const b = baseLayout(title, "z (µm)", yt, extra);
    return f.profiles ? b : { ...b, xaxis: { ...b.xaxis, range: [w0, w1] } };
  };
  const il0 = sp.ilt;
  $("spatial-stats").textContent =
    (sp.multiexp ? `Exponential fits: ${f.n_positions_kept} of ${f.n_positions} positions (every ${fmt(f.spacing_um)} µm${f.profiles ? ", the step of the scan" : f.spacing_auto ? ", the natural resolution" : ""}). ` : "") +
    (il0 ? `ILT: ${f.n_ilt_positions_kept} of ${f.n_ilt_positions} positions ${f.profiles ? "(every measured position)" : `on the zero-filled grid (every ${fmt(f.zf_step_um)} µm) so the map matches the other heat maps`}. ` : "") +
    `Positions with signal below ${fmt(f.min_signal_pct)}% of the profile maximum are not fitted (gaps). ` +
    `Positions closer than the ${f.profiles ? "resolution setting" : "natural resolution"} of ${fmt(f.resolution_um)} µm are not independent measurements.`;
  const t2 = baseLayout("", "z (µm)", "T₂ (s)").yaxis;

  const me = sp.multiexp;
  $("card-sp-t2").hidden = $("card-sp-amp").hidden = !me;
  if (me) {
    const z = me.z_um;
    const sym = me.flag.map((fl, i) => (fl || !me.ok[i] ? "circle-open" : "circle"));
    const palette = [COLORS.blue, COLORS.orange, COLORS.green, COLORS.purple];
    const label = (k) => (me.n === 1 ? "T₂" : `T₂,${k + 1}`);
    const traces = me.T2.map((row, k) => ({
      x: z, y: row, name: label(k), mode: "markers", marker: { color: palette[k], size: 7, symbol: sym },
      error_y: { type: "data", array: bars(me.T2_se[k], me.T2[k]), visible: true, thickness: 1, color: palette[k] },
    }));
    if (me.n > 1) traces.push({ x: z, y: me.mean_T2, name: "mean T₂", mode: "lines", line: { color: COLORS.grey, dash: "dot", width: 2 } });
    const rt = linear && $("sp-hide-outliers").checked ? robustRange(me.T2) : null;          // on the log axis an outlier costs little, so only the linear axis is rescaled
    const t2Layout = zl("T₂ vs position (multi-exponential)", "T₂ (s)", { yaxis: { ...t2, ...T2_AXIS(linear) } });
    if (rt) {
      traces.push(offScaleTrace(rt, z, (k) => label(k), palette));
      t2Layout.yaxis = { ...t2Layout.yaxis, range: rt.range, autorange: false };
    }
    Plotly.react("plot-sp-t2", traces, t2Layout, CFG);

    const amps = me.A.map((row, k) => ({
      x: z, y: row, name: me.n === 1 ? "A" : `A${k + 1}`, mode: "markers", marker: { color: palette[k], size: 7, symbol: sym },
      error_y: { type: "data", array: bars(me.A_se[k], me.A[k]), visible: true, thickness: 1, color: palette[k] },
    }));
    if (me.n > 1) amps.push({ x: z, y: me.total_amplitude, name: "total", mode: "lines", line: { color: COLORS.grey, width: 2 } });
    const rr = $("sp-hide-outliers").checked ? robustRange(me.A) : null;      // the total line is not used for the range: it is the sum of the components
    const ampLayout = zl("Amplitude vs position", "Amplitude (arb.)");
    if (rr) {
      amps.push(offScaleTrace(rr, z, (k) => (me.n === 1 ? "A" : `A${k + 1}`), palette));
      ampLayout.yaxis = { ...ampLayout.yaxis, range: rr.range, autorange: false };
    }
    Plotly.react("plot-sp-amp", amps, ampLayout, CFG);
    $("sp-amp-note").hidden = !rr;
    if (rr) $("sp-amp-note").textContent = `${rr.outliers.length} amplitude${rr.outliers.length > 1 ? "s are" : " is"} far larger than the rest and drawn as triangles at the edge (largest ${fmtSci(Math.max(...rr.outliers.map((p) => Math.abs(p.v))))}); such fits are usually poorly constrained. Untick "hide outliers" to show them.`;
  }

  $("card-sp-chi2").hidden = !me;
  if (me) {
    const base3 = zl("Fit quality vs position", "Reduced χ²");
    Plotly.react("plot-sp-chi2", [{ x: me.z_um, y: me.chi2_red, mode: "lines+markers", name: "reduced χ²", marker: { size: 6, color: COLORS.blue }, line: { color: COLORS.blue }, connectgaps: false }],
      { ...base3, showlegend: false, yaxis: { ...base3.yaxis, rangemode: "tozero" },
        shapes: [{ type: "line", xref: "paper", x0: 0, x1: 1, y0: 1, y1: 1, line: { color: COLORS.grey, dash: "dot" } }] }, CFG);
  }

  const il = sp.ilt;
  for (const id of ["card-sp-ilt", "card-sp-iltsum", "card-sp-iltfrac"]) $(id).hidden = !il;
  if (il) {
    const z = il.z_um;
    const bandColors = ["#ffffff", COLORS.orange, COLORS.purple, "#56B4E9", "#F0E442"];
    const bandName = (b) => `peak ${fmtSci(b.t2_peak)} s`;
    // One track per ILT peak: the geometric-mean T2 inside that peak's band, so the lines follow the heat-map ridges.
    const tracks = il.bands.map((b, k) => ({
      x: z, y: il.band_mean_T2[k], mode: "lines", name: bandName(b), connectgaps: false,
      line: { color: bandColors[k % bandColors.length], width: 2.5 },
    }));
    renderViewer(il, tracks, [w0, w1]);

    const palette = [COLORS.blue, COLORS.orange, COLORS.green, COLORS.purple, "#56B4E9"];
    Plotly.react("plot-sp-iltsum", il.bands.map((b, k) => ({
      x: z, y: il.band_mean_T2[k], name: bandName(b), mode: "lines+markers", connectgaps: false,
      line: { color: palette[k % palette.length] }, marker: { size: 4 },
    })), zl("ILT peak T₂ vs position (geometric mean per peak)", "T₂ (s)", { yaxis: { ...t2, ...T2_AXIS(linear) } }), CFG);

    Plotly.react("plot-sp-iltfrac", il.bands.map((b, k) => ({
      x: z, y: il.band_fraction[k], name: bandName(b), mode: "lines", line: { color: palette[k % palette.length], width: 2 },
    })), zl("Share of the signal in each ILT peak", "Fraction", { yaxis: { ...t2, title: "Fraction", range: [0, 1], type: "linear" } }), CFG);
  }
}

// ── linked cross-section viewer: ILT map (centre), spectrum at a position (right), signal at a T2 (top) ──
const view = { key: "", i: 0, j: 0 };

function renderViewer(il, tracks, window) {
  const gd = $("plot-sp-ilt"), z = il.z_um, tau = il.tau;
  const np = z.length, nt = tau.length, key = `${np}x${nt}`;
  const zi = $("view-z"), tj = $("view-t2");
  if (view.key !== key) {                                   // new dataset or grid: start on the strongest position and its main peak
    const tot = il.spectra.map((row) => row.reduce((a, v) => a + (v ?? 0), 0));
    view.i = tot.indexOf(Math.max(...tot));
    const row = il.spectra[view.i].map((v) => v ?? -Infinity);
    view.j = row.indexOf(Math.max(...row));
    view.key = key;
  }
  zi.max = np - 1; zi.value = view.i;
  tj.max = nt - 1; tj.value = view.j;

  const zmap = tau.map((_, j) => il.spectra.map((row) => row[j]));            // [tau][position]
  const colAt = (j) => il.spectra.map((row) => row[j]);                        // signal vs z at one T2
  const grid = baseLayout("", "", "").xaxis;
  const zRange = window;                           // the processing window, so every spatial axis agrees
  const iTop = 1 + tracks.length, iRight = iTop + 1;
  // One fixed amplitude scale for both side panels (from the whole map), so relative amplitudes survive sweeping the sliders.
  let fMax = 0, fMin = 0;
  for (const row of il.spectra) for (const v of row) if (v !== null) { if (v > fMax) fMax = v; if (v < fMin) fMin = v; }
  const fRange = [fMin < 0 ? 1.05 * fMin : 0, 1.05 * fMax];
  const fixedScale = () => $("view-fixed").checked;
  const data = [
    { type: "heatmap", x: z, y: tau, z: zmap, colorscale: "Viridis", zsmooth: false, xaxis: "x", yaxis: "y",
      colorbar: { title: "f", len: 0.7, y: 0, yanchor: "bottom", x: 1.02 }, hovertemplate: "z %{x:.1f} µm<br>T₂ %{y:.2e} s<br>f %{z:.3g}<extra></extra>" },
    ...tracks.map((t) => ({ ...t, xaxis: "x", yaxis: "y" })),
    { x: z, y: colAt(view.j), xaxis: "x2", yaxis: "y2", mode: "lines", line: { color: COLORS.blue, width: 2 }, name: "signal at T₂", connectgaps: false },
    { x: il.spectra[view.i], y: tau, xaxis: "x3", yaxis: "y3", mode: "lines", line: { color: COLORS.green, width: 2 }, name: "spectrum at z", connectgaps: false },
  ];
  const cross = { color: "rgba(255,255,255,0.9)", width: 1, dash: "dot" };
  const mark = { color: COLORS.orange, width: 1.5, dash: "dot" };
  const L = (j) => tau[j];                    // shape coordinates on a log axis are data values
  const layout = {
    paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)", font: baseLayout("", "", "").font,
    margin: { l: 65, r: 90, t: 15, b: 50 }, showlegend: false, hovermode: "closest",
    xaxis: { ...grid, title: "z (µm)", domain: [0, 0.74], anchor: "y", range: zRange },
    yaxis: { ...grid, title: "T₂ (s)", type: "log", tickformat: ".0e", domain: [0, 0.7], anchor: "x", range: [Math.log10(tau[0]), Math.log10(tau[nt - 1])] },
    xaxis2: { ...grid, domain: [0, 0.74], anchor: "y2", matches: "x", showticklabels: false },
    yaxis2: { ...grid, title: "Signal", domain: [0.77, 1], anchor: "x2", range: fixedScale() ? fRange : undefined, autorange: !fixedScale() },
    xaxis3: { ...grid, title: "Signal", domain: [0.8, 1], anchor: "y3", range: fixedScale() ? fRange : undefined, autorange: !fixedScale() },
    yaxis3: { ...grid, domain: [0, 0.7], anchor: "x3", type: "log", matches: "y", showticklabels: false },
    shapes: [
      { type: "line", xref: "x", yref: "y domain", x0: z[view.i], x1: z[view.i], y0: 0, y1: 1, line: cross },
      { type: "line", xref: "x domain", yref: "y", x0: 0, x1: 1, y0: L(view.j), y1: L(view.j), line: cross },
      { type: "line", xref: "x2", yref: "y2 domain", x0: z[view.i], x1: z[view.i], y0: 0, y1: 1, line: mark },
      { type: "line", xref: "x3 domain", yref: "y3", x0: 0, x1: 1, y0: L(view.j), y1: L(view.j), line: mark },
    ],
  };
  Plotly.react(gd, data, layout, CFG);

  const update = () => {
    $("view-z-out").textContent = `${z[view.i].toFixed(1)} µm`;
    $("view-t2-out").textContent = `${fmtSci(tau[view.j])} s`;
    Plotly.restyle(gd, { x: [z], y: [colAt(view.j)] }, [iTop]);
    Plotly.restyle(gd, { x: [il.spectra[view.i]], y: [tau] }, [iRight]);
    Plotly.relayout(gd, {
      "shapes[0].x0": z[view.i], "shapes[0].x1": z[view.i], "shapes[2].x0": z[view.i], "shapes[2].x1": z[view.i],
      "shapes[1].y0": L(view.j), "shapes[1].y1": L(view.j), "shapes[3].y0": L(view.j), "shapes[3].y1": L(view.j),
    });
  };
  const nearest = (arr, v, log = false) => arr.reduce((best, x, k) => (Math.abs((log ? Math.log(x) : x) - (log ? Math.log(v) : v)) < Math.abs((log ? Math.log(arr[best]) : arr[best]) - (log ? Math.log(v) : v)) ? k : best), 0);
  $("view-fixed").onchange = () => {
    Plotly.relayout(gd, fixedScale()
      ? { "yaxis2.range": fRange, "yaxis2.autorange": false, "xaxis3.range": fRange, "xaxis3.autorange": false }
      : { "yaxis2.autorange": true, "xaxis3.autorange": true });
  };
  zi.oninput = () => { view.i = +zi.value; update(); };
  tj.oninput = () => { view.j = +tj.value; update(); };
  gd.removeAllListeners?.("plotly_click");
  gd.on("plotly_click", (ev) => {                          // click the map to move both cuts; click a side panel to move one
    const pt = ev.points && ev.points[0];
    if (!pt) return;
    const axis = pt.data.xaxis || "x";                     // heatmap and peak tracks are on "x"; the top panel is "x2", the spectrum "x3"
    if (axis === "x") { view.i = nearest(z, pt.x); view.j = nearest(tau, pt.y, true); }
    else if (axis === "x2") view.i = nearest(z, pt.x);
    else if (axis === "x3") view.j = nearest(tau, pt.y, true);
    zi.value = view.i; tj.value = view.j;
    update();
  });
  $("view-z-out").textContent = `${z[view.i].toFixed(1)} µm`;
  $("view-t2-out").textContent = `${fmtSci(tau[view.j])} s`;
}

// ── decay + fits (integrated decay, or the FT window sum) ────────────────
function renderFit(r) {
  const skip = r.decay.skip || 0;
  const t = r.decay.t.slice(skip), y = r.decay.y.slice(skip);                            // the points the fits used
  const traces = [{ x: t, y, name: "Data", mode: "markers", marker: { size: 4, color: COLORS.grey }, xaxis: "x", yaxis: "y" }];
  if (skip) {
    traces.push({ x: r.decay.t.slice(0, skip), y: r.decay.y.slice(0, skip), name: `Excluded (${skip})`, mode: "markers",
                  marker: { size: 7, symbol: "circle-open", color: COLORS.grey, line: { width: 1.5, color: COLORS.grey } } });
  }
  const me = r.multiexp && r.multiexp.selected;
  if (me) {
    traces.push({ x: me.t_dense, y: me.fit_dense, name: `${me.n}-exp ${r.mode === "t1" ? "recovery " : ""}fit`, mode: "lines", line: { color: COLORS.orange, width: 2 } });
    traces.push({ x: t, y: me.resid, name: `${me.n}-exp residual`, mode: "lines", line: { color: COLORS.orange, width: 1 }, yaxis: "y2", showlegend: false });
  }
  if (r.ilt) {
    traces.push({ x: t, y: r.ilt.pred, name: "ILT fit", mode: "lines", line: { color: COLORS.green, width: 2, dash: "dash" } });
    traces.push({ x: t, y: r.ilt.resid, name: "ILT residual", mode: "lines", line: { color: COLORS.green, width: 1 }, yaxis: "y2", showlegend: false });
  }
  const band = state.unc && state.unc.mcmc && state.unc.targetKind === "bulk" ? state.unc.mcmc.predictive : null;
  if (band) {                                   // MCMC posterior-predictive band (only meaningful for the plotted decay)
    const lv = Math.round(state.unc.mcmc.level * 100);
    traces.push({ x: band.t, y: band.hi, mode: "lines", line: { width: 0 }, showlegend: false, hoverinfo: "skip" });
    traces.push({ x: band.t, y: band.lo, mode: "lines", line: { width: 0 }, fill: "tonexty", fillcolor: "rgba(213,94,0,0.28)", name: `MCMC ${lv}% band` });
  }
  const ft = r.mode === "ft", t1 = r.mode === "t1";
  $("fit-heading").textContent = t1 ? "Recovery and fit" : ft ? "Window-summed decay and fits" : "Decay and fits";
  const base = baseLayout(t1 ? "Saturation recovery" : ft ? "Echo decay (FT, summed over z-window)" : "Echo decay (phased, integrated)", t1 ? "Delay (s)" : "Echo time (s)", "Signal (arb.)");
  Plotly.react("plot-fit", traces, {
    ...base,
    margin: { ...base.margin, b: 70 },
    xaxis: { ...base.xaxis, anchor: "y2" },
    yaxis: { ...base.yaxis, domain: [0.3, 1], type: $("fit-log").checked ? "log" : "linear" },
    // a bold zero line in the text colour, so it is clear where the residuals fall relative to 0
    yaxis2: { ...base.yaxis, title: "Residual", domain: [0, 0.22], zeroline: true, zerolinewidth: 2.5, zerolinecolor: ink() },
    legend: { orientation: "h", y: -0.22 },
  }, CFG);
}

function renderMultiexp(r) {
  const card = $("me-results");
  card.hidden = !r.multiexp;
  if (!r.multiexp) return;
  const me = r.multiexp.selected;
  const lvl = Math.round(me.ci_level * 100);
  const S = me.symbol === "T1" ? "T₁" : "T₂";                         // the time constant's name on this page
  $("me-equation").innerHTML = meEquation(me.n, me.offset, me.kind);
  $("me-defs").innerHTML = meDefinitions(me.n, me.kind);
  $("me-defs").hidden = me.n < 2;

  // Each value, its SE and its interval share one base exponent (e.g. 1.99e-2 ± 0.35e-2, [1.31e-2, 2.67e-2]).
  const rows = me.components.map((c, i) => {
    const okT = okUnc(c.T2, c.T2_se), okA = okUnc(c.A, c.A_se);
    const gT = sciGroup(c.T2, okT ? c.T2_se : null);
    const sciA = isOdd(c.A), gA = sciGroup(c.A, okA ? c.A_se : null);
    return [
      String(i + 1), gT.fmt(c.T2), okT ? "± " + gT.fmt(c.T2_se) : "undetermined", okT ? fmtCIWith(gT, c.T2_ci) : "—",
      sciA ? gA.fmt(c.A) : fmt(c.A), !okA ? "—" : sciA ? fmtCIWith(gA, c.A_ci) : fmtCIplain(c.A_ci),
      okUnc(c.fraction, c.fraction_se) ? `${pct(c.fraction)} ± ${pct(c.fraction_se)}` : pct(c.fraction),
    ];
  });
  table($("me-table"), ["#", `${S} (s)`, "SE", `${lvl}% CI`, "Amplitude", `${lvl}% CI`, "Fraction"], rows);

  const notes = [...me.warnings];
  if (r.multiexp.recommended_n !== me.n) {
    notes.push(`BIC prefers ${r.multiexp.recommended_n} component${r.multiexp.recommended_n > 1 ? "s" : ""} over the ${me.n} chosen (see model comparison).`);
  }
  $("me-warnings").replaceChildren(...notes.map((text) => Object.assign(document.createElement("p"), { className: "message warn", textContent: text })));
  if (me.warnings.length) $("me-results").open = true;          // a warning about the fit must not hide in a collapsed section

  const extra = [];
  if (me.offset) extra.push(`offset ${fmtPair(me.offset_value, me.offset_se)}`);
  extra.push(`total amplitude ${fmtPair(me.total_amplitude, me.total_amplitude_se)}`);
  if (okUnc(me.mean_T2, me.mean_T2_se)) {
    const gm = sciGroup(me.mean_T2, me.mean_T2_se);
    extra.push(`amplitude-weighted mean ${S} ${gm.fmt(me.mean_T2)} ± ${gm.fmt(me.mean_T2_se)} s`);
  } else {
    extra.push(`amplitude-weighted mean ${S} ${fmtSci(me.mean_T2)} s (uncertainty undetermined)`);
  }
  $("me-stats").textContent = extra.join(" · ");

  const sig = me.noise_sigma;
  statTable($("me-quality"), [
    ["RSS", fmtSci(me.rss), "Σ residual²; grows with amplitude² and with the number of data points", LINKS.RSS],
    ["MSE", fmtSci(me.mse), "RSS / N; removes the point count but still scales with amplitude²", LINKS.MSE],
    ["Residual SD", fmt(me.resid_sd), "√(RSS / (N − k)), in signal units"],
    ["Residual SD / amplitude", me.resid_sd_over_amp === null ? "—" : pct(me.resid_sd_over_amp, 2),
      "residual SD ÷ the fitted signal range (max − min over the data); independent of amplitude and number of points", LINKS.NRMSD],
    ["Noise σ", sig ? fmt(sig) : "—", sig ? "from the imaginary channel after phasing (model-free)" : "unavailable: the data has no imaginary channel"],
    ["Reduced χ²", me.chi2_red === null ? "—" : fmt(me.chi2_red), "RSS / (σ²(N − k)); ≈ 1 when the model explains everything the noise allows", LINKS.CHI2],
    ["R²", fmt(me.r2, 5), "fraction of variance explained (depends on how much of the decay was sampled)"],
    ["Degrees of freedom", String(me.dof), "N − k"],
  ]);
  $("quality-note").textContent = me.chi2_red === null ? "" :
    me.chi2_red > 2 ? "Reduced χ² well above 1: the model is missing structure in the decay (or the noise estimate is too low)."
    : me.chi2_red < 0.5 ? "Reduced χ² well below 1: the noise estimate is probably too high, or the fit is over-parameterised."
    : "Reduced χ² is close to 1: the residuals are consistent with the measured noise.";

  const best = r.multiexp.recommended_n;
  table($("me-compare-table"),
    ["Components", "Parameters", link("RSS", LINKS.RSS), link("MSE", LINKS.MSE), link("Residual SD / amplitude", LINKS.NRMSD),
     link("Reduced χ²", LINKS.CHI2), link("ΔAIC", LINKS.AIC), link("ΔBIC", LINKS.BIC), ""],
    r.multiexp.comparison.map((c) => [String(c.n), String(c.n_params), fmtSci(c.rss), fmtSci(c.mse),
      c.resid_sd_over_amp === null ? "—" : pct(c.resid_sd_over_amp, 2), c.chi2_red === null ? "—" : fmt(c.chi2_red),
      d1(c.d_aic), d1(c.d_bic),
      [c.n === me.n ? "shown above" : "", c.n === best ? "lowest BIC" : ""].filter(Boolean).join(", ")]));
  const hasComps = r.multiexp.comparison.length > 1 && r.multiexp.comparison[0].components;
  ["me-models-head", "me-models-note"].forEach((id) => { $(id).hidden = !hasComps; });
  $("me-models-table").parentElement.hidden = !hasComps;
  if (hasComps) renderModelsTable(r, S);
}

// every model's components side by side: the lowest-BIC model highlighted, flagged components in orange
function renderModelsTable(r, sym) {
  const el = $("me-models-table");
  const cmp = r.multiexp.comparison;
  const ci = (v, lo, hi, f) => `${f(v)} [${f(lo)}, ${f(hi)}]`;
  const rows = [], meta = [];
  cmp.forEach((m) => {
    const label = `${m.n}-exp${m.n === r.multiexp.recommended_n ? " ★" : ""}${m.n === r.multiexp.selected.n ? " (shown above)" : ""}`;
    const lines = m.components.map((c, i) => ({
      first: i === 0, cells: [String(i + 1), ci(c.T2, c.T2_ci[0], c.T2_ci[1], fmtSci), ci(c.A, c.A_ci[0], c.A_ci[1], fmt), pct(c.fraction, 0),
        (() => { const fl = [...c.flags, ...(i === 0 ? m.model_flags : [])]; return fl.length ? "⚠ " + fl.join("; ") : ""; })()],
    }));
    if (m.offset_value !== null) lines.push({ first: false, cells: ["offset", "—", fmt(m.offset_value), "—", ""] });
    lines.forEach((l) => {
      rows.push([l.first ? label : "", l.first ? d1(m.d_bic) : "", ...l.cells]);
      meta.push({ best: m.n === r.multiexp.recommended_n, groupStart: l.first });
    });
  });
  table(el, ["Model", "ΔBIC", "#", `${sym} (s) [interval]`, "Amplitude [interval]", "Fraction", "Flags"], rows);
  [...el.querySelectorAll("tr")].slice(1).forEach((tr, i) => {
    tr.classList.toggle("best", meta[i].best);
    tr.classList.toggle("group-start", meta[i].groupStart);
    if (tr.lastChild.textContent) tr.lastChild.classList.add("flag");
  });
}

function renderIlt(r) {
  $("ilt-results").hidden = !r.ilt;
  if (!r.ilt) return;
  $("ilt-equation").innerHTML = ILT_EQUATION;
  const il = r.ilt;
  const traces = [{ x: il.tau, y: il.spectrum, name: "ILT", mode: "lines", line: { color: COLORS.green, width: 2 } }];
  if (il.peaks.length) {
    traces.push({
      x: il.peaks.map((p) => p.T2_peak), y: il.peaks.map((p) => il.spectrum[il.tau.findIndex((t) => t === p.T2_peak)]),
      name: "Peaks", mode: "markers+text", marker: { color: COLORS.green, size: 8 },
      text: il.peaks.map((p) => `${fmtSci(p.T2_peak)} · ${pct(p.fraction, 0)}`), showlegend: false,
      // put each label on the side away from its matched exp-fit diamond
      textposition: il.peaks.map((p) => { const m = (il.exp_markers || []).find((x) => x.matched_peak === p.T2_peak); return m && m.T2 > p.T2_peak ? "top left" : "top right"; }),
    });
  }
  const me = r.multiexp && r.multiexp.selected;
  const marks = il.exp_markers || [];
  if (me && marks.length) {
    // Each component sits at the height an ILT peak holding the same amount of signal would have, so heights compare directly.
    const placed = marks.filter((m) => m.height !== null);
    placed.forEach((m) => traces.push({ x: [m.T2, m.T2], y: [0, m.height], mode: "lines", line: { color: COLORS.orange, width: 1.5, dash: "dot" }, showlegend: false, hoverinfo: "skip" }));
    if (placed.length) {
      traces.push({
        x: placed.map((m) => m.T2), y: placed.map((m) => m.height), name: `${me.n}-exp fit T₂ (height = amount)`, mode: "markers+text",
        marker: { symbol: "diamond", size: 10, color: COLORS.orange }, text: placed.map((m) => pct(m.fraction, 0)), textposition: "bottom right",
        textfont: { color: COLORS.orange },
        hovertemplate: "T₂ %{x:.2e} s<br>amount %{text}<extra>exp component</extra>",
      });
    }
    const unplaced = marks.filter((m) => m.height === null);
    if (unplaced.length) {
      traces.push({ x: unplaced.map((m) => m.T2), y: unplaced.map(() => 0), name: "exp components (no ILT peak to compare)", mode: "markers", marker: { symbol: "diamond-open", size: 10, color: COLORS.orange } });
    }
  } else if (me) {
    traces.push({
      x: me.components.map((c) => c.T2), y: me.components.map(() => 0), name: `${me.n}-exp fit T₂`, mode: "markers",
      marker: { symbol: "diamond", size: 10, color: COLORS.orange },
    });
  }
  const base = baseLayout("T₂ spectrum", "T₂ (s)", "Amplitude");
  // x in seconds, one labelled tick per decade: 1e-5, 1e-4, 1e-3, ...
  const xaxis = { ...base.xaxis, type: "log", dtick: 1, tickformat: ".0e", range: [Math.log10(il.t2_min), Math.log10(il.t2_max)] };
  // headroom above the tallest feature so the peak labels are not clipped
  const top = Math.max(...il.spectrum, ...marks.map((m) => m.height || 0));
  Plotly.react("plot-spectrum", traces, { ...base, xaxis, yaxis: { ...base.yaxis, range: [0, 1.25 * top] } }, CFG);
  const mkNote = $("ilt-markers-note");
  mkNote.textContent = 'Dotted lines and diamonds are the multi-exponential fit components (an independent least-squares fit, not ILT peaks): each sits at its fitted T₂, drawn at the height an ILT peak holding the same amount of signal would have. A diamond on a peak top means the two methods agree; an offset in T₂ or height is expected, since ILT peaks broaden and shift with α.';
  mkNote.hidden = !(me && marks.length);
  $("ilt-stats").textContent = `α = ${fmtSci(il.alpha)} · ${il.n_steps} grid points (max ${r.settings.ilt.n_steps}) · T₂ ${fmtSci(il.t2_min)}–${fmtSci(il.t2_max)} s · RMSE ${fmt(il.rmse)}`;
  statTable($("ilt-quality"), [
    ["RSS", fmtSci(il.rss), "Σ residual²", LINKS.RSS],
    ["MSE", fmtSci(il.mse), "RSS / N", LINKS.MSE],
    ["RMSE / amplitude", il.rmse_over_amp === null ? "—" : pct(il.rmse_over_amp, 2), "RMSE ÷ the fitted signal range (max − min over the echoes)", LINKS.NRMSD],
    ["Noise σ", il.noise_sigma ? fmt(il.noise_sigma) : "—", "from the imaginary channel"],
    ["χ² per point", il.chi2_per_point === null ? "—" : fmt(il.chi2_per_point),
      "RSS / (σ² N); regularisation has no clean parameter count, so this is not a reduced χ²", LINKS.CHI2],
  ]);
  table($("ilt-peaks"), ["Peak T₂ (s)", "Mean T₂ of peak (s)", "Fraction of signal"],
    il.peaks.length ? il.peaks.map((p) => [fmtSci(p.T2_peak), fmtSci(p.T2_mean), pct(p.fraction)]) : [["no resolved peaks", "", ""]]);

  $("lcurve-card").hidden = $("lcurve-help").hidden = !il.sweep;
  if (il.sweep) {
    const base2 = baseLayout("α sweep (L-curve)", "Fit RMSE", "Spectrum roughness ‖D₂x‖/‖x‖");
    Plotly.react("plot-lcurve", [{
      x: il.sweep.map((s) => s.rmse), y: il.sweep.map((s) => s.roughness), mode: "lines+markers+text",
      text: il.sweep.map((s) => "α=" + fmtSci(s.alpha, 1)), textposition: "top right", line: { color: COLORS.purple },
      marker: { color: COLORS.purple }, showlegend: false,
    }], { ...base2, xaxis: { ...base2.xaxis, type: "log" }, yaxis: { ...base2.yaxis, type: "log" } }, CFG);
  }
}

export function renderResults() {
  const r = state.results;
  if (!r) return;
  const phase = r.decay.phase_deg === null ? "" : ` (autophase rotation ${fmt(r.decay.phase_deg, 4)}°)`;
  $("results-summary").textContent = r.mode === "t2d"
    ? `T₂–D inversion · ${r.decay.t.length} echoes × ${r.t2d.b_vec.length} diffusion delays`
    : `${r.mode === "ft" ? "FT of each echo" : r.mode === "t1" ? "Saturation-recovery data" : "Integrated each echo"}${phase} · ${r.decay.t.length} ${r.mode === "t1" ? "delays" : "echoes"}`;
  $("fit-section").hidden = r.mode === "t2d";                 // the decay-and-fit plot belongs to the other sequences
  renderT2d(r);
  renderFt(r);
  renderSpatial(r);
  if (r.mode !== "t2d") renderFit(r);
  renderMultiexp(r);
  renderIlt(r);
}

function resizePlots(root) {
  root.querySelectorAll(".js-plotly-plot").forEach((p) => Plotly.Plots.resize(p));
}

export function initResults() {
  // plots drawn inside a collapsed section have no width, so redraw them to fit when it is opened
  document.addEventListener("toggle", (e) => { if (e.target.matches("details.section") && e.target.open) resizePlots(e.target); }, true);
  const sections = () => document.querySelectorAll("#panel-results details.section:not([hidden])");
  $("expand-all").addEventListener("click", () => sections().forEach((d) => { d.open = true; }));
  $("collapse-all").addEventListener("click", () => sections().forEach((d) => { d.open = false; }));
  $("fit-log").addEventListener("change", renderResults);
  $("sp-linear").addEventListener("change", renderResults);
  $("sp-hide-outliers").addEventListener("change", renderResults);
}
