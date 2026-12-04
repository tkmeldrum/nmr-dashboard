"""Write results to disk: CSV tables, figures and a human-readable summary.md.

Everything here takes the JSON-like dicts that pipeline.process / mcmc_finish / boot_finish return.
"""
import base64
import csv
import math
from pathlib import Path

import numpy as np

from . import figures, formatting as F, multiexp, provenance


def _num(v):
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return ""
    return repr(float(v)) if isinstance(v, float) else v


def pct_error(v, se):
    """Relative standard error in percent, 100 * se / |value|; None when either is missing or the value is zero."""
    if v is None or se is None:
        return None
    try:
        if not (math.isfinite(v) and math.isfinite(se)) or v == 0:
            return None
    except TypeError:
        return None
    return 100.0 * se / abs(v)


def write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in rows:
            w.writerow([_num(v) for v in r])


def _col(a):
    return [None if v is None else v for v in a]


# ── tables ───────────────────────────────────────────────────────────────────

def _t2d_tables(res, out):
    r = res["t2d"]
    T2, D = r["T2"], r["D"]
    out("t2d_spectrum.csv", ["D_m2s \\ T2_s"] + [repr(x) for x in T2], [[d] + list(row) for d, row in zip(D, r["spectrum"])])
    out("t2d_projection_T2.csv", ["T2_s", "amplitude"], zip(T2, r["projection_T2"]))
    out("t2d_projection_D.csv", ["D_m2s", "amplitude"], zip(D, r["projection_D"]))
    out("t2d_peaks.csv", ["fraction", "T2_mean_s", "D_mean_m2s", "T2_peak_s", "D_peak_m2s", "height", "constrained_by_data"],
        [[p["fraction"], p["T2_mean"], p["D_mean"], p["T2_peak"], p["D_peak"], p["height"], int(p["constrained"])] for p in r["peaks"]])
    out("t2d_statistics.csv", ["quantity", "value"], [("alpha", r["alpha"]), ("T2_points", r["n_T2"]), ("D_points", r["n_D"]), ("T2_min_s", r["t2_min"]), ("T2_max_s", r["t2_max"]),
        ("D_min_m2s", r["d_min"]), ("D_max_m2s", r["d_max"]), ("excluded_first_echoes", res["decay"].get("skip", 0)), ("D_sensitive_min_m2s", r["d_sensitive"][0]), ("D_sensitive_max_m2s", r["d_sensitive"][1]), ("fraction_of_spectrum_in_sensitive_window", r["fraction_in_sensitive_window"]),
        ("rss", r["rss"]), ("mse", r["mse"]), ("rmse", r["rmse"]),
        ("signal_range", r["signal_range"]), ("rmse_over_signal_range", r["rmse_over_amp"]), ("noise_sigma", r["noise_sigma"]), ("chi2_per_point", r["chi2_per_point"])])
    bi, bc = r["b_info"], r["b_check"]
    out("t2d_b_values.csv", ["delay_tau_s", "b_s_per_m2"], [[t_, b_ * 1e9] for t_, b_ in zip(r["tau_s"], r["b_vec"])])
    out("t2d_b_value_inputs.csv", ["quantity", "value"], [("gradient_G_T_per_m_(used)", bi["gradient_t_per_m"]), ("nucleus", bi["nucleus"]), ("Delta_ms", bi["delta_ms"]),
        ("tau_min_ms", bi["tau_min_ms"]), ("tau_max_ms", bi["tau_max_ms"]), ("n_tau_(log-spaced)", bi["n_tau"]), ("echo_time_us_(echo axis, not in b)", bi["echo_time_us"]),
        ("gradient_implied_by_acqu.par_T_per_m_(cross-check only)", bi["kea_gradient_t_per_m"]), ("formula", "b = (2 pi gamma G)^2 tau^2 (Delta + 2 tau / 3)")] +
        [(f"{c['what']}_vs_{c['file']}_{'max_relative_difference' if c['kind'] == 'match' else 'shape_deviation'}", c["value"]) for c in bc["compared"]] +
        [(f"gradient_implied_by_{c['file']}_b-values_T_per_m", c["implied_gradient_t_per_m"]) for c in bc["compared"] if c.get("implied_gradient_t_per_m")])
    pred, resid = np.asarray(r["pred"]), np.asarray(r["resid"])                         # (n_b, n_echo)
    rows = [[e, b, pred[i, j] + resid[i, j], pred[i, j], resid[i, j]] for i, b in enumerate(r["b_vec"]) for j, e in enumerate(r["echo_s"])]
    out("t2d_data_fit_residual.csv", ["echo_time_s", "b_value_1e-9_s_per_m2", "data", "fit", "residual"], rows)


def _t2d_model_tables(res, out):
    m = (res.get("t2d") or {}).get("model")
    if not m:
        return
    out("t2d_model_populations.csv", ["population", "T2_s", "T2_se", "T2_pct_error", "T2_ci_lo", "T2_ci_hi", "D_m2s", "D_se", "D_pct_error", "D_ci_lo", "D_ci_hi", "amplitude", "amplitude_se", "amplitude_pct_error",
                                      "fraction", "fraction_se", "supported_by_data", "D_at_limit", "T2_at_limit"],
        [[i + 1, p["T2"], p["T2_se"], pct_error(p["T2"], p["T2_se"]), p["T2_ci"][0], p["T2_ci"][1], p["D"], p["D_se"], pct_error(p["D"], p["D_se"]), p["D_ci"][0], p["D_ci"][1], p["A"], p["A_se"], pct_error(p["A"], p["A_se"]), p["fraction"], p["fraction_se"],
          int(p["supported"]), p["D_at_limit"] or "", p["T2_at_limit"] or ""] for i, p in enumerate(m["populations"])])
    out("t2d_model_comparison.csv", ["populations", "parameters", "rss", "chi2_per_point", "delta_aic", "delta_bic"],
        [[c["k"], c["n_params"], c["rss"], c["chi2_per_point"], c["d_aic"], c["d_bic"]] for c in m["comparison"]])
    out("t2d_model_statistics.csv", ["quantity", "value"], [("populations", m["K"]), ("populations_preferred_by_bic", m["recommended_k"]), ("rss", m["rss"]), ("chi2_per_point", m["chi2_per_point"]),
        ("noise_sigma", m["sigma"]), ("data_points", m["n_points"]), ("parameters", m["n_params"]), ("D_window_min_m2s", m["d_window"][0]), ("D_window_max_m2s", m["d_window"][1]),
        ("T2_min_s", m["t2_range"][0]), ("T2_max_s", m["t2_range"][1])])


def write_tables(d, res, mcmc=None, boot=None, samples=True):
    """CSV files into directory d; returns the list of file names written."""
    d = Path(d)
    written = []

    def out(name, header, rows):
        write_csv(d / name, header, rows)
        written.append(name)

    if res.get("mode") == "t2d":
        _t2d_tables(res, out)
        _t2d_model_tables(res, out)
        res = {**res, "_skip_decay": True}
    else:
        _decay_tables(d, res, out)
    _uncertainty_tables(res, mcmc, boot, samples, out)
    return written


def _decay_tables(d, res, out):
    t, y = res["decay"]["t"], res["decay"]["y"]
    me = (res.get("multiexp") or {}).get("selected")
    il = res.get("ilt")
    lab = "T1" if res.get("mode") == "t1" else "T2"                  # name of the time constant in the file headers
    skip = res["decay"].get("skip", 0)
    pad = [None] * skip                                            # excluded leading points have no fit or residual
    cols, head = [t, y, [int(i >= skip) for i in range(len(t))]], ["delay_s" if lab == "T1" else "echo_time_s", "signal", "included_in_fits"]
    if me:
        cols += [pad + list(me["fit"]), pad + list(me["resid"])]
        head += [f"exp{me['n']}_fit", f"exp{me['n']}_residual"]
    if il:
        cols += [pad + list(il["pred"]), pad + list(il["resid"])]
        head += ["ilt_fit", "ilt_residual"]
    out("decay.csv", head, zip(*cols))

    if me:
        lvl = round(100 * me["ci_level"])
        out("multiexp_components.csv",
            ["component", f"{lab}_s", f"{lab}_se", f"{lab}_pct_error", f"{lab}_ci{lvl}_lo", f"{lab}_ci{lvl}_hi", "amplitude", "amplitude_se", "amplitude_pct_error", f"amplitude_ci{lvl}_lo", f"amplitude_ci{lvl}_hi", "fraction", "fraction_se"],
            [[i + 1, c["T2"], c["T2_se"], pct_error(c["T2"], c["T2_se"]), c["T2_ci"][0], c["T2_ci"][1], c["A"], c["A_se"], pct_error(c["A"], c["A_se"]), c["A_ci"][0], c["A_ci"][1], c["fraction"], c["fraction_se"]]
             for i, c in enumerate(me["components"])])
        q = [("n_components", me["n"]), ("offset_fitted", int(me["offset"])), ("offset", me["offset_value"]), ("offset_se", me["offset_se"]),
             ("total_amplitude", me["total_amplitude"]), ("total_amplitude_se", me["total_amplitude_se"]), ("total_amplitude_pct_error", pct_error(me["total_amplitude"], me["total_amplitude_se"])),
             (f"mean_{lab}_s", me["mean_T2"]), (f"mean_{lab}_se", me["mean_T2_se"]), (f"mean_{lab}_pct_error", pct_error(me["mean_T2"], me["mean_T2_se"])),
             ("rss", me["rss"]), ("mse", me["mse"]), ("rmse", me["rmse"]), ("residual_sd", me["resid_sd"]), ("signal_range", me["signal_range"]),
             ("residual_sd_over_signal_range", me["resid_sd_over_amp"]), ("noise_sigma", me["noise_sigma"]), ("reduced_chi2", me["chi2_red"]),
             ("r2", me["r2"]), ("aic", me["aic"]), ("bic", me["bic"]), ("degrees_of_freedom", me["dof"]), ("ci_level", me["ci_level"])]
        out("multiexp_fit_quality.csv", ["quantity", "value"], q)
        cmp_ = res["multiexp"]["comparison"]
        out("model_comparison.csv", ["components", "parameters", "rss", "mse", "residual_sd_over_signal_range", "reduced_chi2", "delta_aic", "delta_bic"],
            [[c["n"], c["n_params"], c["rss"], c["mse"], c["resid_sd_over_amp"], c["chi2_red"], c["d_aic"], c["d_bic"]] for c in cmp_])
        if cmp_ and "components" in cmp_[0]:
            out("multiexp_all_models.csv",
                ["model_components", "bic", "delta_bic", "lowest_bic", "selected", "component", f"{lab}_s", f"{lab}_se", f"{lab}_pct_error", f"{lab}_ci{lvl}_lo", f"{lab}_ci{lvl}_hi",
                 "amplitude", "amplitude_se", "amplitude_pct_error", f"amplitude_ci{lvl}_lo", f"amplitude_ci{lvl}_hi", "fraction", "flags"],
                [[r["n"], r["bic"], r["d_bic"], int(r["best"]), int(r["selected"]), r["component"], r["T2"], r["T2_se"], pct_error(r["T2"], r["T2_se"]), *(r["T2_ci"] or [None, None]),
                  r["A"], r["A_se"], pct_error(r["A"], r["A_se"]), *(r["A_ci"] or [None, None]), r["fraction"], "; ".join(r["flags"])]
                 for r in multiexp.flatten_models(res["multiexp"], lab)])

    if il:
        out("ilt_spectrum.csv", ["T2_s", "amplitude"], zip(il["tau"], il["spectrum"]))
        out("ilt_peaks.csv", ["peak_T2_s", "mean_T2_s", "signal_fraction"], [[p["T2_peak"], p["T2_mean"], p["fraction"]] for p in il["peaks"]])
        out("ilt_statistics.csv", ["quantity", "value"], [("alpha", il["alpha"]), ("grid_points", il["n_steps"]), ("T2_min_s", il["t2_min"]), ("T2_max_s", il["t2_max"]),
            ("rss", il["rss"]), ("mse", il["mse"]), ("rmse", il["rmse"]), ("signal_range", il["signal_range"]), ("rmse_over_signal_range", il["rmse_over_amp"]),
            ("noise_sigma", il["noise_sigma"]), ("chi2_per_point", il["chi2_per_point"])])
        if il.get("sweep"):
            out("ilt_alpha_sweep.csv", ["alpha", "rmse", "roughness"], [[s["alpha"], s["rmse"], s["roughness"]] for s in il["sweep"]])

    ft, sp = res.get("ft"), res.get("spatial") or {}
    if ft:
        lo, hi = ft["window"]
        out("ft_profile.csv", ["z_um", "profile", "in_window"], [[z, p, int(lo <= z <= hi)] for z, p in zip(ft["z_um"], ft["profile"])])
        m = sp.get("multiexp")
        if m:
            n = m["n"]
            head = ["z_um", "fitted"] + [f"T2_{i + 1}_s" for i in range(n)] + [f"T2_{i + 1}_se" for i in range(n)] + [f"A_{i + 1}" for i in range(n)] + \
                   [f"A_{i + 1}_se" for i in range(n)] + [f"T2_{i + 1}_pct_error" for i in range(n)] + [f"A_{i + 1}_pct_error" for i in range(n)] + [f"fraction_{i + 1}" for i in range(n)] + ["mean_T2_s", "mean_T2_se", "total_amplitude", "rmse", "reduced_chi2", "flagged"]
            rows = []
            for i, z in enumerate(m["z_um"]):
                rows.append([z, int(m["ok"][i])] + [m["T2"][k][i] for k in range(n)] + [m["T2_se"][k][i] for k in range(n)] + [m["A"][k][i] for k in range(n)] +
                            [m["A_se"][k][i] for k in range(n)] + [pct_error(m["T2"][k][i], m["T2_se"][k][i]) for k in range(n)] + [pct_error(m["A"][k][i], m["A_se"][k][i]) for k in range(n)] + [m["fraction"][k][i] for k in range(n)] +
                            [m["mean_T2"][i], m["mean_T2_se"][i], m["total_amplitude"][i], m["rmse"][i], m["chi2_red"][i], int(m["flag"][i])])
            out("spatial_multiexp.csv", head, rows)
        m = sp.get("ilt")
        if m:
            out("spatial_ilt_map.csv", ["z_um"] + [repr(t_) for t_ in m["tau"]], [[z] + list(row) for z, row in zip(m["z_um"], m["spectra"])])
            nb = len(m["bands"])
            out("spatial_ilt_peaks.csv", ["z_um", "mean_T2_s", "rmse"] + [f"peak{b['t2_peak']:.2e}_meanT2_s" for b in m["bands"]] + [f"peak{b['t2_peak']:.2e}_fraction" for b in m["bands"]],
                [[z, m["mean_T2"][i], m["rmse"][i]] + [m["band_mean_T2"][k][i] for k in range(nb)] + [m["band_fraction"][k][i] for k in range(nb)] for i, z in enumerate(m["z_um"])])

    return None


def _uncertainty_tables(res, mcmc, boot, samples, out):
    if mcmc:
        out("mcmc_summary.csv", ["parameter", "least_squares", "least_squares_se", "posterior_median", "interval_lo", "interval_hi", "posterior_sd", "posterior_mean"],
            [[p["name"], p.get("ls"), p.get("ls_se"), p["median"], p["lo"], p["hi"], p["sd"], p["mean"]] for p in mcmc["params"] + mcmc["derived"]])
        dg = mcmc["diagnostics"]
        out("mcmc_diagnostics.csv", ["quantity", "value"], [("walkers", mcmc["nwalkers"]), ("steps_run", mcmc["steps_run"]), ("steps_planned", mcmc["steps_planned"]), ("burn_in", mcmc["burn"]),
            ("interval_level", mcmc["level"]), ("acceptance_fraction", dg["acceptance"]), ("autocorrelation_time_max", dg["tau_max"]), ("effective_samples", dg["n_eff"]),
            ("steps_per_autocorrelation_time", dg["steps_per_tau"]), ("noise_sigma_sampled", int(mcmc["sample_sigma"]))])
        if samples and mcmc.get("samples"):
            out("mcmc_samples.csv", mcmc["samples"]["names"], mcmc["samples"]["values"])

    if boot and boot.get("kind") == "bootstrap_t2d":
        out("bootstrap_summary.csv", ["parameter", "least_squares", "bootstrap_median", "interval_lo", "interval_hi", "bootstrap_sd", "bootstrap_mean"],
            [[p["name"], p.get("ls"), p["median"], p["lo"], p["hi"], p["sd"], p["mean"]] for p in boot["params"] + boot["derived"]])
        if samples:
            out("bootstrap_samples.csv", boot["samples"]["names"], boot["samples"]["values"])
    elif boot:
        bm = boot.get("multiexp")
        if bm:
            out("bootstrap_summary.csv", ["parameter", "least_squares", "bootstrap_median", "interval_lo", "interval_hi", "bootstrap_sd", "bootstrap_mean"],
                [[p["name"], p.get("ls"), p["median"], p["lo"], p["hi"], p["sd"], p["mean"]] for p in bm["params"] + bm["derived"]])
            if samples:
                out("bootstrap_samples.csv", bm["samples"]["names"], bm["samples"]["values"])
        bi = boot.get("ilt")
        if bi:
            out("bootstrap_ilt_band.csv", ["T2_s", "ilt_of_data", "bootstrap_lo", "bootstrap_median", "bootstrap_hi"], zip(bi["tau"], bi["spectrum"], bi["lo"], bi["median"], bi["hi"]))
            out("bootstrap_ilt_peaks.csv", ["peak_T2_s", "T2_of_data_s", "T2_lo", "T2_median", "T2_hi", "fraction_of_data", "fraction_lo", "fraction_median", "fraction_hi"],
                [[b["t2_peak"], b["base_mean_T2"], b["T2"]["lo"], b["T2"]["median"], b["T2"]["hi"], b["base_fraction"], b["fraction"]["lo"], b["fraction"]["median"], b["fraction"]["hi"]] for b in bi["bands"]])


# ── figures ──────────────────────────────────────────────────────────────────

def write_figures(d, res, mcmc=None, boot=None, fmt="png", dpi=150, titles=True, band=None, style=None, raw=None, kind="cpmg"):
    """Every figure the page can show, for what was run.

    band: the MCMC result to draw as a band on the decay figure (only when MCMC analysed that same decay).
    style: plot settings (see figures.STYLE_DEFAULTS). Without it, `titles` alone decides whether the figures carry titles.
    raw / kind: the Raw data tab's contents and the sequence kind, for the raw-data figure.
    """
    d = Path(d)
    written = []
    st = dict(style or {})
    if style is None:
        st["title"] = "auto" if titles else "none"

    def save(name, builder, *args, retight=True):
        fig = figures.styled(builder, st, *args, name=name, retight=retight)
        figures.save_figure(fig, d / f"{name}.{fmt}", fmt, dpi)
        written.append(f"{name}.{fmt}")

    if raw:
        save("raw_data", lambda r, titles: figures.raw_figure(r, kind, titles), raw, retight=kind == "cpmg")
    if res.get("mode") == "t2d":
        save("t2d_spectrum", figures.t2d_spectrum_figure, res, retight=False)
        if res["t2d"].get("model"):
            save("t2d_populations", figures.t2d_populations_figure, res, mcmc, boot)
            save("model_comparison", figures.model_comparison_figure, res)
        save("t2d_fit", figures.t2d_fit_figure, res)
        if mcmc:
            (d / "mcmc_corner.png").write_bytes(base64.b64decode(mcmc["corner_png_b64"]))
            written.append("mcmc_corner.png")
            if mcmc.get("trace"):
                save("mcmc_trace", figures.mcmc_trace_figure, mcmc)
        return written
    if res.get("ft"):
        save("ft_profile_map", figures.ft_profile_map_figure, res)
    save("decay_fit", lambda r, b, titles: figures.decay_figure(r, b, titles), res, band)
    if (res.get("multiexp") or {}).get("comparison"):
        save("model_comparison", figures.model_comparison_figure, res)
    if res.get("ilt"):
        save("ilt_spectrum", figures.ilt_figure, res)
        if res["ilt"].get("sweep"):
            save("alpha_sweep", figures.alpha_sweep_figure, res)
    if res.get("ft"):
        save("spatial", figures.spatial_figure, res)
        sp = res.get("spatial") or {}
        if sp.get("multiexp") or sp.get("ilt"):
            save("spatial_extra", figures.spatial_extra_figure, res)
    if mcmc:
        (d / "mcmc_corner.png").write_bytes(base64.b64decode(mcmc["corner_png_b64"]))
        written.append("mcmc_corner.png")
        if mcmc.get("trace"):
            save("mcmc_trace", figures.mcmc_trace_figure, mcmc)
    if boot and boot.get("ilt"):
        save("bootstrap_ilt", figures.bootstrap_ilt_figure, boot)
    if boot and boot.get("multiexp"):
        save("bootstrap_distributions", figures.bootstrap_hist_figure, boot)
    return written


# ── summary.md ───────────────────────────────────────────────────────────────

def spatial_description(ft):
    """(heading, text) for the spatial analysis section of the summary and the report: an FT of each echo, or a profiles scan."""
    span = (f"every measured position is shown; the {ft['n_positions_kept']} fitted ones span {F.fmt(ft['window'][0])} to {F.fmt(ft['window'][1])} µm" if ft.get("profiles")
            else f"window {F.fmt(ft['window'][0])} to {F.fmt(ft['window'][1])} µm")
    common = (f"{span}; +z is towards the magnet. Positions below {F.fmt(ft['min_signal_pct'])}% of the profile maximum are not fitted. "
              f"Exponential fits: {ft['n_positions_kept']} of {ft['n_positions']} positions; ILT: {ft['n_ilt_positions_kept']} of {ft['n_ilt_positions']}.")
    if ft.get("profiles"):
        return ("Spatial analysis (position profiles)",
                f"CPMG at each of {ft['nfft']} lift positions, step {F.fmt(ft['zf_step_um'])} µm (resolution setting {F.fmt(ft['resolution_um'])} µm); z = 0 at the greatest depth of the scan "
                f"({F.fmt(ft['z_origin_depth_um'])} µm), z = that depth minus the lift position; {common}")
    return ("Spatial analysis (FT)",
            f"{ft['nucleus']}, G = {ft['G']} T/m, zero-fill ×2^{ft['zero_fill']} → {ft['nfft']} points (Δz = {F.fmt(ft['zf_step_um'])} µm); natural resolution {F.fmt(ft['resolution_um'])} µm; {common}")


def all_models_rows(mx, sym):
    """The all-models comparison as text rows (shared by the summary and the PDF report): the model and ΔBIC on a model's first row only."""
    rows, seen = [], set()
    for r in multiexp.flatten_models(mx, sym):
        first = r["n"] not in seen
        seen.add(r["n"])
        tcell = "—" if r["T2"] is None else f"{F.fmt_sci(r['T2'])} [{F.fmt_sci(r['T2_ci'][0])}, {F.fmt_sci(r['T2_ci'][1])}]"
        acell = F.fmt(r["A"]) if r["A_ci"] is None else f"{F.fmt(r['A'])} [{F.fmt(r['A_ci'][0])}, {F.fmt(r['A_ci'][1])}]"
        rows.append([(f"{r['n']}-exp" + (" ★" if r["best"] else "") + (" (shown)" if r["selected"] else "")) if first else "", f"{r['d_bic']:.1f}" if first else "",
                     r["component"], tcell, acell, ("⚠ " + "; ".join(r["flags"])) if r["flags"] else ""])
    return rows


def models_overview_rows(mx, sym):
    """One text row per model (the PDF report's compact form): the model, ΔBIC, its time constants, amplitudes and a summary of what is flagged."""
    out = []
    for r in mx["comparison"]:
        comps = r["components"]
        flagged = [c for c in comps if c["flags"]]
        kinds = sorted({f for c in flagged for f in c["flags"]} | set(r["model_flags"]))
        summary = "none" if not kinds else f"{len(flagged)} of {len(comps)} components: " + "; ".join(kinds) if flagged else "; ".join(kinds)
        out.append([f"{r['n']}-exp" + (" ★" if r["n"] == mx["recommended_n"] else "") + (" (shown)" if r["n"] == mx["selected"]["n"] else ""), f"{r['d_bic']:.1f}",
                    ", ".join(F.fmt_sci(c["T2"], 2) for c in comps), ", ".join(F.fmt(c["A"], 2) for c in comps), ("⚠ " + summary) if kinds else "none"])
    return out


def _md_table(header, rows):
    return ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]


def _t2d_summary(res, prov, files, warnings, mcmc=None, boot=None):
    r, acq = res["t2d"], prov.get("acquisition", {})
    when = next((f["modified_utc"] for f in prov["inputs"] if f["name"] in ("data2D_Cp.2d", "data2D.dat") or f["name"].lower().endswith(".tnt")), None)
    tecmag = acq.get("source") == "tecmag"
    skip = res["decay"].get("skip", 0)
    L = [f"# nmrdash results: {prov['dataset']}", "",
         f"- Sequence: {acq.get('experiment', '?')} (T₂–D correlation), {acq.get('nrEchoes', '?')} echoes × {acq.get('nrPntsTau', '?')} diffusion delays, echo time {acq.get('echoTime', '?')} µs, Δ = {acq.get('DELTA', '?')} ms",
         f"- {'2D data: experiment date stored in the .tnt file' if tecmag else '2D data written'}: {when or 'unknown'}"]
    if skip:
        L.append(f"- The first {skip} echoes are excluded from the inversion.")
    bi, bc = r["b_info"], r["b_check"]
    L += [f"- b-values calculated from the acquisition parameters, b = (γG)² τ² (Δ + 2τ/3): G = {F.fmt(bi['gradient_t_per_m'], 4)} T/m (your setting), "
          f"Δ = {F.fmt(bi['delta_ms'])} ms, τ = {F.fmt(bi['tau_min_ms'])}–{F.fmt(bi['tau_max_ms'])} ms ({bi['n_tau']} delays, " + ("from the sequence's delay table plus the pulse width" if tecmag else "log-spaced") + ")."]
    for c in bc["compared"]:
        if c["kind"] == "shape" and c["value"] is not None:
            L.append(f"  - The spectrometer's b-values ({c['file']}) have the same τ and Δ dependence as the calculation (deviation {F.fmt_sci(c['value'])}) and correspond to "
                     f"G = {F.fmt(c['implied_gradient_t_per_m'], 4)} T/m; the b-values used here are {F.fmt((c['b_ratio'] ** -1 - 1) * 100)}% {'higher' if c['b_ratio'] < 1 else 'lower'}.")
        elif c["kind"] == "match" and c["value"] is not None:
            L.append(f"  - {c['what'].capitalize()} agree with {c['file']} (largest relative difference {F.fmt_sci(c['value'])}).")
    L += [f"- Grid: {r['n_T2']} T₂ points {F.fmt_sci(r['t2_min'])} – {F.fmt_sci(r['t2_max'])} s × {r['n_D']} D points {F.fmt_sci(r['d_min'])} – {F.fmt_sci(r['d_max'])} m²/s; α = {F.fmt_sci(r['alpha'])}",
          f"- Fit: RMSE / signal range {F.pct(r['rmse_over_amp'], 2)}; noise σ (imaginary channel) {F.fmt(r['noise_sigma'])}; χ² per point {F.fmt(r['chi2_per_point'])}", ""]
    for w in warnings:
        L.append(f"> **Warning:** {w}")
    if not bc["agrees"]:
        L += ["", "> **The calculated delays, echo times or b-values do not match the spectrometer's files** (to within "
              f"{F.pct(bc['tolerance'], 0)}; for b-values, in shape): " + "; ".join(f"{c['what']} vs {c['file']}: " + (F.fmt_sci(c["value"]) if c["value"] is not None else "different lengths")
                                                                              for c in bc["compared"] if not c["agrees"])
              + ". The calculated values were used. Check `DELTA`, `tauMin`, `tauMax`, `nrPntsTau` and `echoTime` in acqu.par."]
    lo, hi = r["d_sensitive"]
    if r["fraction_in_sensitive_window"] is not None and r["fraction_in_sensitive_window"] < 0.9:
        L += ["", f"> **Only {F.pct(r['fraction_in_sensitive_window'], 0)} of the spectrum lies where the data can constrain it.** The b-values "
                  f"({F.fmt_sci(float(min(r['b_vec'])) * 1e9)} – {F.fmt_sci(float(max(r['b_vec'])) * 1e9)} s/m²) resolve diffusion coefficients from about {F.fmt_sci(lo)} to {F.fmt_sci(hi)} m²/s. "
                  "Signal the regularised solution places outside that window is extrapolation, not measurement; the regions flagged *no* below are in it."]
    edge = [p for p in r["peaks"] if p["D_peak"] <= r["D"][0] * 1.0001 or p["D_peak"] >= r["D"][-1] * 0.9999 or p["T2_peak"] <= r["T2"][0] * 1.0001 or p["T2_peak"] >= r["T2"][-1] * 0.9999]
    if edge:
        L += ["", f"> {len(edge)} region(s) peak at the edge of the grid; signal may extend beyond the range you chose, so widen it to check."]
    L += ["", "## T₂–D regions", "", "Connected regions of the spectrum above "
          f"{F.fmt(float(res['settings'].get('t2d', {}).get('peak_threshold_pct', 10)))}% of its maximum (overlapping peaks can appear as one region).", ""]
    L += _md_table(["#", "fraction", "T₂ (s), mean", "D (m²/s), mean", "T₂ at max (s)", "D at max (m²/s)", "constrained by the data"],
                   [[i + 1, F.pct(p["fraction"]), F.fmt_sci(p["T2_mean"]), F.fmt_sci(p["D_mean"]), F.fmt_sci(p["T2_peak"]), F.fmt_sci(p["D_peak"]), "yes" if p["constrained"] else "**no**"]
                    for i, p in enumerate(r["peaks"])] or [["–", "no regions", "", "", "", "", ""]]) + [""]
    m = r.get("model")
    if m:
        L += ["## Few-population model", "",
              f"{m['K']} population{'s' if m['K'] > 1 else ''} (BIC prefers {m['recommended_k']}), S(t, b) = Σ Aₖ exp(−t/T₂ₖ) exp(−b Dₖ), no offset; χ² per point {F.fmt(m['chi2_per_point'])}; "
              f"D allowed from {F.fmt_sci(m['d_window'][0])} to {F.fmt_sci(m['d_window'][1])} m²/s (what the b-values can resolve, unless widened). Intervals are least-squares {round(100 * 0.95)}% intervals.", ""]
        rows = []
        for i, p in enumerate(m["populations"], 1):
            notes = []
            if p["D_at_limit"]:
                notes.append(f"D at the {p['D_at_limit']} limit: a bound only")
            if p["T2_at_limit"]:
                notes.append(f"T₂ at the {p['T2_at_limit']} limit: a bound only")
            if not p["supported"] and not notes:
                notes.append("not supported by the data")
            f2 = lambda v, ci: F.fmt_sci(v) if ci[0] is None else F.interval(v, ci[0], ci[1], None, sci=True)
            rows.append([i, F.pct(p["fraction"]), f2(p["T2"], p["T2_ci"]), f2(p["D"], p["D_ci"]), "; ".join(notes) or "–"])
        L += _md_table(["#", "fraction", "T₂ (s)", "D (m²/s)", "note"], rows) + [""]
        L += _md_table(["populations", "χ² per point", "ΔBIC"], [[c["k"], F.fmt(c["chi2_per_point"]), F.fmt(c["d_bic"])] for c in m["comparison"]]) + [""]
        for w in m["warnings"]:
            L.append(f"> {w}")
        L.append("")
    L += _uncertainty_md(mcmc, boot)
    L += ["## Provenance", "", *[f"- {line}" for line in provenance.describe(prov)], "- full detail: `provenance.json`; the settings used: `params_used.toml`", ""]
    if files:
        L += ["## Files", "", *[f"- `{f}`" for f in sorted(files)], ""]
    return "\n".join(L)


def _uncertainty_md(mcmc, boot):
    L = []
    for name, r in (("MCMC", mcmc), ("Bootstrap", boot)):
        if not r:
            continue
        L += [f"## {name}", ""]
        if name == "MCMC":
            d = r["diagnostics"]
            L += [f"{r['nwalkers']} walkers × {r['steps_run']} steps (burn-in {r['burn']}); acceptance {F.fmt(d['acceptance'], 2)}; autocorrelation time {F.fmt(d['tau_max'])} steps; "
                  f"{F.fmt(d['n_eff'])} effective samples. σ {'sampled' if r['sample_sigma'] else 'fixed from the imaginary channel'}.", ""]
            rows = [[p["name"], F.interval(p["median"], p["lo"], p["hi"], p["sd"], sci=_sci_name(p["name"]))] for p in r["params"] + r["derived"]]
        else:
            L += [f"{r['replicates']} replicates, noise: {r['method']}; {r['failures']} failed.", ""]
            rows = [[p["name"], F.interval(p["median"], p["lo"], p["hi"], p["sd"], sci=_sci_name(p["name"]))] for p in (r["params"] + r["derived"] if r.get("kind") == "bootstrap_t2d" else (r.get("multiexp") or {}).get("params", []) + (r.get("multiexp") or {}).get("derived", []))]
        L += _md_table(["parameter", f"median [{round(100 * r['level'])}% interval]"], rows) + [""]
        for w in r["warnings"]:
            L.append(f"> {w}")
        L.append("")
    return L


def _sci_name(name):
    """Time constants and diffusion coefficients are always shown in scientific notation."""
    return "T2" in name or "T1" in name or name.startswith("D") or name.startswith("mean D")


def summary_markdown(res, prov, mcmc=None, boot=None, files=(), warnings=()):
    if res.get("mode") == "t2d":
        return _t2d_summary(res, prov, files, warnings, mcmc, boot)
    L = [f"# nmrdash results: {prov['dataset']}", ""]
    acq = prov.get("acquisition", {})
    t1 = res.get("mode") == "t1"
    sym = "T1" if t1 else "T2"
    when = next((f["modified_utc"] for f in prov["inputs"] if f["name"] in ("data.2d", "data.dat") or f["name"].lower().endswith(".tnt")), None)
    tecmag = acq.get("source") == "tecmag"
    written = "experiment date stored in the .tnt file" if tecmag else "written"
    if t1:
        L += [f"- Sequence: {acq.get('experiment', '?')} (saturation recovery), {len(res['decay']['t'])} delays", f"- Data {written}: {when or 'unknown'}",
              "- No imaginary channel in these data, so there is no measured noise σ (reduced χ² is not available; MCMC samples σ, the bootstrap resamples residuals).", ""]
    else:
        L += [f"- Sequence: {acq.get('experiment', '?')}, echo time {acq.get('echoTime', '?')} µs, {acq.get('nrEchoes', '?')} echoes, {acq.get('nrPnts', '?')} points per echo",
              f"- Data {written}: {when or 'unknown'}", f"- Echo processing: {'FT of each echo (signal vs z)' if res.get('mode') == 'ft' else 'integrate each echo'}; "
              f"autophase rotation {F.fmt(res['decay']['phase_deg'], 4)}°; noise σ from the imaginary channel: {F.fmt(res['decay'].get('noise_sigma'))}", ""]
    skip = res["decay"].get("skip", 0)
    if skip:
        L += [f"- The first {skip} {'delays' if t1 else 'echoes'} are excluded from every fit (they are still shown, as open markers).", ""]
    for w in warnings:
        L.append(f"> **Warning:** {w}")
    if warnings:
        L.append("")
    me = (res.get("multiexp") or {}).get("selected")
    if me:
        lvl = round(100 * me["ci_level"])
        shape = (lambda a, tt: f"{a} (1 − exp(−t/{tt}))") if t1 else (lambda a, tt: f"{a} exp(−t/{tt})")
        L += [("## Saturation-recovery fit" if t1 else "## Multi-exponential fit") + (" (window-summed decay)" if res.get("mode") == "ft" else ""), "",
              "S(t) = " + " + ".join(shape(f"A{'' if me['n'] == 1 else i}", f"{sym}{'' if me['n'] == 1 else ',' + str(i)}") for i in range(1, me["n"] + 1)) + (" + c" if me["offset"] else ""), ""]
        rows = []
        for i, c in enumerate(me["components"], 1):
            rows.append([i, F.pair(c["T2"], c["T2_se"], sci=True), F.interval(c["T2"], *c["T2_ci"], se=c["T2_se"], sci=True) if F.ok_unc(c["T2"], c["T2_se"]) else "undetermined",
                         F.fmt(c["A"]), F.pct(c["fraction"]) + (f" ± {F.pct(c['fraction_se'])}" if F.ok_unc(c["fraction"], c["fraction_se"]) else "")])
        L += _md_table(["#", f"{sym} (s) ± SE", f"{lvl}% interval", "amplitude", "fraction"], rows) + [""]
        stats = [("RSS", F.fmt_sci(me["rss"])), ("MSE", F.fmt_sci(me["mse"])), ("residual SD / signal range", F.pct(me["resid_sd_over_amp"], 2)),
                 ("noise σ (imaginary channel)", F.fmt(me["noise_sigma"])), ("reduced χ²", F.fmt(me["chi2_red"])), ("R²", F.fmt(me["r2"], 5)), ("degrees of freedom", me["dof"])]
        L += _md_table(["statistic", "value"], stats) + [""]
        for w in me["warnings"]:
            L.append(f"> {w}")
        if me["warnings"]:
            L.append("")
        cmp_ = res["multiexp"]["comparison"]
        if len(cmp_) > 1:
            L += ["", "Model comparison (Δ relative to the best; ΔBIC > 10 is strong evidence against a model):", ""]
            L += _md_table(["components", "reduced χ²", "ΔAIC", "ΔBIC"], [[c["n"], F.fmt(c["chi2_red"]), f"{c['d_aic']:.1f}", f"{c['d_bic']:.1f}"] for c in cmp_]) + [""]
            if "components" in cmp_[0]:
                L += ["All models, component by component (★ = lowest BIC; ⚠ = flagged):", ""]
                L += _md_table(["model", "ΔBIC", "component", f"{sym} (s) [interval]", "amplitude [interval]", "flags"], all_models_rows(res["multiexp"], sym)) + [""]
    il = res.get("ilt")
    if il:
        L += ["## ILT", "", f"α = {F.fmt_sci(il['alpha'])}, {il['n_steps']} grid points, T2 {F.fmt_sci(il['t2_min'])} – {F.fmt_sci(il['t2_max'])} s; "
              f"RMSE / signal range {F.pct(il['rmse_over_amp'], 2)}; χ² per point {F.fmt(il['chi2_per_point'])}", ""]
        L += _md_table(["peak T2 (s)", "mean T2 of peak (s)", "fraction"], [[F.fmt_sci(p["T2_peak"]), F.fmt_sci(p["T2_mean"]), F.pct(p["fraction"])] for p in il["peaks"]] or [["none", "", ""]]) + [""]
        if il.get("exp_markers"):
            L += [f"> Dotted lines and diamonds are the multi-exponential fit components (an independent least-squares fit, not ILT peaks): each sits at its fitted T2, drawn at the height an ILT peak holding the same amount of signal would have. A diamond on a peak top means the two methods agree; an offset in T2 or height is expected, since ILT peaks broaden and shift with α.", ""]
    ft, sp = res.get("ft"), res.get("spatial") or {}
    if ft:
        head, text = spatial_description(ft)
        L += [f"## {head}", "", text, ""]
    L += _uncertainty_md(mcmc, boot)
    L += ["## Provenance", "", *[f"- {line}" for line in provenance.describe(prov)], "- full detail: `provenance.json`; the settings used: `params_used.toml`", ""]
    if files:
        L += ["## Files", "", *[f"- `{f}`" for f in sorted(files)], ""]
    return "\n".join(L)
