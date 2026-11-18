"""Multi-exponential fitting with confidence intervals and model comparison.

    decay      (CPMG, T2):                    y(t) = sum_i A_i exp(-t / T_i)        [+ c]
    saturation (saturation recovery, T1):     y(t) = sum_i A_i (1 - exp(-t / T_i))  [+ c]

The time constants are stored under the key "T2" in the results whichever kind was fitted (the key is a name, not a
claim); result["symbol"] says whether they are T2 or T1.

Uncertainties come from the least-squares covariance (Jacobian at the optimum,
scaled by the residual variance), as Student-t intervals; derived quantities
(total amplitude, fractions, amplitude-weighted mean T2) use first-order error
propagation with the full covariance. MCMC is a separate, later option.
"""
import itertools

import numpy as np
from scipy import stats
from scipy.optimize import curve_fit

from . import inference, physics

N_STARTS = 12
KERNELS = {"decay": physics.decay_factor, "saturation": physics.recovery_factor}      # the basic factors live in physics.py
SYMBOL = {"decay": "T2", "saturation": "T1"}


def model(t, p, n, offset, kind="decay"):
    A, T = p[0:2 * n:2], p[1:2 * n:2]
    c = p[2 * n] if offset else 0.0
    return (physics.multi_exp if kind == "decay" else physics.multi_saturation)(t, A, T, c)


def _bounds(t, n, offset):
    lo_T, hi_T = t[0] / 10.0, t[-1] * 10.0
    lo = [0.0, lo_T] * n + ([-np.inf] if offset else [])
    hi = [np.inf, hi_T] * n + ([np.inf] if offset else [])
    return (lo, hi), (lo_T, hi_T)


def _starts(t, y, n, offset, lo_T, hi_T, rng, n_starts, kind="decay"):
    tiny = 1e-12 * max(1.0, float(np.max(np.abs(y))))
    if kind == "saturation":                       # recovery: starts near zero, rises to a plateau
        base = 0.0
        amp = max(float(y[-1]), tiny)
        reached = np.flatnonzero(y >= 0.63 * amp)
        t63 = float(t[reached[0]]) if len(reached) else float(t[-1] / 3)       # where it has recovered 63%
        T = np.geomspace(max(t63 / 3, lo_T * 2), min(t63 * 3, hi_T / 2), n) if n > 1 else np.array([t63])
    else:
        base = float(np.mean(y[-max(3, len(y) // 20):])) if offset else 0.0
        amp = max(float(y[0] - base), tiny)
        T = np.geomspace(max(t[0] * 2, lo_T * 5), max(t[-1] / 2, lo_T * 10), n) if n > 1 else np.array([t[-1] / 3])
    yield np.ravel(np.column_stack([np.full(n, amp / n), T])).tolist() + ([base] if offset else [])
    for _ in range(n_starts - 1):
        T = np.sort(np.exp(rng.uniform(np.log(lo_T * 3), np.log(hi_T / 3), n)))
        A = amp * rng.dirichlet(np.ones(n))
        yield np.ravel(np.column_stack([A, T])).tolist() + ([base] if offset else [])


CORRELATION_WARNING = 0.95      # |correlation| between two fitted parameters above which the least-squares intervals are not trusted


def _strongest_correlation(pcov, se, n, offset, sym):
    """The largest |correlation| between two fitted parameters (from the covariance): {r, a, b} with readable names, or None."""
    if not np.all(np.isfinite(se)) or np.any(se <= 0) or len(se) < 2:
        return None
    C = np.abs(pcov / np.outer(se, se))
    np.fill_diagonal(C, 0.0)
    i, j = np.unravel_index(int(np.argmax(C)), C.shape)
    name = lambda k: "the offset" if (offset and k == 2 * n) else f"the {'amplitude' if k % 2 == 0 else sym} of component {k // 2 + 1}"
    return {"r": float(C[i, j]), "a": name(min(i, j)), "b": name(max(i, j))}


def _numeric_jacobian(f, p):
    f0 = np.atleast_1d(f(p))
    J = np.empty((len(f0), len(p)))
    for k in range(len(p)):
        h = 1e-6 * max(abs(p[k]), 1e-12)
        q = p.copy()
        q[k] += h
        J[:, k] = (np.atleast_1d(f(q)) - f0) / h
    return f0, J


def fit(t, y, n, offset=True, ci_level=0.95, seed=0, n_starts=N_STARTS, sigma=None, p0=None, kind="decay"):
    """Fit one model; returns a JSON-friendly dict (NaN where not estimable).

    n_starts : number of starting guesses (the best of them is kept); fewer is faster.
    sigma : noise SD of y (e.g. from the imaginary channel); enables the reduced chi-square.
    p0 : starting point [A1, T1, ..., (c)] tried first; if it converges no other start is used (fast refits, e.g. bootstrap).
    kind : "decay" (CPMG, T2) or "saturation" (saturation recovery, T1).
    """
    sym = SYMBOL[kind]
    t = np.asarray(t, float)
    y = np.asarray(y, float)
    N = len(t)
    k = 2 * n + int(offset)
    if N <= k + 1:
        raise ValueError(f"{n} component{'s' if n > 1 else ''} need more than {k + 1} data points (have {N})")
    bounds, (lo_T, hi_T) = _bounds(t, n, offset)
    rng = np.random.default_rng(seed)

    best = None
    starts = _starts(t, y, n, offset, lo_T, hi_T, rng, n_starts, kind)
    user_start = None
    if p0 is not None:
        user_start = list(np.clip(p0, bounds[0], bounds[1]))
        starts = itertools.chain([user_start], starts)
    for p0 in starts:
        try:
            popt, pcov = curve_fit(lambda tt, *p: model(tt, np.array(p), n, offset, kind), t, y,
                                   p0=p0, bounds=bounds, maxfev=4000)
        except (RuntimeError, ValueError):
            continue
        rss = float(np.sum((y - model(t, popt, n, offset, kind)) ** 2))
        if best is None or rss < best[0]:
            best = (rss, popt, pcov)
        if user_start is not None and best is not None:
            break                                    # a supplied starting point that converged is enough
    if best is None:
        raise RuntimeError(f"{n}-component fit did not converge")
    rss, p, pcov = best

    # order components fast -> slow, permuting the covariance to match
    order = np.argsort(p[1:2 * n:2])
    idx = [j for o in order for j in (2 * o, 2 * o + 1)] + ([2 * n] if offset else [])
    p, pcov = p[idx], pcov[np.ix_(idx, idx)]

    dof = N - k
    s2 = rss / dof
    tcrit = inference.student_t_critical(ci_level, dof)
    finite = bool(np.all(np.isfinite(pcov)))
    se = np.sqrt(np.diag(pcov)) if finite else np.full(len(p), np.nan)

    A, T = p[0:2 * n:2], p[1:2 * n:2]

    def derived(q):
        a, tt = q[0:2 * n:2], q[1:2 * n:2]
        tot = a.sum()
        return np.concatenate([[tot, (a * tt).sum() / tot], a / tot])

    d0 = derived(p)
    if finite and d0[0] > 0:
        _, J = _numeric_jacobian(derived, p)
        d_se = np.sqrt(np.clip(np.diag(J @ pcov @ J.T), 0, None))
    else:
        d_se = np.full(len(d0), np.nan)

    warnings = []
    if not finite:
        warnings.append("Parameter uncertainties could not be estimated (components are not resolved; try fewer components).")
    at_lo = [i for i in range(n) if T[i] <= lo_T * 1.01]
    at_hi = [i for i in range(n) if T[i] >= hi_T * 0.99]
    if at_lo or at_hi:
        warnings.append(f"A {sym} hit the edge of the allowed range; treat it as unresolved.")
    if n > 1 and np.any(np.diff(T) / T[1:] < 0.1):
        warnings.append(f"Two {sym} components are within 10% of each other; consider fewer components.")
    total = max(abs(d0[0]), 1e-300)
    unsupported = [i for i in range(n)
                   if A[i] < 1e-3 * total or (finite and np.isfinite(se[2 * i]) and A[i] - tcrit * se[2 * i] <= 0 and A[i] < 0.05 * total)]
    for i in unsupported:
        why = "its amplitude is essentially zero" if A[i] < 1e-3 * total else "its amplitude is consistent with zero (the confidence interval includes 0)"
        warnings.append(f"Component {i + 1} ({sym} = {T[i]:.3g} s) is not supported by the data: {why}. "
                        f"Try {max(n - len(unsupported), 1)} component{'s' if n - len(unsupported) > 1 else ''}.")

    corr = _strongest_correlation(pcov, se, n, offset, sym) if finite else None
    if corr and corr["r"] >= CORRELATION_WARNING:
        warnings.append(f"The fitted parameters trade off against each other (|r| = {corr['r']:.3f} between {corr['a']} and {corr['b']}), so the least-squares intervals understate "
                        "the uncertainty: in tests on synthetic data with known values, 95% intervals of fits like this contained the true value only 75-85% of the time. "
                        "Check with MCMC or the bootstrap (Advanced settings), or use fewer components.")
    if finite:
        for i in range(n):
            if T[i] - tcrit * se[2 * i + 1] <= 0:
                warnings.append(f"The {sym} of component {i + 1} is poorly determined (its confidence interval includes 0).")
    comps = []
    for i in range(n):
        flags = []
        if not finite:
            flags.append("uncertainty not estimable")
        else:
            if T[i] - tcrit * se[2 * i + 1] <= 0:
                flags.append(f"{sym} CI includes 0")
            if A[i] - tcrit * se[2 * i] <= 0:
                flags.append("amplitude CI includes 0")
        if T[i] <= lo_T * 1.01:
            flags.append(f"{sym} at lower bound")
        if T[i] >= hi_T * 0.99:
            flags.append(f"{sym} at upper bound")
        comps.append({
            "T2": T[i], "T2_se": se[2 * i + 1], "T2_ci": [T[i] - tcrit * se[2 * i + 1], T[i] + tcrit * se[2 * i + 1]],
            "A": A[i], "A_se": se[2 * i], "A_ci": [A[i] - tcrit * se[2 * i], A[i] + tcrit * se[2 * i]],
            "fraction": d0[2 + i], "fraction_se": d_se[2 + i], "flags": flags,
        })
    model_flags = [f"parameters trade off (correlation {corr['r']:.2f}: {corr['a']} vs {corr['b']})"] if corr and corr["r"] >= CORRELATION_WARNING else []
    t_dense = np.linspace(0, t[-1], 400)
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    # Denominator for the normalised residual: the fitted signal's range over the sampled echoes. Unlike the sum
    # of component amplitudes it cannot be inflated by degenerate (cancelling) components, so it is comparable
    # between models of different order.
    amp = float(np.ptp(model(t, p, n, offset, kind)))
    return {
        "mse": rss / N,
        # amplitude- and N-independent measures of fit quality
        "signal_range": amp,
        "resid_sd_over_amp": float(np.sqrt(s2) / amp) if amp > 0 else None,
        "noise_sigma": sigma,
        "chi2_red": inference.reduced_chi2(rss, sigma, dof),
        "n": n, "offset": offset, "ci_level": ci_level, "t_crit": tcrit, "dof": dof, "kind": kind, "symbol": sym,
        "components": comps,
        "offset_value": p[2 * n] if offset else None,
        "offset_se": se[2 * n] if offset else None,
        "total_amplitude": d0[0], "total_amplitude_se": d_se[0],
        "mean_T2": d0[1], "mean_T2_se": d_se[1],
        "rss": rss, "rmse": float(np.sqrt(rss / N)), "resid_sd": float(np.sqrt(s2)),
        "r2": 1 - rss / ss_tot if ss_tot > 0 else None,
        "aic": inference.information_criteria(rss, N, k)[0], "bic": inference.information_criteria(rss, N, k)[1],
        "n_params": k,
        "fit": model(t, p, n, offset, kind), "resid": y - model(t, p, n, offset, kind),
        "t_dense": t_dense, "fit_dense": model(t_dense, p, n, offset, kind),
        "warnings": warnings, "unsupported": [i + 1 for i in unsupported], "max_correlation": corr, "model_flags": model_flags,
    }


def fit_with_comparison(t, y, n, offset=True, ci_level=0.95, compare_up_to=4, sigma=None, kind="decay"):
    """Fit the chosen n and, for model selection, 1..max(n, compare_up_to) ranked by BIC.

    AIC/BIC only mean something as differences between models fitted to the same data, so each row
    carries d_aic / d_bic relative to the best model (0 for the best).
    """
    selected = fit(t, y, n, offset, ci_level, sigma=sigma, kind=kind)
    rows = []
    for m in range(1, max(n, compare_up_to) + 1):
        try:
            f = selected if m == n else fit(t, y, m, offset, ci_level, sigma=sigma, kind=kind)
        except (ValueError, RuntimeError):
            continue
        rows.append({"n": m, "n_params": f["n_params"], "rss": f["rss"], "mse": f["mse"],
                     "resid_sd_over_amp": f["resid_sd_over_amp"], "chi2_red": f["chi2_red"],
                     "aic": f["aic"], "bic": f["bic"], "components": f["components"], "offset_value": f["offset_value"], "offset_se": f["offset_se"],
                     "model_flags": f["model_flags"]})
    if rows:
        a0, b0 = min(r["aic"] for r in rows), min(r["bic"] for r in rows)
        for r in rows:
            r["d_aic"], r["d_bic"] = r["aic"] - a0, r["bic"] - b0
    best = min(rows, key=lambda r: r["bic"])["n"] if rows else n
    return {"selected": selected, "comparison": rows, "recommended_n": best}


def flatten_models(mx, sym="T2"):
    """One dict per fitted component of every model in a comparison (fit_with_comparison's result), for tables and CSV.

    Each dict: n (components in the model), bic, d_bic, best (lowest BIC), selected (the model shown in the main results), component (1.. or "offset"),
    T2/T2_se/T2_ci/A/A_se/A_ci/fraction (None for the offset row, where A is the offset value), flags (list of strings; the model-level flags go on its first row).
    """
    out = []
    for r in mx["comparison"]:
        base = {"n": r["n"], "bic": r["bic"], "d_bic": r["d_bic"], "best": r["n"] == mx["recommended_n"], "selected": r["n"] == mx["selected"]["n"]}
        for i, c in enumerate(r["components"]):
            flags = list(c["flags"]) + (r["model_flags"] if i == 0 else [])
            out.append({**base, "component": i + 1, "T2": c["T2"], "T2_se": c["T2_se"], "T2_ci": c["T2_ci"], "A": c["A"], "A_se": c["A_se"], "A_ci": c["A_ci"],
                        "fraction": c["fraction"], "flags": flags})
        if r["offset_value"] is not None:
            out.append({**base, "component": "offset", "T2": None, "T2_se": None, "T2_ci": None, "A": r["offset_value"], "A_se": r["offset_se"], "A_ci": None, "fraction": None, "flags": []})
    return out
