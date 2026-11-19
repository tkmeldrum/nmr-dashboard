"""The all-models comparison: components of every fitted model, with flags for intervals that include 0, values at the bound, and degeneracy."""
import csv

import numpy as np

from nmrdash import multiexp, outputs, params as P, runner


def _decay(seed=1):
    rng = np.random.default_rng(seed)
    t = np.arange(1, 301) * 400e-6
    y = 6000 * np.exp(-t / 0.007) + 6000 * np.exp(-t / 0.08) + 500 + rng.normal(0, 300, t.size)
    return t, y


def test_comparison_keeps_every_models_components_and_flags_the_over_fitted_ones():
    t, y = _decay()
    mx = multiexp.fit_with_comparison(t, y, 2, True, 0.95, 4, sigma=300)
    assert [r["n"] for r in mx["comparison"]] == [1, 2, 3, 4]
    assert all(len(r["components"]) == r["n"] for r in mx["comparison"])
    assert mx["recommended_n"] == 2
    two, four = mx["comparison"][1], mx["comparison"][3]
    assert not any(c["flags"] for c in two["components"])                       # the right model is clean
    assert any("CI includes 0" in f for c in four["components"] for f in c["flags"])  # the over-fitted one is not


def test_flatten_models_marks_best_and_selected_and_adds_an_offset_row():
    t, y = _decay()
    mx = multiexp.fit_with_comparison(t, y, 3, True, 0.95, 4, sigma=300)
    rows = multiexp.flatten_models(mx)
    assert {r["n"] for r in rows if r["best"]} == {mx["recommended_n"]}
    assert {r["n"] for r in rows if r["selected"]} == {3}
    assert sum(r["component"] == "offset" for r in rows) == 4
    assert sum(isinstance(r["component"], int) for r in rows) == 1 + 2 + 3 + 4


def test_flag_for_a_component_at_the_fit_bound():
    t = np.arange(1, 201) * 400e-6
    y = 1000 * np.exp(-t / (100 * t[-1])) + np.random.default_rng(0).normal(0, 1, t.size)     # nearly flat: T2 runs to the upper limit
    mx = multiexp.fit_with_comparison(t, y, 1, False, 0.95, 1)
    assert any("at upper bound" in f for c in mx["selected"]["components"] for f in c["flags"])


def test_all_models_csv_and_summary_are_written(tmp_path):
    folder = next(p for p in (runner.Path("test_data") / "kea_cpmg_snr30",) if p.exists())
    p = P.defaults()
    row = runner.run_dataset(folder, p, quiet=True)
    out = runner.Path(row["output_dir"])
    table = list(csv.DictReader(open(out / "multiexp_all_models.csv")))
    assert {r["model_components"] for r in table} == {"1", "2", "3", "4"}
    assert sum(r["lowest_bic"] == "1" for r in table if r["component"] == "1") == 1
    assert "T2_pct_error" in table[0]
    md = (out / "summary.md").read_text()
    assert "All models, component by component" in md and "★" in md and "⚠" in md


def test_robust_ylim_ignores_a_few_wild_amplitudes_and_leaves_clean_data_alone():
    from nmrdash import figures
    rng = np.random.default_rng(0)
    clean = rng.uniform(800, 1200, 60)
    assert figures.robust_ylim([clean]) is None
    wild = clean.copy()
    wild[[5, 40]] = [5e6, -3e6]
    lo, hi, out = figures.robust_ylim([wild])
    assert sorted(i for _, i, _ in out) == [5, 40] and 1200 < hi < 2000 and lo <= 0
    assert hi < 5e4 and figures.robust_ylim([np.array([1.0, 2.0])]) is None
