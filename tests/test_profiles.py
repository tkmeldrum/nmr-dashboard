"""CPMG profiles (Kea CPMGFast): a CPMG at each lift position, analysed like an FT of each echo but with the position axis from the scan."""
import csv

import numpy as np
import pytest

from nmrdash import params as P, runner
from nmrdash.pipeline import load, process

from sample_data import PRIVATE_PROFILES, cpmg_profiles

SETTINGS = {"exclude_first": 0, "echo": "integrate", "ft": {"min_signal_pct": 5},
            "multiexp": {"enabled": True, "n": 1, "offset": False, "ci_level": 0.95, "compare": False},
            "ilt": {"enabled": False}}


def test_a_profiles_scan_loads_with_z_zero_at_the_greatest_depth_and_plus_z_towards_the_magnet(tmp_path):
    info = load(cpmg_profiles(tmp_path / "s"))
    assert info["supported"] and info["profiles"] and info["kind"] == "cpmg" and info["is_cpmg"]
    raw = info["raw"]
    assert raw["n_points"] == 36 and raw["n_echoes"] == 64
    z = np.array(raw["z_um"])
    assert z[0] == 0 and z[-1] == 700 and np.all(np.diff(z) == 20)                 # depth 1000 -> 300 becomes z = 0 -> 700
    prof = np.hypot(np.array(raw["real"]), np.array(raw["imag"])).sum(axis=1)
    assert z[prof.argmax()] == 380                                                  # the layer at depth 620


def test_profiles_are_processed_per_position_whatever_the_echo_setting_says(tmp_path):
    load(cpmg_profiles(tmp_path / "s"))
    r = process(SETTINGS)                                                           # echo "integrate" is overridden: the data are position-resolved already
    assert r["mode"] == "ft" and r["ft"]["profiles"] is True
    lo, hi = r["ft"]["window"]
    assert lo < 380 < hi and (lo, hi) != tuple(r["ft"]["view"])                    # the fitted span is narrower than what is shown
    assert r["ft"]["view"] == [0.0, 700.0] and r["ft"]["n_positions"] == 36          # every measured position is kept and drawn
    assert r["ft"]["n_positions_kept"] < 36                                          # only those with signal are fitted
    assert len(r["spatial"]["multiexp"]["z_um"]) == 36 and not all(r["spatial"]["multiexp"]["ok"])
    sp = r["spatial"]["multiexp"]
    z, T2, A = np.array(sp["z_um"]), np.array(sp["T2"][0], float), np.array(sp["A"][0], float)
    centre = (np.abs(z - 380) <= 20) & np.isfinite(T2)
    assert centre.any() and T2[centre] == pytest.approx(0.004, rel=0.15)
    assert z[np.nanargmax(A)] in (360.0, 380.0, 400.0)
    assert r["decay"]["phase_deg"] == pytest.approx(-40, abs=3)                    # the scan was made with a 40 degree phase


def test_a_run_writes_the_spatial_outputs_with_profiles_wording(tmp_path):
    folder = cpmg_profiles(tmp_path / "s")
    p = P.defaults()
    p["multiexp"]["n"] = 1
    row = runner.run_dataset(folder, p, quiet=True)
    assert row["status"] == "ok" and row["mode"] == "ft" and row["kind"] == "cpmg"
    out = runner.Path(row["output_dir"])
    names = {f.name for f in out.iterdir()}
    assert {"ft_profile.csv", "spatial_multiexp.csv", "summary.md", "report.pdf", "spatial.png"} <= names
    md = (out / "summary.md").read_text()
    assert "Spatial analysis (position profiles)" in md and "G =" not in md and "lift positions" in md
    rows = list(csv.DictReader(open(out / "ft_profile.csv")))
    assert float(rows[0]["z_um"]) == 0 and len(rows) == 36


def test_a_scan_without_its_position_file_is_declined_with_a_reason(tmp_path):
    folder = cpmg_profiles(tmp_path / "s")
    (folder / "scan-position.1d").unlink()
    info = load(folder)
    assert not info["supported"] and "CPMGFast" in info["reason"]


@pytest.mark.skipif(not PRIVATE_PROFILES.is_dir(), reason="the private profiles example is not in this checkout")
def test_the_real_profiles_scan_loads_and_is_fitted():
    info = load(PRIVATE_PROFILES, fallback_to_mtime=False)
    assert info["supported"] and info["profiles"] and info["raw"]["n_points"] == 36 and info["raw"]["n_echoes"] == 64
    z = np.array(info["raw"]["z_um"])
    assert z[0] == 0 and z[-1] == 700
    r = process({**SETTINGS, "multiexp": {**SETTINGS["multiexp"], "n": 2, "offset": True}})
    assert r["ft"]["profiles"] and r["ft"]["n_positions_kept"] >= 5
    assert 300 < np.array(r["ft"]["z_um"])[np.argmax(r["ft"]["profile"])] < 460                  # the layer sits near depth 620 (z = 380)
    assert all(c["T2"] > 0 for c in r["multiexp"]["selected"]["components"])


def test_the_reason_names_the_files_a_cpmgfast_folder_needs(tmp_path):
    folder = cpmg_profiles(tmp_path / "s")
    (folder / "scan.2d").unlink()
    info = load(folder)
    assert not info["supported"] and 'expected "scan.2d" and "scan-position.1d"' in info["reason"] and "scan-position.1d" in info["reason"].split("found")[1]
