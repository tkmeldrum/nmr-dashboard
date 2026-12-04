"""CPMG profiles (Kea sequence CPMGFast, run through the profiles macro): a CPMG at each position of the mechanical lift.

Files in the folder (<name> is `expName` in acqu.par): `<name>.2d` holds the echo-integrated decays, complex, 64 echoes x 36 positions say (x = echo, y = position);
`<name>-position.1d` holds the lift positions. Everything else the macro writes (<name>.dat contrast sums, the -decaysRe/-decaysIm text copies, exptime, the plot files)
is not used. The positions are depths in micrometres, which decrease during the scan towards the magnet; this lab's convention is +z = towards the magnet, with z = 0 at the
greatest depth of the scan: z = max(depth) - depth. The decays then go through the same position-resolved analysis as an FT of each echo (see pipeline._run_profiles).
"""
from pathlib import Path

import numpy as np

from .kea_io import read_kea_binary


def find(d, params):
    """(decay file, position file) of a profiles scan in folder d, or None when they are not there (then the folder is read as a plain CPMG)."""
    d = Path(d)
    name = params.get("expName")
    cands = [(d / f"{name}.2d", d / f"{name}-position.1d")] if name else []
    cands += [(p.with_name(p.name[: -len("-position.1d")] + ".2d"), p) for p in sorted(d.glob("*-position.1d"))]
    return next(((a, b) for a, b in cands if a.is_file() and b.is_file()), None)


def load(d, params):
    """The scan as {z_um (n_pos,), S (n_pos, n_echo) complex, phased so the signal is real, depth_um, phase_deg, step_um, resolution_um}; positions sorted by increasing z."""
    found = find(d, params)
    if found is None:
        raise ValueError("the decay file <expName>.2d and the position file <expName>-position.1d were not both found next to acqu.par")
    data_path, pos_path = found
    h, spec = read_kea_binary(data_path)
    _, depth = read_kea_binary(pos_path)
    depth = np.asarray(depth, float).ravel()
    n_echo, n_pos = h["xDim"], h["yDim"]
    if len(depth) != n_pos:
        raise ValueError(f"{data_path.name} has {n_pos} positions but {pos_path.name} lists {len(depth)}")
    if "nrEchoes" in params and int(params["nrEchoes"]) != n_echo:
        raise ValueError(f"{data_path.name} has {n_echo} echoes but acqu.par says nrEchoes = {int(params['nrEchoes'])}")
    if n_pos < 2:
        raise ValueError("a profiles scan needs at least two positions")
    S = np.asarray(spec[: n_echo * n_pos]).reshape((n_echo, n_pos), order="F").T
    z = depth.max() - depth
    order = np.argsort(z, kind="stable")
    z, S, depth = z[order], S[order], depth[order]
    if np.any(np.diff(z) <= 0):
        raise ValueError("two positions in the scan are the same")
    phase_deg = 0.0
    if np.iscomplexobj(S):
        theta = -np.angle(S.sum())
        S = S * np.exp(1j * theta)
        phase_deg = float(np.degrees(theta))
    step = float(np.median(np.diff(z)))
    res = params.get("resolution")
    return {"z_um": z, "S": S, "depth_um": depth, "phase_deg": phase_deg, "step_um": step,
            "resolution_um": float(res) if isinstance(res, (int, float)) and res > 0 else step}
