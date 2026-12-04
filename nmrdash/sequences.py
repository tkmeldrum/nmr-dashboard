"""Which analysis a dataset gets, read from the sequence name in acqu.par (the `experiment` key)."""
import re

# normalised name -> kind. Spelling variants (case, hyphens, spaces) are tolerated: "SSE-T2" == "SSET2".
KINDS = {"cpmg": "cpmg", "cpmgfast": "cpmg", "t1sat": "t1", "sset2": "t2d"}      # CPMGFast (the profiles macro) is a CPMG at each lift position: see pipeline._load_profiles

ANALYSIS = {
    "cpmg": "exponential decay (T₂)",
    "t1": "saturation recovery (T₁)",
    "t2d": "T₂–D correlation",
}
SUPPORTED = {"cpmg", "t1", "t2d"}

# Some Kea software versions write no `experiment` entry. The page then offers these names to pick from; CPMG is the default.
CHOICES = ["CPMG", "T1Sat", "SSE-T2"]
DEFAULT = "CPMG"


def normalise(name):
    return re.sub(r"[^a-z0-9]", "", str(name or "").lower())


def kind_of(params):
    """'cpmg', 't1', 't2d' or None for an unrecognised sequence."""
    return KINDS.get(normalise(params.get("experiment")))


def describe(params):
    """{kind, supported, analysis, reason} for the page and the runner."""
    kind = kind_of(params)
    name = params.get("experiment")
    if kind is None:
        return {"kind": None, "supported": False, "analysis": None,
                "reason": f'the sequence "{name}" is not one nmrdash can analyse (CPMG, T1Sat)' if name else "acqu.par has no `experiment` entry"}
    if kind not in SUPPORTED:
        return {"kind": kind, "supported": False, "analysis": ANALYSIS[kind],
                "reason": f'{ANALYSIS[kind]} analysis (sequence "{name}") is not available yet'}
    return {"kind": kind, "supported": True, "analysis": ANALYSIS[kind], "reason": ""}
