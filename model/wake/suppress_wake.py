"""Small-count suppression for the Wake aggregate JSON files (same rule as public/pipeline/suppress.py: counts of 1 to 4
are never published).

  * A metrics table row (a dict with 'n' and 'n_well') whose wells or non-wells number 1 to 4 is replaced by a
    'suppressed' marker, because its rates would reveal the small count.
  * Any other integer from 1 to 4 under a count-like key is replaced by the string "<5".
Keys that are settings rather than counts (model parameters, years, repeat numbers) are left alone.
"""
SMALL = range(1, 5)
NOT_COUNTS = {"provenance", "model_params", "params", "repeat", "repeats", "n_target", "n_resamples", "year",
              "permit_start_year", "statewide_permit_law_year", "new_build_year", "max_homes_per_parcel",
              "orphan_well_radius_ft", "fold"}
MARK = "<5"


def is_table_row(o):
    return isinstance(o, dict) and "n" in o and "n_well" in o and isinstance(o["n"], int)


def suppress(o, key=None):
    if key in NOT_COUNTS:
        return o
    if is_table_row(o):
        n, w = o["n"], o["n_well"]
        if w in SMALL or (n - w) in SMALL:
            return {"suppressed": "fewer than 5 wells or non-wells in this group",
                    "n": n if n not in SMALL else MARK}
    if isinstance(o, dict):
        return {k: suppress(v, k) for k, v in o.items()}
    if isinstance(o, list):
        return [suppress(v, key) for v in o]
    if isinstance(o, bool):
        return o
    if isinstance(o, int) and o in SMALL:
        return MARK
    return o


def leaks(o, key=None, path=""):
    """Paths of any integer 1-4 left under a count-like key (used by the tests)."""
    out = []
    if key in NOT_COUNTS:
        return out
    if isinstance(o, dict):
        for k, v in o.items():
            out += leaks(v, k, f"{path}/{k}")
    elif isinstance(o, list):
        for i, v in enumerate(o):
            out += leaks(v, key, f"{path}[{i}]")
    elif isinstance(o, int) and not isinstance(o, bool) and o in SMALL:
        out.append(path)
    return out
