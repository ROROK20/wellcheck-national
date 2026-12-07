"""Roll the per-state summaries (OUT_DIR/summary/*.json from run_state.py) into one national JSON and a short table.
Parts of big states (TX_p2of4 ...) are added up into their state. Aggregates only.

Usage:
    python summarize_national.py OUT_DIR NATIONAL_JSON
"""
import collections
import glob
import json
import os
import sys

KEYS = ["blocks", "blocks_with_scored_buildings", "house_size_buildings", "housing_units_2020",
        "epa_well_households_2020", "pred_well_households", "pred_well_households_prob",
        "housing_units_in_blocks_without_buildings", "epa_zero_well_blocks", "housing_units_in_epa_zero_well_blocks",
        "pred_well_households_in_epa_zero_well_blocks", "pred_well_households_prob_in_epa_zero_well_blocks"]


def num(v):
    return v if isinstance(v, (int, float)) else 0


def main():
    out_dir, dest = sys.argv[1], sys.argv[2]
    states = collections.OrderedDict()
    meta = {}
    for f in sorted(glob.glob(os.path.join(out_dir, "summary", "*.json"))):
        s = json.load(open(f))
        st = s["state"]
        row = states.setdefault(st, {"state": st, "parts": 0, "epa_method": s.get("epa_method_for_state"),
                                     **{k: 0 for k in KEYS}})
        row["parts"] += 1
        for k in KEYS:
            row[k] += num(s["total"].get(k))
        meta.setdefault("model_sha256", s.get("model_sha256"))
        meta.setdefault("overture_release", s.get("overture_release"))
        meta.setdefault("code_commit", s.get("code_commit"))
    us = {k: sum(r[k] for r in states.values()) for k in KEYS}
    by_method = {}
    for m in sorted({r["epa_method"] for r in states.values()}):
        rs = [r for r in states.values() if r["epa_method"] == m]
        by_method[m] = {"states": len(rs), **{k: sum(r[k] for r in rs) for k in KEYS}}
    res = {"what": "WellCheck national run: frozen model applied to every finished state; UNVALIDATED predictions "
                   "except where county well records exist (see the validation file)",
           "states_finished": len(states), **meta, "us_total_so_far": us, "by_epa_method": by_method,
           "states": list(states.values())}
    json.dump(res, open(dest, "w"), indent=1)
    print(f"{len(states)} states | US so far: buildings {us['house_size_buildings']:,} | housing units "
          f"{us['housing_units_2020']:,} | EPA well households {us['epa_well_households_2020']:,} | predicted "
          f"{us['pred_well_households']:,} (prob-sum {us['pred_well_households_prob']:,}) | predicted in EPA zero-well "
          f"blocks {us['pred_well_households_in_epa_zero_well_blocks']:,}")
    for r in sorted(states.values(), key=lambda r: -r["housing_units_2020"]):
        print(f"{r['state']:3} {r['epa_method'] or '':15} HU {r['housing_units_2020']:>11,} EPA {r['epa_well_households_2020']:>9,}"
              f" pred {r['pred_well_households']:>9,} prob {r['pred_well_households_prob']:>9,}"
              f" inEPA0 {r['pred_well_households_in_epa_zero_well_blocks']:>8,}")


if __name__ == "__main__":
    main()
