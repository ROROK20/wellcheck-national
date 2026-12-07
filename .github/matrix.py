"""Print the job matrix for the national workflow: one task per state, or per part of a big state (CA, FL, TX), largest
first so the longest jobs start earliest. Optional argument: comma-separated tasks or states to run (blank = all).

Writes `matrix=[...]` for $GITHUB_OUTPUT.
"""
import csv
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rows = list(csv.DictReader(open(os.path.join(ROOT, "model", "nationwide", "states.csv"))))
only = {s.strip().upper() for s in (sys.argv[1] if len(sys.argv) > 1 else "").split(",") if s.strip()}


def size(r):
    return os.path.getsize(os.path.join(ROOT, "epa", f"epa_well_estimates_2020_blocks_{r['fips']}.csv.gz"))


tasks = []
for r in sorted(rows, key=lambda r: -size(r) / int(r["parts"])):
    n = int(r["parts"])
    for t in ([r["abbr"]] if n == 1 else [f"{r['abbr']}:{k}/{n}" for k in range(1, n + 1)]):
        if not only or t.upper() in only or r["abbr"] in only:
            tasks.append(t)
# explicit parts (e.g. VA:2/3) run as given, so any state can be split for a rerun
tasks += [t for t in sorted(only) if ":" in t and t not in tasks]
print("matrix=" + json.dumps(tasks))
