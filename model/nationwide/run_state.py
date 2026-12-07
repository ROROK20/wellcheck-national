"""Predict private-well households for every census block of one state (or one part of a big state) with the FROZEN
national model, and write block-level aggregates only. Workers never train; they all run the same model file.

Steps: stream the inputs (stream_state.py) -> house-size buildings (national.is_house_size) -> national features
(national.build_features, in chunks) -> well probability from the frozen model -> per-block aggregates
(national.aggregate_blocks) -> outputs -> the streamed inputs are deleted.

Outputs (no house-level row is ever written):
  OUT_DIR/blocks/<TASK>.csv.gz     one row per 2020 census block: housing units, EPA's estimated well households,
                                   house-size buildings scored, predicted well households (share called a well x housing
                                   units, and mean probability x housing units). Values from 1 to 4 shown as "<5".
  OUT_DIR/summary/<TASK>.json      state (or part) and county totals, stamped with the code commit, the model file's
                                   SHA-256, the Overture release, EPA's method for the state (well logs or all-or-
                                   nothing) and "validated": false (validation is done centrally, validate_national.py).

TASK is a state abbreviation (NC) or a part of a big state (TX:2/4 = the second of four strips of counties ordered
west to east).

Usage:
    python run_state.py TASK WORK_ROOT EPA_DIR OUT_DIR MODEL_DIR [--keep-raw] [--chunk 500000]
"""
import argparse
import datetime
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys

import geopandas as gpd
import lightgbm as lgb
import numpy as np
import pandas as pd
from pyproj import Transformer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import national as nt  # noqa: E402
import stream_state as ss  # noqa: E402
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "wake"))
from suppress_wake import suppress  # noqa: E402

COUNT_COLS = ["Housing_Units", "Est_Wells_2020", "buildings", "pred_well_households", "pred_well_households_prob"]


def parse_task(task):
    if ":" in task:
        st, part = task.split(":")
        k, n = part.split("/")
        return st.upper(), int(k), int(n)
    return task.upper(), 1, 1


def task_counties(blk, k, n):
    """Counties of part k of n: strips of counties ordered by the longitude of their block centroids."""
    if n == 1:
        return None
    c = blk.to_crs(4326).geometry.centroid.x.groupby(blk.COUNTYFP20.values).mean().sort_values()
    return list(np.array_split(c.index.values, n)[k - 1])


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def code_commit():
    try:
        c = subprocess.run(["git", "-C", HERE, "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                           check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", HERE, "status", "--porcelain", "--", "."], capture_output=True,
                               text=True).stdout.strip()
        return c + ("+uncommitted-changes" if dirty else "")
    except Exception:
        return "unknown"


def load_model(MODEL_DIR):
    meta = json.load(open(f"{MODEL_DIR}/model_meta.json"))
    path = f"{MODEL_DIR}/model_national.txt"
    sha = file_sha256(path)
    if meta.get("model_sha256") and meta["model_sha256"] != sha:
        raise SystemExit("model file does not match model_meta.json (sha256): refusing to run")
    return lgb.Booster(model_file=path), meta, sha


def score(W, st, blk, model, meta, chunk):
    fcrs = ss.feet_crs(st["crs"])
    b = pd.read_parquet(f"{W}/buildings.parquet")
    house = nt.is_house_size(b.area_sqft.values, b.subtype.values, b["class"].values)
    t = Transformer.from_crs(4326, fcrs, always_xy=True)
    x, y = t.transform(b.lon.values[house], b.lat.values[house])
    xy = np.column_stack([x, y])
    area = b.area_sqft.values[house]
    blk_f = blk.to_crs(fcrs)
    epa = pd.read_parquet(f"{W}/epa.parquet")
    sa = gpd.read_parquet(f"{W}/service_areas.parquet").to_crs(fcrs).geometry.values
    towns = gpd.read_parquet(f"{W}/places.parquet").to_crs(fcrs).geometry.values
    geoid, p = [], []
    for s in range(0, len(xy), chunk):
        f = nt.build_features(xy[s:s + chunk], area[s:s + chunk], xy, blk_f, epa, sa, towns)
        keep = f.GEOID20.notna().values
        if keep.any():  # a chunk can fall wholly outside the state's blocks (the bbox takes in neighbours)
            geoid.append(f.GEOID20.values[keep])
            p.append(model.predict(f.loc[keep, meta["features"]]))
        print(f"  scored {min(s + chunk, len(xy)):,} / {len(xy):,} house-size buildings", flush=True)
    stats = {"overture_buildings_in_bbox": int(len(b)), "house_size_buildings_in_bbox": int(house.sum())}
    return np.concatenate(geoid) if geoid else np.array([]), np.concatenate(p) if p else np.array([]), epa, stats


def epa_zero_gap(t):
    """Predicted well households in blocks where EPA's 2020 estimate counts zero wells (but has housing units)."""
    z = (t.Est_Wells_2020.fillna(0) == 0) & (t.Housing_Units > 0)
    return {"epa_zero_well_blocks": int(z.sum()),
            "housing_units_in_epa_zero_well_blocks": round(float(t.Housing_Units[z].sum())),
            "pred_well_households_in_epa_zero_well_blocks": round(float(t.pred_well_households[z].fillna(0).sum())),
            "pred_well_households_prob_in_epa_zero_well_blocks":
                round(float(t.pred_well_households_prob[z].fillna(0).sum()))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task"); ap.add_argument("WORK_ROOT"); ap.add_argument("EPA_DIR"); ap.add_argument("OUT_DIR")
    ap.add_argument("MODEL_DIR")
    ap.add_argument("--keep-raw", action="store_true"); ap.add_argument("--chunk", type=int, default=500000)
    a = ap.parse_args()
    abbr, k, n = parse_task(a.task)
    tag = abbr if n == 1 else f"{abbr}_p{k}of{n}"
    W = os.path.join(a.WORK_ROOT, tag)
    os.makedirs(W, exist_ok=True)
    model, meta, sha = load_model(a.MODEL_DIR)
    st = ss.state_row(abbr)
    counties = task_counties(ss.blocks(st["fips"], W), k, n)
    ss.stream(abbr, W, a.EPA_DIR, counties)
    blk = ss.blocks(st["fips"], W, counties)
    geoid, p, epa, stats = score(W, st, blk, model, meta, a.chunk)
    epa = epa[epa.GEOID_Block.isin(set(blk.GEOID20))]
    t = nt.aggregate_blocks(geoid, p, meta["threshold"], epa)

    os.makedirs(f"{a.OUT_DIR}/blocks", exist_ok=True)
    os.makedirs(f"{a.OUT_DIR}/summary", exist_ok=True)
    with gzip.open(f"{a.OUT_DIR}/blocks/{tag}.csv.gz", "wt") as fh:
        nt.suppress_small(t[["GEOID20"] + COUNT_COLS], COUNT_COLS).to_csv(fh, index=False)
    county = {c: nt.summarize(g, c) for c, g in t.groupby(t.GEOID20.str[:5])}
    for c, g in t.groupby(t.GEOID20.str[:5]):
        county[c].update(epa_zero_gap(g))
    out = {"task": a.task, "state": abbr, "generated": datetime.date.today().isoformat(),
           "code_commit": code_commit(), "model_sha256": sha, "model_trained_on": meta.get("trained_on"),
           "overture_release": ss.RELEASE, "epa_method_for_state": st["epa_method"],
           "validated": False,
           "note": ("unvalidated prediction: no well records were used here; validation is central "
                    "(validate_national.py) and only where public well records exist"),
           "worker": os.environ.get("WELLCHECK_WORKER", "unnamed"),
           "inputs": stats, "total": {**nt.summarize(t, abbr if n == 1 else tag), **epa_zero_gap(t)},
           "counties": county}
    json.dump(suppress(out), open(f"{a.OUT_DIR}/summary/{tag}.json", "w"), indent=1)
    print(json.dumps(out["total"], indent=1))
    if not a.keep_raw:
        shutil.rmtree(W, ignore_errors=True)
        print("deleted streamed inputs:", W)


if __name__ == "__main__":
    main()
