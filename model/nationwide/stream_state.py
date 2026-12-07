"""Stream one state's (or one part of a big state's) national inputs into WORK_DIR. run_state.py deletes WORK_DIR as
soon as the state's aggregates are written. Nothing here is house-level personal data: building outlines carry no
address or owner, and only each outline's centroid and area are kept.

  buildings.parquet      Overture Maps buildings (RELEASE below) in the area's bounding box plus a margin: id, centroid
                         lon/lat, outline area in sq ft, subtype, class. Read from Overture's public S3 bucket by DuckDB
                         with bounding-box filters, so only matching row groups travel; outlines are never stored.
  blocks.parquet         TIGER/Line 2024, 2020 tabulation blocks (GEOID20, COUNTYFP20, UR20, HOUSING20); the census.gov
                         zip is deleted after reading.
  places.parquet         TIGER/Line 2024 places, incorporated only (FUNCSTAT not 'S': census-designated places dropped).
  service_areas.parquet  EPA SAB v3 community-water-system polygons in the bounding box (GDAL byte-range read of EPA's
                         GeoPackage; the 686 MB file is never downloaded whole).
  epa.parquet            EPA 2020 block table for the state: GEOID_Block, Est_Wells_2020, Housing_Units,
                         Probability_Public, from EPA_DIR/epa_well_estimates_2020_blocks_<FIPS>.csv (written once for
                         many states by research/national/fetch_epa_states.py, which streams EPA's national file).

Usage (normally called by run_state.py):
    python stream_state.py STATE WORK_DIR EPA_DIR [--counties 001,003,...]
"""
import argparse
import csv
import os
import sys
import time

import geopandas as gpd
import pandas as pd
import requests
from pyproj import CRS

HERE = os.path.dirname(os.path.abspath(__file__))
RELEASE = "2026-11-18.0"
OVERTURE = f"s3://overturemaps-us-west-2/release/{RELEASE}/theme=buildings/type=building/*"
TIGER = "https://www2.census.gov/geo/tiger/TIGER2024"
SAB_GPKG = ("/vsicurl/https://media.githubusercontent.com/media/USEPA/ORD_SAB_Model/main/Version_History/3_0/"
            "Service_Areas_V_3_0.gpkg")
MARGIN_DEG = 0.01        # about 1 km: buildings just across the edge still count as neighbours
SQFT_PER_SQM = 10.7639104
UA = {"User-Agent": "Mozilla/5.0 (research script; student project)"}
EPA_COLS = ["GEOID_Block", "Est_Wells_2020", "Housing_Units", "Probability_Public"]


def state_row(abbr):
    with open(os.path.join(HERE, "states.csv")) as fh:
        for r in csv.DictReader(fh):
            if r["abbr"] == abbr.upper():
                return r
    raise SystemExit(f"unknown state {abbr}")


def feet_crs(code):
    """The state's equal-area CRS with feet as the unit, so every distance and area in national.py is in feet."""
    p = CRS(code).to_proj4()
    return CRS(p.replace("+units=m", "+units=ft"))


def download(url, path, tries=5):
    for k in range(tries):
        try:
            with requests.get(url, stream=True, timeout=600, headers=UA) as r:
                r.raise_for_status()
                with open(path, "wb") as fh:
                    for chunk in r.iter_content(1 << 20):
                        fh.write(chunk)
            return path
        except Exception as e:  # network hiccup: back off and retry
            print(f"retry {k}: {e}", file=sys.stderr)
            time.sleep(10 * (k + 1))
    raise SystemExit(f"failed: {url}")


def blocks(fips, W, counties=None):
    out = f"{W}/blocks.parquet"
    if not os.path.exists(out):
        z = download(f"{TIGER}/TABBLOCK20/tl_2024_{fips}_tabblock20.zip", f"{W}/blocks.zip")
        b = gpd.read_file(f"zip://{z}", engine="pyogrio", columns=["GEOID20", "COUNTYFP20", "UR20", "HOUSING20"])
        b.to_parquet(out)
        os.remove(z)
    b = gpd.read_parquet(out)
    return b[b.COUNTYFP20.isin(counties)] if counties else b


def places(fips, W):
    out = f"{W}/places.parquet"
    if not os.path.exists(out):
        z = download(f"{TIGER}/PLACE/tl_2024_{fips}_place.zip", f"{W}/places.zip")
        p = gpd.read_file(f"zip://{z}", engine="pyogrio", columns=["GEOID", "NAME", "FUNCSTAT", "LSAD"])
        p[p.FUNCSTAT.fillna("") != "S"].to_parquet(out)
        os.remove(z)
    return gpd.read_parquet(out)


def service_areas(bbox, W):
    out = f"{W}/service_areas.parquet"
    if not os.path.exists(out):
        s = gpd.read_file(SAB_GPKG, layer="CWS", engine="pyogrio", bbox=bbox, columns=["PWSID"])
        s.to_parquet(out)
    return gpd.read_parquet(out)


def epa(fips, EPA_DIR, W):
    out = f"{W}/epa.parquet"
    if not os.path.exists(out):
        src = f"{EPA_DIR}/epa_well_estimates_2020_blocks_{fips}.csv"
        if not os.path.exists(src):
            raise SystemExit(f"missing {src}: run research/national/fetch_epa_states.py {EPA_DIR} {fips} first")
        pd.read_csv(src, usecols=EPA_COLS, dtype={"GEOID_Block": str}).to_parquet(out)
    return pd.read_parquet(out)


def overture_buildings(bbox, W, area_crs, threads=2, memory="3GB"):
    """Centroid and outline area of every Overture building whose bounding box meets bbox (lon/lat)."""
    out = f"{W}/buildings.parquet"
    if os.path.exists(out):
        return out
    import duckdb
    xmin, ymin, xmax, ymax = bbox
    con = duckdb.connect()
    for s in ("INSTALL spatial", "LOAD spatial", "INSTALL httpfs", "LOAD httpfs", "SET s3_region='us-west-2'",
              f"SET threads={threads}", f"SET memory_limit='{memory}'",
              "SET geometry_always_xy = true"):  # DuckDB 2.0: Overture geometries are lon/lat (x, y)
        con.execute(s)
    tmp = out + ".part"
    con.execute(f"""
        COPY (
          SELECT id,
                 ST_X(ST_Centroid(geometry)) AS lon,
                 ST_Y(ST_Centroid(geometry)) AS lat,
                 ST_Area(ST_Transform(geometry, 'OGC:CRS84', '{area_crs}')) * {SQFT_PER_SQM} AS area_sqft,
                 subtype, class
          FROM read_parquet('{OVERTURE}', hive_partitioning = 1)
          WHERE bbox.xmin <= {xmax} AND bbox.xmax >= {xmin} AND bbox.ymin <= {ymax} AND bbox.ymax >= {ymin}
        ) TO '{tmp}' (FORMAT parquet, COMPRESSION zstd)""")
    os.replace(tmp, out)
    return out


def stream(abbr, W, EPA_DIR, counties=None):
    st = state_row(abbr)
    os.makedirs(W, exist_ok=True)
    b = blocks(st["fips"], W, counties)
    g = b.to_crs(4326)
    x0, y0, x1, y1 = g.total_bounds
    if x1 - x0 > 180:  # crosses the antimeridian (Alaska's western Aleutians): stream the western-hemisphere part only;
        x0, y0, x1, y1 = g[g.bounds.maxx < 0].total_bounds  # blocks past 180 deg count as blocks without buildings
        print(f"{abbr}: blocks cross the antimeridian; streaming buildings west of 180 deg only "
              f"({int((g.bounds.maxx >= 0).sum())} blocks east of it get none)")
    bbox =(x0 - MARGIN_DEG, y0 - MARGIN_DEG, x1 + MARGIN_DEG, y1 + MARGIN_DEG)
    places(st["fips"], W)
    service_areas(bbox, W)
    epa(st["fips"], EPA_DIR, W)
    t = time.time()
    overture_buildings(bbox, W, st["crs"], threads=int(os.environ.get("WELLCHECK_DUCKDB_THREADS", "2")),
                       memory=os.environ.get("WELLCHECK_DUCKDB_MEMORY", "3GB"))
    print(f"{abbr}: streamed buildings in {time.time() - t:.0f} s | bbox {tuple(round(v, 3) for v in bbox)}")
    return st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("state"); ap.add_argument("W"); ap.add_argument("EPA_DIR")
    ap.add_argument("--counties", default=None, help="comma-separated 3-digit county FIPS (parts of big states)")
    a = ap.parse_args()
    stream(a.state, a.W, a.EPA_DIR, a.counties.split(",") if a.counties else None)


if __name__ == "__main__":
    main()
