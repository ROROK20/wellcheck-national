"""Behaviour tests for the national feature and aggregation code (synthetic data, no downloads).

Run:  .venv/bin/python -m pytest -q public/model/nationwide/tests
"""
import os
import sys

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import box

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import national as nt  # noqa: E402


def test_house_size_rule():
    a = [300, 400, 2500, 10000, 12000, 2500, 2500, 2500]
    sub = [None, None, None, None, None, "commercial", "residential", None]
    cls = [None, None, None, None, None, None, None, "garage"]
    assert list(nt.is_house_size(a, sub, cls)) == [False, True, True, True, False, False, True, False]


def test_counts_exclude_self():
    xy = np.array([[0, 0], [100, 0], [650, 0], [2000, 0]], dtype=float)
    assert list(nt.count_within(xy, xy, 500)) == [1, 1, 0, 0]
    assert list(nt.count_within(xy, xy, 1500)) == [2, 2, 3, 1]
    assert list(nt.count_within(xy, np.array([[50.0, 0]]), 500, query_in_all=False)) == [2]


def test_service_area_and_blocks_and_towns():
    sa = [box(0, 0, 1000, 1000)]
    xy = np.array([[500, 500], [900, 500], [1300, 500], [5000, 5000]], dtype=float)
    ins, edge = nt.service_area_features(xy, sa)
    assert list(ins) == [1, 1, 0, 0]
    assert np.allclose(edge[:3], [-500, -100, 300])
    ins0, edge0 = nt.service_area_features(xy, [])
    assert list(ins0) == [0, 0, 0, 0] and (edge0 == nt.EDGE_CAP_FT).all()
    blocks = gpd.GeoDataFrame({"GEOID20": ["A", "B"], "UR20": ["U", "R"]},
                              geometry=[box(0, 0, 1000, 1000), box(1000, 0, 2000, 1000)], crs=2264)
    assert list(nt.block_of(np.array([[500, 500], [1500, 500], [1500, 1100], [9000, 9000]], float), blocks)) == \
        [0, 1, 1, -1]
    assert list(nt.in_any(xy, [box(400, 400, 600, 600)])) == [True, False, False, False]


def test_build_and_aggregate():
    blocks = gpd.GeoDataFrame({"GEOID20": ["A", "B"], "UR20": ["U", "R"]},
                              geometry=[box(0, 0, 1000, 1000), box(1000, 0, 2000, 1000)], crs=2264)
    epa = pd.DataFrame({"GEOID_Block": ["A", "B", "C"], "Est_Wells_2020": [0.0, 8.0, 3.0],
                        "Housing_Units": [10.0, 10.0, 3.0], "Probability_Public": [0.95, 0.1, 0.2]})
    xy = np.array([[100, 100], [200, 100], [1500, 500], [1600, 500]], dtype=float)
    f = nt.build_features(xy, [1500, 1600, 2000, 2100], xy, blocks, epa, [box(0, 0, 1000, 1000)],
                          [box(0, 0, 1000, 1000)])
    assert list(f.GEOID20) == ["A", "A", "B", "B"]
    assert list(f.in_service_area) == [1, 1, 0, 0] and list(f.unincorporated) == [0, 0, 1, 1]
    assert list(f.urban_block) == [1, 1, 0, 0] and np.allclose(f.epa_well_share, [0, 0, 0.8, 0.8])
    assert list(f.homes_500ft) == [1, 1, 1, 1] and list(f.columns[1:]) == nt.NAT_FEATURES
    t = nt.aggregate_blocks(f.GEOID20.values, np.array([0.1, 0.2, 0.9, 0.4]), 0.5, epa).set_index("GEOID20")
    assert t.loc["B", "pred_well_households"] == 5.0 and t.loc["A", "pred_well_households"] == 0.0
    assert t.loc["C", "buildings"] == 0 and np.isnan(t.loc["C", "pred_well_households"])
    s = nt.suppress_small(t.reset_index(), ["pred_well_households", "Est_Wells_2020"]).set_index("GEOID20")
    assert s.loc["B", "pred_well_households"] == "5" and s.loc["C", "Est_Wells_2020"] == "<5"
    assert s.loc["A", "pred_well_households"] == "0" and s.loc["C", "pred_well_households"] == ""
    tot = nt.summarize(t.reset_index(), "test")
    assert tot["house_size_buildings"] == 4 and tot["housing_units_in_blocks_without_buildings"] == 3


def test_snap_and_dedup(tmp_path):
    """Labeled homes snap to the nearest house-size building within 200 ft; conflicting claims are dropped."""
    from types import SimpleNamespace

    from scipy.spatial import cKDTree
    import train_national as tn
    xy = np.array([[100, 100], [5000, 100], [9000, 100]], dtype=float)
    S = SimpleNamespace(crs=2264, xy=xy, area=np.array([2000.0, 1800.0, 1500.0]), tree=cKDTree(xy),
                        blocks=gpd.GeoDataFrame({"GEOID20": ["370010001001000"], "UR20": ["R"]},
                                                geometry=[box(0, 0, 10000, 1000)], crs=2264),
                        epa=pd.DataFrame({"GEOID_Block": ["370010001001000"], "Est_Wells_2020": [5.0],
                                          "Housing_Units": [10.0], "Probability_Public": [0.5]}),
                        sa=[], towns=[])
    D = tmp_path / "cty"
    D.mkdir()
    pts = gpd.GeoSeries.from_xy([150, 120, 5050, 5100, 9500, 7000], [100, 100, 100, 100, 100, 100], crs=2264)
    gpd.GeoDataFrame(geometry=pts).to_parquet(D / "homes.parquet")
    pd.DataFrame({"y_well": [1, 1, 1, 0, 1, -1]}).to_parquet(D / "labels.parquet")
    f, st = tn.county_table(str(tmp_path), "cty", S)
    assert st == {"labeled_homes": 5, "snapped_within_200ft": 4, "buildings_after_dedup": 1,
                  "buildings_dropped_conflict": 1, "wells": 1}
    assert list(f.y) == [1] and f.largest_bldg_sqft.iloc[0] == 2000.0 and f.bg.iloc[0] == "370010001001"


def test_run_state_end_to_end_offline(tmp_path):
    """The whole worker on a tiny fake Vermont with every input already 'streamed' (no network, no DuckDB)."""
    import gzip
    import json
    import subprocess

    import lightgbm as lgb
    W = tmp_path / "work" / "VT"
    W.mkdir(parents=True)
    rng = np.random.default_rng(0)
    lon0, lat0 = -72.6, 44.2
    blocks = gpd.GeoDataFrame({"GEOID20": ["500010001001000", "500010001001001"], "COUNTYFP20": ["001", "001"],
                               "UR20": ["R", "U"], "HOUSING20": [20, 30]},
                              geometry=[box(lon0, lat0, lon0 + 0.01, lat0 + 0.01),
                                        box(lon0 + 0.01, lat0, lon0 + 0.02, lat0 + 0.01)], crs=4326)
    blocks.to_parquet(W / "blocks.parquet")
    n = 60
    pd.DataFrame({"id": [str(i) for i in range(n)], "lon": lon0 + rng.uniform(0, 0.02, n),
                  "lat": lat0 + rng.uniform(0, 0.01, n), "area_sqft": rng.uniform(200, 4000, n),
                  "subtype": None, "class": None}).to_parquet(W / "buildings.parquet")
    gpd.GeoDataFrame({"GEOID": ["5000001"], "FUNCSTAT": ["A"]},
                     geometry=[box(lon0 + 0.01, lat0, lon0 + 0.02, lat0 + 0.01)], crs=4326).to_parquet(
        W / "places.parquet")
    gpd.GeoDataFrame({"PWSID": ["VT0000001"]}, geometry=[box(lon0 + 0.012, lat0, lon0 + 0.02, lat0 + 0.01)],
                     crs=4326).to_parquet(W / "service_areas.parquet")
    pd.DataFrame({"GEOID_Block": ["500010001001000", "500010001001001"], "Est_Wells_2020": [18.0, 2.0],
                  "Housing_Units": [20.0, 30.0], "Probability_Public": [0.05, 0.9]}).to_parquet(W / "epa.parquet")
    M = tmp_path / "model"
    M.mkdir()
    X = pd.DataFrame(rng.uniform(0, 1, (200, len(nt.NAT_FEATURES))), columns=nt.NAT_FEATURES)
    m = lgb.LGBMClassifier(n_estimators=5, verbose=-1).fit(X, (X.epa_well_share > 0.5).astype(int))
    m.booster_.save_model(str(M / "model_national.txt"))
    json.dump({"features": nt.NAT_FEATURES, "threshold": 0.5, "trained_on": ["test"]}, open(M / "model_meta.json", "w"))
    out = tmp_path / "out"
    py = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE)))), ".venv", "bin", "python")
    r = subprocess.run([py if os.path.exists(py) else sys.executable, os.path.join(os.path.dirname(HERE), "run_state.py"),
                        "VT", str(tmp_path / "work"), str(tmp_path / "epa"), str(out), str(M)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    assert not W.exists()                                   # streamed inputs deleted
    s = json.load(open(out / "summary" / "VT.json"))
    assert s["validated"] is False and s["epa_method_for_state"] in ("well_log", "all_or_nothing")
    assert s["total"]["blocks"] == "<5" and s["total"]["epa_well_households_2020"] == 20   # small counts suppressed
    b = pd.read_csv(gzip.open(out / "blocks" / "VT.csv.gz"), dtype=str)
    assert list(b.columns) == ["GEOID20", "Housing_Units", "Est_Wells_2020", "buildings", "pred_well_households",
                               "pred_well_households_prob"]
    assert b.loc[b.GEOID20.str.endswith("1"), "Est_Wells_2020"].iloc[0] == "<5"
