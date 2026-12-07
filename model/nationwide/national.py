"""Nationwide WellCheck: the features that exist everywhere for free, and the block-level aggregation. Pure functions,
no I/O, so the same code builds the training table (NC counties with real labels) and every state's predictions.

Unit: a house-size building outline (Overture Maps buildings), represented by its centroid and its area. A building
is house-size if its outline is 400 to 10,000 sq ft and Overture does not class it as clearly not a home (commercial,
industrial, outbuilding, ...). Most US outlines carry no class at all; size alone decides for them.

Features (README_nationwide.md; same names and meanings as model/features.py, built from national sources):
  in_service_area    centroid inside an EPA SAB v3 community-water-system polygon (0/1)
  signed_edge_ft     distance to the nearest service-area edge; negative inside, positive outside (capped at 50 mi)
  epa_well_share     EPA 2020 estimated wells / housing units of the centroid's 2020 census block
  epa_prob_public    EPA block probability of public water
  urban_block        Census 2020 urban block (UR20 == 'U')
  unincorporated     centroid outside every incorporated Census place (census-designated places do not count)
  homes_500ft        other house-size buildings within 500 ft
  homes_1500ft       other house-size buildings within 1,500 ft
  largest_bldg_sqft  the building's own outline area
"""
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from shapely import STRtree, points

NAT_FEATURES = ["in_service_area", "signed_edge_ft", "epa_well_share", "epa_prob_public", "urban_block",
                "unincorporated", "homes_500ft", "homes_1500ft", "largest_bldg_sqft"]
HOUSE_MIN_SQFT, HOUSE_MAX_SQFT = 400.0, 10000.0
EDGE_CAP_FT = 264000.0          # 50 miles
NEAR_BLOCK_FT = 200.0           # a centroid on no block polygon takes the nearest block within this distance
FT_PER_M = 3.280839895
NOT_HOME_SUBTYPES = {"agricultural", "civic", "commercial", "education", "entertainment", "industrial", "medical",
                     "military", "outbuilding", "religious", "service", "transportation"}
NOT_HOME_CLASSES = {"garage", "garages", "shed", "carport", "barn", "greenhouse", "hangar", "warehouse", "factory",
                    "office", "retail", "church", "school", "hospital", "parking", "silo", "storage_tank", "roof",
                    "commercial", "industrial", "kiosk", "service", "stadium", "train_station", "transportation"}


def is_house_size(area_sqft, subtype=None, cls=None):
    a = np.asarray(area_sqft, dtype=float)
    ok = (a >= HOUSE_MIN_SQFT) & (a <= HOUSE_MAX_SQFT)
    if subtype is not None:
        ok &= ~pd.Series(subtype).fillna("").astype(str).str.lower().isin(NOT_HOME_SUBTYPES).values
    if cls is not None:
        ok &= ~pd.Series(cls).fillna("").astype(str).str.lower().isin(NOT_HOME_CLASSES).values
    return ok


def count_within(xy_all, xy_query, radius, query_in_all=True):
    """How many points of xy_all lie within radius of each query point (minus itself when the query points are part
    of xy_all). KD-tree counts only, so memory stays small even in dense cities."""
    if len(xy_all) == 0:
        return np.zeros(len(xy_query), dtype=int)
    n = cKDTree(xy_all).query_ball_point(xy_query, radius, return_length=True)
    return np.asarray(n, dtype=int) - (1 if query_in_all else 0)


def service_area_features(xy, polygons):
    """(in_service_area, signed_edge_ft) for points xy (feet CRS) and service-area polygons in the same CRS."""
    pts = points(xy[:, 0], xy[:, 1])
    inside = np.zeros(len(xy), dtype=bool)
    dist = np.full(len(xy), EDGE_CAP_FT)
    polys = [g for g in polygons if g is not None and not g.is_empty]
    if polys and len(xy):
        tree = STRtree(polys)
        hit, _ = tree.query(pts, predicate="within")
        inside[np.unique(hit)] = True
        edges = STRtree([g.boundary for g in polys])
        idx, d = edges.query_nearest(pts, return_distance=True, all_matches=False)
        dist[idx[0]] = np.minimum(d, EDGE_CAP_FT)
    return inside.astype(int), np.where(inside, -dist, dist)


def block_of(xy, blocks):
    """Index (row position in blocks) of the census block holding each point; nearest block within NEAR_BLOCK_FT
    for points on no polygon (slivers, water); -1 if none."""
    pts = points(xy[:, 0], xy[:, 1])
    out = np.full(len(xy), -1, dtype=int)
    if len(blocks) == 0 or len(xy) == 0:
        return out
    tree = STRtree(blocks.geometry.values)
    p, b = tree.query(pts, predicate="within")
    out[p] = b
    miss = np.flatnonzero(out < 0)
    if len(miss):
        idx, d = tree.query_nearest(pts[miss], max_distance=NEAR_BLOCK_FT, return_distance=True)
        out[miss[idx[0]]] = idx[1]
    return out


def in_any(xy, polygons):
    pts = points(xy[:, 0], xy[:, 1])
    out = np.zeros(len(xy), dtype=bool)
    polys = [g for g in polygons if g is not None and not g.is_empty]
    if polys and len(xy):
        hit, _ = STRtree(polys).query(pts, predicate="within")
        out[np.unique(hit)] = True
    return out


def build_features(xy, area_sqft, xy_houses, blocks, epa, service_areas, towns):
    """National features for buildings at xy (feet CRS).
    xy_houses: every house-size building centroid in and around the area (for the density counts; xy must be a subset).
    blocks: GeoDataFrame with GEOID20, UR20 and polygons; epa: DataFrame GEOID_Block, Est_Wells_2020, Housing_Units,
    Probability_Public; service_areas, towns: polygon sequences (towns = incorporated places only).
    Returns a DataFrame with GEOID20 and NAT_FEATURES (rows aligned with xy)."""
    f = pd.DataFrame(index=range(len(xy)))
    f["in_service_area"], f["signed_edge_ft"] = service_area_features(xy, service_areas)
    b = block_of(xy, blocks)
    geoid = np.where(b >= 0, blocks.GEOID20.values[np.maximum(b, 0)], None)
    f["GEOID20"] = geoid
    e = epa.drop_duplicates("GEOID_Block").set_index("GEOID_Block")
    hu = pd.Series(geoid).map(e.Housing_Units).astype(float)
    f["epa_well_share"] = (pd.Series(geoid).map(e.Est_Wells_2020).astype(float) / hu.where(hu > 0)).clip(0, 1).values
    f["epa_prob_public"] = pd.Series(geoid).map(e.Probability_Public).astype(float).values
    ur = np.where(b >= 0, blocks.UR20.values[np.maximum(b, 0)], None)
    f["urban_block"] = (pd.Series(ur).astype(str) == "U").astype(int).values
    f["unincorporated"] = (~in_any(xy, towns)).astype(int)
    f["homes_500ft"] = count_within(xy_houses, xy, 500.0)
    f["homes_1500ft"] = count_within(xy_houses, xy, 1500.0)
    f["largest_bldg_sqft"] = np.asarray(area_sqft, dtype=float)
    return f[["GEOID20"] + NAT_FEATURES]


def aggregate_blocks(geoid, p, thr, epa):
    """Per census block: house-size buildings scored, mean well probability, share called a well, and predicted
    well households = share called a well x the block's 2020 housing units (EPA's denominator), next to EPA's own
    Est_Wells_2020. Blocks with housing units but no scored building keep EPA's numbers and NaN predictions."""
    d = pd.DataFrame({"GEOID20": geoid, "p": p, "call": np.asarray(p) >= thr}).dropna(subset=["GEOID20"])
    g = d.groupby("GEOID20").agg(buildings=("p", "size"), mean_p=("p", "mean"), share_called=("call", "mean"))
    e = epa.drop_duplicates("GEOID_Block").set_index("GEOID_Block")[["Housing_Units", "Est_Wells_2020"]]
    t = e.join(g, how="left")
    t["buildings"] = t.buildings.fillna(0).astype(int)
    t["pred_well_households"] = t.share_called * t.Housing_Units
    t["pred_well_households_prob"] = t.mean_p * t.Housing_Units
    t.index.name = "GEOID20"
    return t.reset_index()


def suppress_small(t, cols):
    """Block rows are aggregates, but small counts are still shown as '<5' (1 to 4, after rounding), as everywhere."""
    t = t.copy()
    for c in cols:
        v = pd.to_numeric(t[c], errors="coerce").round()
        txt = v.astype("Int64").astype("string").fillna("")
        t[c] = np.where((v >= 1) & (v <= 4), "<5", txt).astype(object)
    return t


def summarize(t, label):
    """County- or state-level totals from a block table (numbers before suppression; totals are large)."""
    return {"label": label, "blocks": int(len(t)), "blocks_with_scored_buildings": int((t.buildings > 0).sum()),
            "house_size_buildings": int(t.buildings.sum()), "housing_units_2020": round(float(t.Housing_Units.sum())),
            "epa_well_households_2020": round(float(t.Est_Wells_2020.sum())),
            "pred_well_households": round(float(t.pred_well_households.fillna(0).sum())),
            "pred_well_households_prob": round(float(t.pred_well_households_prob.fillna(0).sum())),
            "housing_units_in_blocks_without_buildings": round(float(t.Housing_Units[t.buildings == 0].sum()))}
