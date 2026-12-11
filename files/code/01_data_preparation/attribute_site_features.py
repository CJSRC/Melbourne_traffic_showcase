"""Aggregate the CLUE building census into site-year attributes.

For every site and census year, the buildings inside a square centred on the site, the size of
the satellite patch (500 m by default), are summarised into 43 attributes: floor statistics,
tall-building counts, the same sums for an inner square of half the width and weighted by
1/distance, the distance to the nearest tall building, and land-use shares by building count
and by floors.

Inputs: attribute_features/clue_buildings.csv and a site list (--sites).
Outputs: attribute_features/site_year_attributes_sq<patch>m.csv and covered_sites.csv.

Usage: python attribute_site_features.py --sites area_sites.csv
"""

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
SITES = PROJECT / "data/area_sites.csv"
OUT = HERE / "attribute_features"
BUILDINGS = OUT / "clue_buildings.csv"

# space uses with their own column; rarer uses are pooled into "other"
USES = ["House/Townhouse", "Residential Apartment", "Office", "Retail - Shop",
        "Entertainment/Recreation - Indoor", "Educational/Research", "Storage",
        "Commercial Accommodation", "Hospital/Clinic", "Student Accommodation",
        "Workshop/Studio", "Unoccupied - Unused"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--patch-m", type=float, default=500.0,
                        help="side of the square, matching the satellite patch")
    parser.add_argument("--min-buildings", type=int, default=20,
                        help="a site counts as covered if this many buildings sit "
                             "inside the patch in every year")
    parser.add_argument("--sites", type=Path, default=SITES)
    parser.add_argument("--suffix", default="",
                        help="appended to the output filenames, to keep runs apart")
    args = parser.parse_args()

    frame = pd.read_csv(BUILDINGS, encoding="utf-8-sig", low_memory=False)
    frame = frame[frame.longitude.notna()].copy()
    frame["floors"] = pd.to_numeric(frame.number_of_floors_above_ground,
                                    errors="coerce").fillna(1.0)
    frame["bicycle_spaces"] = pd.to_numeric(frame.bicycle_spaces, errors="coerce").fillna(0.0)
    frame["built"] = pd.to_numeric(frame.construction_year, errors="coerce")
    frame["use"] = np.where(frame.predominant_space_use.isin(USES),
                            frame.predominant_space_use, "other")

    sites = pd.read_csv(args.sites)
    reference = float(sites.LATITUDE.mean())
    metres_per_lon = 111_320.0 * math.cos(math.radians(reference))
    site_x = sites.LONGITUDE.values * metres_per_lon
    site_y = sites.LATITUDE.values * 110_540.0

    years = sorted(frame.census_year.unique())
    print(f"{len(frame)} building-years, census years {years}")
    print(f"{len(sites)} sites, square {args.patch_m:.0f} m across (the satellite patch), "
          f"inner square {args.patch_m / 2:.0f} m\n")

    rows = []
    for year in years:
        near_year = frame[frame.census_year == year]
        bx = near_year.longitude.values * metres_per_lon
        by = near_year.latitude.values * 110_540.0
        dx = np.abs(site_x[:, None] - bx[None, :])
        dy = np.abs(site_y[:, None] - by[None, :])
        half = args.patch_m / 2.0
        within = (dx <= half) & (dy <= half)
        inner = (dx <= half / 2.0) & (dy <= half / 2.0)
        distance = np.hypot(site_x[:, None] - bx[None, :], site_y[:, None] - by[None, :])
        for index, site_no in enumerate(sites.SITE_NO.astype(int).values):
            near = near_year[within[index]]
            record = {"SITE_NO": site_no, "year": int(year), "buildings": len(near)}
            if len(near):
                floors = near.floors.values
                record.update({
                    "floors_mean": float(floors.mean()),
                    "floors_max": float(floors.max()),
                    "floors_sum": float(floors.sum()),
                    "floors_p90": float(np.percentile(floors, 90)),
                    "tall_over_10": float((floors >= 10).sum()),
                    "tall_over_30": float((floors >= 30).sum()),
                    "bicycle_spaces": float(near.bicycle_spaces.sum()),
                    "built_last_5y": float((near.built >= year - 5).sum()),
                    "median_age": float(year - near.built.median())
                    if near.built.notna().any() else np.nan,
                })
                # the same sums for the inner square and weighted by 1/distance, so that
                # buildings at the intersection count more than those at the patch edge
                close = near_year[inner[index]]
                record["buildings_inner"] = len(close)
                record["floors_sum_inner"] = float(close.floors.sum()) if len(close) else 0.0
                record["floors_max_inner"] = float(close.floors.max()) if len(close) else 0.0
                metres = np.maximum(distance[index][within[index]], 20.0)
                record["floors_sum_weighted"] = float((floors / metres).sum())
                record["buildings_weighted"] = float((1.0 / metres).sum())
                for threshold in (10, 30):
                    tall = metres[floors >= threshold]
                    record[f"nearest_over_{threshold}_m"] = (float(tall.min()) if len(tall)
                                                            else float(args.patch_m))
                # land use as shares of the building count and as floor-weighted shares
                counts = near.use.value_counts()
                weighted = near.groupby("use").floors.sum()
                for use in USES + ["other"]:
                    key = use.replace(" ", "_").replace("/", "_").replace("-", "").lower()
                    record[f"share_{key}"] = float(counts.get(use, 0)) / len(near)
                    record[f"floorshare_{key}"] = float(weighted.get(use, 0.0)) / float(
                        near.floors.sum() or 1.0)
            rows.append(record)

    table = pd.DataFrame(rows).fillna(0.0)
    table["nearest_over_10_m"] = table.nearest_over_10_m.fillna(args.patch_m)
    table["nearest_over_30_m"] = table.nearest_over_30_m.fillna(args.patch_m)
    covered = (table.groupby("SITE_NO").buildings.min() >= args.min_buildings)
    keep = sorted(covered[covered].index.tolist())
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / f"site_year_attributes_sq{int(args.patch_m)}m{args.suffix}.csv",
                 index=False)
    pd.DataFrame({"SITE_NO": keep}).to_csv(OUT / f"covered_sites{args.suffix}.csv", index=False)

    print(f"{'year':>6}{'sites with >=1 building':>26}{'median buildings':>19}"
          f"{'median floors_max':>20}")
    for year, group in table.groupby("year"):
        hit = group[group.buildings > 0]
        print(f"{year:>6}{len(hit):>26}{hit.buildings.median():>19.0f}"
              f"{hit.floors_max.median():>20.0f}")
    print(f"\ncovered sites (>= {args.min_buildings} buildings in every year): "
          f"{len(keep)} of {len(sites)}")
    print(f"feature columns: {len([c for c in table.columns if c not in ('SITE_NO','year')])}")
    print(f"\n-> {OUT}")


if __name__ == "__main__":
    main()
