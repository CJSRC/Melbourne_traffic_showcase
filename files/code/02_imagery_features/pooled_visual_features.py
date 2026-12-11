"""Pool the projected DINOv3 region vectors into one row of visual features per site-year.

Every column is a statistic over the set of regions in a patch, so it does not depend on the
order or number of regions or on matching regions across years:

    16   mean region vector
    16   area-weighted mean region vector
    96   mean region vector within each of six classes
     7   region distance to the detector at the patch centre, nearest roof, total roof area
         and roof area in distance rings

An optional summary table adds whole-patch columns.

Input: the projected region table (dino_emb_* columns, centroid, area_ratio, semantic_label)
from project_region_embeddings.py. Output: one CSV row per site-year.

    python pooled_visual_features.py --region-csv reduce/region_dino_embeddings.csv --out-csv pooled.csv
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "pooled_visual"

CLASSES = ["vegetation", "building_roof", "road", "parking_paved", "water", "other"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rings", type=float, nargs="+", default=[62.0, 124.0, 248.0],
                        help="distance bands in metres for the roof-area histogram")
    parser.add_argument("--region-csv", type=Path, required=True)
    parser.add_argument("--summary-csv", type=Path, default=None,
                        help="table of whole-patch summary columns to merge in; omit to skip")
    parser.add_argument("--image-px", type=int, default=1024)
    parser.add_argument("--patch-m", type=float, default=500.0)
    parser.add_argument("--out-csv", type=Path, default=OUT / "site_year_pooled_visual.csv")
    # Optionally keep only the regions within this distance of the detector.
    parser.add_argument("--max-region-distance-m", type=float, default=None)
    args = parser.parse_args()
    # The detector sits at the patch centre.
    centre = args.image_px / 2.0
    metres_per_px = args.patch_m / args.image_px

    regions = pd.read_csv(args.region_csv)
    dino = [c for c in regions.columns if c.startswith("dino_")]
    print(f"{len(regions)} regions, {len(dino)} DINO components, "
          f"{regions.SITE_NO.nunique()} sites, years {sorted(regions.year.unique())}")

    regions["distance_m"] = np.hypot(regions.centroid_x - centre,
                                     regions.centroid_y - centre) * metres_per_px
    regions["label"] = np.where(regions.semantic_label.isin(CLASSES),
                                regions.semantic_label, "other")
    if args.max_region_distance_m is not None:
        before = len(regions)
        regions = regions[regions.distance_m <= args.max_region_distance_m].copy()
        print(f"kept {len(regions)} of {before} regions within "
              f"{args.max_region_distance_m:.0f} m of the detector")

    rows = []
    for (site, year), group in regions.groupby(["SITE_NO", "year"]):
        vectors = group[dino].to_numpy(dtype=np.float32)
        weights = group.area_ratio.to_numpy(dtype=np.float32)
        record = {"SITE_NO": int(site), "year": int(year)}

        for index, value in enumerate(vectors.mean(axis=0)):
            record[f"dino_mean_{index}"] = float(value)
        total = float(weights.sum()) or 1.0
        for index, value in enumerate((vectors * weights[:, None]).sum(axis=0) / total):
            record[f"dino_areaw_{index}"] = float(value)
        for name in CLASSES:
            mask = (group.label == name).to_numpy()
            block = vectors[mask].mean(axis=0) if mask.any() else np.zeros(len(dino), np.float32)
            for index, value in enumerate(block):
                record[f"dino_{name}_{index}"] = float(value)

        # region position relative to the detector
        distance = group.distance_m.to_numpy(dtype=np.float32)
        record["region_distance_mean"] = float(distance.mean())
        record["region_distance_areaw"] = float((distance * weights).sum() / total)
        roofs = group.label == "building_roof"
        far = args.patch_m / 2.0
        record["roof_distance_min"] = float(distance[roofs].min()) if roofs.any() else far
        record["roof_area_total"] = float(weights[roofs.to_numpy()].sum())
        edges = [0.0, *args.rings]
        for lower, upper in zip(edges[:-1], edges[1:]):
            band = roofs.to_numpy() & (distance >= lower) & (distance < upper)
            record[f"roof_area_{int(lower)}_{int(upper)}m"] = float(weights[band].sum())
        rows.append(record)

    pooled = pd.DataFrame(rows)
    if args.summary_csv and Path(args.summary_csv).is_file():
        summaries = pd.read_csv(args.summary_csv).drop_duplicates(["SITE_NO", "year"])
        keep = ["SITE_NO", "year"] + [c for c in summaries.columns
                                      if not c.startswith("region_")
                                      and c not in ("SITE_NO", "year")]
        table = summaries[keep].merge(pooled, on=["SITE_NO", "year"], how="inner")
    else:
        print("no summary table given; whole-patch summary columns are omitted")
        keep = ["SITE_NO", "year"]
        table = pooled
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out_csv, index=False)

    width = table.shape[1] - 2
    print(f"\n{len(table)} site-years, {width} features")
    print(f"  {len(keep) - 2:>4}  SAM whole-patch summaries")
    print(f"  {len(dino):>4}  mean DINO")
    print(f"  {len(dino):>4}  area-weighted DINO")
    print(f"  {len(CLASSES) * len(dino):>4}  per-class DINO ({', '.join(CLASSES)})")
    print(f"  {width - (len(keep) - 2) - len(dino) * (2 + len(CLASSES)):>4}  region position "
          f"and roof-area rings")
    print(f"\nregions per site-year: median {regions.groupby(['SITE_NO','year']).size().median():.0f}"
          f", min {regions.groupby(['SITE_NO','year']).size().min()}"
          f", max {regions.groupby(['SITE_NO','year']).size().max()}")
    print(f"-> {args.out_csv}")


if __name__ == "__main__":
    main()
