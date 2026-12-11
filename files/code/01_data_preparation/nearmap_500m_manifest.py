"""Write the manifest and year catalogue of the 500 m Nearmap patches for the segmentation step.

One row per site and year, 2014-2026, from nearmap_site_year_plan.csv: 500 m x 500 m patches at
1024 px and zoom 18, with a dataset_split label by year (2014-2024, 2025, 2026) that the feature
scripts carry along (the traffic model uses its own split: training 2014-2019 and 2022,
validation 2023, test 2024). The catalogue points each year at its patch folder under
--catalog-root, the imagery folder as seen by the machine that runs the segmentation.

Inputs: nearmap_site_year_plan.csv (next to this script) and the patches in --imagery-dir, the
--out folder of nearmap_download.py.
Outputs: manifest.csv and year_root_catalog.csv in --imagery-dir.

Usage: python nearmap_500m_manifest.py --imagery-dir nearmap_500m --catalog-root /data/nearmap_500m
"""

import argparse
import pathlib

import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
PLAN = HERE / "nearmap_site_year_plan.csv"
YEARS = [2014, 2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026]
PATCH_M = 500.0
PIXELS = 1024
ZOOM = 18


def split_of(year: int) -> str:
    return "test" if year == 2026 else ("val" if year == 2025 else "train")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--imagery-dir", type=pathlib.Path, required=True,
                        help="folder of the downloaded 500 m patches; the outputs are written here")
    parser.add_argument("--catalog-root", type=str, required=True,
                        help="the same folder as seen by the machine that runs the segmentation")
    args = parser.parse_args()

    plan = pd.read_csv(PLAN)
    plan = plan[plan.year.isin(YEARS)].copy()

    rows = pd.DataFrame({
        "SITE_NO": plan.SITE_NO.astype(int),
        "SITE_NAME": plan.SITE_NO.astype(int),
        "LATITUDE": plan.LATITUDE,
        "LONGITUDE": plan.LONGITUDE,
        "year": plan.year.astype(int),
        "dataset_split": plan.year.map(split_of),
        "patch_size_m": PATCH_M,
        "image_size_px": PIXELS,
        "zoom": ZOOM,
    })
    rows["satellite_patch_id"] = (
        "site_" + rows.SITE_NO.astype(str) + "__year_" + rows.year.astype(str))
    rows["satellite_relative_image_path"] = (
        "satellite/year_" + rows.year.astype(str) + "/site_" + rows.SITE_NO.astype(str)
        + "__year_" + rows.year.astype(str) + f"__ps{int(PATCH_M)}m__z{ZOOM}.png")
    rows = rows.sort_values(["year", "SITE_NO"]).reset_index(drop=True)

    out = args.imagery_dir / "manifest.csv"
    rows.to_csv(out, index=False)

    catalog = pd.DataFrame({
        "year": YEARS,
        "patch_root": [f"{args.catalog_root}/site_year_satellite_nearmap_{y}_ps500m_v1" for y in YEARS],
    })
    catalog.to_csv(args.imagery_dir / "year_root_catalog.csv", index=False)

    present = sum(1 for row in rows.itertuples()
                  if (args.imagery_dir / f"site_year_satellite_nearmap_{row.year}_ps500m_v1"
                      / row.satellite_relative_image_path).is_file())
    print(f"{len(rows)} rows, {rows.SITE_NO.nunique()} sites, years {sorted(rows.year.unique())}")
    print(f"  split: " + ", ".join(f"{k} {v}" for k, v in rows.dataset_split.value_counts().items()))
    print(f"  images on disk: {present}/{len(rows)}")
    print(f"-> {out}")
    print(f"-> {args.imagery_dir / 'year_root_catalog.csv'}")


if __name__ == "__main__":
    main()
