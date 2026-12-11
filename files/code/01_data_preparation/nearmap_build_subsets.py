"""Build the site lists and adjacency matrices of the visual and attribute subsets.

visual keeps the sites with SCATS volumes in every model year. attr further keeps only the
sites with non-zero CLUE attributes: the CLUE census covers the City of Melbourne only, so
sites outside it would carry an all-zero attribute vector.

Inputs: area_sites.csv and area_adjacency.csv of the study area, the volume table from
merge_2019_into_flow.py and the site-year attributes from attribute_site_features.py.
Outputs: subsets/area_sites_<subset>.csv, area_adjacency_<subset>.csv and subset_summary.csv.

Usage: python nearmap_build_subsets.py
"""

import argparse
import pathlib

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
BASE = PROJECT / "data"
ATTR = HERE / "attribute_features"
FLOW = ATTR / "slot_wide_2014_2026_with2019.parquet"
OUT = HERE / "subsets"


def adjacency_for(full: pd.DataFrame, keep: list[int]) -> pd.DataFrame:
    """Return the rows and columns of the kept sites, in the order of keep."""
    index_column = full.columns[0]
    frame = full.set_index(index_column)
    frame.index = frame.index.astype(int)
    frame.columns = [int(c) for c in frame.columns]
    block = frame.loc[keep, keep]
    block.index.name = index_column
    return block.reset_index()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--area-dir", type=pathlib.Path, default=BASE,
                        help="folder with area_sites.csv and area_adjacency.csv (area_baseline.py)")
    parser.add_argument("--flow-parquet", type=pathlib.Path, default=FLOW,
                        help="volume table with SITE_NO and date (build_slot_history.py, merge_2019_into_flow.py)")
    parser.add_argument("--attr-dir", type=pathlib.Path, default=ATTR,
                        help="folder with site_year_attributes_sq500m.csv (attribute_site_features.py)")
    parser.add_argument("--out-dir", type=pathlib.Path, default=OUT)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    sites = pd.read_csv(args.area_dir / "area_sites.csv")
    adjacency = pd.read_csv(args.area_dir / "area_adjacency.csv")

    flow = pd.read_parquet(args.flow_parquet, columns=["SITE_NO", "date"])
    flow["year"] = pd.to_datetime(flow.date).dt.year
    # a site is kept only if it has volumes in every model year; 2020 and 2021 are left out
    # because of the COVID-19 drop in traffic
    used_years = [2014, 2015, 2016, 2017, 2018, 2019, 2022, 2023, 2024]
    per_year = {year: set(flow[flow.year == year].SITE_NO.astype(int))
                for year in used_years}
    complete = set.intersection(*per_year.values())
    print("flow coverage in the years the model will see:")
    for year in used_years:
        print(f"  {year}  {len(per_year[year]):>4} sites")
    print(f"  present in all of them: {len(complete)}")

    attributes = pd.read_csv(args.attr_dir / "site_year_attributes_sq500m.csv")
    value_columns = [c for c in attributes.columns if c not in ("SITE_NO", "year")]
    magnitude = attributes.groupby("SITE_NO")[value_columns].apply(
        lambda g: float(np.abs(g.to_numpy(float)).sum()))
    with_clue = set(int(s) for s in magnitude[magnitude > 0].index)

    all_sites = set(sites.SITE_NO.astype(int))
    print(f"\n{len(all_sites)} sites in the study area")
    print(f"  usable flow in every year  {len(complete):>4}   "
          f"(dropped {sorted(all_sites - complete)})")
    print(f"  CLUE attributes            {len(with_clue):>4}   "
          f"({len(all_sites - with_clue)} sites are all-zero, outside the CoM boundary)")

    definitions = {
        "visual": sorted(complete),
        # models that use the attributes take only the sites with CLUE attributes
        "attr": sorted(complete & with_clue),
    }

    print()
    for name, keep in definitions.items():
        site_frame = sites[sites.SITE_NO.astype(int).isin(keep)].copy()
        site_frame["site_idx"] = range(len(site_frame))
        site_frame.to_csv(args.out_dir / f"area_sites_{name}.csv", index=False)
        adjacency_for(adjacency, keep).to_csv(args.out_dir / f"area_adjacency_{name}.csv", index=False)
        print(f"  {name:<11} {len(keep):>4} sites -> area_sites_{name}.csv, "
              f"area_adjacency_{name}.csv")

    years = {"visual": used_years, "attr": used_years}
    print()
    print(f"{'subset':<11}{'sites':>7}{'years':>7}{'site-years':>12}   years")
    print("-" * 78)
    for name, keep in definitions.items():
        span = years[name]
        print(f"{name:<11}{len(keep):>7}{len(span):>7}{len(keep) * len(span):>12}   "
              f"{span[0]}-{span[-1]}" + (" (no 2019)" if 2019 not in span
                                         and span[0] < 2019 else ""))
    pd.DataFrame([{"subset": n, "n_sites": len(k), "years": " ".join(map(str, years[n])),
                   "site_years": len(k) * len(years[n])}
                  for n, k in definitions.items()]).to_csv(
        args.out_dir / "subset_summary.csv", index=False)
    print(f"\n-> {args.out_dir}")


if __name__ == "__main__":
    main()

