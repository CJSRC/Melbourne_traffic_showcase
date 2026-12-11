"""Build the land-use dose tables of the sensitivity analysis.

For each use (office, residential apartment, retail) the 2024 attributes of the training sites
are changed in two ways, only where the use is present: add-on doses scale the use's floorspace
by 0.5, 1.5, 2 and 3 times, the total rising with it, and a swap dose at 2 times raises the use's
share while total floorspace stays fixed. Tables already in --work-dir are checked against this
rule and kept; nothing is written if any of them differs.

Inputs: attr_base.csv (the attribute table the models were trained with) in --work-dir, and the
training-site list.
Outputs: attr_<use>_x<multiplier>.csv and attr_<use>_x2_swap.csv in --work-dir.

Usage: python lu_dose_tables.py --work-dir <attr_dir> --train-sites <data>/area_sites_attr.csv
"""

import argparse
import pathlib

import numpy as np
import pandas as pd

WORK = None         # set from --work-dir in main()
KEY = ["SITE_NO", "year"]
SHARE = "floorshare_"
VOLUME = ["floors_sum", "floors_sum_inner", "floors_mean", "floors_sum_weighted"]
USES = {"office": "floorshare_office",
        "resi": "floorshare_residential_apartment",
        "retail": "floorshare_retail__shop"}
MULTIPLIERS = [0.5, 1.5, 2.0, 3.0]


TARGET_YEAR = 2024
TRAIN_SITES = None  # set from --train-sites in main()


def share_columns(frame: pd.DataFrame) -> list[str]:
    return [c for c in frame.columns if c.startswith(SHARE)]


def dosed_rows(base: pd.DataFrame, column: str) -> np.ndarray:
    """Rows to dose: the test year, the training sites, and only sites where the use is present."""
    train = set(pd.read_csv(TRAIN_SITES).SITE_NO.astype(int))
    return ((base.year == TARGET_YEAR).to_numpy()
            & base.SITE_NO.astype(int).isin(train).to_numpy()
            & (base[column].to_numpy(dtype=float) > 0))


def dose_add(base: pd.DataFrame, column: str, multiplier: float) -> pd.DataFrame:
    """Scale one use's floorspace, letting the total rise with it, then renormalise the shares."""
    out = base.copy()
    live = dosed_rows(base, column)
    shares = share_columns(base)
    target = base[column].to_numpy(dtype=float)
    rest = base[shares].to_numpy(dtype=float).sum(axis=1) - target
    total = rest + target * multiplier
    with np.errstate(invalid="ignore", divide="ignore"):
        scale = np.where(total > 0, 1.0 / total, 1.0)
    for c in shares:
        v = base[c].to_numpy(dtype=float)
        out[c] = np.where(live, np.where(c == column, v * multiplier, v) * scale, v)
    # the volume columns follow the floorspace that was added
    grew = np.where(rest + target > 0, total / np.maximum(rest + target, 1e-12), 1.0)
    for c in VOLUME:
        if c in base.columns:
            v = base[c].to_numpy(dtype=float)
            out[c] = np.where(live, v * grew, v)
    return out


def dose_swap(base: pd.DataFrame, column: str, multiplier: float) -> pd.DataFrame:
    """Raise one use's share by converting the others, with every volume column untouched."""
    out = base.copy()
    live = dosed_rows(base, column)
    shares = share_columns(base)
    target = base[column].to_numpy(dtype=float)
    rest = base[shares].to_numpy(dtype=float).sum(axis=1) - target
    wanted = np.minimum(target * multiplier, target + rest)
    with np.errstate(invalid="ignore", divide="ignore"):
        shrink = np.where(rest > 0, (rest - (wanted - target)) / rest, 1.0)
    for c in shares:
        v = base[c].to_numpy(dtype=float)
        out[c] = np.where(live, wanted if c == column else v * shrink, v)
    return out


def matches(a: pd.DataFrame, b: pd.DataFrame, tolerance: float = 5e-4) -> tuple[bool, str]:
    cols = [c for c in a.columns if c not in KEY]
    worst, name = 0.0, ""
    for c in cols:
        gap = float(np.nanmax(np.abs(a[c].to_numpy(dtype=float) - b[c].to_numpy(dtype=float))))
        if gap > worst:
            worst, name = gap, c
    return worst <= tolerance, f"largest difference {worst:.6f} on {name}"


def main() -> None:
    global WORK, TRAIN_SITES
    parser = argparse.ArgumentParser(description="Build the land-use dose tables.")
    parser.add_argument("--work-dir", type=pathlib.Path, required=True,
                        help="folder with attr_base.csv; the dose tables are written here")
    parser.add_argument("--train-sites", type=pathlib.Path, required=True,
                        help="CSV of the sites the model trains on (SITE_NO column)")
    args = parser.parse_args()
    WORK, TRAIN_SITES = args.work_dir, args.train_sites

    base = pd.read_csv(WORK / "attr_base.csv").sort_values(KEY).reset_index(drop=True)
    print(f"  base table: {len(base)} rows, {len(share_columns(base))} share columns")

    tables = {}
    for use, column in USES.items():
        for multiplier in MULTIPLIERS:
            tables[f"attr_{use}_x{multiplier:g}.csv"] = dose_add(base, column, multiplier)
        tables[f"attr_{use}_x2_swap.csv"] = dose_swap(base, column, 2.0)

    # a table already in the folder must be the one this rule builds, so that every dose is
    # built the same way
    ok = True
    for name, rebuilt in tables.items():
        if not (WORK / name).is_file():
            continue
        existing = pd.read_csv(WORK / name).sort_values(KEY).reset_index(drop=True)
        good, detail = matches(existing, rebuilt[existing.columns])
        print(f"    {name:<28}{'matches the rule' if good else 'DIFFERS':<18}{detail}")
        ok &= good
    if not ok:
        raise SystemExit("\n  existing tables differ from the dose rule; nothing is written")

    written = []
    for name, table in tables.items():
        if not (WORK / name).is_file():
            table.to_csv(WORK / name, index=False)
            written.append(name)
    for name in written:
        print(f"    {name}")
    print(f"\n  {len(written)} new tables; {len(list(WORK.glob('attr_*.csv')))} in total")

if __name__ == "__main__":
    main()
