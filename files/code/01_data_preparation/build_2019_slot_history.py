"""Build the 2019 site-day table of 96 fifteen-minute volumes from the extracted SCATS files.

Traffic_Signal_Volume_Data_2019.zip uses a compression method Python's zipfile cannot read, so
its daily VSDATA_*.csv files are extracted beforehand (data/raw/vs2019, or data/raw/vs2019_extract).
Each day is aggregated to the study-area sites with the same function that builds the other
years (build_slot_history.aggregate_slot_wide_from_stream).

Inputs: the extracted daily files and the study-area site list.
Outputs: Traffic_Signal_Volume_Data_2019_site_slot_wide.parquet and source_progress.csv.

Usage: python build_2019_slot_history.py
"""

import importlib.util
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
RAW = PROJECT / "data/raw/vs2019"
FALLBACK = PROJECT / "data/raw/vs2019_extract"
SITES = PROJECT / "data/area_sites.csv"
OUT = PROJECT / "data/slot_history_2019"

spec = importlib.util.spec_from_file_location(
    "builder", HERE / "build_slot_history.py")
builder = importlib.util.module_from_spec(spec)
sys.modules["builder"] = builder
spec.loader.exec_module(builder)


def main() -> None:
    source = RAW if RAW.is_dir() and any(RAW.glob("VSDATA_*.csv")) else FALLBACK
    days = sorted(source.glob("VSDATA_*.csv"))
    if not days:
        raise SystemExit(f"no VSDATA_*.csv under {RAW} or {FALLBACK}")
    sites = pd.read_csv(SITES)
    keep = set(pd.to_numeric(sites.SITE_NO, errors="coerce").dropna().astype(int))
    print(f"{len(days)} days from {source}")
    print(f"{len(keep)} study-area sites\n")

    parts, progress = [], []
    for position, day in enumerate(days, start=1):
        with day.open("r", newline="") as handle:
            frame = builder.aggregate_slot_wide_from_stream(
                handle, keep, chunksize=50000)
        progress.append({
            "zip_name": "Traffic_Signal_Volume_Data_2019 (extracted)",
            "source": day.name,
            "n_area_rows": len(frame),
            "n_sites_hit": int(frame.SITE_NO.nunique()) if len(frame) else 0,
            "date_min": str(frame.date.min()) if len(frame) else "",
            "date_max": str(frame.date.max()) if len(frame) else "",
        })
        if len(frame):
            parts.append(frame)
        if position % 30 == 0 or position == len(days):
            print(f"  {position}/{len(days)} days, {sum(len(p) for p in parts)} rows",
                  flush=True)

    wide = pd.concat(parts, ignore_index=True)
    wide = wide.groupby(["SITE_NO", "date"], as_index=False)[
        builder.VOLUME_COLS].sum(min_count=1)
    OUT.mkdir(parents=True, exist_ok=True)
    wide.to_parquet(OUT / "Traffic_Signal_Volume_Data_2019_site_slot_wide.parquet",
                    index=False)
    pd.DataFrame(progress).to_csv(OUT / "source_progress.csv", index=False)

    slots = wide[builder.VOLUME_COLS]
    print(f"\n{len(wide)} site-days, {wide.SITE_NO.nunique()} sites, "
          f"{wide.date.nunique()} dates")
    print(f"  {wide.date.min()} -> {wide.date.max()}")
    print(f"  missing slot readings: {int(slots.isna().sum().sum()):,} of "
          f"{slots.size:,} ({100 * slots.isna().sum().sum() / slots.size:.2f}%)")
    print(f"  daily total, median over site-days: {slots.sum(axis=1).median():,.0f} vehicles")
    print(f"\n-> {OUT}")


if __name__ == "__main__":
    main()
