"""Build the 15-minute volume table of the study sites from the SCATS volume archives.

Reads every Traffic_Signal_Volume_Data_*.zip under --volume-root (CSV files, also inside nested
zips), keeps the sites listed in --study-area-csv, sums the detectors of each site per day and
writes one row per site and day with the 96 interval volumes (V00-V95).

    python build_slot_history.py --volume-root <scats_zips> --study-area-csv <area_sites.csv> --out-dir <out>
"""

from __future__ import annotations

import argparse
import io
import json
import zipfile
from pathlib import Path

import pandas as pd


VOLUME_COLS = [f"V{i:02d}" for i in range(96)]
USECOLS = ["NB_SCATS_SITE", "QT_INTERVAL_COUNT", *VOLUME_COLS]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build the site-level 15-minute volume table of the study area"
    )
    parser.add_argument("--volume-root", type=Path, required=True)
    parser.add_argument("--study-area-csv", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--years", nargs="*", default=None)
    parser.add_argument("--chunksize", type=int, default=50000)
    return parser.parse_args()


def iter_csv_streams(zip_path: Path):
    with zipfile.ZipFile(zip_path) as outer_zip:
        for member in outer_zip.namelist():
            lower = member.lower()
            if lower.endswith(".csv"):
                with outer_zip.open(member) as handle:
                    yield f"{zip_path.name}::{member}", handle
            elif lower.endswith(".zip"):
                nested_bytes = outer_zip.read(member)
                with zipfile.ZipFile(io.BytesIO(nested_bytes)) as nested_zip:
                    for nested_csv in nested_zip.namelist():
                        if nested_csv.lower().endswith(".csv"):
                            with nested_zip.open(nested_csv) as handle:
                                yield f"{zip_path.name}::{member}::{nested_csv}", handle


def aggregate_slot_wide_from_stream(handle, area_site_set: set[int], chunksize: int) -> pd.DataFrame:
    parts = []
    for chunk in pd.read_csv(handle, usecols=USECOLS, chunksize=chunksize):
        chunk["NB_SCATS_SITE"] = pd.to_numeric(chunk["NB_SCATS_SITE"], errors="coerce").astype("Int64")
        chunk = chunk[chunk["NB_SCATS_SITE"].isin(area_site_set)].dropna(subset=["NB_SCATS_SITE", "QT_INTERVAL_COUNT"])
        if chunk.empty:
            continue

        chunk["SITE_NO"] = chunk["NB_SCATS_SITE"].astype(int)
        chunk["date"] = pd.to_datetime(chunk["QT_INTERVAL_COUNT"], errors="coerce").dt.date
        chunk = chunk.dropna(subset=["date"])
        if chunk.empty:
            continue

        for column in VOLUME_COLS:
            chunk[column] = pd.to_numeric(chunk[column], errors="coerce")
            chunk.loc[chunk[column] < 0, column] = pd.NA

        grouped = chunk.groupby(["SITE_NO", "date"], as_index=False)[VOLUME_COLS].sum(min_count=1)
        parts.append(grouped)

    if not parts:
        return pd.DataFrame(columns=["SITE_NO", "date", *VOLUME_COLS])

    out = pd.concat(parts, ignore_index=True)
    out = out.groupby(["SITE_NO", "date"], as_index=False)[VOLUME_COLS].sum(min_count=1)
    return out


def main() -> None:
    args = parse_args()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    area_sites = pd.read_csv(args.study_area_csv)
    area_sites["SITE_NO"] = pd.to_numeric(area_sites["SITE_NO"], errors="coerce").astype(int)
    area_site_set = set(area_sites["SITE_NO"].tolist())

    zip_paths = sorted(args.volume_root.glob("Traffic_Signal_Volume_Data_*.zip"))
    if args.years:
        year_tokens = set(args.years)
        zip_paths = [p for p in zip_paths if any(token in p.name for token in year_tokens)]

    progress_rows = []
    output_parts = []

    for zip_path in zip_paths:
        part_rows = []
        for source_name, handle in iter_csv_streams(zip_path):
            slot_wide = aggregate_slot_wide_from_stream(handle, area_site_set, chunksize=args.chunksize)
            if slot_wide.empty:
                progress_rows.append(
                    {
                        "zip_name": zip_path.name,
                        "source": source_name,
                        "n_area_rows": 0,
                        "n_sites_hit": 0,
                        "date_min": "",
                        "date_max": "",
                    }
                )
                continue

            slot_wide["source"] = source_name
            part_rows.append(slot_wide)
            progress_rows.append(
                {
                    "zip_name": zip_path.name,
                    "source": source_name,
                    "n_area_rows": int(len(slot_wide)),
                    "n_sites_hit": int(slot_wide["SITE_NO"].nunique()),
                    "date_min": str(slot_wide["date"].min()),
                    "date_max": str(slot_wide["date"].max()),
                }
            )

        if part_rows:
            zip_df = pd.concat(part_rows, ignore_index=True)
            agg_cols = ["SITE_NO", "date"]
            zip_df = zip_df.groupby(agg_cols, as_index=False)[VOLUME_COLS].sum(min_count=1)
            zip_df = zip_df.sort_values(["SITE_NO", "date"]).reset_index(drop=True)
            zip_df.to_parquet(out_dir / f"{zip_path.stem}_site_slot_wide.parquet", index=False)
            output_parts.append(zip_df)

        pd.DataFrame(progress_rows).to_csv(out_dir / "source_progress.csv", index=False)

    if not output_parts:
        raise RuntimeError("No study-area records were found in the provided volume root.")

    site_slot = pd.concat(output_parts, ignore_index=True)
    site_slot = site_slot.groupby(["SITE_NO", "date"], as_index=False)[VOLUME_COLS].sum(min_count=1)
    site_slot = site_slot.sort_values(["SITE_NO", "date"]).reset_index(drop=True)
    site_slot.to_parquet(out_dir / "square_area_site_slot_wide_long.parquet", index=False)

    valid_values = site_slot[VOLUME_COLS].to_numpy()
    overview = {
        "zip_count": int(len(zip_paths)),
        "site_count": int(len(area_site_set)),
        "row_count": int(len(site_slot)),
        "date_min": str(site_slot["date"].min()),
        "date_max": str(site_slot["date"].max()),
        "n_unique_dates": int(site_slot["date"].nunique()),
        "n_unique_sites": int(site_slot["SITE_NO"].nunique()),
        "slot_count": 96,
        "slot_na_count": int(pd.isna(valid_values).sum()),
    }
    with open(out_dir / "overview.json", "w", encoding="utf-8") as handle:
        json.dump(overview, handle, indent=2)
    print(json.dumps(overview, indent=2))


if __name__ == "__main__":
    main()
