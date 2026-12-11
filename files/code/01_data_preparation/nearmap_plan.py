"""Choose the Nearmap capture of every site and year: the one closest to the same calendar date.

Nearmap flies several surveys a year. Taking each year's capture closest to a fixed date
(default 1 February) keeps the season, sun angle and leaf cover alike across years, so a change
between years is a change on the ground. One coverage call per site lists its surveys.

Input: the site table (SITE_NO, LATITUDE, LONGITUDE) and the NEARMAP_API_KEY environment
variable. Output: nearmap_site_year_plan.csv (site, year, survey id, capture date), which
nearmap_download.py reads.

    python nearmap_plan.py --sites-csv <area_sites.csv> --target 02-01
"""

import argparse
import datetime as dt
import os
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
COVERAGE = "https://api.nearmap.com/coverage/v2/point/{lon},{lat}"
HEADERS = {"User-Agent": "melbourne-scats-imagery/1.0"}
KEY = os.environ.get("NEARMAP_API_KEY", "").strip()


def surveys_at(lon: float, lat: float) -> list[dict]:
    response = requests.get(COVERAGE.format(lon=lon, lat=lat),
                            params={"apikey": KEY, "limit": 500}, timeout=90,
                            headers=HEADERS)
    response.raise_for_status()
    return response.json().get("surveys", [])


def pick(surveys: list[dict], year: int, target: str) -> dict | None:
    """The capture closest to the same date each year, so season does not drift."""
    same_year = [s for s in surveys if s.get("captureDate", "")[:4] == str(year)]
    if not same_year:
        return None
    month, day = (int(part) for part in target.split("-"))
    wanted = dt.date(year, month, day)
    return min(same_year, key=lambda s: abs(
        dt.date.fromisoformat(s["captureDate"]) - wanted))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sites-csv", type=Path, required=True, help="site table with SITE_NO, LATITUDE, LONGITUDE")
    parser.add_argument("--first-year", type=int, default=2014)
    parser.add_argument("--last-year", type=int, default=2026)
    parser.add_argument("--target", default="02-01",
                        help="MM-DD each year's capture is chosen closest to")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--out-csv", type=Path, default=HERE / "nearmap_site_year_plan.csv")
    args = parser.parse_args()
    if not KEY:
        sys.exit("NEARMAP_API_KEY is not set in this process")

    sites = pd.read_csv(args.sites_csv)
    years = list(range(args.first_year, args.last_year + 1))
    print(f"{len(sites)} sites x {len(years)} years = {len(sites) * len(years)} site-years")
    print(f"choosing each year's capture closest to {args.target}\n")

    def probe(row):
        try:
            return int(row.SITE_NO), surveys_at(float(row.LONGITUDE), float(row.LATITUDE)), None
        except Exception as exc:  # noqa: BLE001
            return int(row.SITE_NO), [], str(exc)[:80]

    found, failures = {}, []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for done, (site, surveys, error) in enumerate(
                pool.map(probe, [r for r in sites.itertuples()]), start=1):
            if error:
                failures.append((site, error))
            found[site] = surveys
            if done % 25 == 0 or done == len(sites):
                print(f"  {done}/{len(sites)} sites queried", flush=True)

    rows, gaps = [], defaultdict(list)
    for site_row in sites.itertuples():
        site = int(site_row.SITE_NO)
        surveys = found.get(site, [])
        for year in years:
            chosen = pick(surveys, year, args.target)
            if chosen is None:
                gaps[year].append(site)
                continue
            captured = dt.date.fromisoformat(chosen["captureDate"])
            month, day = (int(p) for p in args.target.split("-"))
            rows.append({
                "SITE_NO": site, "year": year,
                "capture_date": chosen["captureDate"],
                "survey_id": chosen["id"],
                "days_from_target": (captured - dt.date(year, month, day)).days,
                "n_surveys_that_year": sum(
                    1 for s in surveys if s.get("captureDate", "")[:4] == str(year)),
                "LATITUDE": float(site_row.LATITUDE),
                "LONGITUDE": float(site_row.LONGITUDE),
            })

    plan = pd.DataFrame(rows)
    plan.to_csv(args.out_csv, index=False)

    print(f"\n{'year':<7}{'sites covered':>15}{'median |days off|':>20}{'worst':>9}")
    print("-" * 53)
    for year in years:
        block = plan[plan.year == year]
        if block.empty:
            print(f"{year:<7}{0:>15}{'-':>20}{'-':>9}")
            continue
        off = block.days_from_target.abs()
        print(f"{year:<7}{len(block):>15}{off.median():>20.0f}{off.max():>9.0f}")

    print(f"\nsite-years planned: {len(plan)} of {len(sites) * len(years)}")
    if gaps:
        for year, missing in sorted(gaps.items()):
            print(f"  {year}: {len(missing)} sites with no capture -> {missing[:12]}")
    else:
        print("  no gaps: every site has a capture in every year")
    if failures:
        print(f"\n{len(failures)} sites failed to query:")
        for site, error in failures[:10]:
            print(f"  {site}: {error}")

    spread = plan.groupby("year").capture_date.nunique()
    print(f"\ndistinct capture dates per year (1 means the whole area flew together):")
    print("  " + ", ".join(f"{y}:{n}" for y, n in spread.items()))
    print(f"\ncoverage calls used: {len(sites)}")
    print(f"-> {args.out_csv}")


if __name__ == "__main__":
    main()
