"""Calendar features and historical volume profiles, imported by train_model.py.

make_date_arrays turns each date into calendar features. build_profile_array averages the 96
interval volumes per site and group (day of week or month), build_long_run_array per site over
all rows, and fill_profile_nans fills the gaps of one profile from another.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def safe_divide(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    out = np.full_like(num, np.nan, dtype=np.float32)
    valid = den > 0
    out[valid] = (num[valid] / den[valid]).astype(np.float32)
    return out


def build_profile_array(
    site_idx_arr: np.ndarray,
    group_idx_arr: np.ndarray,
    values: np.ndarray,
    n_sites: int,
    n_groups: int,
    slot_count: int = 96,
) -> np.ndarray:
    out = np.full((n_sites, n_groups, slot_count), np.nan, dtype=np.float32)
    for group in range(n_groups):
        group_mask = group_idx_arr == group
        if not group_mask.any():
            continue
        site_idx_group = site_idx_arr[group_mask]
        value_group = values[group_mask]
        for slot in range(slot_count):
            slot_vals = value_group[:, slot]
            valid = np.isfinite(slot_vals)
            if not valid.any():
                continue
            sums = np.bincount(site_idx_group[valid], weights=slot_vals[valid], minlength=n_sites).astype(np.float32)
            counts = np.bincount(site_idx_group[valid], minlength=n_sites).astype(np.float32)
            out[:, group, slot] = safe_divide(sums, counts)
    return out


def build_long_run_array(site_idx_arr: np.ndarray, values: np.ndarray, n_sites: int, slot_count: int = 96) -> np.ndarray:
    out = np.full((n_sites, slot_count), np.nan, dtype=np.float32)
    for slot in range(slot_count):
        slot_vals = values[:, slot]
        valid = np.isfinite(slot_vals)
        if not valid.any():
            continue
        sums = np.bincount(site_idx_arr[valid], weights=slot_vals[valid], minlength=n_sites).astype(np.float32)
        counts = np.bincount(site_idx_arr[valid], minlength=n_sites).astype(np.float32)
        out[:, slot] = safe_divide(sums, counts)
    return out


def fill_profile_nans(profile: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    if profile.ndim == 3:
        fallback_exp = fallback[:, None, :]
    else:
        fallback_exp = fallback
    return np.where(np.isfinite(profile), profile, fallback_exp).astype(np.float32)


def make_date_arrays(dates: pd.Series) -> dict[str, np.ndarray]:
    idx = pd.DatetimeIndex(pd.to_datetime(dates))
    dow = idx.dayofweek.to_numpy(dtype=np.int16)
    month = (idx.month - 1).to_numpy(dtype=np.int16)
    doy = (idx.dayofyear - 1).to_numpy(dtype=np.int16)
    years = idx.year.to_numpy(dtype=np.int16)
    min_year = int(years.min())
    max_year = int(years.max())
    denom = max(max_year - min_year, 1)
    year_norm = ((years - min_year) / denom).astype(np.float32)
    return {
        "dow": dow,
        "month": month,
        "doy": doy,
        "year": years,
        "dow_sin": np.sin(2 * np.pi * dow / 7.0).astype(np.float32),
        "dow_cos": np.cos(2 * np.pi * dow / 7.0).astype(np.float32),
        "month_sin": np.sin(2 * np.pi * month / 12.0).astype(np.float32),
        "month_cos": np.cos(2 * np.pi * month / 12.0).astype(np.float32),
        "doy_sin": np.sin(2 * np.pi * doy / 366.0).astype(np.float32),
        "doy_cos": np.cos(2 * np.pi * doy / 366.0).astype(np.float32),
        "is_weekend": (dow >= 5).astype(np.float32),
        "year_norm": year_norm,
    }
