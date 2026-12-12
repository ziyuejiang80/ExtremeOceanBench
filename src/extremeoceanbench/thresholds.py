"""Daily climatological thresholds for the heatwave workflow."""

import numpy as np


def day_of_year_index(dates: np.ndarray) -> np.ndarray:
    """Return zero-based Gregorian day-of-year indices, including day 366."""
    year_start = dates.astype("datetime64[Y]").astype("datetime64[D]")
    return (dates.astype("datetime64[D]") - year_start).astype(np.intp)


def nearest_rank(samples: np.ndarray, percentile: float) -> np.ndarray:
    """Calculate a nearest-rank percentile over time, ignoring nonfinite samples."""
    if not 0 < percentile <= 100:
        raise ValueError("percentile must be in (0, 100]")
    if samples.ndim == 0 or samples.shape[0] == 0:
        raise ValueError("at least one time sample is required")
    finite = np.isfinite(samples)
    count = finite.sum(axis=0)
    rank = np.maximum(0, np.ceil(count * (percentile / 100)).astype(np.intp) - 1)
    sortable = np.where(finite, samples, np.inf)
    ordered = np.partition(sortable, np.unique(rank), axis=0)
    result = np.take_along_axis(ordered, rank[None, ...], axis=0)[0]
    return np.where(count > 0, result, np.nan)


def daily_p95(history: np.ndarray, dates: np.ndarray) -> np.ndarray:
    """Estimate P95 by actual day of year, then apply a circular 31-day mean."""
    indices = day_of_year_index(dates)
    daily = np.full((366, *history.shape[1:]), np.nan)
    for index in np.unique(indices):
        daily[index] = nearest_rank(history[indices == index], 95)

    smooth = np.full_like(daily, np.nan)
    offsets = np.arange(-15, 16)
    for index in range(366):
        window = daily[(index + offsets) % 366]
        count = np.isfinite(window).sum(axis=0)
        np.divide(np.nansum(window, axis=0), count, out=smooth[index], where=count > 0)
    return smooth


def packed_daily_p95(
    history: np.ndarray, dates: np.ndarray, scale: float, offset: float
) -> np.ndarray:
    """Reproduce P95 from a native int16 temperature archive."""
    if not np.isfinite(scale) or scale <= 0 or not np.isfinite(offset):
        raise ValueError("history packing requires a positive finite scale and finite offset")

    finite = np.isfinite(history)
    packed = np.full_like(history, np.nan, dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        native = (history[finite] - offset) / scale
        nearest = np.rint(native)
    if np.any(~np.isfinite(nearest) | (nearest <= -32767) | (nearest > 32767)):
        raise ValueError("history packing values exceed the valid int16 temperature range")
    if np.any(np.abs(native - nearest) > 0.02):
        raise ValueError("history values do not match the specified int16 packing")
    packed[finite] = nearest
    smoothed = daily_p95(packed, dates).astype(np.float32)
    return smoothed * np.float32(scale) + np.float32(offset)
