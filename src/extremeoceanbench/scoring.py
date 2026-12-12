"""Area-weighted grid detection, temporal IoU, and regional field errors."""

from functools import lru_cache

import numpy as np

from .events import MIN_GRID_DAYS


MAX_FORECAST_DAYS = 15
TEMPORAL_IOU_THRESHOLD = 0.5


def _ratio(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator > 0 else float("nan")


def _detection(
    truth: np.ndarray, forecast: np.ndarray, matched: np.ndarray, weights: np.ndarray
) -> dict[str, int | float]:
    false_positive = forecast & ~matched
    false_negative = truth & ~matched
    tp = float(weights[matched].sum())
    fp = float(weights[false_positive].sum())
    fn = float(weights[false_negative].sum())
    return {
        "tp": int(matched.sum()),
        "fp": int(false_positive.sum()),
        "fn": int(false_negative.sum()),
        "tp_area_km2": tp,
        "fp_area_km2": fp,
        "fn_area_km2": fn,
        "csi": _ratio(tp, tp + fp + fn),
        "pod": _ratio(tp, tp + fn),
        "far": _ratio(fp, tp + fp),
    }


def _encode_sequence(mask: np.ndarray) -> np.ndarray:
    codes = np.zeros(mask.shape[1], dtype=np.uint16)
    for day, active in enumerate(mask):
        codes |= active.astype(np.uint16) << np.uint16(day)
    return codes


@lru_cache(maxsize=MAX_FORECAST_DAYS)
def _target_spans(length: int, day: int) -> tuple[np.ndarray, np.ndarray]:
    """Find the qualifying active span at day for every possible binary history."""
    codes = np.arange(1 << length, dtype=np.uint16)
    active = ((codes >> day) & 1).astype(bool)

    starts = np.full(codes.size, day, dtype=np.int16)
    reaches_day = active.copy()
    for previous in range(day - 1, -1, -1):
        reaches_day &= ((codes >> previous) & 1) != 0
        starts[reaches_day] = previous

    ends = np.full(codes.size, day, dtype=np.int16)
    reaches_day = active.copy()
    for following in range(day + 1, length):
        reaches_day &= ((codes >> following) & 1) != 0
        ends[reaches_day] = following

    eligible = active & (ends - starts + 1 >= MIN_GRID_DAYS)
    return np.where(eligible, starts, -1), np.where(eligible, ends, -1)


def _temporal_detection(
    truth_codes: np.ndarray,
    forecast_codes: np.ndarray,
    length: int,
    day: int,
    weights: np.ndarray,
) -> dict[str, int | float]:
    starts, ends = _target_spans(length, day)
    ts, te = starts[truth_codes], ends[truth_codes]
    ps, pe = starts[forecast_codes], ends[forecast_codes]
    truth, forecast = ts >= 0, ps >= 0
    intersection = np.maximum(0, np.minimum(te, pe) - np.maximum(ts, ps) + 1)
    union = (te - ts + 1) + (pe - ps + 1) - intersection
    matched = truth & forecast & (intersection >= TEMPORAL_IOU_THRESHOLD * union)
    return _detection(truth, forecast, matched, weights)


def _field_errors(
    reference: np.ndarray, forecast: np.ndarray, weights: np.ndarray
) -> dict[str, int | float]:
    error = forecast - reference
    weight_total = float(weights.sum())
    mse = _ratio(float(np.sum(np.square(error) * weights)), weight_total)
    return {
        "n_error_cells": int(error.size),
        "area_weighted_rmse_degC": float(np.sqrt(mse)),
        "area_weighted_mae_degC": _ratio(float(np.sum(np.abs(error) * weights)), weight_total),
        "area_weighted_bias_degC": _ratio(float(np.sum(error * weights)), weight_total),
    }


def score_heatwaves(
    dates: np.ndarray,
    truth: np.ndarray,
    forecast: np.ndarray,
    reference_temperature: np.ndarray,
    forecast_temperature: np.ndarray,
    weights: np.ndarray,
) -> list[dict]:
    """Score each forecast date on the common valid domain."""
    truth_codes = _encode_sequence(truth)
    forecast_codes = _encode_sequence(forecast)
    rows = []
    for day, date in enumerate(dates):
        observed = truth[day]
        predicted = forecast[day]
        grid = _detection(observed, predicted, observed & predicted, weights)
        temporal = _temporal_detection(truth_codes, forecast_codes, len(dates), day, weights)
        errors = _field_errors(
            reference_temperature[day, observed],
            forecast_temperature[day, observed],
            weights[observed],
        )
        rows.append(
            {
                "forecast_day": day + 1,
                "valid_date": str(date),
                "n_valid_cells": int(weights.size),
                **{f"grid_{name}": value for name, value in grid.items()},
                **{f"temporal_{name}": value for name, value in temporal.items()},
                **errors,
            }
        )
    return rows
