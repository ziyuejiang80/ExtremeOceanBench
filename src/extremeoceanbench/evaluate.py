"""Load aligned surface fields and evaluate a single forecast sequence."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import xarray as xr

from .events import MIN_OBJECT_DAYS, grid_cell_areas, heatwave_mask, reference_objects
from .scoring import MAX_FORECAST_DAYS, score_heatwaves
from .thresholds import daily_p95, day_of_year_index, packed_daily_p95


_DIMS = ("time", "latitude", "longitude")
_CELSIUS = {"c", "°c", "degc", "celsius", "degree_c", "degrees_c", "degree_celsius", "degrees_celsius"}
_KELVIN = {"k", "kelvin", "degree_kelvin", "degrees_kelvin"}


@dataclass(frozen=True)
class Evaluation:
    p95: xr.DataArray
    reference_events: list[dict]
    scores: list[dict]


def read_surface_temperature(path: Path) -> xr.DataArray:
    """Read daily surface thetao and convert it to degrees Celsius."""
    with xr.open_dataset(path) as dataset:
        if "thetao" not in dataset.data_vars:
            raise ValueError(f"{path}: expected a thetao data variable")
        field = dataset["thetao"]
        if "depth" in field.dims and field.sizes["depth"] == 1:
            field = field.isel(depth=0, drop=True)
        if set(field.dims) != set(_DIMS):
            raise ValueError(f"{path}: expected surface thetao on time, latitude and longitude")

        for dimension in _DIMS:
            if dimension not in field.coords or field[dimension].dims != (dimension,):
                raise ValueError(f"{path}: {dimension} must be a one-dimensional coordinate")
        times = field["time"].values
        if times.dtype.kind != "M" or times.size == 0 or np.isnat(times).any():
            raise ValueError(f"{path}: expected a nonempty Gregorian time coordinate")
        dates = times.astype("datetime64[D]")
        if not np.all(np.diff(dates) == np.timedelta64(1, "D")):
            raise ValueError(f"{path}: time must contain one entry per day in increasing order")
        if "valid_time" in dataset:
            valid_time = dataset["valid_time"]
            if (
                valid_time.dims != ("time",)
                or valid_time.dtype.kind != "M"
                or not np.array_equal(valid_time.values.astype("datetime64[D]"), dates)
            ):
                raise ValueError(f"{path}: valid_time must agree with the dates in time")

        for coordinate in ("latitude", "longitude"):
            values = np.asarray(field[coordinate], dtype=np.float64)
            if not np.isfinite(values).all() or np.unique(values).size != values.size:
                raise ValueError(f"{path}: {coordinate} must be finite and unique")
            if coordinate == "latitude" and np.any(np.abs(values) > 90):
                raise ValueError(f"{path}: latitude must lie between -90 and 90 degrees")
            field = field.assign_coords({coordinate: values}).sortby(coordinate)

        units = str(field.attrs.get("units", "")).strip().lower()
        if units not in _CELSIUS | _KELVIN:
            raise ValueError(f"{path}: thetao.units must identify Celsius or Kelvin")
        field = field.transpose(*_DIMS).astype(np.float64)
        if units in _KELVIN:
            field = field - 273.15
        field = field.assign_coords(time=dates)
        field.attrs["units"] = "degrees_Celsius"
        return field.load()


def evaluate_heatwaves(
    history_path: Path,
    reference_path: Path,
    forecast_path: Path,
    *,
    history_packing: tuple[float, float] | None = None,
) -> Evaluation:
    """Build the climatology, detect heatwaves, and score one forecast window."""
    history = read_surface_temperature(history_path)
    reference = read_surface_temperature(reference_path)
    forecast = read_surface_temperature(forecast_path)

    for name, field in (("reference", reference), ("forecast", forecast)):
        for coordinate in ("latitude", "longitude"):
            if not np.array_equal(history[coordinate].values, field[coordinate].values):
                raise ValueError(f"{name} and history must use the same {coordinate} grid")
    latitude = history["latitude"].values
    longitude = history["longitude"].values
    areas, periodic = grid_cell_areas(latitude, longitude)

    history_dates = history["time"].values.astype("datetime64[D]")
    reference_dates = reference["time"].values.astype("datetime64[D]")
    forecast_dates = forecast["time"].values.astype("datetime64[D]")
    start_year, end_year = history_dates[[0, -1]].astype("datetime64[Y]")
    year_end = (end_year + np.timedelta64(1, "Y")).astype("datetime64[D]") - np.timedelta64(1, "D")
    if history_dates[0] != start_year.astype("datetime64[D]") or history_dates[-1] != year_end:
        raise ValueError("history must cover complete Gregorian years")
    if history_dates[-1] >= reference_dates[0]:
        raise ValueError("history must end before the reference period begins")
    if reference_dates.size < MIN_OBJECT_DAYS:
        raise ValueError(f"reference must provide at least {MIN_OBJECT_DAYS} days of event context")
    if forecast_dates.size > MAX_FORECAST_DAYS:
        raise ValueError(f"forecast must contain at most {MAX_FORECAST_DAYS} daily valid times")
    if forecast_dates[0] < reference_dates[0] or forecast_dates[-1] > reference_dates[-1]:
        raise ValueError("forecast valid dates must fall within the reference period")

    if history_packing is None:
        p95 = daily_p95(history.values, history_dates)
    else:
        p95 = packed_daily_p95(history.values, history_dates, *history_packing)
    reference_p95 = p95[day_of_year_index(reference_dates)]
    forecast_p95 = p95[day_of_year_index(forecast_dates)]
    reference_indices = (forecast_dates - reference_dates[0]).astype(np.intp)
    reference_during_forecast = reference.values[reference_indices]
    common = np.all(
        np.isfinite(forecast.values) & np.isfinite(reference_during_forecast) & np.isfinite(forecast_p95),
        axis=0,
    )
    if not common.any():
        raise ValueError("no grid cell has valid forecast, reference and P95 on every forecast day")

    observed_mask = heatwave_mask(reference.values, reference_p95)
    truth, events = reference_objects(observed_mask, areas, reference_dates, periodic)
    predictions = heatwave_mask(forecast.values, forecast_p95)

    scores = score_heatwaves(
        forecast_dates,
        truth[reference_indices][:, common],
        predictions[:, common],
        reference_during_forecast[:, common],
        forecast.values[:, common],
        areas[common],
    )
    result_p95 = xr.DataArray(
        p95,
        dims=("dayofyear", "latitude", "longitude"),
        coords={"dayofyear": np.arange(1, 367), "latitude": latitude, "longitude": longitude},
        name="thetao_p95",
        attrs={
            "units": "degrees_Celsius",
            "history_start": str(history_dates[0]),
            "history_end": str(history_dates[-1]),
            "percentile_method": "nearest rank by actual Gregorian day of year",
            "circular_smoothing_days": 31,
        },
    )
    if history_packing is not None:
        result_p95.attrs["history_packing_scale"], result_p95.attrs["history_packing_offset"] = history_packing
    return Evaluation(result_p95, events, scores)
