"""Regenerate the synthetic NetCDF inputs checked into this directory."""

from pathlib import Path

import numpy as np
import xarray as xr


LATITUDE = np.array([0.0, 1.0, 2.0])
LONGITUDE = np.array([140.0, 141.0, 142.0, 143.0])


def write_temperature(path: Path, dates: np.ndarray, values: np.ndarray) -> None:
    values[:, 2, 0] = np.nan
    dataset = xr.Dataset(
        {
            "thetao": (
                ("time", "latitude", "longitude"),
                values,
                {"units": "degrees_Celsius"},
            )
        },
        coords={"time": dates, "latitude": LATITUDE, "longitude": LONGITUDE},
        attrs={"description": "Synthetic ExtremeOceanBench marine heatwave example"},
    )
    dataset.to_netcdf(
        path, encoding={"thetao": {"zlib": True, "complevel": 4, "dtype": "float32"}}
    )


def main() -> None:
    target = Path(__file__).resolve().parent
    history_days = np.arange("1993-01-01", "2024-01-01", dtype="datetime64[D]")
    sample = np.where(history_days >= np.datetime64("2020-01-01"), 20, 19)
    history = np.broadcast_to(sample[:, None, None], (sample.size, 3, 4)).copy().astype(float)

    reference_days = np.arange("2024-01-01", "2024-01-17", dtype="datetime64[D]")
    reference = np.full((reference_days.size, 3, 4), 18.0)
    reference[:14, 0, 0] = 22
    reference[1:15, 2, 3] = 21

    forecast_days = reference_days[3:10]
    forecast = np.full((forecast_days.size, 3, 4), 18.0)
    forecast[:5, 0, 0] = 23
    forecast[5:, 0, 0] = 19
    forecast[:, 2, 3] = 19
    forecast[:, 0, 3] = 21

    write_temperature(target / "history.nc", history_days, history)
    write_temperature(target / "reference.nc", reference_days, reference)
    write_temperature(target / "forecast.nc", forecast_days, forecast)


if __name__ == "__main__":
    main()
