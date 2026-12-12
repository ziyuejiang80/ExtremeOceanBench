# ExtremeOceanBench

ExtremeOceanBench: Benchmarking Global Ocean Forecasting Models under Extreme Events.

This release provides a regional marine heatwave workflow for evaluating daily
sea-surface temperature forecasts. It starts with a historical temperature
field, a reference field and one precomputed forecast window.

## Installation

Use Python 3.10 or later.

~~~bash
python -m venv .venv
source .venv/bin/activate
python -m pip install .
~~~

## Run the example

The repository includes three synthetic NetCDF files on a 3 × 4 grid.
The reference contains two heatwave events. The seven-day forecast captures
part of one event, misses the other and produces an additional false alarm.
One grid cell is masked throughout.

~~~bash
extremeoceanbench \
  --history examples/marine_heatwave/history.nc \
  --reference examples/marine_heatwave/reference.nc \
  --forecast examples/marine_heatwave/forecast.nc \
  --output-dir runs/marine_heatwave

diff -u examples/marine_heatwave/expected_scores.csv runs/marine_heatwave/scores.csv
~~~

The example produces seven score rows and two reference events. On the first
five days, the grid and temporal checks each count one hit, one false alarm
and one miss. On the last two days, each counts zero hits, one false alarm
and two misses. The script `examples/marine_heatwave/generate_inputs.py`
regenerates the synthetic inputs.

## Input format

Each NetCDF file contains a `thetao` variable with `time`, `latitude` and
`longitude` coordinates. A singleton `depth` dimension is accepted. Supply
temperature units in `thetao.units` as Celsius or Kelvin. The loader decodes
NetCDF packing and missing values and converts temperatures to Celsius.

| File | Expected content |
| --- | --- |
| `--history` | Daily temperatures spanning one or more complete Gregorian years ending before the reference period. Use 1993–2023 to match the paper's reference years. |
| `--reference` | A continuous daily series of at least ten days covering the forecast window. Include enough context on either side to capture the start and end of any events being evaluated. |
| `--forecast` | One window of 1–15 consecutive daily predictions. `time` contains the valid dates. If supplied, `valid_time` agrees with those dates. |

Prepare the three inputs on the same rectilinear grid with the same longitude
convention, using at least two latitudes and longitudes. Longitude spacing
must be regular. The workflow pairs forecasts and reference data by calendar
date and scores grid cells with temperature and P95 available throughout the
forecast window. Use cropped regional inputs for manageable memory use.

For a historical field decoded from a native int16 temperature archive,
`--history-packing SCALE OFFSET` reproduces the archive's P95 arithmetic.
Supply the source `scale_factor` and `add_offset` in Celsius, with
temperature = packed_value × SCALE + OFFSET. The option checks that the
history values lie on the packing grid and writes P95 in the archive's
float32 precision. The detector uses the resulting unrounded thresholds.

## Event and score definitions

1. Estimate the nearest-rank P95 separately for each actual Gregorian day
   of year and grid cell. Smooth the 366-day series with a centered,
   circular 31-day mean that omits missing values.
2. Identify temperatures at or above the local P95. Keep runs of at least
   five days, then bridge gaps of up to two valid days between retained
   runs.
3. Build reference objects with 26-neighbor spatiotemporal connectivity.
   Connect the longitude seam on a full 360-degree grid. Keep episodes
   whose affected area reaches 1,000 km² for at least ten consecutive
   days.
4. Calculate grid and temporal detection scores. The temporal score
   matches the reference and predicted runs covering the target day at
   each grid cell. Both runs must last at least five days within the
   forecast window and have temporal IoU of at least 0.5. If both runs
   qualify but fail to match, count a false alarm and a miss at that cell.
   Compute field errors on the reference event cells at each valid date.

| Output | Contents |
| --- | --- |
| `p95.nc` | Daily smoothed climatology on the 366-day axis. |
| `reference_events.csv` | Regional event IDs, dates, duration and affected-area statistics. |
| `scores.csv` | Per-date grid and temporal TP, FP and FN counts and areas, area-weighted CSI, POD and FAR, and temperature RMSE, MAE and bias within reference events. |

The area-weighted CSI is TP / (TP + FP + FN), POD is TP / (TP + FN), and
FAR is FP / (TP + FP), using the respective areas. Undefined metrics have
empty CSV cells. `forecast_day` is the one-based position of `valid_date` in
the submitted window. Use a new output directory for each evaluation.

## Tests

~~~bash
python -m unittest discover -s tests -v
~~~

## Citation and license

Please cite *ExtremeOceanBench: Benchmarking Global Ocean Forecasting Models
under Extreme Events* and record the commit used for evaluation. The source
and synthetic examples are available under the [MIT License](LICENSE).
