"""Regression cases for the released marine heatwave workflow."""

import csv
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import xarray as xr

from extremeoceanbench.events import grid_cell_areas, heatwave_mask, reference_objects
from extremeoceanbench.scoring import score_heatwaves
from extremeoceanbench.thresholds import daily_p95, day_of_year_index, nearest_rank


EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "marine_heatwave"


class ThresholdTests(unittest.TestCase):
    def test_nearest_rank_ignores_missing_history(self):
        samples = np.array([[10, np.nan, np.nan], [1, 5, np.nan], [3, 7, np.nan]])
        np.testing.assert_equal(nearest_rank(samples, 5), [1, 5, np.nan])
        np.testing.assert_equal(nearest_rank(samples, 95), [10, 7, np.nan])

    def test_actual_day_of_year_and_circular_smoothing(self):
        dates = np.array(["2020-01-01", "2019-03-01", "2020-03-01", "2020-12-31"], dtype="datetime64[D]")
        np.testing.assert_equal(day_of_year_index(dates), [0, 59, 60, 365])
        history = np.array([4.0, 100.0, 200.0, 8.0]).reshape(4, 1, 1)
        p95 = daily_p95(history, dates)
        self.assertEqual(p95[0, 0, 0], 6)
        self.assertEqual(p95[-1, 0, 0], 6)
        self.assertTrue(np.isnan(p95[240, 0, 0]))


class ObjectTests(unittest.TestCase):
    def test_persistence_before_gap_bridging(self):
        field = np.zeros((13, 1, 3))
        field[:4, 0, 0] = field[6:10, 0, 0] = 20
        field[:5, 0, 1:] = field[7:12, 0, 1:] = 20
        field[6, 0, 2] = np.nan
        actual = heatwave_mask(field, np.full_like(field, 20))

        self.assertFalse(actual[:, 0, 0].any())
        np.testing.assert_equal(actual[:, 0, 1], [True] * 12 + [False])
        np.testing.assert_equal(actual[:, 0, 2], [True] * 5 + [False] * 2 + [True] * 5 + [False])

    def test_periodic_seam_enables_joint_area_qualification(self):
        mask = np.zeros((10, 2, 4), dtype=bool)
        mask[:, 0, 0] = mask[:, 1, -1] = True
        weights = np.full((2, 4), 600.0)
        dates = np.arange("2024-01-01", "2024-01-11", dtype="datetime64[D]")
        regional, regional_records = reference_objects(mask, weights, dates, False)
        periodic, global_records = reference_objects(mask, weights, dates, True)

        self.assertFalse(regional.any())
        self.assertEqual(regional_records, [])
        np.testing.assert_equal(periodic, mask)
        self.assertEqual(len(global_records), 1)
        self.assertEqual(global_records[0]["duration_days"], 10)
        self.assertEqual(global_records[0]["max_daily_area_km2"], 1200)

    def test_daily_area_break_splits_a_connected_object(self):
        mask = np.ones((21, 1, 2), dtype=bool)
        mask[10, 0, 1] = False
        dates = np.arange("2024-01-01", "2024-01-22", dtype="datetime64[D]")
        retained, records = reference_objects(mask, np.full((1, 2), 500.0), dates, False)

        self.assertEqual([row["duration_days"] for row in records], [10, 10])
        self.assertFalse(retained[10].any())
        self.assertTrue(retained[:10].all())
        self.assertTrue(retained[11:].all())

    def test_global_cell_area(self):
        weights, periodic = grid_cell_areas(np.array([-45.0, 45.0]), np.arange(45.0, 360, 90))
        self.assertTrue(periodic)
        self.assertAlmostEqual(float(weights.sum() / (4 * np.pi * 6371**2)), 1.0, places=14)


class ScoreTests(unittest.TestCase):
    def test_temporal_iou_includes_exact_boundary_and_counts_unmatched_runs(self):
        dates = np.arange("2024-01-01", "2024-01-11", dtype="datetime64[D]")
        truth = np.zeros((10, 2), dtype=bool)
        truth[:, 0] = truth[:5, 1] = True
        forecast = np.zeros_like(truth)
        forecast[:5, 0] = forecast[4:9, 1] = True
        errors = np.tile([1.0, -2.0], (len(dates), 1))
        weights = np.array([2.0, 3.0])
        scores = score_heatwaves(dates, truth, forecast, np.zeros_like(errors), errors, weights)

        day = scores[4]
        self.assertEqual((day["grid_tp"], day["grid_fp"], day["grid_fn"]), (2, 0, 0))
        self.assertEqual((day["temporal_tp"], day["temporal_fp"], day["temporal_fn"]), (1, 1, 1))
        self.assertAlmostEqual(day["temporal_csi"], 2 / 8)
        self.assertAlmostEqual(day["area_weighted_rmse_degC"], np.sqrt(14 / 5))
        self.assertAlmostEqual(day["area_weighted_mae_degC"], 8 / 5)
        self.assertAlmostEqual(day["area_weighted_bias_degC"], -4 / 5)
        self.assertTrue(np.isnan(scores[-1]["grid_far"]))


class CommandTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)

    def run_evaluation(self, forecast=None, reference=None, output="run", extra=()):
        return subprocess.run(
            [
                sys.executable,
                "-m",
                "extremeoceanbench.cli",
                "--history",
                str(EXAMPLE / "history.nc"),
                "--reference",
                str(reference or EXAMPLE / "reference.nc"),
                "--forecast",
                str(forecast or EXAMPLE / "forecast.nc"),
                "--output-dir",
                str(self.directory / output),
                *extra,
            ],
            cwd=self.directory,
            capture_output=True,
            text=True,
            timeout=30,
        )

    def test_example_matches_independent_scores(self):
        result = self.run_evaluation()
        self.assertEqual(result.returncode, 0, result.stderr)
        output = self.directory / "run"
        self.assertEqual((output / "scores.csv").read_bytes(), (EXAMPLE / "expected_scores.csv").read_bytes())
        with (output / "reference_events.csv").open(newline="", encoding="utf-8") as handle:
            events = list(csv.DictReader(handle))
        self.assertEqual([(e["start_date"], e["end_date"]) for e in events],
                         [("2024-01-01", "2024-01-14"), ("2024-01-02", "2024-01-15")])
        with xr.open_dataset(output / "p95.nc") as thresholds:
            p95 = thresholds["thetao_p95"].values
            self.assertEqual(p95.shape, (366, 3, 4))
            self.assertTrue(np.isnan(p95[:, 2, 0]).all())
            self.assertTrue(np.all(p95[np.isfinite(p95)] == 20))
        retry = self.run_evaluation()
        self.assertEqual(retry.returncode, 2)
        self.assertIn("output directory already exists", retry.stderr)
        self.assertEqual((output / "scores.csv").read_bytes(), (EXAMPLE / "expected_scores.csv").read_bytes())

    def test_kelvin_single_depth_and_reversed_latitude_are_normalized(self):
        path = self.directory / "kelvin_forecast.nc"
        with xr.open_dataset(EXAMPLE / "forecast.nc") as forecast:
            source = forecast.isel(latitude=slice(None, None, -1))
            source["thetao"] = (source.thetao.astype(np.float64) + 273.15).expand_dims(depth=[0.5])
            source.thetao.attrs["units"] = "K"
            source.to_netcdf(path)

        result = self.run_evaluation(forecast=path)
        self.assertEqual(result.returncode, 0, result.stderr)
        expected = (EXAMPLE / "expected_scores.csv").read_bytes()
        self.assertEqual((self.directory / "run" / "scores.csv").read_bytes(), expected)

    def test_native_packing_reproduces_the_demo_and_checks_declared_scale(self):
        result = self.run_evaluation(extra=("--history-packing", "0.5", "10"))
        self.assertEqual(result.returncode, 0, result.stderr)
        output = self.directory / "run"
        self.assertEqual((output / "scores.csv").read_bytes(), (EXAMPLE / "expected_scores.csv").read_bytes())
        with xr.open_dataset(output / "p95.nc") as thresholds:
            self.assertEqual(thresholds.thetao_p95.dtype, np.dtype("float32"))
            self.assertEqual(thresholds.thetao_p95.attrs["history_packing_scale"], 0.5)
            self.assertEqual(thresholds.thetao_p95.attrs["history_packing_offset"], 10)

        invalid = self.run_evaluation(
            output="invalid", extra=("--history-packing", "0.3", "10")
        )
        self.assertEqual(invalid.returncode, 2)
        self.assertIn("history values do not match", invalid.stderr)
        self.assertFalse((self.directory / "invalid").exists())

    def test_wrong_valid_time_rejected_before_outputs(self):
        path = self.directory / "wrong_date.nc"
        with xr.open_dataset(EXAMPLE / "forecast.nc") as forecast:
            forecast.assign_coords(valid_time=forecast.time + np.timedelta64(1, "D")).to_netcdf(path)
        result = self.run_evaluation(forecast=path)
        self.assertEqual(result.returncode, 2)
        self.assertIn("valid_time must agree", result.stderr)
        self.assertFalse((self.directory / "run").exists())

    def test_forecast_window_must_be_contained(self):
        path = self.directory / "wrong_window.nc"
        with xr.open_dataset(EXAMPLE / "forecast.nc") as forecast:
            forecast.assign_coords(time=forecast.time - np.timedelta64(5, "D")).to_netcdf(path)
        result = self.run_evaluation(forecast=path)
        self.assertEqual(result.returncode, 2)
        self.assertIn("valid dates must fall within the reference period", result.stderr)
        self.assertFalse((self.directory / "run").exists())

    def test_zero_reference_events_has_catalog_header_and_empty_field_errors(self):
        path = self.directory / "cool_reference.nc"
        with xr.open_dataset(EXAMPLE / "reference.nc") as reference:
            reference["thetao"][:] = 18
            reference.to_netcdf(path)
        result = self.run_evaluation(reference=path)
        self.assertEqual(result.returncode, 0, result.stderr)
        output = self.directory / "run"
        with (output / "reference_events.csv").open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            self.assertEqual(list(reader), [])
            self.assertIn("event_id", reader.fieldnames)
        with (output / "scores.csv").open(newline="", encoding="utf-8") as handle:
            row = next(csv.DictReader(handle))
        self.assertEqual(row["n_error_cells"], "0")
        self.assertEqual(row["area_weighted_rmse_degC"], "")


if __name__ == "__main__":
    unittest.main()
