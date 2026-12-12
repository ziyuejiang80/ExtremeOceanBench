"""Command-line entry point for marine heatwave verification."""

import argparse
import csv
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from .evaluate import Evaluation, evaluate_heatwaves


_EVENT_COLUMNS = (
    "event_id",
    "start_date",
    "end_date",
    "duration_days",
    "max_daily_area_km2",
    "mean_daily_area_km2",
)


def _format_cell(value):
    if isinstance(value, float):
        return f"{value:.10g}" if math.isfinite(value) else ""
    return value


def _write_csv(path: Path, rows: list[dict], columns: tuple[str, ...]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows({key: _format_cell(value) for key, value in row.items()} for row in rows)


def _write_evaluation(output: Path, evaluation: Evaluation) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".extremeoceanbench-", dir=output.parent) as temporary:
        staging = Path(temporary) / "evaluation"
        staging.mkdir()
        evaluation.p95.to_netcdf(
            staging / "p95.nc",
            encoding={"thetao_p95": {"zlib": True, "complevel": 4}},
        )
        _write_csv(staging / "reference_events.csv", evaluation.reference_events, _EVENT_COLUMNS)
        _write_csv(staging / "scores.csv", evaluation.scores, tuple(evaluation.scores[0]))
        staging.rename(output)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate marine heatwaves in a daily surface forecast.")
    parser.add_argument("--history", required=True, type=Path, help="Pre-evaluation daily thetao climatology")
    parser.add_argument("--reference", required=True, type=Path, help="Daily reference thetao with event context")
    parser.add_argument("--forecast", required=True, type=Path, help="One forecast at consecutive daily valid times")
    parser.add_argument("--output-dir", required=True, type=Path, help="New directory for scores, events and P95")
    parser.add_argument(
        "--history-packing",
        nargs=2,
        type=float,
        metavar=("SCALE", "OFFSET"),
        help="Native int16 scale_factor and add_offset in Celsius for archived P95 reproduction",
    )
    args = parser.parse_args(argv)
    if args.output_dir.exists() or args.output_dir.is_symlink():
        parser.error(f"output directory already exists: {args.output_dir}")
    try:
        packing = tuple(args.history_packing) if args.history_packing is not None else None
        evaluation = evaluate_heatwaves(
            args.history, args.reference, args.forecast, history_packing=packing
        )
        _write_evaluation(args.output_dir, evaluation)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(f"Scored {len(evaluation.scores)} days and {len(evaluation.reference_events)} reference events.")
    print(args.output_dir / "scores.csv")


if __name__ == "__main__":
    main()
