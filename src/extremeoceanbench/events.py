"""Marine heatwave persistence and reference-event objects."""

from itertools import product

import numpy as np
from scipy import ndimage


MIN_GRID_DAYS = 5
MAX_GAP_DAYS = 2
MIN_DAILY_AREA_KM2 = 1000.0
MIN_OBJECT_DAYS = 10
EARTH_RADIUS_KM = 6371.0


def grid_cell_areas(
    latitude: np.ndarray, longitude: np.ndarray
) -> tuple[np.ndarray, bool]:
    """Return areas in km² and whether the longitude grid is global."""
    if latitude.size < 2 or longitude.size < 2:
        raise ValueError("the grid needs at least two latitudes and longitudes")

    differences = np.diff(longitude)
    width = float(differences.mean())
    if np.any(differences <= 0) or not np.allclose(differences, width, rtol=0, atol=5e-5):
        raise ValueError("longitude must be uniformly spaced and increasing")
    coverage = width * longitude.size
    periodic = bool(np.isclose(coverage, 360, rtol=0, atol=5e-5))
    if coverage > 360 and not periodic:
        raise ValueError("longitude cells cover more than one revolution")

    edges = np.empty(latitude.size + 1)
    edges[1:-1] = (latitude[:-1] + latitude[1:]) / 2
    edges[0] = latitude[0] - (latitude[1] - latitude[0]) / 2
    edges[-1] = latitude[-1] + (latitude[-1] - latitude[-2]) / 2
    np.clip(edges, -90, 90, out=edges)
    bands = EARTH_RADIUS_KM**2 * np.deg2rad(width) * np.diff(np.sin(np.deg2rad(edges)))
    return np.broadcast_to(bands[:, None], (latitude.size, longitude.size)), periodic


def heatwave_mask(temperature: np.ndarray, threshold: np.ndarray) -> np.ndarray:
    """Qualify runs of five days before bridging gaps of at most two valid days."""
    finite = np.isfinite(temperature) & np.isfinite(threshold)
    raw = finite & (temperature >= threshold)
    temporal = np.zeros((3, 3, 3), dtype=bool)
    temporal[:, 1, 1] = True
    labels, count = ndimage.label(raw, structure=temporal)
    keep = np.bincount(labels.ravel(), minlength=count + 1) >= MIN_GRID_DAYS
    keep[0] = False
    qualified = keep[labels]
    merged = qualified.copy()

    for gap in range(1, MAX_GAP_DAYS + 1):
        window = qualified.shape[0] - gap - 1
        if window <= 0:
            break
        bounded = qualified[:window] & qualified[gap + 1 :]
        for offset in range(1, gap + 1):
            bounded &= ~qualified[offset : offset + window]
            bounded &= finite[offset : offset + window]
        for offset in range(1, gap + 1):
            merged[offset : offset + window] |= bounded
    return merged


def _overlap(size: int, shift: int) -> tuple[slice, slice]:
    if shift >= 0:
        return slice(0, size - shift), slice(shift, size)
    return slice(-shift, size), slice(0, size + shift)


def _merge_longitude_seam(labels: np.ndarray, count: int) -> np.ndarray:
    parent = np.arange(count + 1, dtype=np.intp)

    def root(label: int) -> int:
        while label != parent[label]:
            parent[label] = parent[parent[label]]
            label = int(parent[label])
        return label

    for time_shift, latitude_shift in product((-1, 0, 1), repeat=2):
        t_left, t_right = _overlap(labels.shape[0], time_shift)
        y_left, y_right = _overlap(labels.shape[1], latitude_shift)
        left = labels[t_left, y_left, 0]
        right = labels[t_right, y_right, -1]
        adjacent = (left > 0) & (right > 0)
        pairs = np.stack((left[adjacent], right[adjacent]), axis=1)
        for first, second in np.unique(pairs, axis=0):
            left_root, right_root = root(int(first)), root(int(second))
            parent[max(left_root, right_root)] = min(left_root, right_root)

    roots = np.array([root(label) for label in range(count + 1)], dtype=labels.dtype)
    return roots[labels]


def reference_objects(
    persistent: np.ndarray,
    cell_areas: np.ndarray,
    dates: np.ndarray,
    periodic_longitude: bool,
) -> tuple[np.ndarray, list[dict]]:
    """Retain reference episodes that satisfy the daily area and duration criteria."""
    labels, count = ndimage.label(
        persistent, structure=ndimage.generate_binary_structure(3, 3)
    )
    if periodic_longitude and count > 1:
        labels = _merge_longitude_seam(labels, count)

    retained = np.zeros_like(persistent)
    records = []
    for label, region in enumerate(ndimage.find_objects(labels), start=1):
        if region is None:
            continue
        time_slice, lat_slice, lon_slice = region
        local = labels[region] == label
        areas = np.sum(local * cell_areas[lat_slice, lon_slice], axis=(1, 2))
        qualifies = np.concatenate(([False], areas >= MIN_DAILY_AREA_KM2, [False]))
        edges = np.flatnonzero(qualifies[1:] != qualifies[:-1])
        for start, stop in edges.reshape(-1, 2):
            if stop - start < MIN_OBJECT_DAYS:
                continue
            start_day = time_slice.start + start
            stop_day = time_slice.start + stop
            retained[start_day:stop_day, lat_slice, lon_slice] |= local[start:stop]
            records.append(
                {
                    "event_id": f"mhw_{len(records) + 1:06d}",
                    "start_date": str(dates[start_day]),
                    "end_date": str(dates[stop_day - 1]),
                    "duration_days": int(stop - start),
                    "max_daily_area_km2": float(areas[start:stop].max()),
                    "mean_daily_area_km2": float(areas[start:stop].mean()),
                }
            )
    return retained, records
