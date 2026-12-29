"""Splits what an image shows into fixed squares of the world map.

Every image of the same place uses the same squares, so saved analyses can be combined without
counting a vehicle twice. They are the tiles of ordinary web maps at one zoom level."""

import math

import numpy as np

from .geo import GeoReference, metres_per_degree
from .schemas import MapCell, MapVehicle

ZOOM = 18  # 153 m at the equator, 127 m at 34 degrees; src/MilitaryTrack.Data assumes the same
SAMPLE_M = 2.0


def describe(
    geo: GeoReference, width: int, height: int, vehicles: list, seen: np.ndarray | None = None
) -> list[MapCell]:
    """`vehicles` have class_name, confidence, is_military and a center `x`, `y` in pixels of this
    image. `seen` marks the pixels that count as observed; None = all."""
    # Asking for the position of every pixel would be slow, so evenly spread samples stand for the area.
    nx, ny = (max(1, round(side * geo.gsd_m_per_px / SAMPLE_M)) for side in (width, height))
    xs, ys = np.meshgrid((np.arange(nx) + 0.5) * width / nx, (np.arange(ny) + 0.5) * height / ny)
    samples = np.column_stack([xs.ravel(), ys.ravel()])
    if seen is not None:
        samples = samples[seen[samples[:, 1].astype(int), samples[:, 0].astype(int)]]
    sample_ha = width * height * geo.gsd_m_per_px**2 / 10_000 / (nx * ny)

    tiles, counts = np.unique(_tiles(geo.to_lon_lat(samples)), axis=0, return_counts=True)
    observed_ha = {(int(x), int(y)): int(count) * sample_ha for (x, y), count in zip(tiles, counts) if _on_map(y)}

    vehicles_in: dict[tuple[int, int], list[MapVehicle]] = {}
    positions = geo.to_lon_lat(np.array([(v.x, v.y) for v in vehicles], dtype=float).reshape(-1, 2))
    for vehicle, (longitude, latitude), (x, y) in zip(vehicles, positions, _tiles(positions)):
        if _on_map(y):
            vehicles_in.setdefault((int(x), int(y)), []).append(
                MapVehicle(
                    class_name=vehicle.class_name,
                    confidence=vehicle.confidence,
                    is_military=vehicle.is_military,
                    latitude=latitude,
                    longitude=longitude,
                )
            )

    return [
        MapCell(
            x=x,
            y=y,
            observed_ha=observed_ha.get((x, y), 0.0),
            observed_ratio=min(observed_ha.get((x, y), 0.0) / _tile_ha(y), 1.0),
            vehicles=vehicles_in.get((x, y), []),
        )
        for x, y in sorted(observed_ha.keys() | vehicles_in.keys())
    ]


def _tiles(lon_lat: np.ndarray) -> np.ndarray:
    """Web Mercator tile numbers (N, 2): x counts eastwards from 180 W, y southwards from 85 N."""
    n = 2**ZOOM
    x = np.floor((lon_lat[:, 0] + 180) / 360 * n).astype(np.int64) % n
    with np.errstate(divide="ignore"):  # the poles are infinitely far away on this map
        sine = np.sin(np.radians(lon_lat[:, 1]))
        y = np.floor((0.5 - np.arctanh(sine) / (2 * np.pi)) * n)
    return np.column_stack([x, np.clip(y, -1, n).astype(np.int64)])


def _on_map(y: int) -> bool:
    return 0 <= y < 2**ZOOM


def _tile_ha(y: int) -> float:
    n = 2**ZOOM
    north, south = (math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * edge / n)))) for edge in (int(y), int(y) + 1))
    lon_m, lat_m = metres_per_degree((north + south) / 2)
    return 360 / n * lon_m * (north - south) * lat_m / 10_000
