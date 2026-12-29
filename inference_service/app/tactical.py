import math
from dataclasses import dataclass

import numpy as np

from .alignment import Alignment
from .detection import FoundObject, is_military
from .geometry import clip_to_rectangle, polygon_area


# Every sector becomes a cell that the browser has to draw.
MAX_SECTORS = 10_000

# Chosen on unchanged tiles that were only relit or cropped: these values cut the false changes by
# about two thirds, and 59 instead of 60 of 72 really removed vehicles were found.
WEAK_CONFIDENCE = 0.1
MATCH_RADIUS = 0.5  # of the vehicle's size
DUPLICATE_OVERLAP = 0.7  # shared area / combined area of two boxes


@dataclass(frozen=True)
class Vehicle:
    class_name: str
    confidence: float
    x: float  # center, in T0 pixels
    y: float
    size: float  # shorter side of the box, in T0 pixels
    is_military: bool = True


def calculate_grid_dimensions(img_w: int, img_h: int, gsd_m_per_px: float, grid_size_m: float) -> tuple[int, int]:
    sector_px = grid_size_m / gsd_m_per_px

    # Every sector is exactly grid_size_m wide, so the last row/column may extend past the
    # image edge. (Truncating with int() and stretching the bins over the whole image made
    # sectors silently larger than requested, e.g. 64 m instead of 50 m on a 640 px tile.)
    # A strip below 1% of a sector gets no row of its own: GeoTIFF resolutions are never round, so
    # a 200 m image is really 200.16 m.
    bins_x = max(math.ceil(img_w / sector_px - 0.01), 1)
    bins_y = max(math.ceil(img_h / sector_px - 0.01), 1)
    return bins_x, bins_y


def place_on_t0(objects: list[FoundObject], aligned: Alignment | None = None) -> list[Vehicle]:
    """Detections of T0 as they are, or those of T1 moved by `aligned`. Weak and civilian ones are
    kept too: matching needs them. The model sometimes puts two boxes of different classes on one
    vehicle; only the more confident one stays."""
    objects = _merge_duplicates(objects)
    centers = np.array([obj.center for obj in objects], dtype=float).reshape(-1, 2)
    scale = 1.0
    if aligned:
        centers, scale = aligned.to_t0(centers), aligned.scale
    return [
        Vehicle(obj.class_name, obj.confidence, x, y, obj.size * scale, is_military(obj))
        for obj, (x, y) in zip(objects, centers.tolist())
    ]


def _merge_duplicates(objects: list[FoundObject]) -> list[FoundObject]:
    if not objects:
        return []
    objects = sorted(objects, key=lambda obj: -obj.confidence)
    boxes = np.array([obj.bbox for obj in objects])
    areas = (boxes[:, 2:] - boxes[:, :2]).prod(axis=1)
    kept = []
    for i, box in enumerate(boxes):
        sides = np.minimum(box[2:], boxes[kept, 2:]) - np.maximum(box[:2], boxes[kept, :2])
        shared = np.maximum(sides, 0).prod(axis=1)
        if not (shared / (areas[i] + areas[kept] - shared) > DUPLICATE_OVERLAP).any():
            kept.append(i)
    return [objects[i] for i in kept]


def match_vehicles(
    vehicles_t0: list[Vehicle], vehicles_t1: list[Vehicle], confidence_threshold: float
) -> tuple[list[Vehicle], list[Vehicle]]:
    """The military vehicles that left and the ones that arrived.

    Comparing only the confident detections reports every vehicle that crosses the threshold as
    movement: the same parked truck can score 0.4 on one date and 0.3 on the other. So a vehicle has
    moved only if the other date has nothing at its spot, not even a weak detection or one of another
    class. Both lists must therefore include those."""
    minimum = min(WEAK_CONFIDENCE, confidence_threshold)
    candidates_t0 = [v for v in vehicles_t0 if v.confidence >= minimum]
    candidates_t1 = sorted((v for v in vehicles_t1 if v.confidence >= minimum), key=lambda v: v.x)
    xs_t1 = np.array([v.x for v in candidates_t1])

    pairs = []
    for i, a in enumerate(candidates_t0):
        reach = MATCH_RADIUS * a.size
        for j in range(np.searchsorted(xs_t1, a.x - reach), np.searchsorted(xs_t1, a.x + reach, side="right")):
            b = candidates_t1[j]
            distance = math.hypot(a.x - b.x, a.y - b.y)
            if distance <= MATCH_RADIUS * min(a.size, b.size):
                weak = (a.confidence < confidence_threshold) + (b.confidence < confidence_threshold)
                pairs.append((weak, distance, i, j))

    # Confident ones first, so that a weak detection cannot take their match. Then the closest, and
    # each vehicle only once: in a tight row, a neighbour is not a match.
    paired_t0, paired_t1 = set(), set()
    for *_, i, j in sorted(pairs):
        if i not in paired_t0 and j not in paired_t1:
            paired_t0.add(i)
            paired_t1.add(j)

    def unpaired(candidates, paired):
        return [
            v for i, v in enumerate(candidates) if i not in paired and v.is_military and v.confidence >= confidence_threshold
        ]

    return unpaired(candidates_t0, paired_t0), unpaired(candidates_t1, paired_t1)


def count_per_sector(
    vehicles: list[Vehicle], img_w: int, img_h: int, gsd_m_per_px: float, grid_size_m: float
) -> np.ndarray:
    """counts[x][y] for every sector."""
    sector_px = grid_size_m / gsd_m_per_px
    bins_x, bins_y = calculate_grid_dimensions(img_w, img_h, gsd_m_per_px, grid_size_m)
    counts = np.zeros((bins_x, bins_y), dtype=int)
    for v in vehicles:
        counts[min(int(v.x / sector_px), bins_x - 1), min(int(v.y / sector_px), bins_y - 1)] += 1
    return counts


def find_covered_sectors(
    overlap: np.ndarray, img_w: int, img_h: int, bins_x: int, bins_y: int, sector_px: float,
    shared: np.ndarray | None = None,
) -> np.ndarray:
    """True for every sector where T1 sees at least half of the ground that T0 sees. Below that,
    "no change" would be a claim about ground that was mostly not compared. `overlap` is a convex
    polygon in T0 pixels; `shared` marks the pixels in it that both images have data for."""
    covered = np.zeros((bins_x, bins_y), dtype=bool)
    for x in range(bins_x):
        for y in range(bins_y):
            # Edge sectors can extend past the image; only the part inside T0 matters.
            left, top = x * sector_px, y * sector_px
            right, bottom = min(left + sector_px, img_w), min(top + sector_px, img_h)
            if shared is None:
                shared_area = polygon_area(clip_to_rectangle(overlap, left, top, right, bottom))
            else:
                pixels = shared[round(top) : round(bottom), round(left) : round(right)]
                shared_area = pixels.mean() * (right - left) * (bottom - top) if pixels.size else 0
            # The tolerance absorbs sub-pixel alignment error.
            covered[x, y] = shared_area >= 0.49 * (right - left) * (bottom - top)
    return covered


def calculate_density(vehicle_count: int, area_px: float, gsd_m_per_px: float):
    # Ground area that was actually compared, not the area of the sector grid
    # (edge sectors can extend past the image).
    total_area_ha = area_px * gsd_m_per_px**2 / 10000
    density = vehicle_count / total_area_ha if total_area_ha > 0 else 0.0
    return total_area_ha, density
