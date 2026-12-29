import math

import cv2
import numpy as np


# Every sector becomes a cell that the browser has to draw.
MAX_SECTORS = 10_000


def calculate_grid_dimensions(img_w: int, img_h: int, gsd_m_per_px: float, grid_size_m: float) -> tuple[int, int]:
    sector_px = grid_size_m / gsd_m_per_px

    # Every sector is exactly grid_size_m wide, so the last row/column may extend past the
    # image edge. (Truncating with int() and stretching the bins over the whole image made
    # sectors silently larger than requested, e.g. 64 m instead of 50 m on a 640 px tile.)
    # The small epsilon keeps an exact fit (e.g. 1000 px / 100 px) from adding an empty column.
    bins_x = max(math.ceil(img_w / sector_px - 1e-9), 1)
    bins_y = max(math.ceil(img_h / sector_px - 1e-9), 1)
    return bins_x, bins_y


def calculate_tactical_heatmap(
    points_t0: np.ndarray,
    points_t1: np.ndarray,
    img_w: int,
    img_h: int,
    gsd_m_per_px: float,
    grid_size_m: float,
):
    sector_px = grid_size_m / gsd_m_per_px
    bins_x, bins_y = calculate_grid_dimensions(img_w, img_h, gsd_m_per_px, grid_size_m)
    grid_range = [[0, bins_x * sector_px], [0, bins_y * sector_px]]

    p0_x = points_t0[:, 0] if points_t0.size > 0 else []
    p0_y = points_t0[:, 1] if points_t0.size > 0 else []

    p1_x = points_t1[:, 0] if points_t1.size > 0 else []
    p1_y = points_t1[:, 1] if points_t1.size > 0 else []

    heatmap_t0, _, _ = np.histogram2d(p0_x, p0_y, bins=[bins_x, bins_y], range=grid_range)
    heatmap_t1, _, _ = np.histogram2d(p1_x, p1_y, bins=[bins_x, bins_y], range=grid_range)

    diff_matrix = heatmap_t1 - heatmap_t0
    return diff_matrix, bins_x, bins_y


def find_covered_sectors(
    overlap: np.ndarray, img_w: int, img_h: int, bins_x: int, bins_y: int, sector_px: float
) -> np.ndarray:
    """True for every sector where T1 sees at least half of the ground that T0 sees. Below that,
    "no change" would be a claim about ground that was mostly not compared. `overlap` is a convex
    polygon in T0 pixels."""
    overlap = overlap.astype(np.float32)
    covered = np.zeros((bins_x, bins_y), dtype=bool)
    for x in range(bins_x):
        for y in range(bins_y):
            # Edge sectors can extend past the image; only the part inside T0 matters.
            left, top = x * sector_px, y * sector_px
            right, bottom = min(left + sector_px, img_w), min(top + sector_px, img_h)
            sector = np.array([[left, top], [right, top], [right, bottom], [left, bottom]], dtype=np.float32)
            shared_area, _ = cv2.intersectConvexConvex(sector, overlap)
            # The tolerance absorbs sub-pixel alignment error.
            covered[x, y] = shared_area >= 0.49 * (right - left) * (bottom - top)
    return covered


def calculate_density(vehicle_count: int, area_px: float, gsd_m_per_px: float):
    # Ground area that was actually compared, not the area of the sector grid
    # (edge sectors can extend past the image).
    total_area_ha = area_px * gsd_m_per_px**2 / 10000
    density = vehicle_count / total_area_ha if total_area_ha > 0 else 0.0
    return total_area_ha, density
