"""Dev-only sanity script: runs the tactical-map pipeline locally against two
image files, without going through the HTTP API. Replaces the old hmp.py.

Usage: python examples/hmp_cli_example.py picture_1.jpg picture_2.jpg
"""

import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import alignment, detection, tactical
from app.config import get_settings


def main():
    if len(sys.argv) != 3:
        print(f"Usage: {sys.argv[0]} <image_t0> <image_t1>")
        sys.exit(1)

    settings = get_settings()
    model = detection.load_model(settings)

    image_t0 = Image.open(sys.argv[1]).convert("RGB")
    image_t1 = Image.open(sys.argv[2]).convert("RGB")

    try:
        aligned = alignment.align(np.array(image_t0), np.array(image_t1))
    except alignment.AlignmentError as e:
        sys.exit(str(e))

    gsd = settings.default_gsd_m_per_px
    print("Analysing T0...")
    objects_t0 = detection.find_objects(
        np.array(image_t0), gsd, model, settings.default_slice_size, settings.default_overlap_ratio, settings
    )
    print("Analysing T1...")
    objects_t1 = detection.find_objects(
        np.array(image_t1), gsd * aligned.scale, model, settings.default_slice_size, settings.default_overlap_ratio, settings
    )

    vehicles_t0 = tactical.place_on_t0(objects_t0)
    vehicles_t1 = tactical.place_on_t0(objects_t1, aligned)
    threshold = settings.default_confidence_threshold
    left, arrived = tactical.match_vehicles(vehicles_t0, vehicles_t1, threshold)
    left, arrived, seen_t1 = (
        [v for v in vehicles if aligned.in_overlap(v.x, v.y)]
        for vehicles in (left, arrived, [v for v in vehicles_t1 if v.is_military and v.confidence >= threshold])
    )

    img_w, img_h = image_t0.size
    grid = (img_w, img_h, gsd, settings.default_grid_size_m)
    counts = {"Arrived": tactical.count_per_sector(arrived, *grid), "Left": tactical.count_per_sector(left, *grid)}
    bins_x, bins_y = counts["Arrived"].shape
    sector_px = settings.default_grid_size_m / gsd
    covered = tactical.find_covered_sectors(aligned.overlap, img_w, img_h, bins_x, bins_y, sector_px)
    # NaN (left blank in the plot) where T1 mostly does not see the sector: unknown, not "no change".
    known = covered | (counts["Arrived"] > 0) | (counts["Left"] > 0)
    counts = {name: np.where(known, matrix, np.nan) for name, matrix in counts.items()}
    total_area_ha, density = tactical.calculate_density(len(seen_t1), aligned.overlap_area_px, gsd)

    print(f"Tactical Grid: {bins_x}x{bins_y} sectors.")
    print(f"Arrived: {len(arrived)}, left: {len(left)}")
    print(f"Vehicles T1: {len(seen_t1)}, Area: {total_area_ha:.2f} ha, Density: {density:.2f} veh/ha")

    try:
        import matplotlib.pyplot as plt
        import seaborn as sns
    except ImportError:
        print("matplotlib/seaborn not installed (see requirements-dev.txt); skipping plot.")
        print(counts)
        return

    _, axes = plt.subplots(1, 2, figsize=(18, 8))
    for ax, (name, matrix), colors in zip(axes, counts.items(), ("Reds", "Blues")):
        sns.heatmap(matrix.T, cmap=colors, vmin=0, annot=True, fmt=".0f", ax=ax)
        ax.set(title=f"{name}, vehicles per sector", xlabel="X COORDINATE (Sectors)", ylabel="Y COORDINATE (Sectors)")
    plt.show()


if __name__ == "__main__":
    main()
