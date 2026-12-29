import numpy as np
import pytest

from app.tactical import calculate_density, calculate_tactical_heatmap, find_covered_sectors

# 0.5 m/px and 50 m sectors -> each sector is 100x100 px.
GSD = 0.5
GRID = 50.0


def points(*xy):
    return np.array(xy, dtype=float).reshape(-1, 2)


NO_POINTS = np.empty((0, 2))


def test_grid_dimensions_follow_image_size_and_resolution():
    diff, bins_x, bins_y = calculate_tactical_heatmap(NO_POINTS, NO_POINTS, 1000, 500, GSD, GRID)

    assert (bins_x, bins_y) == (10, 5)
    assert diff.shape == (10, 5)


def test_no_vehicles_gives_all_zero_matrix():
    diff, _, _ = calculate_tactical_heatmap(NO_POINTS, NO_POINTS, 1000, 500, GSD, GRID)

    assert not diff.any()


def test_arrivals_are_positive_and_departures_negative():
    t0 = points([50, 50])                # one vehicle in sector (0, 0)
    t1 = points([50, 50], [60, 70], [950, 450])  # it stays, one more joins it, one appears in (9, 4)

    diff, _, _ = calculate_tactical_heatmap(t0, t1, 1000, 500, GSD, GRID)

    assert diff[0, 0] == 1
    assert diff[9, 4] == 1
    assert diff.sum() == 2


def test_vehicle_moving_between_sectors():
    t0 = points([150, 50])   # sector (1, 0)
    t1 = points([350, 250])  # sector (3, 2)

    diff, _, _ = calculate_tactical_heatmap(t0, t1, 1000, 500, GSD, GRID)

    assert diff[1, 0] == -1
    assert diff[3, 2] == 1
    assert diff.sum() == 0


def test_diff_is_indexed_x_then_y():
    # Regression guard for the [x][y] layout the Blazor heatmap relies on.
    t1 = points([850, 150])  # x -> sector 8, y -> sector 1

    diff, _, _ = calculate_tactical_heatmap(NO_POINTS, t1, 1000, 500, GSD, GRID)

    assert diff[8, 1] == 1


def test_image_smaller_than_one_sector_still_has_one_cell():
    diff, bins_x, bins_y = calculate_tactical_heatmap(NO_POINTS, points([10, 10]), 40, 40, GSD, GRID)

    assert (bins_x, bins_y) == (1, 1)
    assert diff[0, 0] == 1


def test_sectors_are_exactly_grid_size_with_partial_edge_sectors():
    # 640 px at 0.3 m/px = 192 m -> three full 50 m sectors plus a partial fourth one.
    # (The old int()-based grid gave 3 sectors of 64 m each.)
    t1 = points([170, 10])  # 51 m from the left edge -> second 50 m sector, not the first

    diff, bins_x, bins_y = calculate_tactical_heatmap(NO_POINTS, t1, 640, 640, 0.3, 50.0)

    assert (bins_x, bins_y) == (4, 4)
    assert diff[1, 0] == 1


def test_vehicle_on_the_far_image_edge_is_counted():
    diff, _, _ = calculate_tactical_heatmap(NO_POINTS, points([639.9, 639.9]), 640, 640, 0.3, 50.0)

    assert diff[3, 3] == 1


def test_density_uses_the_real_ground_footprint():
    # 640 x 640 px at 0.3 m/px = 192 m x 192 m = 3.6864 ha
    area_ha, density = calculate_density(30, 640 * 640, 0.3)

    assert area_ha == pytest.approx(3.6864)
    assert density == pytest.approx(30 / 3.6864)


def test_density_per_hectare():
    # 1000 x 1000 px at 0.1 m/px = 100 m x 100 m = 1 ha
    area_ha, density = calculate_density(10, 1000 * 1000, 0.1)

    assert area_ha == pytest.approx(1.0)
    assert density == pytest.approx(10.0)


def test_density_with_zero_area_does_not_divide_by_zero():
    area_ha, density = calculate_density(5, 0, 0.3)

    assert area_ha == 0
    assert density == 0.0


def test_sectors_mostly_outside_the_shared_area_are_not_covered():
    # 4x1 sectors of 100 px; T1 sees up to x = 260 (60% of the third sector).
    overlap = np.array([[0, 0], [260, 0], [260, 100], [0, 100]])
    assert find_covered_sectors(overlap, 400, 100, 4, 1, 100).tolist() == [[True], [True], [True], [False]]

    # ... and only up to x = 210 (10% of it).
    overlap = np.array([[0, 0], [210, 0], [210, 100], [0, 100]])
    assert find_covered_sectors(overlap, 400, 100, 4, 1, 100).tolist() == [[True], [True], [False], [False]]


def test_partial_edge_sector_is_covered_when_its_part_of_the_image_is():
    # A 110 px wide image: the second sector holds only 10 px of image, all of it seen by T1.
    overlap = np.array([[0, 0], [110, 0], [110, 100], [0, 100]])

    assert find_covered_sectors(overlap, 110, 100, 2, 1, 100).tolist() == [[True], [True]]
