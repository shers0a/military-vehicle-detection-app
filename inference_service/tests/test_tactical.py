import numpy as np
import pytest

from app.alignment import Alignment
from app.detection import FoundObject
from app.tactical import (
    Vehicle,
    calculate_density,
    count_per_sector,
    find_covered_sectors,
    match_vehicles,
    place_on_t0,
)

# 0.5 m/px and 50 m sectors -> each sector is 100x100 px.
GSD = 0.5
GRID = 50.0


def vehicle(x, y, confidence=0.8, size=20, name="Large_Military_Vehicle"):
    return Vehicle(name, confidence, x, y, size, is_military=name != "Civilian_Vehicle")


def match(t0, t1, threshold=0.35):
    return match_vehicles(t0, t1, threshold)


def test_parked_vehicles_are_not_movement_even_if_the_boxes_shift_a_little():
    assert match([vehicle(50, 50), vehicle(80, 50)], [vehicle(83, 52), vehicle(48, 47)]) == ([], [])


def test_moved_vehicle_left_one_place_and_arrived_at_another():
    before, after = vehicle(150, 50), vehicle(350, 250)

    assert match([before], [after]) == ([before], [after])


@pytest.mark.parametrize(
    "other_date",
    [
        pytest.param(vehicle(50, 50, confidence=0.12), id="weak"),
        pytest.param(vehicle(50, 50, name="Civilian_Vehicle"), id="other-class"),
        pytest.param(vehicle(50, 50, confidence=0.34), id="just-below-the-threshold"),
    ],
)
def test_vehicle_that_the_other_date_shows_less_clearly_has_not_moved(other_date):
    assert match([vehicle(50, 50)], [other_date]) == ([], [])
    assert match([other_date], [vehicle(50, 50)]) == ([], [])


def test_only_confident_military_vehicles_are_reported():
    unsure, noise, car = vehicle(50, 50, 0.2), vehicle(200, 50, 0.05), vehicle(300, 50, name="Civilian_Vehicle")

    assert match([unsure, noise, car], []) == ([], [])
    assert match([vehicle(200, 50)], [noise]) == ([vehicle(200, 50)], [])  # below 0.1 proves nothing
    assert match([vehicle(200, 50, 0.07)], [], threshold=0.06) == ([vehicle(200, 50, 0.07)], [])


def test_each_vehicle_is_matched_once_in_a_tight_row():
    # Vehicles 9 px apart are within reach of each other; the second of three leaves.
    row = [vehicle(100 + 9 * i, 50) for i in range(3)]

    assert match(row, [row[0], row[2]]) == ([row[1]], [])


def test_weak_detection_cannot_take_the_match_of_a_confident_one():
    parked = vehicle(50, 50)
    ghost = vehicle(53, 50, confidence=0.12)  # closer to where the other date sees the vehicle

    assert match([parked, ghost], [vehicle(53, 50)]) == ([], [])
    assert match([vehicle(53, 50)], [parked, ghost]) == ([], [])


def test_two_boxes_of_different_classes_on_one_vehicle_are_one_vehicle():
    twice = [
        FoundObject("Armored_Fighting_Vehicle", 0.4, (1, 0, 21, 20)),
        FoundObject("Large_Military_Vehicle", 0.8, (0, 0, 20, 20)),
        FoundObject("Large_Military_Vehicle", 0.5, (12, 0, 32, 20)),  # the neighbour in a tight row
    ]

    assert [v.confidence for v in place_on_t0(twice)] == [0.8, 0.5]


def test_distance_limit_follows_the_smaller_vehicle():
    large, small = vehicle(100, 50, size=40), vehicle(112, 50, size=20)

    assert match([large], [small]) == ([large], [small])
    assert match([large], [vehicle(112, 50, size=40)]) == ([], [])


def test_matching_thousands_of_vehicles_is_quick_and_exact():
    rng = np.random.default_rng(0)
    t0 = [vehicle(30 * (i % 80), 30 * (i // 80)) for i in range(5000)]
    t1 = [vehicle(v.x + rng.uniform(-5, 5), v.y + rng.uniform(-5, 5)) for v in t0[10:]]

    left, arrived = match(t0, t1)

    assert (left, arrived) == (t0[:10], [])


def test_t1_vehicles_are_moved_and_scaled_onto_t0():
    objects = [FoundObject("Large_Military_Vehicle", 0.8, (0, 0, 20, 10)), FoundObject("Civilian_Vehicle", 0.2, (0, 0, 2, 2))]
    aligned = Alignment(np.array([[2.0, 0, 100], [0, 2, 50]]), np.empty((0, 2)), 0)

    assert place_on_t0(objects, aligned) == [
        Vehicle("Large_Military_Vehicle", 0.8, 120, 60, 20, True),
        Vehicle("Civilian_Vehicle", 0.2, 102, 52, 4, False),
    ]
    assert place_on_t0(objects[:1])[0].x == 10
    assert place_on_t0([], aligned) == []


def test_sectors_count_vehicles_and_are_indexed_x_then_y():
    # x -> sector 8, y -> sector 1. Regression guard for the [x][y] layout the UI relies on.
    counts = count_per_sector([vehicle(850, 150), vehicle(860, 160)], 1000, 500, GSD, GRID)

    assert counts.shape == (10, 5)
    assert counts[8, 1] == counts.sum() == 2
    assert not count_per_sector([], 1000, 500, GSD, GRID).any()


def test_image_smaller_than_one_sector_still_has_one_cell():
    assert count_per_sector([vehicle(10, 10)], 40, 40, GSD, GRID).tolist() == [[1]]


def test_sectors_are_exactly_grid_size_with_partial_edge_sectors():
    # 640 px at 0.3 m/px = 192 m -> three full 50 m sectors plus a partial fourth one.
    # (The old int()-based grid gave 3 sectors of 64 m each.)
    # The first vehicle is 51 m from the left edge: second sector. The other is on the far image edge.
    counts = count_per_sector([vehicle(170, 10), vehicle(639.9, 639.9)], 640, 640, 0.3, 50.0)

    assert counts.shape == (4, 4)
    assert counts[1, 0] == counts[3, 3] == 1


def test_a_sliver_at_the_edge_belongs_to_the_last_sector():
    # 667 px at 0.30009 m/px is 200.16 m: four sectors, and a vehicle in the last 16 cm still counts.
    counts = count_per_sector([vehicle(666.9, 666.9)], 667, 667, 0.30009, 50.0)

    assert counts.shape == (4, 4)
    assert counts[3, 3] == 1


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


def test_sectors_without_data_are_not_covered():
    overlap = np.array([[0, 0], [300, 0], [300, 100], [0, 100]])
    shared = np.zeros((100, 300), dtype=bool)
    shared[:, 40:180] = True  # 60%, 80% and 0% of the three sectors

    assert find_covered_sectors(overlap, 300, 100, 3, 1, 100, shared).tolist() == [[True], [True], [False]]
