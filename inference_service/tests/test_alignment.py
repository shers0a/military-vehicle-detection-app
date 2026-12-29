import threading
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pytest
import rasterio.warp

from app import alignment
from app.alignment import AlignmentError, align, align_by_coordinates
from app.geo import GeoReference

from scenes import make_scene, relight

SCENE = make_scene()


def assert_maps(aligned, point_t1, expected_t0, tolerance=1.5):
    assert aligned.to_t0(np.array([point_t1], dtype=float))[0] == pytest.approx(expected_t0, abs=tolerance)


def test_identical_images_align_in_place():
    aligned = align(SCENE, SCENE)

    assert_maps(aligned, (300, 200), (300, 200), tolerance=0.1)
    assert aligned.overlap_area_px == pytest.approx(600 * 600, rel=0.001)


def test_shifted_and_relit_crop_is_located():
    crop = relight(SCENE[150:550, 100:500])

    aligned = align(SCENE, crop)

    assert_maps(aligned, (0, 0), (100, 150))
    assert aligned.overlap_area_px == pytest.approx(400 * 400, rel=0.02)


def test_different_resolution_is_measured():
    coarser = cv2.resize(SCENE, None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA)

    assert_maps(align(SCENE, relight(coarser)), (180, 120), (300, 200))


def test_rotated_image_is_located():
    rotated = np.rot90(SCENE, k=-1).copy()  # clockwise: T0 (x, y) moves to (600 - y, x)

    assert_maps(align(SCENE, rotated), (600 - 200, 300), (300, 200))


def test_large_images_are_shrunk_only_for_matching(monkeypatch):
    monkeypatch.setattr(alignment, "MAX_MATCHING_SIDE_PX", 400)

    # Coordinates must still come back in full-size pixels.
    assert_maps(align(SCENE, SCENE[150:, 100:].copy()), (0, 0), (100, 150), tolerance=3)


def test_unrelated_images_are_refused():
    with pytest.raises(AlignmentError, match="same area"):
        align(SCENE, make_scene(seed=99))


@pytest.mark.parametrize("blank_first", [True, False])
def test_blank_image_is_refused(blank_first):
    blank = np.zeros_like(SCENE)

    with pytest.raises(AlignmentError, match="same area"):
        align(*((blank, SCENE) if blank_first else (SCENE, blank)))


def test_extremely_thin_image_is_refused():
    # Shrinking 5000 x 1 px for matching used to round the height down to 0.
    with pytest.raises(AlignmentError, match="same area"):
        align(np.zeros((1, 5000, 3), dtype=np.uint8), SCENE)


def test_only_one_alignment_runs_at_a_time(monkeypatch):
    # A pair of large images needs about 1 GB, so parallel requests must take turns.
    running, most_at_once, guard = 0, 0, threading.Lock()
    find_features = alignment._find_features

    def tracked(image):
        nonlocal running, most_at_once
        with guard:
            running += 1
            most_at_once = max(most_at_once, running)
        time.sleep(0.05)
        try:
            return find_features(image)
        finally:
            with guard:
                running -= 1

    monkeypatch.setattr(alignment, "_find_features", tracked)
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(lambda _: align(SCENE, SCENE), range(3)))

    assert most_at_once == 1


def test_too_different_resolution_is_refused():
    with pytest.raises(AlignmentError, match="resolution"):
        align(SCENE, cv2.resize(SCENE, None, fx=0.4, fy=0.4, interpolation=cv2.INTER_AREA))


def test_too_small_overlap_is_refused():
    # Two views of one larger scene that share only a 60 px strip (10%).
    wide = make_scene(seed=5, width=1140)

    with pytest.raises(AlignmentError, match="too little"):
        align(wide[:, :600].copy(), wide[:, 540:].copy())


def test_points_outside_the_shared_area_are_recognised():
    aligned = align(SCENE, SCENE[:, 300:].copy())

    assert aligned.in_overlap(450, 100)
    assert not aligned.in_overlap(100, 100)


# Coordinates: 600 px at 0.3 m/px, so the scene is 180 x 180 m.
def georeference(x_px=0.0, y_px=0.0, gsd=0.3, crs="EPSG:26916"):
    """For an image whose top left corner is at this pixel of SCENE."""
    transform = rasterio.Affine(gsd, 0, 600_000 + x_px * 0.3, 0, -gsd, 3_700_000 - y_px * 0.3)
    return GeoReference(rasterio.crs.CRS.from_string(crs), transform, gsd)


def test_wrong_coordinates_are_corrected_by_the_ground():
    # T1 really starts at (30, 20), but its file is 3 m west and 2.4 m north of that.
    aligned = align_by_coordinates(SCENE, georeference(), relight(SCENE[20:, 30:]), georeference(30 - 10, 20 - 8))

    assert aligned.method == "coordinates_corrected"
    assert aligned.correction_m == pytest.approx(np.hypot(3, 2.4), abs=0.4)
    assert_maps(aligned, (0, 0), (30, 20))
    assert aligned.overlap_area_px == pytest.approx(570 * 580, rel=0.01)


def test_ground_that_does_not_match_leaves_the_coordinates_as_they_are():
    # Also what happens if everything was rebuilt, or one file has the coordinates of another place.
    aligned = align_by_coordinates(SCENE, georeference(), make_scene(seed=99), georeference(50, 0))

    assert (aligned.method, aligned.correction_m) == ("coordinates", 0)
    assert_maps(aligned, (0, 0), (50, 0), tolerance=0.01)


def test_the_border_of_missing_data_is_not_mistaken_for_ground():
    # The same large black corner in both files, but the ground itself is shifted by 10 px.
    valid = np.ones((600, 600), dtype=bool)
    valid[:150, :150] = False
    t0, t1 = SCENE.copy(), np.roll(SCENE, -10, axis=1)
    t0[~valid] = t1[~valid] = 0

    aligned = align_by_coordinates(t0, georeference(), t1, georeference(), valid, valid)

    assert_maps(aligned, (400, 400), (410, 400))


def test_much_coarser_file_is_refused_even_with_coordinates():
    # It shows fewer vehicles, which would look like departures.
    coarse = cv2.resize(SCENE, (60, 60), interpolation=cv2.INTER_AREA)

    with pytest.raises(AlignmentError, match="resolution"):
        align_by_coordinates(SCENE, georeference(), coarse, georeference(gsd=3))


def test_rows_of_identical_vehicles_do_not_cause_a_false_correction():
    yard = np.full((600, 600, 3), 180, dtype=np.uint8)
    for x in range(20, 580, 12):
        for y in range(20, 560, 40):
            yard[y : y + 22, x : x + 8] = 60

    aligned = align_by_coordinates(yard, georeference(), yard, georeference(4, 0))

    assert aligned.method == "coordinates"


def test_files_with_different_resolution_and_map_projection():
    # The same ground stored in UTM zone 17, whose grid is rotated by about 3 degrees here.
    t0 = georeference()
    corners = np.array([[0.0, 0.0], [600, 0], [0, 600]])
    t1_size = 300
    lon, lat = t0.to_lon_lat(corners).T
    xs, ys = rasterio.warp.transform("EPSG:4326", "EPSG:26917", lon, lat)
    transform = rasterio.Affine(
        (xs[1] - xs[0]) / t1_size, (xs[2] - xs[0]) / t1_size, xs[0],
        (ys[1] - ys[0]) / t1_size, (ys[2] - ys[0]) / t1_size, ys[0],
    )  # fmt: skip
    t1 = GeoReference(rasterio.crs.CRS.from_epsg(26917), transform, 0.6)

    aligned = align_by_coordinates(SCENE, t0, cv2.resize(SCENE, (300, 300), interpolation=cv2.INTER_AREA), t1)

    assert_maps(aligned, (200, 100), (400, 200), tolerance=2.1)
    assert aligned.scale == pytest.approx(2, rel=0.001)


@pytest.mark.parametrize(
    "elsewhere",
    [
        pytest.param(georeference(x_px=560), id="almost-no-overlap"),
        pytest.param(georeference(x_px=50_000), id="15-km-away"),
        pytest.param(georeference(crs="EPSG:32733"), id="another-continent"),
    ],
)
def test_coordinates_of_another_place_are_refused_even_if_the_images_look_the_same(elsewhere):
    with pytest.raises(AlignmentError, match="too little ground|same place"):
        align_by_coordinates(SCENE, georeference(), SCENE, elsewhere)
