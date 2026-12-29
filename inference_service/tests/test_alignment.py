import threading
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pytest

from app import alignment
from app.alignment import AlignmentError, align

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


def test_points_outside_the_shared_area_are_dropped():
    aligned = align(SCENE, SCENE[:, 300:].copy())

    assert aligned.inside_overlap(np.array([[450.0, 100.0], [100.0, 100.0]])).tolist() == [[450.0, 100.0]]
    assert aligned.inside_overlap(np.empty((0, 2))).shape == (0, 2)
