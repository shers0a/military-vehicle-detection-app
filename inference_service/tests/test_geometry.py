import numpy as np
import pytest

from app.geometry import clip_to_rectangle, polygon_area

SQUARE = np.array([[0.0, 0], [600, 0], [600, 600], [0, 600]])


@pytest.mark.parametrize(
    "polygon, expected_area",
    [
        pytest.param(SQUARE, 600 * 600, id="identical"),
        pytest.param(SQUARE + [450, 300], 150 * 300, id="shifted"),
        pytest.param(SQUARE * 0.5 + 100, 300 * 300, id="inside"),
        pytest.param(SQUARE * 3 - 600, 600 * 600, id="around"),
        pytest.param(SQUARE + 600, 0, id="touching-corner"),
        pytest.param(SQUARE + 5000, 0, id="far-away"),
        pytest.param(np.array([[300.0, -300], [900, 300], [300, 900], [-300, 300]]), 600 * 600, id="diamond-around"),
        pytest.param(np.array([[0.0, 0], [600, 600], [0, 1200]]), 600 * 600 / 2, id="triangle"),
    ],
)
def test_area_inside_the_rectangle(polygon, expected_area):
    for corners in (polygon, polygon[::-1]):  # either direction around
        assert polygon_area(clip_to_rectangle(corners, 0, 0, 600, 600)) == pytest.approx(expected_area)


def test_almost_identical_shapes_keep_their_area():
    # cv2.intersectConvexConvex loses up to 65% of the area for some of these.
    rng = np.random.default_rng(0)
    for _ in range(2000):
        polygon = SQUARE + rng.normal(0, 1e-6, SQUARE.shape)
        assert polygon_area(clip_to_rectangle(polygon, 0, 0, 600, 600)) == pytest.approx(360_000, rel=1e-6)
