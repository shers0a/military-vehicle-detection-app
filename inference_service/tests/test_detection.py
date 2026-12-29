from types import SimpleNamespace

import numpy as np
import pytest

from app import detection
from app.config import Settings

SETTINGS = Settings()
MODEL_GSD = SETTINGS.model_gsd_m_per_px


@pytest.fixture
def fake_model(monkeypatch):
    """Records the image the model gets and returns the boxes set by the test."""
    fake = SimpleNamespace(seen=None, boxes=[], scores=None)

    def run(image, *args):
        fake.seen = image
        return SimpleNamespace(
            object_prediction_list=[
                SimpleNamespace(
                    category=SimpleNamespace(name="Large_Military_Vehicle"),
                    score=SimpleNamespace(value=score),
                    bbox=SimpleNamespace(to_xyxy=lambda box=box: box),
                )
                for box, score in zip(fake.boxes, fake.scores or [0.9] * len(fake.boxes))
            ]
        )

    monkeypatch.setattr(detection, "run_sliced_detection", run)
    return fake


def find(image, gsd):
    return detection.find_objects(image, gsd, None, 640, 0.2, SETTINGS)


def blank(width, height):
    return np.zeros((height, width, 3), dtype=np.uint8)


def test_image_at_the_models_resolution_is_not_touched(fake_model):
    image = blank(800, 700)

    find(image, MODEL_GSD)

    assert fake_model.seen is image


@pytest.mark.parametrize("factor", [2, 0.5])
def test_image_is_scaled_to_the_model_and_boxes_back_to_the_image(fake_model, factor):
    fake_model.boxes = [[100 * factor, 200 * factor, 140 * factor, 260 * factor]]

    objects = find(blank(1600, 1400), MODEL_GSD * factor)

    assert fake_model.seen.shape[:2] == (1400 * factor, 1600 * factor)
    assert objects[0].bbox == pytest.approx((100, 200, 140, 260))
    assert objects[0].center == pytest.approx((120, 230))


def test_small_image_is_padded_not_enlarged(fake_model):
    image = blank(300, 200) + 7
    fake_model.boxes = [
        [10, 20, 30, 40],
        [290, 100, 320, 120],  # reaches into the padding: cut at the image edge
        [400, 400, 420, 420],  # entirely in the padding: dropped
    ]

    objects = find(image, MODEL_GSD)

    assert fake_model.seen.shape == (640, 640, 3)
    assert (fake_model.seen[:200, :300] == 7).all()
    assert [obj.bbox for obj in objects] == [(10, 20, 30, 40), (290, 100, 300, 120)]


def test_two_boxes_on_one_vehicle_are_one_vehicle(fake_model):
    fake_model.boxes = [[1, 0, 21, 20], [0, 0, 20, 20], [12, 0, 32, 20]]  # the last is the neighbour in a tight row
    fake_model.scores = [0.4, 0.8, 0.5]

    assert [obj.confidence for obj in find(blank(700, 700), MODEL_GSD)] == [0.8, 0.5]


def test_too_large_an_area_is_refused_before_detection(fake_model):
    # 5000 px at 0.3 m/px = 1.5 km, which is 10,000 px or 100 megapixels for the model.
    with pytest.raises(detection.AreaTooLargeError, match="1500 x 1500 m"):
        find(blank(5000, 5000), 0.3)

    assert fake_model.seen is None


def test_thin_image_cannot_get_around_the_limit_by_its_padding(fake_model):
    # 1 px high counts as only 0.2 megapixels, but the model needs it padded to 640 px: 128.
    with pytest.raises(detection.AreaTooLargeError):
        find(blank(200_000, 1), MODEL_GSD)

    assert fake_model.seen is None


def test_only_coarse_images_get_a_warning():
    assert detection.coarse_image_warning(0.3, SETTINGS) is None
    assert detection.coarse_image_warning(0.35 / 0.9996, SETTINGS) is None  # a 0.35 m UTM file, on the ground
    assert "0.6 m/px" in detection.coarse_image_warning(0.6, SETTINGS)
