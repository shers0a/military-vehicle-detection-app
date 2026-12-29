"""API tests that run without real model weights: the model is either absent or replaced
by a fake `run_sliced_detection`, so these exercise request handling, validation and the
response shape, not YOLO itself."""

import io
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import detection
from app.config import get_settings
from app.main import create_app

from scenes import make_scene, relight


def fake_prediction(class_name, score, bbox):
    return SimpleNamespace(
        category=SimpleNamespace(name=class_name),
        score=SimpleNamespace(value=score),
        bbox=SimpleNamespace(to_xyxy=lambda: bbox),
    )


def png_bytes(width=200, height=100):
    buffer = io.BytesIO()
    Image.new("RGB", (width, height)).save(buffer, format="PNG")
    return buffer.getvalue()


def to_png(pixels):
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format="PNG")
    return buffer.getvalue()


def make_client(model):
    # Not used as a context manager, so the lifespan (which loads real weights) never runs.
    app = create_app()
    app.state.settings = get_settings()
    app.state.model = model
    app.state.model_error = None if model else "No model weights found (test)"
    return TestClient(app)


@pytest.fixture
def client_without_model():
    return make_client(model=None)


@pytest.fixture
def client_with_fake_model(monkeypatch):
    predictions = [
        fake_prediction("Armored_Fighting_Vehicle", 0.90, [10, 10, 30, 30]),
        fake_prediction("Armored_Fighting_Vehicle", 0.80, [50, 10, 70, 30]),
        fake_prediction("Civilian_Vehicle", 0.60, [100, 50, 120, 70]),
        fake_prediction("Small_Military_Vehicle", 0.10, [150, 50, 160, 60]),  # below default threshold
    ]
    monkeypatch.setattr(
        detection,
        "run_sliced_detection",
        lambda *args, **kwargs: SimpleNamespace(object_prediction_list=predictions),
    )
    return make_client(model=object())


def test_health_reports_degraded_without_model(client_without_model):
    body = client_without_model.get("/api/v1/health").json()

    assert body["status"] == "degraded"
    assert body["model_loaded"] is False


def test_config_exposes_class_list(client_without_model):
    body = client_without_model.get("/api/v1/config").json()

    assert "Armored_Fighting_Vehicle" in body["class_names"]


def test_detect_returns_503_without_model(client_without_model):
    response = client_without_model.post("/api/v1/detect", files={"file": ("a.png", png_bytes())})

    assert response.status_code == 503


@pytest.mark.parametrize(
    "field, value",
    [
        ("confidence_threshold", "1.5"),
        ("confidence_threshold", "-0.1"),
        ("slice_size", "0"),
        ("overlap_ratio", "0.95"),
    ],
)
def test_detect_rejects_out_of_range_parameters(client_without_model, field, value):
    response = client_without_model.post(
        "/api/v1/detect", files={"file": ("a.png", png_bytes())}, data={field: value}
    )

    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"][-1] == field


def test_detect_rejects_non_image_upload(client_with_fake_model):
    response = client_with_fake_model.post("/api/v1/detect", files={"file": ("notes.txt", b"not an image")})

    assert response.status_code == 400
    assert "notes.txt" in response.json()["detail"]


def noise_image_bytes(image_format):
    # Noise barely compresses, so cutting or corrupting the file always hits pixel data.
    pixels = np.random.default_rng(0).integers(0, 255, (100, 100, 3), dtype=np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format=image_format)
    return buffer.getvalue()


def truncated(data):
    return data[: len(data) // 2]


def with_corrupted_byte(data):
    middle = len(data) // 2
    return data[:middle] + bytes([data[middle] ^ 0xFF]) + data[middle + 1 :]


@pytest.mark.parametrize(
    "data",
    [
        pytest.param(truncated(noise_image_bytes("PNG")), id="truncated-png"),
        pytest.param(truncated(noise_image_bytes("JPEG")), id="truncated-jpeg"),
        pytest.param(with_corrupted_byte(noise_image_bytes("PNG")), id="corrupted-png"),
    ],
)
def test_detect_rejects_damaged_image(client_with_fake_model, data):
    response = client_with_fake_model.post("/api/v1/detect", files={"file": ("broken.img", data)})

    assert response.status_code == 400
    assert "broken.img" in response.json()["detail"]
    assert "damaged" in response.json()["detail"]


def test_detect_rejects_damaged_image_whatever_the_decoder_raises(client_with_fake_model):
    # Some of Pillow's decoders fail with unexpected types; a truncated QOI raises IndexError.
    data = noise_image_bytes("QOI")

    response = client_with_fake_model.post("/api/v1/detect", files={"file": ("broken.qoi", data[: len(data) * 8 // 10])})

    assert response.status_code == 400
    assert "damaged" in response.json()["detail"]


def test_oversized_image_is_rejected_even_after_sahi_disables_pillows_limit(client_with_fake_model, monkeypatch):
    # SAHI sets this to None for the whole process the first time it slices an image.
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", None)
    buffer = io.BytesIO()
    Image.new("1", (20_000, 20_000)).save(buffer, format="PNG")  # 400 megapixels in under 100 KB
    huge = buffer.getvalue()

    detect = client_with_fake_model.post("/api/v1/detect", files={"file": ("huge.png", huge)})
    tactical_map = client_with_fake_model.post(
        "/api/v1/tactical-map",
        files={"file_t0": ("t0.png", to_png(make_scene())), "file_t1": ("huge.png", huge)},
    )

    assert (detect.status_code, tactical_map.status_code) == (413, 413)
    assert "huge.png" in detect.json()["detail"]


def test_detect_filters_by_confidence_and_counts_classes(client_with_fake_model):
    response = client_with_fake_model.post(
        "/api/v1/detect",
        files={"file": ("a.png", png_bytes(200, 100))},
        data={"confidence_threshold": "0.5"},
    )

    assert response.status_code == 200
    body = response.json()
    assert (body["image_width"], body["image_height"]) == (200, 100)
    assert body["total_objects"] == 3
    assert body["counts"] == {"Armored_Fighting_Vehicle": 2, "Civilian_Vehicle": 1}
    assert body["detections"][0]["bbox"] == [10, 10, 30, 30]


def test_detect_uses_the_given_resolution_and_warns_when_it_is_coarse(client_with_fake_model):
    # At 0.6 m/px the image is enlarged 4x for the model, so its boxes are 4x smaller here.
    response = client_with_fake_model.post(
        "/api/v1/detect", files={"file": ("a.png", png_bytes(200, 100))}, data={"gsd_m_per_px": "0.6"}
    )

    body = response.json()
    assert body["detections"][0]["bbox"] == [2.5, 2.5, 7.5, 7.5]
    assert body["gsd_m_per_px"] == 0.6
    assert "too coarse" in body["warnings"][0]


def test_too_large_an_area_is_refused(client_with_fake_model):
    scene = to_png(make_scene())
    settings = {"gsd_m_per_px": "10", "grid_size_m": "500"}  # 600 px -> 6 km

    detect = client_with_fake_model.post("/api/v1/detect", files={"file": ("a.png", scene)}, data={"gsd_m_per_px": "10"})
    tactical_map = client_with_fake_model.post(
        "/api/v1/tactical-map", files={"file_t0": ("a.png", scene), "file_t1": ("b.png", scene)}, data=settings
    )

    assert (detect.status_code, tactical_map.status_code) == (413, 413)
    assert "6000 x 6000 m" in detect.json()["detail"]


def test_tactical_map_rejects_grid_smaller_than_a_pixel(client_without_model):
    response = client_without_model.post(
        "/api/v1/tactical-map",
        files={"file_t0": ("t0.png", png_bytes()), "file_t1": ("t1.png", png_bytes())},
        data={"gsd_m_per_px": "0.5", "grid_size_m": "0.1"},
    )

    assert response.status_code == 422


def test_tactical_map_rejects_too_many_sectors(client_with_fake_model):
    scene = to_png(make_scene())  # 600 px at 0.3 m/px = 180 m -> 180 x 180 sectors of 1 m

    response = client_with_fake_model.post(
        "/api/v1/tactical-map",
        files={"file_t0": ("t0.png", scene), "file_t1": ("t1.png", scene)},
        data={"gsd_m_per_px": "0.3", "grid_size_m": "1"},
    )

    assert response.status_code == 422
    assert "180 x 180" in response.json()["detail"]


@pytest.mark.parametrize(
    "settings",
    [
        {"grid_size_m": "inf"},
        {"gsd_m_per_px": "1e200", "grid_size_m": "1e203"},  # overflowed when squared
        {"gsd_m_per_px": "1e-10", "grid_size_m": "1e300"},  # sector size in pixels became infinite
    ],
)
def test_tactical_map_rejects_unrealistic_settings(client_with_fake_model, settings):
    scene = to_png(make_scene())

    response = client_with_fake_model.post(
        "/api/v1/tactical-map",
        files={"file_t0": ("t0.png", scene), "file_t1": ("t1.png", scene)},
        data=settings,
    )

    assert response.status_code == 422


def test_tactical_map_excludes_civilian_vehicles(client_with_fake_model):
    # Same fake predictions for T0 and T1 -> no change anywhere, and only the
    # two military vehicles above the threshold count as tactical points.
    response = client_with_fake_model.post(
        "/api/v1/tactical-map",
        files={"file_t0": ("t0.png", to_png(make_scene())), "file_t1": ("t1.png", to_png(make_scene()))},
        data={"confidence_threshold": "0.5"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["points_t0_count"] == body["points_t1_count"] == 2
    assert not any(any(row) for row in body["diff_matrix"])
    assert body["warnings"] == []


def test_tactical_map_refuses_images_of_different_areas(client_with_fake_model):
    response = client_with_fake_model.post(
        "/api/v1/tactical-map",
        files={
            "file_t0": ("t0.png", to_png(make_scene(seed=0))),
            "file_t1": ("t1.png", to_png(make_scene(seed=99))),
        },
    )

    assert response.status_code == 422
    assert "same area" in response.json()["detail"]


def test_tactical_map_compares_only_the_shared_area(monkeypatch):
    # T1 is the right part of T0, starting at x = 200. One vehicle stays at T0 (450, 100), i.e.
    # T1 (250, 100). One arrives at T0 (350, 350). One at T0 (50, 50) is out of T1's view.
    vehicle = lambda x, y: fake_prediction("Armored_Fighting_Vehicle", 0.9, [x - 5, y - 5, x + 5, y + 5])
    found = iter([[vehicle(450, 100), vehicle(50, 50)], [vehicle(250, 100), vehicle(150, 350)]])  # T0, then T1
    monkeypatch.setattr(
        detection,
        "run_sliced_detection",
        lambda image, *args: SimpleNamespace(object_prediction_list=next(found)),
    )
    scene = make_scene()

    response = make_client(model=object()).post(
        "/api/v1/tactical-map",
        files={"file_t0": ("t0.png", to_png(scene)), "file_t1": ("t1.png", to_png(relight(scene[:, 200:])))},
        data={"gsd_m_per_px": "0.15", "grid_size_m": "15"},  # 100 px sectors -> 6x6 grid
    )

    assert response.status_code == 200
    body = response.json()
    assert (body["points_t0_count"], body["points_t1_count"]) == (1, 2)
    expected = [[None] * 6] * 2 + [[0] * 6 for _ in range(4)]
    expected[3][3] = 1
    assert body["diff_matrix"] == expected
    assert body["t0_coverage_ratio"] == pytest.approx(4 / 6, abs=0.01)
    assert body["total_area_ha"] == pytest.approx(60 * 90 / 10000, rel=0.02)
    assert "1 in T0, 0 in T1" in body["warnings"][0]


@asynccontextmanager
async def _no_lifespan(app):
    yield


def test_health_stays_responsive_during_inference(monkeypatch):
    # Regression test: with `async def` endpoints, blocking inference froze the event loop
    # and /health waited for the whole detection to finish.
    started = threading.Event()

    def slow_detection(*args, **kwargs):
        started.set()
        time.sleep(2)
        return SimpleNamespace(object_prediction_list=[])

    monkeypatch.setattr(detection, "run_sliced_detection", slow_detection)
    app = create_app()
    app.router.lifespan_context = _no_lifespan
    app.state.settings = get_settings()
    app.state.model = object()
    app.state.model_error = None

    # As a context manager, TestClient serves every request from one event loop, like uvicorn.
    with TestClient(app) as client, ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(client.post, "/api/v1/detect", files={"file": ("a.png", png_bytes())})
        assert started.wait(timeout=5)

        start = time.perf_counter()
        assert client.get("/api/v1/health").status_code == 200
        assert time.perf_counter() - start < 1.0

        assert pending.result().status_code == 200
