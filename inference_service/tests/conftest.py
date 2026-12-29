import io
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import detection
from app.config import Settings, get_settings
from app.main import create_app

# Tests check the defaults in the code, not whatever a developer has in a local .env file.
Settings.model_config["env_file"] = None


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
