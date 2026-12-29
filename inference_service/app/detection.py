import threading
from collections import Counter
from dataclasses import dataclass

import cv2
import numpy as np
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction

from .config import Settings

CIVILIAN_CLASSES = {"Civilian_Vehicle"}

# One model instance is shared by every request, and Ultralytics YOLO models are not
# thread-safe. Endpoints run in a thread pool, so inferences must take turns.
_inference_lock = threading.Lock()


MIN_SIDE_PX = 640  # the tile size the model was trained on
PADDING_GRAY = 114  # the value YOLO itself pads with
DUPLICATE_OVERLAP = 0.7  # shared area / combined area of two boxes


class ModelNotAvailableError(RuntimeError):
    pass


class AreaTooLargeError(ValueError):
    pass


@dataclass(frozen=True)
class FoundObject:
    class_name: str
    confidence: float
    bbox: tuple[float, float, float, float]  # x_min, y_min, x_max, y_max in original image pixels

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return (x1 + x2) / 2, (y1 + y2) / 2

    @property
    def size(self) -> float:
        x1, y1, x2, y2 = self.bbox
        return min(x2 - x1, y2 - y1)

    @property
    def x(self) -> float:
        return self.center[0]

    @property
    def y(self) -> float:
        return self.center[1]

    @property
    def is_military(self) -> bool:
        return self.class_name not in CIVILIAN_CLASSES


def load_model(settings: Settings) -> AutoDetectionModel:
    model_path = settings.resolve_model_path()
    if model_path is None:
        raise ModelNotAvailableError(
            "No model weights found. Set MODEL_PATH or place best.pt in models/ "
            "(or the inference_service directory, the project root, or "
            "runs/detect/rezultat_militar/weights/)."
        )

    device = settings.resolve_device()
    return AutoDetectionModel.from_pretrained(
        model_type="yolov8",
        model_path=str(model_path),
        confidence_threshold=settings.model_load_confidence_floor,
        device=device,
    )


def run_sliced_detection(image_np: np.ndarray, model: AutoDetectionModel, slice_size: int, overlap_ratio: float):
    with _inference_lock:
        return get_sliced_prediction(
            image_np,
            model,
            slice_height=slice_size,
            slice_width=slice_size,
            overlap_height_ratio=overlap_ratio,
            overlap_width_ratio=overlap_ratio,
        )


def find_objects(
    image: np.ndarray, gsd_m_per_px: float, model, slice_size: int, overlap_ratio: float, settings: Settings
) -> list[FoundObject]:
    """Detects at the resolution the model was trained at, whatever the resolution of the image.
    Boxes come back in the pixels of the original image."""
    check_size(image, gsd_m_per_px, settings)
    h, w = image.shape[:2]
    scaled = _scale(image, gsd_m_per_px / settings.model_gsd_m_per_px)
    # Exact per-axis factors: the scaled size is rounded to whole pixels.
    scale_x, scale_y = scaled.shape[1] / w, scaled.shape[0] / h

    result = run_sliced_detection(_pad(scaled), model, slice_size, overlap_ratio)

    objects = []
    for prediction in result.object_prediction_list:
        x1, y1, x2, y2 = prediction.bbox.to_xyxy()
        box = (max(x1 / scale_x, 0), max(y1 / scale_y, 0), min(x2 / scale_x, w), min(y2 / scale_y, h))
        if box[0] < box[2] and box[1] < box[3]:  # not entirely in the padding
            objects.append(FoundObject(prediction.category.name, float(prediction.score.value), box))
    return _merge_duplicates(objects)


def _merge_duplicates(objects: list[FoundObject]) -> list[FoundObject]:
    """The model sometimes puts two boxes of different classes on one vehicle. Only the more
    confident one stays."""
    if not objects:
        return []
    objects = sorted(objects, key=lambda obj: -obj.confidence)
    boxes = np.array([obj.bbox for obj in objects])
    areas = (boxes[:, 2:] - boxes[:, :2]).prod(axis=1)
    kept = []
    for i, box in enumerate(boxes):
        sides = np.minimum(box[2:], boxes[kept, 2:]) - np.maximum(box[:2], boxes[kept, :2])
        shared = np.maximum(sides, 0).prod(axis=1)
        if not (shared / (areas[i] + areas[kept] - shared) > DUPLICATE_OVERLAP).any():
            kept.append(i)
    return [objects[i] for i in kept]


def check_size(image: np.ndarray, gsd_m_per_px: float, settings: Settings):
    h, w = image.shape[:2]
    factor = gsd_m_per_px / settings.model_gsd_m_per_px
    # Including the padding, which can be far larger than a very thin image itself.
    megapixels = max(w * factor, MIN_SIDE_PX) * max(h * factor, MIN_SIDE_PX) / 1e6
    if megapixels > settings.max_detection_megapixels:
        raise AreaTooLargeError(
            f"The image covers {w * gsd_m_per_px:.0f} x {h * gsd_m_per_px:.0f} m, too much for one request: "
            f"{megapixels:.0f} megapixels at the {settings.model_gsd_m_per_px:g} m/px the model needs "
            f"(at most {settings.max_detection_megapixels:g}). Use a smaller area, or check the resolution."
        )


def coarse_image_warning(gsd_m_per_px: float, settings: Settings, name: str = "The image") -> str | None:
    # 1% of tolerance: a file of exactly this resolution measures slightly more or less on the ground.
    if gsd_m_per_px <= settings.coarse_gsd_m_per_px * 1.01:
        return None
    return (
        f"{name} is too coarse for reliable counts ({gsd_m_per_px:.2g} m/px, the model needs "
        f"{settings.coarse_gsd_m_per_px:g} or finer). Most vehicles are probably missed."
    )


def _scale(image: np.ndarray, factor: float) -> np.ndarray:
    if abs(factor - 1) < 0.02:
        return image
    h, w = image.shape[:2]
    size = (max(1, round(w * factor)), max(1, round(h * factor)))
    return cv2.resize(image, size, interpolation=cv2.INTER_CUBIC if factor > 1 else cv2.INTER_AREA)


def _pad(image: np.ndarray) -> np.ndarray:
    """YOLO enlarges small inputs to its fixed size, which would change the scale again."""
    h, w = image.shape[:2]
    if min(h, w) >= MIN_SIDE_PX:
        return image
    padded = np.full((max(h, MIN_SIDE_PX), max(w, MIN_SIDE_PX), 3), PADDING_GRAY, dtype=np.uint8)
    padded[:h, :w] = image
    return padded


def filter_by_confidence(objects: list[FoundObject], confidence_threshold: float) -> list[FoundObject]:
    return [obj for obj in objects if obj.confidence >= confidence_threshold]


def get_class_counts(objects: list[FoundObject]) -> dict[str, int]:
    return dict(Counter(obj.class_name for obj in objects))

