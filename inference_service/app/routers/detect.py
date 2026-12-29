import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile

from .. import detection
from ..config import MAX_GSD_M_PER_PX, MIN_GSD_M_PER_PX, get_settings
from ..schemas import DetectResponse, Detection
from .uploads import read_rgb_image

router = APIRouter(tags=["detect"])


# Plain `def` (not `async def`): inference is blocking CPU/GPU work, so FastAPI must run
# this in its thread pool. Inside `async def` it would freeze the event loop and every
# other request (including /health) would wait until inference finished.
@router.post("/detect", response_model=DetectResponse)
def detect_objects(
    request: Request,
    file: UploadFile = File(...),
    confidence_threshold: float | None = Form(None, ge=0, le=1),
    slice_size: int | None = Form(None, ge=64, le=4096),
    overlap_ratio: float | None = Form(None, ge=0, le=0.9),
    gsd_m_per_px: float | None = Form(None, ge=MIN_GSD_M_PER_PX, le=MAX_GSD_M_PER_PX),
):
    model = request.app.state.model
    if model is None:
        raise HTTPException(status_code=503, detail=request.app.state.model_error)

    settings = get_settings()
    confidence_threshold = confidence_threshold if confidence_threshold is not None else settings.default_confidence_threshold
    slice_size = slice_size if slice_size is not None else settings.default_slice_size
    overlap_ratio = overlap_ratio if overlap_ratio is not None else settings.default_overlap_ratio
    gsd_m_per_px = gsd_m_per_px if gsd_m_per_px is not None else settings.default_gsd_m_per_px

    image = read_rgb_image(file)
    image_np = np.array(image)

    try:
        objects = detection.find_objects(image_np, gsd_m_per_px, model, slice_size, overlap_ratio, settings)
    except detection.AreaTooLargeError as e:
        raise HTTPException(status_code=413, detail=str(e))
    predictions = detection.filter_by_confidence(objects, confidence_threshold)
    warning = detection.coarse_image_warning(gsd_m_per_px, settings)

    detections = [
        Detection(class_name=obj.class_name, confidence=obj.confidence, bbox=list(obj.bbox)) for obj in predictions
    ]

    return DetectResponse(
        image_width=image.width,
        image_height=image.height,
        total_objects=len(detections),
        counts=detection.get_class_counts(predictions),
        detections=detections,
        model_device=settings.resolve_device(),
        confidence_threshold_applied=confidence_threshold,
        gsd_m_per_px=gsd_m_per_px,
        warnings=[warning] if warning else [],
    )
