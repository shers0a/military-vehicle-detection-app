import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile

from .. import detection, map_cells
from ..config import MAX_GSD_M_PER_PX, MIN_GSD_M_PER_PX, get_settings
from ..schemas import DetectResponse, Detection
from .uploads import read_image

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

    image = read_image(file)
    gsd_m_per_px, warnings = image.choose_resolution(gsd_m_per_px, settings.default_gsd_m_per_px)

    try:
        objects = detection.find_objects(image.pixels, gsd_m_per_px, model, slice_size, overlap_ratio, settings)
    except detection.AreaTooLargeError as e:
        raise HTTPException(status_code=413, detail=str(e))
    predictions = detection.filter_by_confidence(objects, confidence_threshold)
    warnings = image.warnings + warnings
    if coarse := detection.coarse_image_warning(gsd_m_per_px, settings):
        warnings.append(coarse)

    detections = [
        Detection(class_name=obj.class_name, confidence=obj.confidence, bbox=list(obj.bbox)) for obj in predictions
    ]
    if image.geo:
        positions = image.geo.to_lon_lat(np.array([obj.center for obj in predictions]))
        for item, (longitude, latitude) in zip(detections, positions):
            item.longitude, item.latitude = longitude, latitude

    height, width = image.pixels.shape[:2]
    return DetectResponse(
        image_width=width,
        image_height=height,
        total_objects=len(detections),
        counts=detection.get_class_counts(predictions),
        detections=detections,
        model_device=settings.resolve_device(),
        confidence_threshold_applied=confidence_threshold,
        gsd_m_per_px=gsd_m_per_px,
        location=image.location,
        map_cells=map_cells.describe(image.geo, width, height, predictions, image.valid) if image.geo else None,
        warnings=warnings,
    )
