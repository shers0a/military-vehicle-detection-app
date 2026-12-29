import base64

import cv2
from fastapi import APIRouter, File, HTTPException, UploadFile

from .. import detection
from ..config import get_settings
from ..schemas import PreviewResponse
from .uploads import read_image

router = APIRouter(tags=["preview"])

MAX_PREVIEW_SIDE_PX = 2000


@router.post("/preview", response_model=PreviewResponse)
def preview(file: UploadFile = File(...)):
    """Browsers cannot show TIFF files, and only this service can read what is in them."""
    settings = get_settings()
    image = read_image(file)
    h, w = image.pixels.shape[:2]
    warnings = list(image.warnings)

    gsd = image.geo.gsd_m_per_px if image.geo else None
    if gsd is not None:
        if warning := detection.coarse_image_warning(gsd, settings):
            warnings.append(warning)
        try:  # said now, not after the user has filled in the rest of the page
            detection.check_size(image.pixels, gsd, settings)
        except detection.AreaTooLargeError as e:
            warnings.append(str(e))

    pixels = image.pixels
    factor = min(1.0, MAX_PREVIEW_SIDE_PX / max(w, h))
    if factor < 1:
        size = (max(1, round(w * factor)), max(1, round(h * factor)))
        pixels = cv2.resize(pixels, size, interpolation=cv2.INTER_AREA)
    ok, jpeg = cv2.imencode(".jpg", cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise HTTPException(status_code=500, detail="The preview could not be created.")

    return PreviewResponse(
        image_width=w,
        image_height=h,
        gsd_m_per_px=gsd,
        location=image.location,
        jpeg_base64=base64.b64encode(jpeg).decode(),
        warnings=warnings,
    )
