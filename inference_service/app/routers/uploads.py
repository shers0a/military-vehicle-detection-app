from dataclasses import dataclass, field

import numpy as np
from fastapi import HTTPException, UploadFile
from PIL import Image, ImageOps, UnidentifiedImageError

from ..config import MAX_GSD_M_PER_PX, MIN_GSD_M_PER_PX
from ..geo import GeoReference, TooManyPixelsError, is_tiff, read_tiff
from ..schemas import GeoLocation

# Same limit as Pillow's own. It is checked here too, because SAHI turns Pillow's off for the whole
# process (Image.MAX_IMAGE_PIXELS = None) the first time it runs a detection.
MAX_IMAGE_PIXELS = 178_956_970

# TIFF is read by geo.py. Pillow supports many more formats, but some are risky to open: EPS files,
# for example, are programs that it runs in Ghostscript.
PILLOW_FORMATS = ["JPEG", "PNG", "WEBP", "BMP"]


@dataclass(frozen=True)
class UploadedImage:
    pixels: np.ndarray  # RGB, uint8
    geo: GeoReference | None = None
    warnings: list[str] = field(default_factory=list)
    valid: np.ndarray | None = None  # where the file has data; None = everywhere

    @property
    def location(self) -> GeoLocation | None:
        if self.geo is None:
            return None
        h, w = self.pixels.shape[:2]
        points = self.geo.to_lon_lat(np.array([[w / 2, h / 2], [0, 0], [w, 0], [w, h], [0, h]]))
        (longitude, latitude), corners = points[0], points[1:]
        west, south = corners.min(axis=0)
        east, north = corners.max(axis=0)
        if east - west > 180:  # across the 180 degree meridian: west is then the larger number
            west, east = corners[corners[:, 0] > 0, 0].min(), corners[corners[:, 0] < 0, 0].max()
        return GeoLocation(
            latitude=latitude,
            longitude=longitude,
            bounds=[west, south, east, north],
            crs=self.geo.crs.to_string() if self.geo.crs.to_epsg() else "custom",
        )

    def choose_resolution(self, given: float | None, default: float) -> tuple[float, list[str]]:
        """The file knows its own resolution best; a typed value is only for files that do not."""
        if self.geo is None:
            return (given if given is not None else default), []
        actual = self.geo.gsd_m_per_px
        if given is not None and abs(given / actual - 1) > 0.05:
            return actual, [f"The resolution in the file was used ({actual:.3g} m/px), not the given {given:g} m/px."]
        return actual, []


def read_image(upload: UploadFile) -> UploadedImage:
    first_bytes = upload.file.read(4)
    upload.file.seek(0)
    try:
        if is_tiff(first_bytes):
            tiff = read_tiff(upload.file, MAX_IMAGE_PIXELS)
            image = UploadedImage(tiff.pixels, tiff.geo, tiff.warnings, tiff.valid)
        else:
            image = UploadedImage(_read_with_pillow(upload.file))
    except UnidentifiedImageError:
        raise HTTPException(
            status_code=400,
            detail=f"'{upload.filename}' is not a supported image file (JPEG, PNG, TIFF, WebP or BMP).",
        )
    except (Image.DecompressionBombError, TooManyPixelsError):
        raise HTTPException(status_code=413, detail=f"'{upload.filename}' has too many pixels to process safely.")
    # The header was recognised but the pixels could not be decoded: a truncated or corrupted
    # file. Deliberately broad, because the decoders raise many types (OSError, SyntaxError,
    # IndexError, ...). Must come last: the errors above need their own answers.
    except Exception:
        raise HTTPException(status_code=400, detail=f"'{upload.filename}' is damaged or incomplete.")

    if image.geo and not MIN_GSD_M_PER_PX <= image.geo.gsd_m_per_px <= MAX_GSD_M_PER_PX:
        raise HTTPException(
            status_code=422,
            detail=f"'{upload.filename}' has {image.geo.gsd_m_per_px:.3g} m/px; "
            f"{MIN_GSD_M_PER_PX:g} to {MAX_GSD_M_PER_PX:g} m/px is supported.",
        )
    return image


def _read_with_pillow(file) -> np.ndarray:
    image = Image.open(file, formats=PILLOW_FORMATS)  # reads only the header, so the size is known before decoding
    if image.width * image.height > MAX_IMAGE_PIXELS:
        raise Image.DecompressionBombError
    # Browsers turn a photo the way its EXIF data says, so the positions must be for the turned one.
    return np.array(ImageOps.exif_transpose(image).convert("RGB"))
