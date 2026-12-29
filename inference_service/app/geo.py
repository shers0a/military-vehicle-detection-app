"""Reads TIFF files: their pixels as ordinary 8-bit RGB, and where on Earth they are."""

import logging
import warnings
from dataclasses import dataclass

import cv2
import numpy as np
import rasterio
from rasterio.enums import ColorInterp
from rasterio.errors import NotGeoreferencedWarning
from rasterio.warp import transform as transform_coordinates

logger = logging.getLogger(__name__)

WGS84 = "EPSG:4326"
EARTH_RADIUS_M = 6_378_137.0
EARTH_ECCENTRICITY_SQ = 0.00669437999014

# Brightness range kept when converting 16-bit data to 8-bit, so that a few very bright roofs do not
# leave the rest of the image black. The usual 2-98 cut changes the contrast so much that the model
# sees other vehicles than in an 8-bit file of the same photo.
STRETCH_PERCENTILES = (0.1, 99.9)
MAX_STRETCH_SAMPLES = 1_000_000
MAX_PIXEL_ASPECT = 1.02
MIN_MISSING_RATIO_TO_REPORT = 0.01
MIN_MISSING_SIDE_PX = 15  # smaller holes are not missing scenes, see _without_small_holes

# No sidecar files and no directory listing: only the uploaded bytes are read.
GDAL_OPTIONS = {"GDAL_PAM_ENABLED": "NO", "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR"}


class TooManyPixelsError(ValueError):
    pass


@dataclass(frozen=True)
class GeoReference:
    crs: rasterio.crs.CRS
    transform: rasterio.Affine  # pixels -> coordinates in `crs`
    gsd_m_per_px: float  # real metres on the ground, also when `crs` uses degrees

    def to_lon_lat(self, points: np.ndarray) -> np.ndarray:
        """Pixels (N, 2) to longitude and latitude (N, 2)."""
        return _to_lon_lat(self.crs, self.transform, points)

    def to_pixels_of(self, other: "GeoReference", points: np.ndarray) -> np.ndarray:
        """Pixels (N, 2) of this image to the pixels of another image that show the same ground."""
        xs, ys = _to_map(self.transform, points)
        if self.crs != other.crs:
            xs, ys = transform_coordinates(self.crs, other.crs, xs, ys)
        result = np.column_stack(_to_map(~other.transform, np.column_stack([xs, ys])))
        if not np.isfinite(result).all():
            raise ValueError("the two coordinate systems do not cover the same ground")
        return result


@dataclass(frozen=True)
class TiffImage:
    pixels: np.ndarray  # RGB, uint8
    geo: GeoReference | None
    warnings: list[str]
    valid: np.ndarray | None = None  # where the file has data; None = everywhere


def is_tiff(first_bytes: bytes) -> bool:
    return first_bytes[:4] in (b"II*\0", b"MM\0*", b"II+\0", b"MM\0+")  # the last two are BigTIFF


def read_tiff(file, max_pixels: int) -> TiffImage:
    # Only the GeoTIFF driver: some of GDAL's other formats can point to other files or URLs.
    with warnings.catch_warnings(), rasterio.Env(**GDAL_OPTIONS):
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        with rasterio.open(file, driver="GTiff") as source:
            # The limit is meant for 8-bit images, so deeper pixels count for more.
            if source.width * source.height * np.dtype(source.dtypes[0]).itemsize > max_pixels:
                raise TooManyPixelsError
            pixels, valid, notes = _read_rgb(source)
            crs, transform = source.crs, source.transform

    if crs is None or transform.is_identity or transform.is_degenerate:
        return TiffImage(
            pixels, None, [*notes, "The file has no map coordinates; it is treated as a normal image."], valid
        )
    try:
        pixels, valid, geo = _square_pixels(pixels, valid, crs, transform, max_pixels)
    except TooManyPixelsError:
        raise
    except Exception as e:  # GDAL has its own error types here, which rasterio does not export
        logger.warning("Coordinates ignored: %s", e)
        return TiffImage(
            pixels,
            None,
            [*notes, "The map coordinates in the file cannot be used; it is treated as a normal image."],
            valid,
        )
    return TiffImage(pixels, geo, notes, valid)


def _read_rgb(source) -> tuple[np.ndarray, np.ndarray | None, list[str]]:
    notes = []
    kinds = list(source.colorinterp)
    rgb = (ColorInterp.red, ColorInterp.green, ColorInterp.blue)

    if kinds[0] == ColorInterp.palette:
        indexes = source.read(1)
        colors = np.zeros((np.iinfo(indexes.dtype).max + 1, 3), dtype=np.uint8)
        for index, color in source.colormap(1).items():
            colors[index] = color[:3]
        return colors[indexes], None, notes

    if all(kind in kinds for kind in rgb):
        bands = [kinds.index(kind) + 1 for kind in rgb]
    elif source.count >= 3:
        bands = [1, 2, 3]
        notes.append("The file does not say which bands are red, green and blue; bands 1, 2 and 3 were used.")
    else:
        bands = [1]

    valid = source.read_masks(bands).max(axis=0) > 0
    channels = [source.read(band) for band in bands]
    for values in channels:
        if np.issubdtype(values.dtype, np.floating):
            valid &= np.isfinite(values)
    if any(values.dtype != np.uint8 for values in channels):
        channels = _to_8_bit(channels, valid)
    pixels = np.dstack(channels if len(channels) == 3 else channels * 3)
    valid = _without_small_holes(valid)
    pixels[~valid] = 0

    missing = 1 - valid.mean()
    if missing >= MIN_MISSING_RATIO_TO_REPORT:
        notes.append(f"{missing:.0%} of the image has no data. Vehicles there cannot be seen.")
    return pixels, None if valid.all() else valid, notes


def _without_small_holes(valid: np.ndarray) -> np.ndarray:
    """Many files use black as "no data", so every black pixel in a shadow looks like a hole. That is
    ground, and treating it as missing would stop the alignment and hide the vehicles there."""
    if valid.all():
        return valid
    square = np.ones((MIN_MISSING_SIDE_PX, MIN_MISSING_SIDE_PX), np.uint8)
    return cv2.morphologyEx((~valid).astype(np.uint8), cv2.MORPH_OPEN, square) == 0


def _to_8_bit(channels: list[np.ndarray], valid: np.ndarray) -> list[np.ndarray]:
    """One brightness range for all colours, so that they keep their balance."""
    step = max(1, int(np.sqrt(valid.size / MAX_STRETCH_SAMPLES)))
    seen = valid[::step, ::step]
    if not seen.any():
        return [np.zeros(valid.shape, dtype=np.uint8) for _ in channels]
    low, high = np.percentile([values[::step, ::step][seen] for values in channels], STRETCH_PERCENTILES)
    factor = 255 / max(high - low, 1e-9)
    return [
        np.clip(np.nan_to_num((values.astype(np.float32) - low) * factor), 0, 255).astype(np.uint8)
        for values in channels
    ]


def _square_pixels(
    pixels: np.ndarray, valid: np.ndarray | None, crs, transform, max_pixels: int
) -> tuple[np.ndarray, np.ndarray | None, GeoReference]:
    """Files in degrees have pixels that are narrower than they are tall. The model, the grid and the
    areas all need square ones."""
    h, w = pixels.shape[:2]
    _to_lon_lat(crs, transform, np.array([[0, 0], [w, 0], [w, h], [0, h]]))  # raises if a corner is not on Earth
    width_m, height_m = _pixel_size_m(crs, transform, w, h)
    gsd = min(width_m, height_m)
    if max(width_m, height_m) / gsd > MAX_PIXEL_ASPECT:
        new_w, new_h = round(w * width_m / gsd), round(h * height_m / gsd)
        if new_w * new_h > max_pixels:
            raise TooManyPixelsError
        pixels = cv2.resize(pixels, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
        if valid is not None:
            valid = cv2.resize(valid.astype(np.uint8), (new_w, new_h), interpolation=cv2.INTER_NEAREST) > 0
        x, y = w / new_w, h / new_h
        t = transform
        transform = rasterio.Affine(t.a * x, t.b * y, t.c, t.d * x, t.e * y, t.f)
    return pixels, valid, GeoReference(crs, transform, gsd)


def metres_per_degree(latitude: float) -> tuple[float, float]:
    """Length of one degree of longitude and one of latitude."""
    radians = np.radians(latitude)
    curvature = 1 - EARTH_ECCENTRICITY_SQ * np.sin(radians) ** 2
    m_per_radian_lon = EARTH_RADIUS_M / np.sqrt(curvature) * np.cos(radians)
    m_per_radian_lat = EARTH_RADIUS_M * (1 - EARTH_ECCENTRICITY_SQ) / curvature**1.5
    return float(np.radians(m_per_radian_lon)), float(np.radians(m_per_radian_lat))


def _pixel_size_m(crs, transform, w: int, h: int) -> tuple[float, float]:
    """Measured on the ground in the middle of the image. The units of the file cannot be trusted for
    this: they can be degrees, feet, or web-map metres that are far too long away from the equator."""
    step = 10.0
    middle = np.array([w / 2, h / 2])
    lon_lat = _to_lon_lat(crs, transform, middle + [[0, 0], [step, 0], [0, step]])
    offsets_m = _wrap_degrees(lon_lat[1:] - lon_lat[0]) * metres_per_degree(lon_lat[0, 1])
    width_m, height_m = np.hypot(offsets_m[:, 0], offsets_m[:, 1]) / step
    if not (0 < width_m < np.inf and 0 < height_m < np.inf):
        raise ValueError(f"pixel size {width_m} x {height_m} m")
    return float(width_m), float(height_m)


def _to_lon_lat(crs, transform, points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    if len(points) == 0:
        return points
    lon, lat = transform_coordinates(crs, WGS84, *_to_map(transform, points))
    result = np.column_stack([_wrap_degrees(np.array(lon)), lat])
    if not np.isfinite(result).all() or np.abs(result[:, 1]).max() > 90:
        raise ValueError("coordinates outside the Earth")
    return result


def _wrap_degrees(degrees: np.ndarray) -> np.ndarray:
    """To -180...180, also for files that continue counting past the 180 degree meridian."""
    return (degrees + 180) % 360 - 180


def _to_map(transform, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x, y, t = points[:, 0], points[:, 1], transform
    return t.a * x + t.b * y + t.c, t.d * x + t.e * y + t.f
