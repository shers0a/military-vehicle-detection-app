"""Finds how image T1 lies on top of image T0, so both dates can share one ground grid.

Comparing raw pixels or bytes cannot do this: light, haze and compression change every pixel
between two dates. There are two ways instead:

- Both files have coordinates: those say where T1 lies, to within a few metres. Comparing the edges
  (roads, roofs) of the two dates then corrects the rest.
- Otherwise: SIFT finds distinctive points in both images, and RANSAC keeps the largest group of
  matches that agree on a single shift + rotation + scale. Unrelated images have no such group,
  which is how they are recognised and refused."""

import threading
from dataclasses import dataclass, replace

import cv2
import numpy as np

from .geo import GeoReference
from .geometry import clip_to_rectangle, polygon_area

# Unrelated MVRSD tiles reached at most 9 agreeing points.
MIN_AGREEING_POINTS = 15
MAX_SCALE_DIFFERENCE = 2.1  # so that 0.3 and 0.6 m/px still work when they measure as 2.01x
MIN_OVERLAP_RATIO = 0.2  # of the smaller image

# Matching works on shrunken copies of very large images; detection never does.
MAX_MATCHING_SIDE_PX = 2000
MAX_FEATURES = 20_000
MATCH_RATIO = 0.85  # Lowe's ratio test: the best match must clearly beat the second best
MATCH_CHUNK = 2048  # rows compared at once, which keeps memory low
RANSAC_TOLERANCE_PX = 4.0
RANSAC_MAX_ITERATIONS = 20_000

# Correcting the coordinates. Aerial and satellite products are typically a few metres off. The
# limits were set on six real pairs of aerial photos (Anniston and Yermo, 2020-2025) and on windows cut
# from them: about 1% of the corrected windows ended up more than 2 m off, and none was corrected
# when the two files showed different ground under the same coordinates.
GROUND_RESOLUTION_M = 0.6
MAX_GROUND_RESOLUTION_M = 1.5  # coarser images show too little detail for this
AREA_M = 40.0
MAX_CORRECTION_M = 12.0
TYPICAL_ERROR_M = 6.0
MIN_AREAS = 16  # about 150 x 150 m
# How much better the best shift must fit, in average correlation, than any clearly different one.
# An average over more areas is less noisy, so it needs a smaller lead.
MIN_LEAD, MIN_LEAD_FOR_50_AREAS = 0.02, 0.04
RIVAL_DISTANCE_M = 2.5


# SIFT needs up to about 1 GB for a pair of large images, so requests take turns.
_alignment_lock = threading.Lock()


class AlignmentError(ValueError):
    pass


@dataclass(frozen=True)
class Alignment:
    matrix: np.ndarray  # 2x3 matrix taking T1 pixels to T0 pixels
    overlap: np.ndarray  # corners of the area seen in both images, (N, 2), in T0 pixels
    agreeing_points: int  # 0 when coordinates were used
    method: str = "features"  # or "coordinates" (used as they are) or "coordinates_corrected"
    correction_m: float = 0.0  # how far the coordinates were off
    shared: np.ndarray | None = None  # T0 pixels that both images have data for; None = all of `overlap`

    @property
    def scale(self) -> float:
        """How many T0 pixels one T1 pixel covers."""
        return float(np.hypot(self.matrix[0, 0], self.matrix[1, 0]))

    @property
    def overlap_area_px(self) -> float:
        return polygon_area(self.overlap) if self.shared is None else float(np.count_nonzero(self.shared))

    def to_t0(self, points_t1: np.ndarray) -> np.ndarray:
        return _transform(points_t1, self.matrix)

    def in_overlap(self, x: float, y: float) -> bool:
        """Whether both images can see this point (in T0 pixels)."""
        if cv2.pointPolygonTest(self.overlap.astype(np.float32), (float(x), float(y)), False) < 0:
            return False
        if self.shared is None:
            return True
        h, w = self.shared.shape
        return bool(self.shared[min(max(int(y), 0), h - 1), min(max(int(x), 0), w - 1)])

    def shared_pixels(self, width: int, height: int) -> np.ndarray:
        """The T0 pixels that both images show, as a mask."""
        if self.shared is not None:
            return self.shared
        mask = np.zeros((height, width), np.uint8)
        cv2.fillConvexPoly(mask, np.round(self.overlap * 16).astype(np.int32), 1, shift=4)
        return mask > 0

    def without_missing_data(
        self, image_t0: np.ndarray, valid_t0: np.ndarray | None, image_t1: np.ndarray, valid_t1: np.ndarray | None
    ) -> "Alignment":
        """Clipped scenes have empty parts. Nothing can be said about vehicles there. Raises
        AlignmentError if too little of the rest is shared."""
        if valid_t0 is None and valid_t1 is None:
            return self
        seen_t1 = np.ones(image_t1.shape[:2], np.uint8) if valid_t1 is None else valid_t1.astype(np.uint8)
        h, w = image_t0.shape[:2]
        shared = cv2.warpAffine(seen_t1, self.matrix, (w, h), flags=cv2.INTER_NEAREST) > 0
        area_t0 = h * w
        if valid_t0 is not None:
            shared &= valid_t0
            area_t0 = np.count_nonzero(valid_t0)
        aligned = replace(self, shared=shared)
        _check_overlap(aligned, area_t0, np.count_nonzero(seen_t1))
        return aligned


def align(image_t0: np.ndarray, image_t1: np.ndarray) -> Alignment:
    """Both images are RGB arrays. Raises AlignmentError if they do not show the same area."""
    with _alignment_lock:
        return _align(image_t0, image_t1)


def _align(image_t0: np.ndarray, image_t1: np.ndarray) -> Alignment:
    points_t0, descriptors_t0 = _find_features(image_t0)
    points_t1, descriptors_t1 = _find_features(image_t1)

    matrix, agreeing = None, 0
    matches = _match(descriptors_t1, descriptors_t0)
    if len(matches) >= MIN_AGREEING_POINTS:
        matrix, inliers = cv2.estimateAffinePartial2D(
            points_t1[matches[:, 0]],
            points_t0[matches[:, 1]],
            method=cv2.RANSAC,
            # Points are in full-size pixels, so the tolerance grows with the shrinking.
            ransacReprojThreshold=RANSAC_TOLERANCE_PX / _shrink_factor(image_t0),
            maxIters=RANSAC_MAX_ITERATIONS,
            confidence=0.9999,
        )
        agreeing = int(inliers.sum()) if matrix is not None else 0

    if agreeing < MIN_AGREEING_POINTS:
        raise AlignmentError(
            "T0 and T1 do not appear to show the same area: "
            f"only {agreeing} matching points agree (at least {MIN_AGREEING_POINTS} needed)."
        )

    aligned = Alignment(matrix, _find_overlap(image_t0, image_t1, matrix), agreeing)
    _check_scale(aligned.scale)
    _check_overlap(aligned, _area(image_t0), _area(image_t1))
    return aligned


def _check_scale(scale: float):
    """A coarser image shows fewer vehicles, which would look like departures."""
    if not 1 / MAX_SCALE_DIFFERENCE <= scale <= MAX_SCALE_DIFFERENCE:
        raise AlignmentError(
            f"T0 and T1 differ too much in resolution: one T1 pixel covers {scale:.2f} T0 pixels "
            f"(at most a {MAX_SCALE_DIFFERENCE:g}x difference is supported)."
        )


def align_by_coordinates(
    image_t0: np.ndarray,
    geo_t0: GeoReference,
    image_t1: np.ndarray,
    geo_t1: GeoReference,
    valid_t0: np.ndarray | None = None,
    valid_t1: np.ndarray | None = None,
) -> Alignment:
    """For two files that say where they are. Raises AlignmentError if that is not the same place."""
    # An affine matrix fitted through a grid of points: also right for two different map projections.
    h, w = image_t1.shape[:2]
    grid = np.array([[x, y] for x in (0, w / 2, w) for y in (0, h / 2, h)], dtype=float)
    try:
        on_t0 = geo_t1.to_pixels_of(geo_t0, grid)
    except Exception:  # GDAL's own error types: a position that does not exist in the system of T0
        raise AlignmentError("T0 and T1 do not show the same place, according to their coordinates.")
    matrix = np.linalg.lstsq(np.column_stack([grid, np.ones(len(grid))]), on_t0, rcond=None)[0].T

    aligned = Alignment(matrix, _find_overlap(image_t0, image_t1, matrix), 0, method="coordinates")
    _check_scale(aligned.scale)
    _check_overlap(aligned, _area(image_t0), _area(image_t1))

    with _alignment_lock:
        shift_m = _measure_shift(
            image_t0, geo_t0.gsd_m_per_px, valid_t0, image_t1, geo_t1.gsd_m_per_px, valid_t1, aligned
        )
    if shift_m is None:
        return aligned
    matrix = matrix.copy()
    matrix[:, 2] += shift_m / geo_t0.gsd_m_per_px
    return Alignment(
        matrix,
        _find_overlap(image_t0, image_t1, matrix),
        0,
        method="coordinates_corrected",
        correction_m=float(np.hypot(*shift_m)),
    )


def _measure_shift(image_t0, gsd_t0, valid_t0, image_t1, gsd_t1, valid_t1, aligned: Alignment) -> np.ndarray | None:
    """How far T1 has to move, in metres along the axes of T0, or None if no shift clearly fits best."""
    resolution = max(GROUND_RESOLUTION_M, gsd_t0, gsd_t1)
    if resolution > MAX_GROUND_RESOLUTION_M:
        return None

    # Both dates on one grid over the shared ground.
    left, top = np.floor(aligned.overlap.min(axis=0))
    width, height = np.ceil((aligned.overlap.max(axis=0) - [left, top]) * gsd_t0 / resolution).astype(int)
    step = resolution / gsd_t0
    grid_to_t0 = np.array([[step, 0, left], [0, step, top], [0, 0, 1]])
    t0_to_t1 = np.linalg.inv(np.vstack([aligned.matrix, [0, 0, 1]]))
    edges_t0, seen_t0 = _edges_on_grid(image_t0, valid_t0, grid_to_t0, (width, height), gsd_t0 / resolution)
    edges_t1, seen_t1 = _edges_on_grid(image_t1, valid_t1, t0_to_t1 @ grid_to_t0, (width, height), gsd_t1 / resolution)

    # Every small area rates every possible shift. Taking the average, instead of the favourite of each
    # area, matters: rows of parked vehicles also fit well when they are shifted by one vehicle.
    size, reach = round(AREA_M / resolution), round(MAX_CORRECTION_M / resolution)
    total, areas = np.zeros((2 * reach + 1, 2 * reach + 1)), 0
    for y in range(reach, height - size - reach + 1, size // 2):
        for x in range(reach, width - size - reach + 1, size // 2):
            area = edges_t1[y : y + size, x : x + size]
            around = np.s_[y - reach : y + size + reach, x - reach : x + size + reach]
            # Empty ground has nothing to compare, and an image border is an edge that means nothing.
            if area.std() < 0.05 or not (seen_t0[around].all() and seen_t1[around].all()):
                continue
            total += cv2.matchTemplate(edges_t0[around], area, cv2.TM_CCOEFF_NORMED)
            areas += 1
    if areas < MIN_AREAS:
        return None

    likeness = total / areas
    offsets = np.arange(-reach, reach + 1) * resolution
    shift_x, shift_y = np.meshgrid(offsets, offsets)
    expected = np.exp(-(shift_x**2 + shift_y**2) / (2 * TYPICAL_ERROR_M**2))  # small errors are likelier
    first = np.unravel_index((likeness * expected).argmax(), likeness.shape)
    rivals = np.hypot(shift_x - shift_x[first], shift_y - shift_y[first]) > RIVAL_DISTANCE_M
    # `expected` only chooses between peaks; the exact position comes from the images alone.
    best = np.unravel_index(np.where(rivals, -1, likeness).argmax(), likeness.shape)
    min_lead = max(MIN_LEAD, MIN_LEAD_FOR_50_AREAS * np.sqrt(50 / areas))
    if likeness[best] - likeness[rivals].max() < min_lead:
        return None
    return np.array([shift_x[best], shift_y[best]])


def _edges_on_grid(image, valid, grid_to_image, size, shrink) -> tuple[np.ndarray, np.ndarray]:
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    size = (int(size[0]), int(size[1]))
    has_data = np.ones_like(gray) if valid is None else valid.astype(np.uint8)
    seen = cv2.warpAffine(has_data, grid_to_image[:2], size, flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP) > 0
    if shrink < 1:  # averaging first: skipping pixels would invent edges
        h, w = gray.shape
        gray = cv2.resize(gray, (max(1, round(w * shrink)), max(1, round(h * shrink))), interpolation=cv2.INTER_AREA)
        grid_to_image = np.diag([gray.shape[1] / w, gray.shape[0] / h, 1]) @ grid_to_image
    options = {"flags": cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP}
    ground = cv2.warpAffine(gray, grid_to_image[:2], size, borderMode=cv2.BORDER_REPLICATE, **options)

    smooth = cv2.GaussianBlur(ground.astype(np.float32), (0, 0), 1.2)
    strength = np.hypot(cv2.Sobel(smooth, cv2.CV_32F, 1, 0), cv2.Sobel(smooth, cv2.CV_32F, 0, 1))
    # Relative to the surroundings, so that light and shade count for less than shape.
    return np.minimum(strength / (cv2.GaussianBlur(strength, (0, 0), 25) + 4), 4), seen


def _find_overlap(image_t0, image_t1, matrix) -> np.ndarray:
    h, w = image_t0.shape[:2]
    return clip_to_rectangle(_transform(_corners(image_t1), matrix), 0, 0, w, h)


def _check_overlap(aligned: Alignment, area_t0: float, area_t1: float):
    """Each area in the pixels of its own image."""
    smaller_area = min(area_t0, area_t1 * abs(np.linalg.det(aligned.matrix[:, :2])))
    shared = aligned.overlap_area_px / smaller_area if smaller_area else 0
    if shared < MIN_OVERLAP_RATIO:
        raise AlignmentError(
            f"T0 and T1 share too little ground: {shared:.0%} of the smaller image "
            f"(at least {MIN_OVERLAP_RATIO:.0%} needed)."
        )


def _shrink_factor(image: np.ndarray) -> float:
    return min(1.0, MAX_MATCHING_SIDE_PX / max(image.shape[:2]))


def _find_features(image: np.ndarray):
    factor = _shrink_factor(image)
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    if factor < 1:
        h, w = gray.shape
        # At least 1 px: the short side of a very thin image would round down to 0.
        size = (max(1, round(w * factor)), max(1, round(h * factor)))
        gray = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
    gray = cv2.createCLAHE(clipLimit=3, tileGridSize=(8, 8)).apply(gray)  # detail in shade and glare
    keypoints, descriptors = cv2.SIFT_create(MAX_FEATURES, contrastThreshold=0.02).detectAndCompute(gray, None)
    points = np.array([k.pt for k in keypoints], dtype=np.float32).reshape(-1, 2) / factor
    if descriptors is None:
        return points, None
    # RootSIFT: compares gradients by proportion, which changes less with the light. Unit length.
    return points, np.sqrt(descriptors / (descriptors.sum(axis=1, keepdims=True) + 1e-6))


def _match(descriptors_from, descriptors_to) -> np.ndarray:
    """Index pairs that are each other's best match. Without the "each other's" part, many points
    can match the same one, which looks like agreement but collapses the image to a dot."""
    if descriptors_from is None or descriptors_to is None:
        return np.empty((0, 2), dtype=int)
    forward = _best_matches(descriptors_from, descriptors_to)
    backward = _best_matches(descriptors_to, descriptors_from)
    pairs = [(a, b) for a, b in forward.items() if backward.get(b) == a]
    return np.array(pairs, dtype=int).reshape(-1, 2)


def _best_matches(query, train) -> dict[int, int]:
    """Exact nearest neighbours, so the same pair of images always gives the same answer."""
    if len(train) < 2:
        return {}
    matches = {}
    for start in range(0, len(query), MATCH_CHUNK):
        likeness = query[start : start + MATCH_CHUNK] @ train.T
        rows = np.arange(len(likeness))
        best = likeness.argmax(axis=1)
        best_likeness = likeness[rows, best]
        likeness[rows, best] = -1
        # For unit vectors, distance^2 = 2 - 2 * likeness.
        distance = 2 - 2 * np.minimum(best_likeness, 1)
        second_distance = 2 - 2 * np.minimum(likeness.max(axis=1), 1)
        for row in np.flatnonzero(distance < MATCH_RATIO**2 * second_distance):
            matches[start + int(row)] = int(best[row])
    return matches


def _area(image: np.ndarray) -> int:
    return image.shape[0] * image.shape[1]


def _corners(image: np.ndarray) -> np.ndarray:
    h, w = image.shape[:2]
    return np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=float)


def _transform(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    return points @ matrix[:, :2].T + matrix[:, 2]
