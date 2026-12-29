"""Finds how image T1 lies on top of image T0, so both dates can share one ground grid.

Comparing raw pixels or bytes cannot do this: light, haze and compression change every pixel
between two dates. Instead, SIFT finds distinctive points in both images, and RANSAC keeps the
largest group of matches that agree on a single shift + rotation + scale. Unrelated images have
no such group, which is how they are recognised and refused."""

import threading
from dataclasses import dataclass

import cv2
import numpy as np

# Measured on MVRSD tiles: true pairs (relit, rescaled, half of the content replaced) had at
# least 22 agreeing points, unrelated tiles at most 5.
MIN_AGREEING_POINTS = 15
MAX_SCALE_DIFFERENCE = 2.0
MIN_OVERLAP_RATIO = 0.2  # of the smaller image

# Matching works on shrunken copies of very large images; detection never does.
MAX_MATCHING_SIDE_PX = 2000
MAX_FEATURES = 4000
MATCH_RATIO = 0.75  # Lowe's ratio test: the best match must clearly beat the second best
RANSAC_TOLERANCE_PX = 3.0


# SIFT needs up to about 1 GB for a pair of large images, so requests take turns.
_alignment_lock = threading.Lock()


class AlignmentError(ValueError):
    pass


@dataclass(frozen=True)
class Alignment:
    matrix: np.ndarray  # 2x3 matrix taking T1 pixels to T0 pixels
    overlap: np.ndarray  # corners of the area seen in both images, (N, 2), in T0 pixels
    agreeing_points: int

    @property
    def scale(self) -> float:
        """How many T0 pixels one T1 pixel covers."""
        return float(np.hypot(self.matrix[0, 0], self.matrix[1, 0]))

    @property
    def overlap_area_px(self) -> float:
        return float(cv2.contourArea(self.overlap))

    def to_t0(self, points_t1: np.ndarray) -> np.ndarray:
        return _transform(points_t1, self.matrix)

    def inside_overlap(self, points: np.ndarray) -> np.ndarray:
        """Keeps only the points (in T0 pixels) that both images can see."""
        keep = [cv2.pointPolygonTest(self.overlap, (float(x), float(y)), False) >= 0 for x, y in points]
        return points[np.array(keep, dtype=bool)]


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
        )
        agreeing = int(inliers.sum()) if matrix is not None else 0

    if agreeing < MIN_AGREEING_POINTS:
        raise AlignmentError(
            "T0 and T1 do not appear to show the same area: "
            f"only {agreeing} matching points agree (at least {MIN_AGREEING_POINTS} needed)."
        )

    scale = float(np.hypot(matrix[0, 0], matrix[1, 0]))
    if not 1 / MAX_SCALE_DIFFERENCE <= scale <= MAX_SCALE_DIFFERENCE:
        raise AlignmentError(
            f"T0 and T1 differ too much in resolution: one T1 pixel covers {scale:.2f} T0 pixels "
            f"(at most a {MAX_SCALE_DIFFERENCE:g}x difference is supported)."
        )

    corners_t0 = _corners(image_t0)
    corners_t1 = _transform(_corners(image_t1), matrix).astype(np.float32)
    overlap_area, overlap = cv2.intersectConvexConvex(corners_t0, corners_t1)
    smaller_area = min(cv2.contourArea(corners_t0), cv2.contourArea(corners_t1))
    if overlap_area < MIN_OVERLAP_RATIO * smaller_area:
        raise AlignmentError(
            f"T0 and T1 share too little ground: {overlap_area / smaller_area:.0%} of the smaller image "
            f"(at least {MIN_OVERLAP_RATIO:.0%} needed)."
        )

    return Alignment(matrix=matrix, overlap=overlap.reshape(-1, 2), agreeing_points=agreeing)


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
    keypoints, descriptors = cv2.SIFT_create(MAX_FEATURES).detectAndCompute(gray, None)
    points = np.array([k.pt for k in keypoints], dtype=np.float32).reshape(-1, 2) / factor
    return points, descriptors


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
    candidates = cv2.BFMatcher().knnMatch(query, train, k=2)
    return {
        pair[0].queryIdx: pair[0].trainIdx
        for pair in candidates
        if len(pair) == 2 and pair[0].distance < MATCH_RATIO * pair[1].distance
    }


def _corners(image: np.ndarray) -> np.ndarray:
    h, w = image.shape[:2]
    return np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)


def _transform(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    return points @ matrix[:, :2].T + matrix[:, 2]
