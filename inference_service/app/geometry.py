import numpy as np


def clip_to_rectangle(polygon: np.ndarray, left: float, top: float, right: float, bottom: float) -> np.ndarray:
    """The part of a convex polygon (N, 2) inside a rectangle; (0, 2) if there is none.

    Replaces cv2.intersectConvexConvex, which loses up to half of the area when edges of the two
    shapes almost coincide. That is the normal case here: two images of the same ground."""
    for axis, limit, sign in ((0, left, 1), (0, right, -1), (1, top, 1), (1, bottom, -1)):
        if len(polygon) == 0:
            break
        inside = sign * (polygon[:, axis] - limit)  # negative = outside this edge
        kept = []
        for i in range(len(polygon)):
            j = (i + 1) % len(polygon)
            if inside[i] >= 0:
                kept.append(polygon[i])
            if (inside[i] >= 0) != (inside[j] >= 0):  # the side crosses the edge
                part = inside[i] / (inside[i] - inside[j])
                kept.append(polygon[i] + part * (polygon[j] - polygon[i]))
        polygon = np.array(kept, dtype=float).reshape(-1, 2)
    return polygon


def polygon_area(polygon: np.ndarray) -> float:
    if len(polygon) < 3:
        return 0.0
    x, y = (polygon - polygon[0]).T
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2)
