"""Local registration of independently oriented plate scans."""

import cv2
import numpy as np
from PIL import Image


def registered_plate(first, second):
    return compose(first, second, register(first, second))


def register(first, second, *, min_agreement=0.64, require_extension=True):
    factor = min(1, 1400 / max(*first.size, *second.size))
    detector = cv2.SIFT_create(nfeatures=3500, contrastThreshold=0.02)
    matcher = cv2.BFMatcher()

    def features(image):
        gray = np.asarray(
            image.convert("L").resize(
                tuple(max(1, round(value * factor)) for value in image.size),
                Image.Resampling.LANCZOS,
            )
        )
        keypoints, descriptors = detector.detectAndCompute(
            cv2.createCLAHE(2, (8, 8)).apply(gray), None
        )
        return gray, keypoints, descriptors

    a, ka, da = features(first)
    b, kb, db = features(second)
    if da is None or db is None or min(len(da), len(db)) < 30:
        raise ValueError("Insufficient overlap detail")
    reverse = {match.queryIdx: match.trainIdx for match in matcher.match(da, db)}
    matches = [
        m
        for m, n in matcher.knnMatch(db, da, k=2)
        if m.distance < 0.76 * n.distance and reverse.get(m.trainIdx) == m.queryIdx
    ]
    if len(matches) < 30:
        raise ValueError("Insufficient corresponding detail")
    pa = np.float32([ka[m.trainIdx].pt for m in matches])
    pb = np.float32([kb[m.queryIdx].pt for m in matches])
    transform, inliers = cv2.estimateAffinePartial2D(
        pb, pa, ransacReprojThreshold=3, maxIters=5000
    )
    if transform is None:
        raise ValueError("No consistent alignment")
    support = inliers.ravel().astype(bool)
    angle = np.degrees(np.arctan2(transform[1, 0], transform[0, 0]))
    scale = np.linalg.norm(transform[:, 0])
    if (
        support.sum() < max(30, len(matches) * 0.48)
        or np.any(np.ptp(pa[support], axis=0) / a.shape[::-1] < 0.17)
        or abs(angle - round(angle / 90) * 90) > 3
        or not 0.94 <= scale <= 1.06
    ):
        raise ValueError("Alignment is ambiguous or scans have different scales")
    aligned = cv2.warpAffine(b, transform, a.shape[::-1], borderValue=255)
    mask = cv2.warpAffine(np.ones_like(b), transform, a.shape[::-1]) > 0
    if mask.mean() < 0.07:
        raise ValueError("Too little shared area")
    # Confirm that the estimated overlap agrees independently of the feature matches.
    left = cv2.GaussianBlur(a, (0, 0), 1.05)[mask]
    right = cv2.GaussianBlur(aligned, (0, 0), 1.05)[mask]
    agreement = np.corrcoef(left, right)[0, 1] if left.std() and right.std() else 0
    if not agreement >= min_agreement:
        raise ValueError("The overlapping detail does not agree")
    transform[:, 2] /= factor
    low, high, _ = joined_bounds(first.size, second.size, transform)
    if require_extension and max((high - low) / first.size) < 1.035:
        raise ValueError("Both scans cover the same area without an extension")
    return transform


def joined_bounds(first_size, second_size, transform):
    w, h = first_size
    u, v = second_size
    corners = np.float32([[0, 0], [u, 0], [u, v], [0, v]])
    mapped = cv2.transform(corners[None, :, :], transform)[0]
    low = np.floor(np.minimum([0, 0], mapped.min(axis=0))).astype(int)
    high = np.ceil(np.maximum([w, h], mapped.max(axis=0))).astype(int)
    return low, high, mapped


def compose(first, second, transform):
    w, h = first.size
    u, v = second.size
    low, high, mapped = joined_bounds(first.size, second.size, transform)
    width, height = (high - low).tolist()
    if width * height > 110_000_000:
        raise ValueError("The combined plate exceeds the edit memory limit")
    matrix = transform.copy()
    matrix[:, 2] -= low
    mode = "L" if first.mode == second.mode == "L" else "RGB"
    canvas = cv2.warpAffine(
        np.asarray(second.convert(mode)),
        matrix,
        (width, height),
        borderValue=255 if mode == "L" else (255, 255, 255),
    )
    valid = cv2.warpAffine(np.ones((v, u), dtype=np.uint8), matrix, (width, height)) > 0
    x, y = -low
    # Place the seam near the middle of the overlap. Keep singly covered pixels.
    other_center = mapped.mean(axis=0)
    delta = other_center - [w / 2, h / 2]
    axis = int(np.argmax(np.abs(delta) / [w, h]))
    center = (other_center[axis] + [w / 2, h / 2][axis]) / 2
    coordinate = np.arange((w, h)[axis])
    prefer_other = coordinate > center if delta[axis] >= 0 else coordinate < center
    prefer_other = prefer_other[None, :] if axis == 0 else prefer_other[:, None]
    region = valid[y : y + h, x : x + w]
    keep = ~(region & prefer_other)
    np.copyto(
        canvas[y : y + h, x : x + w],
        np.asarray(first.convert(mode)),
        where=keep if mode == "L" else keep[:, :, None],
    )
    return Image.fromarray(canvas)
