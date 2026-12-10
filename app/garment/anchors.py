"""Garment anchor extraction.

Flat-lay / ghost-mannequin scanner (DESIGN 3.3 B): works on the alpha mask only.
Anchor convention: LS/RS = torso side edges at shoulder height, LH/RH = hem corners.
Wearer's left (L) is image right.
"""
from __future__ import annotations

import numpy as np

ALPHA_ON = 127


class AnchorError(Exception):
    pass


def _run_containing(row: np.ndarray, x: int) -> tuple[int, int] | None:
    """[left, right) of the opaque run in a boolean row that contains column x."""
    if x < 0 or x >= len(row) or not row[x]:
        return None
    off = np.flatnonzero(~row)
    left = off[off < x]
    right = off[off > x]
    return (int(left[-1]) + 1 if len(left) else 0, int(right[0]) if len(right) else len(row))


def torso_edges(mask: np.ndarray, top: int, bottom: int, cx: int,
                band: tuple[float, float] = (0.55, 0.85)) -> tuple[float, float]:
    """Median left/right edges of the body run (the run under the centre column).

    The lower-middle band contains only the body for short sleeves, and separates hanging
    long sleeves from the body by a gap, so the centre run is the torso.
    """
    h = bottom - top
    lefts, rights = [], []
    for y in range(top + int(band[0] * h), top + int(band[1] * h)):
        run = _run_containing(mask[y], cx)
        if run:
            lefts.append(run[0])
            rights.append(run[1])
    if len(lefts) < 3:
        raise AnchorError("Tidak menemukan badan baju di tengah gambar")
    return float(np.median(lefts)), float(np.median(rights))


def scan_flatlay(bgra: np.ndarray) -> dict[str, list[float]]:
    if bgra.ndim != 3 or bgra.shape[2] != 4:
        raise AnchorError("Butuh gambar dengan alpha (hasil cutout)")
    mask = bgra[..., 3] > ALPHA_ON
    ys, xs = np.nonzero(mask)
    if len(xs) < 100:
        raise AnchorError("Gambar baju kosong")
    top, bottom = int(ys.min()), int(ys.max()) + 1
    h = bottom - top
    cx = int((xs.min() + xs.max()) // 2)
    # Re-centre on the median column of the opaque mass in the lower band (asymmetric sleeves).
    left, right = torso_edges(mask, top, bottom, cx)
    cx = int((left + right) / 2)
    left, right = torso_edges(mask, top, bottom, cx)
    tw = right - left

    anchors: dict[str, list[float]] = {}
    for name, edge, inward in (("LS", right, -1), ("RS", left, +1)):
        col = int(round(edge + inward * 0.03 * tw))
        col_rows = np.flatnonzero(mask[:, col])
        col_top = int(col_rows[0]) if len(col_rows) else bottom
        if col_top - top < 0.12 * h:   # shoulder line present (sleeved garment)
            y = col_top + 0.025 * h
        else:                          # sleeveless: armhole is low; use strap height
            y = top + 0.05 * h
        anchors[name] = [float(edge), float(y)]

    for name, edge, inward in (("LH", right, -1), ("RH", left, +1)):
        col = int(round(edge + inward * 0.03 * tw))
        col_rows = np.flatnonzero(mask[:, col])
        hem = float(col_rows[-1] + 1) if len(col_rows) else float(bottom)
        anchors[name] = [float(edge), hem]
    return {k: anchors[k] for k in ("LS", "RS", "RH", "LH")}


# --- worn photos (DESIGN 3.3 A) ------------------------------------------------------------

SEG_CLOTHES = 4
WORN_MIN_VISIBILITY = 0.5


def detect_pose_image(bgr: np.ndarray, model_path) -> np.ndarray | None:
    """Pose landmarks (33, 4) in pixels for a still photo, or None."""
    import cv2
    import mediapipe as mp

    from app.core.tracking import create_pose, landmarks_to_array, vision

    h, w = bgr.shape[:2]
    with create_pose(model_path, vision.RunningMode.IMAGE) as pose:
        res = pose.detect(mp.Image(image_format=mp.ImageFormat.SRGB,
                                   data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
    return landmarks_to_array(res.pose_landmarks[0], w, h) if res.pose_landmarks else None


def clothes_mask(bgr: np.ndarray, model_path) -> np.ndarray:
    """uint8 mask (h, w): 255 where the multiclass segmenter sees clothes."""
    import cv2
    import mediapipe as mp

    from app.core.tracking import create_segmenter, vision

    with create_segmenter(model_path, vision.RunningMode.IMAGE) as seg:
        res = seg.segment(mp.Image(image_format=mp.ImageFormat.SRGB,
                                   data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
        # copy while the task is alive: the view points into memory freed on close()
        cm = res.category_mask.numpy_view().copy()
    cm = cm.reshape(cm.shape[:2])
    if cm.shape != bgr.shape[:2]:
        cm = cv2.resize(cm, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_NEAREST)
    return (cm == SEG_CLOTHES).astype(np.uint8) * 255


def classify(lms: np.ndarray | None) -> str:
    """'worn' when a person's torso is clearly visible in the product photo, else 'flatlay'."""
    from app.core.mapping import torso_visible
    return "worn" if torso_visible(lms, WORN_MIN_VISIBILITY) else "flatlay"


def worn_anchors(lms: np.ndarray) -> dict[str, list[float]]:
    """Anchors on a worn photo use the same padded quad as the live target points, so the
    homography maps the model's body onto the user's body one-to-one."""
    from app.core.mapping import ANCHOR_ORDER, MappingParams, target_points
    quad = target_points(lms, MappingParams())
    return {k: [float(x), float(y)] for k, (x, y) in zip(ANCHOR_ORDER, quad)}


def top_garment_limit(lms: np.ndarray, below_hips: float = 0.12) -> int:
    """Lowest row a top can reach: hip line + a fraction of torso height.

    The segmenter has one 'clothes' class, so trousers/shorts must be cut off geometrically.
    """
    from app.core.mapping import L_HIP, L_SHOULDER, R_HIP, R_SHOULDER
    mid_s = (lms[L_SHOULDER, :2] + lms[R_SHOULDER, :2]) / 2
    mid_h = (lms[L_HIP, :2] + lms[R_HIP, :2]) / 2
    torso_h = float(np.linalg.norm(mid_s - mid_h))
    return int(max(lms[L_HIP, 1], lms[R_HIP, 1]) + below_hips * torso_h)


def isolate_worn_garment(bgra: np.ndarray, clothes: np.ndarray, feather: int = 3,
                         max_y: int | None = None) -> np.ndarray:
    """Keep only clothes pixels: alpha = cutout alpha AND clothes mask (removes skin, hair, face).

    max_y: rows below this are dropped (see top_garment_limit).
    """
    import cv2
    m = clothes
    if max_y is not None:
        m = m.copy()
        m[max(max_y, 0):] = 0
    if feather > 0:
        k = feather * 2 + 1
        m = cv2.GaussianBlur(cv2.erode(m, np.ones((3, 3), np.uint8)), (k, k), 0)
    out = bgra.copy()
    out[..., 3] = (bgra[..., 3].astype(np.uint16) * m // 255).astype(np.uint8)
    return out
