"""
FLAME landmarks -> render-frame pixels, and the face-contour drawing (lips, brows, eyes) used as extra guidance.

numpy + cv2 only. Keep ONE version of this file and copy it to both places, because training renders and
inference renders must be drawn by exactly the same code:
    au2render/lmk_utils.py                 (extract_render_videos_smooth.py, make_au_pose_renders.py)
    animation_model/datasets/lmk_utils.py  (celedataset.py)

Parts (68-point convention), RGB colours that never occur in a render (skin, orange mouth interior, black background):
    lips    outer 48-59 green (0, 255, 0), inner 60-67 blue (0, 0, 255), closed
    brows   17-21 and 22-26, red (255, 0, 0), open
    eyes    36-41 and 42-47, cyan (0, 255, 255), closed
draw_lip_lines(img, pts, t) == draw_face_lines(img, pts, ("lips",), t), pixel for pixel the same as the first
version (the ft_lips model was trained with it).
"""
import cv2
import numpy as np

LIP_OUTER = list(range(48, 60))   # 68-point convention
LIP_INNER = list(range(60, 68))
BROWS = (list(range(17, 22)), list(range(22, 27)))   # image left / right side of a frontal face
EYES = (list(range(36, 42)), list(range(42, 48)))
# RGB. Pure colours that never occur in a render (skin, orange mouth interior, black background).
LIP_COLORS = {"outer": (0, 255, 0), "inner": (0, 0, 255)}
BROW_COLOR = (255, 0, 0)
EYE_COLOR = (0, 255, 255)
PARTS = ("lips", "brows", "eyes")   # canonical order; also the order in directory names
# brows / eyes of one side are not drawn when that side is much narrower than the other (head turned away,
# the far eye is hidden behind the nose); lips are always drawn, as in the first version
HIDE_RATIO = 0.45


def lmk_to_pixels(raw, tform, crop_size, orig_hw, hw):
    """raw (N, 68, >=2): DECA landmarks2d, crop-normalized [-1, 1] (y already pointing down).
    tform (N, 3, 3): the tform passed to deca.decode (inverse crop transform, transposed).
    Mapped to the original image as decalib's transform_points does, then scaled from orig_hw (the image
    get_image_dict cropped from) to hw (the render frame). Returns (N, 68, 2) float32 x, y pixels."""
    xy = (np.asarray(raw, np.float64)[..., :2] * 0.5 + 0.5) * float(crop_size)
    xy1 = np.concatenate([xy, np.ones_like(xy[..., :1])], -1)
    px = np.einsum("tni,tij->tnj", xy1, np.asarray(tform, np.float64))[..., :2]
    oh, ow = orig_hw
    h, w = hw
    return (px * np.array([w / ow, h / oh])).astype(np.float32)


def lmk_pixels(z, idx=None):
    """z: np.load(<name>.npz) from extract_render_videos_smooth.py --save_codes.
    Returns (T, 68, 2) pixels of the render video (or only the frames in idx); NaN where not drawn."""
    raw, tf = z["lmk2d_raw"], z["tform"]
    if idx is not None:
        raw, tf = raw[idx], tf[idx]
    return lmk_to_pixels(raw, tf, z["crop_size"], z["orig_hw"], z["hw"])


def parse_parts(spec):
    """'lips+brows+eyes', 'lips,eyes' or a list -> tuple in canonical order, e.g. ('lips', 'brows', 'eyes')."""
    if spec is None:
        return ()
    if isinstance(spec, str):
        spec = spec.replace(",", "+").split("+")
    parts = [str(p).strip() for p in spec if str(p).strip()]
    bad = [p for p in parts if p not in PARTS]
    if bad:
        raise ValueError(f"unknown face line part(s) {bad}; use {PARTS}")
    return tuple(p for p in PARTS if p in parts)


def lines_dir(parts):
    """render directory name for a set of parts: ('lips',) -> 'render_lips', all -> 'render_lips_brows_eyes'."""
    return "render_" + "_".join(parse_parts(parts))


def visible_sides(pts, hide_ratio=HIDE_RATIO):
    """(left, right) booleans: draw the brow / eye of that side. A side is hidden when its eye + brow width is
    below hide_ratio x the other side's (strong head turn)."""
    p = np.asarray(pts)
    w = [np.ptp(p[e, 0]) + np.ptp(p[b, 0]) for e, b in zip(EYES, BROWS)]
    big = max(w)
    if big <= 0:
        return True, True
    return w[0] >= hide_ratio * big, w[1] >= hide_ratio * big


def _poly(out, pts, idx, closed, col, t):
    poly = np.round(np.asarray(pts)[idx] * 4).astype(np.int32)  # shift=2: 1/4-pixel fixed point
    cv2.polylines(out, [poly], closed, col, t, cv2.LINE_AA, shift=2)


def draw_face_lines(img, pts, parts=("lips",), thickness=2.0):
    """img: (H, W, 3) uint8 RGB render frame; pts: (68, 2) pixels (or None / NaN: returned unchanged).
    Draws the contours of `parts` (see module doc), anti-aliased with quarter-pixel positions so that small
    movements still move the line. Line width is `thickness` px at 512 px and scales with the frame.
    Returns a new array."""
    out = np.ascontiguousarray(img, dtype=np.uint8).copy()
    parts = parse_parts(parts)
    if pts is None or not parts or not np.isfinite(pts).all():
        return out
    t = max(1, int(round(thickness * min(out.shape[:2]) / 512)))
    if "lips" in parts:
        _poly(out, pts, LIP_OUTER, True, LIP_COLORS["outer"], t)
        _poly(out, pts, LIP_INNER, True, LIP_COLORS["inner"], t)
    if "brows" in parts or "eyes" in parts:
        vis = visible_sides(pts)
        for side in (0, 1):
            if not vis[side]:
                continue
            if "brows" in parts:
                _poly(out, pts, BROWS[side], False, BROW_COLOR, t)
            if "eyes" in parts:
                _poly(out, pts, EYES[side], True, EYE_COLOR, t)
    return out


def draw_lip_lines(img, pts, thickness=2.0):
    """The first version: outer (green) and inner (blue) lip contours only."""
    return draw_face_lines(img, pts, ("lips",), thickness)
