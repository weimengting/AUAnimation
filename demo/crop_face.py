"""
Square face crops (512 x 512) for AUAnimation inputs, framed like the training data:
crop side = --scale x 68-landmark box, centre moved up by --shift x box (forehead and hair).
Where the crop extends past the photo, the photo is padded (--pad), so the face keeps its size; the old behaviour
(shrinking the crop to stay inside the photo, which makes the face larger) is --pad none.
Works on images and on videos (one fixed box for the whole video, from --n_det frames).
Needs face_alignment (the DECA env has it).

    python demo/crop_face.py photo1.jpg photo2.png --out_dir demo/inputs          # -> demo/inputs/photo1.png ...
    python demo/crop_face.py portrait.png --out_dir demo/inputs --pad white       # photo on a white background
    python demo/crop_face.py head_turn.mov --out_dir demo/inputs --max_frames 150  # -> demo/inputs/head_turn.mp4

For every output it prints the distance between the eye centres as a fraction of the crop width. In the training
data (CelebV-HQ) this is about 0.18 (10-90 %: 0.13-0.23); up to about 0.25 works, larger faces (e.g. 0.32) give
clearly weaker expressions and artifacts. A warning is printed outside 0.13-0.25.
"""
import argparse
import os
import os.path as osp
import subprocess

import cv2
import numpy as np

os.environ.setdefault('TORCHDYNAMO_DISABLE', '1')  # face_alignment calls torch.compile; fails without a C compiler

try:
    import imageio_ffmpeg
    FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
except ImportError:
    FFMPEG = 'ffmpeg'

VIDEO = ('.mp4', '.mov', '.avi', '.mkv', '.webm')


IOD_TRAIN = (0.13, 0.18, 0.23)     # eye distance / frame width in CelebV-HQ: 10 %, median, 90 %
IOD_OK = (0.13, 0.25)              # warn outside this range
PADS = {'replicate': (cv2.BORDER_REPLICATE, None), 'reflect': (cv2.BORDER_REFLECT_101, None),
        'white': (cv2.BORDER_CONSTANT, (255, 255, 255)), 'black': (cv2.BORDER_CONSTANT, (0, 0, 0))}


def landmarks(fa, img_bgr):
    """(68, 2) landmarks of the largest face, or None."""
    lms = fa.get_landmarks_from_image(np.ascontiguousarray(img_bgr[:, :, ::-1]))
    if not lms:
        return None
    return max(lms, key=lambda l: np.ptp(l[:, 0]) * np.ptp(l[:, 1]))


def box_of(lm):
    (x0, y0), (x1, y1) = lm.min(0), lm.max(0)
    return (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0)


def landmark_box(fa, img_bgr):
    lm = landmarks(fa, img_bgr)
    return None if lm is None else box_of(lm)


def square(box, hw, scale, shift, clamp=True):
    """Crop square (x0, y0, side) in pixels. clamp=True keeps it inside the image by shrinking it (old behaviour)."""
    cx, cy, s = box
    H, W = hw
    side = scale * s
    cy = cy - shift * s
    if clamp:
        side = min(side, W, H)
        cx = float(np.clip(cx, side / 2, W - side / 2))
        cy = float(np.clip(cy, side / 2, H - side / 2))
    x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    side = int(round(side))
    return x0, y0, side


def crop(img, x0, y0, side, size, pad):
    """Square crop resized to size; parts outside the image are padded (pad: a key of PADS)."""
    H, W = img.shape[:2]
    l, t, r, b = max(0, -x0), max(0, -y0), max(0, x0 + side - W), max(0, y0 + side - H)
    if l or t or r or b:
        mode, val = PADS[pad]
        img = cv2.copyMakeBorder(img, t, b, l, r, mode, value=val)
        x0, y0 = x0 + l, y0 + t
    return cv2.resize(img[y0:y0 + side, x0:x0 + side], (size, size), interpolation=cv2.INTER_AREA)


def eye_measure(lm, x0, y0, side):
    """(eye distance, eye height) as fractions of the crop."""
    le, re_ = lm[36:42].mean(0), lm[42:48].mean(0)
    return float(np.linalg.norm(re_ - le)) / side, float((le[1] + re_[1]) / 2 - y0) / side


def report(src, dst, iod, eye_y, padded, extra=''):
    msg = f'{src} -> {dst}{extra}: eye distance {iod:.3f} of the width, eyes at {eye_y:.2f} of the height'
    if padded:
        msg += ' (padded)'
    print(msg)
    if iod > IOD_OK[1]:
        print(f'  [warn] face larger than in training ({IOD_TRAIN[1]:.2f}, up to {IOD_TRAIN[2]:.2f}); expressions get '
              f'weaker above ~{IOD_OK[1]:.2f}. Use a larger --scale (or --pad instead of none).')
    elif iod < IOD_OK[0]:
        print(f'  [warn] face smaller than in training ({IOD_TRAIN[1]:.2f}, from {IOD_TRAIN[0]:.2f}); fine details '
              f'may be lost. Use a smaller --scale.')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('inputs', nargs='+')
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--size', type=int, default=512)
    ap.add_argument('--scale', type=float, default=2.0)
    ap.add_argument('--shift', type=float, default=0.15)
    ap.add_argument('--n_det', type=int, default=8, help='video: frames used for the box')
    ap.add_argument('--max_frames', type=int, default=0, help='video: keep at most this many frames (0 = all)')
    ap.add_argument('--pad', default='replicate', choices=['replicate', 'reflect', 'white', 'black', 'none'],
                    help='fill where the crop extends past the photo (none: shrink the crop instead, old behaviour)')
    a = ap.parse_args()

    import face_alignment
    import torch
    lt = getattr(face_alignment.LandmarksType, 'TWO_D', None) or getattr(face_alignment.LandmarksType, '_2D')
    fa = face_alignment.FaceAlignment(lt, flip_input=False, device='cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(a.out_dir, exist_ok=True)

    for src in a.inputs:
        stem = osp.splitext(osp.basename(src))[0]
        if src.lower().endswith(VIDEO):
            cap = cv2.VideoCapture(src)
            fps = cap.get(cv2.CAP_PROP_FPS) or 25
            frames = []
            while True:
                ok, f = cap.read()
                if not ok or (a.max_frames and len(frames) >= a.max_frames):
                    break
                frames.append(f)
            cap.release()
            lms = [landmarks(fa, frames[i]) for i in np.linspace(0, len(frames) - 1, min(a.n_det, len(frames))).astype(int)]
            lms = [l for l in lms if l is not None]
            if not lms:
                print(f'[skip] {src}: no face found')
                continue
            boxes = [box_of(l) for l in lms]
            box = (float(np.median([b[0] for b in boxes])), float(np.median([b[1] for b in boxes])),
                   float(max(b[2] for b in boxes)))
            x0, y0, side = square(box, frames[0].shape[:2], a.scale, a.shift, clamp=a.pad == 'none')
            dst = osp.join(a.out_dir, stem + '.mp4')
            cmd = [FFMPEG, '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{a.size}x{a.size}',
                   '-r', f'{fps}', '-i', '-', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '15', dst]
            p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
            for f in frames:
                c = crop(f, x0, y0, side, a.size, a.pad)
                p.stdin.write(np.ascontiguousarray(c).tobytes())
            p.stdin.close()
            p.wait()
            m = np.median([eye_measure(l, x0, y0, side) for l in lms], 0)
            H, W = frames[0].shape[:2]
            padded = x0 < 0 or y0 < 0 or x0 + side > W or y0 + side > H
            report(src, dst, m[0], m[1], padded, f' ({len(frames)} frames, {fps:g} fps)')
        else:
            img = cv2.imread(src)
            if img is None:
                print(f'[skip] {src}: cannot read')
                continue
            lm = landmarks(fa, img)
            if lm is None:
                print(f'[skip] {src}: no face found')
                continue
            x0, y0, side = square(box_of(lm), img.shape[:2], a.scale, a.shift, clamp=a.pad == 'none')
            dst = osp.join(a.out_dir, stem + '.png')
            cv2.imwrite(dst, crop(img, x0, y0, side, a.size, a.pad))
            H, W = img.shape[:2]
            padded = x0 < 0 or y0 < 0 or x0 + side > W or y0 + side > H
            report(src, dst, *eye_measure(lm, x0, y0, side), padded)


if __name__ == '__main__':
    main()
