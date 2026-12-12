"""
Square face crops (512 x 512) for AUAnimation inputs, framed like the NeRSemble training clips:
crop side = --scale x landmark box, centre moved up by --shift x box (forehead and hair), kept inside the
image. Works on images and on videos (one fixed box for the whole video, from --n_det frames).
Needs face_alignment (the DECA env has it).

    python demo/crop_face.py photo1.jpg photo2.png --out_dir demo/inputs          # -> demo/inputs/photo1.png ...
    python demo/crop_face.py head_turn.mov --out_dir demo/inputs --max_frames 150  # -> demo/inputs/head_turn.mp4
"""
import argparse
import os
import os.path as osp
import subprocess

import cv2
import numpy as np

try:
    import imageio_ffmpeg
    FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
except ImportError:
    FFMPEG = 'ffmpeg'

VIDEO = ('.mp4', '.mov', '.avi', '.mkv', '.webm')


def landmark_box(fa, img_bgr):
    lms = fa.get_landmarks_from_image(np.ascontiguousarray(img_bgr[:, :, ::-1]))
    if not lms:
        return None
    lm = max(lms, key=lambda l: np.ptp(l[:, 0]) * np.ptp(l[:, 1]))     # largest face
    (x0, y0), (x1, y1) = lm.min(0), lm.max(0)
    return (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0)


def square(box, hw, scale, shift):
    cx, cy, s = box
    H, W = hw
    side = min(scale * s, W, H)
    cy = cy - shift * s
    cx = float(np.clip(cx, side / 2, W - side / 2))
    cy = float(np.clip(cy, side / 2, H - side / 2))
    x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    side = int(round(side))
    return x0, y0, side


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('inputs', nargs='+')
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--size', type=int, default=512)
    ap.add_argument('--scale', type=float, default=2.0)
    ap.add_argument('--shift', type=float, default=0.15)
    ap.add_argument('--n_det', type=int, default=8, help='video: frames used for the box')
    ap.add_argument('--max_frames', type=int, default=0, help='video: keep at most this many frames (0 = all)')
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
            boxes = [landmark_box(fa, frames[i]) for i in np.linspace(0, len(frames) - 1, min(a.n_det, len(frames))).astype(int)]
            boxes = [b for b in boxes if b is not None]
            if not boxes:
                print(f'[skip] {src}: no face found')
                continue
            box = (float(np.median([b[0] for b in boxes])), float(np.median([b[1] for b in boxes])),
                   float(max(b[2] for b in boxes)))
            x0, y0, side = square(box, frames[0].shape[:2], a.scale, a.shift)
            dst = osp.join(a.out_dir, stem + '.mp4')
            cmd = [FFMPEG, '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{a.size}x{a.size}',
                   '-r', f'{fps}', '-i', '-', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '15', dst]
            p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
            for f in frames:
                c = cv2.resize(f[y0:y0 + side, x0:x0 + side], (a.size, a.size), interpolation=cv2.INTER_AREA)
                p.stdin.write(np.ascontiguousarray(c).tobytes())
            p.stdin.close()
            p.wait()
            print(f'{src} -> {dst} ({len(frames)} frames, {fps:g} fps)')
        else:
            img = cv2.imread(src)
            if img is None:
                print(f'[skip] {src}: cannot read')
                continue
            box = landmark_box(fa, img)
            if box is None:
                print(f'[skip] {src}: no face found')
                continue
            x0, y0, side = square(box, img.shape[:2], a.scale, a.shift)
            dst = osp.join(a.out_dir, stem + '.png')
            cv2.imwrite(dst, cv2.resize(img[y0:y0 + side, x0:x0 + side], (a.size, a.size), interpolation=cv2.INTER_AREA))
            print(f'{src} -> {dst}')


if __name__ == '__main__':
    main()
