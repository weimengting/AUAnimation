"""
Crop NeRSemble multi-view videos into square face videos in the same format as CelebV-HQ/videos
(512x512 mp4, ~25 fps). One output per (subject, sequence, camera): <subj>_<seq>_<cam>.mp4

Run in the diffusionrig env (needs face_alignment, cv2, imageio_ffmpeg):

    # 1. check the crop on a few videos first (writes one preview jpg, no videos)
    python prep_nersemble.py --src_root /path/to/nersemble_data \
        --out_dir /path/to/nersemble_512/videos --subjects 036 400 --preview

    # 2. full run, sharded (see prep_nersemble.sh)
    python prep_nersemble.py --src_root ... --out_dir ... --num_shards 100 --shard_id $SLURM_ARRAY_TASK_ID
"""
import os
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")  # face_alignment calls torch.compile; no C compiler on nodes
import os.path as osp
import argparse
import json
import subprocess
import traceback

import cv2
import numpy as np
import imageio_ffmpeg
import torch
import face_alignment

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()

# tongue sequences (EXP-6, EXP-7) are left out: FLAME renders have no tongue
SEQS = ['EMO-1', 'EMO-2', 'EMO-3', 'EMO-4',
        'EXP-1', 'EXP-2', 'EXP-3', 'EXP-4', 'EXP-5', 'EXP-8', 'EXP-9']
# frontal / near-frontal cameras at eye level
CAMS = ['222200037', '220700191', '222200047', '222200036', '222200049']


def list_jobs(src_root, seqs, cams, subjects=None):
    jobs = []
    for subj in sorted(os.listdir(src_root)):
        if subjects and subj not in subjects:
            continue
        sdir = osp.join(src_root, subj)
        if not osp.isdir(sdir):
            continue
        for seq_dir in sorted(os.listdir(sdir)):
            seq = '-'.join(seq_dir.split('-')[:2])  # 'EXP-2-eyes' -> 'EXP-2'
            if seq not in seqs:
                continue
            for cam in cams:
                p = osp.join(sdir, seq_dir, f'cam_{cam}.mp4')
                if osp.isfile(p):
                    jobs.append((f'{subj}_{seq}_{cam}', p))
    return jobs


def read_frames(path, stride, keep_scale):
    """Decode every `stride`-th frame, downscaled by keep_scale to save memory."""
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 73.0
    frames, i = [], 0
    while cap.grab():
        if i % stride == 0:
            ok, f = cap.retrieve()
            if not ok:
                break
            if keep_scale != 1:
                f = cv2.resize(f, None, fx=keep_scale, fy=keep_scale, interpolation=cv2.INTER_AREA)
            frames.append(f)
        i += 1
    cap.release()
    return frames, fps / stride


def face_box(fa, frames, n_det, det_scale):
    """Landmark box over n_det frames: median center, max size (fixed crop for the whole clip)."""
    idx = np.linspace(0, len(frames) - 1, min(n_det, len(frames))).astype(int)
    centers, sizes = [], []
    for i in idx:
        small = cv2.resize(frames[i], None, fx=det_scale, fy=det_scale, interpolation=cv2.INTER_AREA)
        lms = fa.get_landmarks_from_image(np.ascontiguousarray(small[:, :, ::-1]))
        if not lms:
            continue
        lm = max(lms, key=lambda l: np.ptp(l[:, 0]) * np.ptp(l[:, 1])) / det_scale
        (x0, y0), (x1, y1) = lm.min(0), lm.max(0)
        centers.append(((x0 + x1) / 2, (y0 + y1) / 2))
        sizes.append(max(x1 - x0, y1 - y0))
    if len(centers) < max(2, len(idx) // 2):
        return None
    cx, cy = np.median(np.array(centers), 0)
    return float(cx), float(cy), float(np.max(sizes))


def crop_square(img, cx, cy, side):
    side = int(round(side))
    x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    H, W = img.shape[:2]
    pad = max(0, -x0, -y0, x0 + side - W, y0 + side - H)
    if pad:
        img = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        x0, y0 = x0 + pad, y0 + pad
    return img[y0:y0 + side, x0:x0 + side]


def write_video(frames, path, fps, crf):
    h, w = frames[0].shape[:2]
    cmd = [FFMPEG, '-y', '-loglevel', 'error',
           '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{w}x{h}', '-r', f'{fps:.4f}', '-i', '-',
           '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', str(crf), '-preset', 'medium', path]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(np.ascontiguousarray(f).tobytes())
    p.stdin.close()
    if p.wait() != 0:
        raise RuntimeError('ffmpeg failed')


def process(fa, name, src, args):
    frames, fps = read_frames(src, args.stride, args.keep_scale)
    if len(frames) < 10:
        raise RuntimeError(f'only {len(frames)} frames')
    box = face_box(fa, frames, args.n_det, args.det_scale)
    if box is None:
        raise RuntimeError('face not found')
    cx, cy, s = box
    side = args.scale * s
    cy = cy - args.shift * s  # landmarks start at the brows; move the center up to include forehead/hair
    # keep the crop inside the frame: padding (edge replicate) leaves streaks the model would learn
    H, W = frames[0].shape[:2]
    clamped = side > min(W, H)
    side = min(side, W, H)
    cx = float(np.clip(cx, side / 2, W - side / 2))
    cy = float(np.clip(cy, side / 2, H - side / 2))
    crops = [cv2.resize(crop_square(f, cx, cy, side), (args.size, args.size), interpolation=cv2.INTER_AREA)
             for f in frames]
    info = dict(name=name, n_frames=len(crops), fps=round(fps, 3), clamped=clamped,
                box=[round(v / args.keep_scale, 1) for v in (cx, cy, side)])  # in original pixels
    return crops, fps, info


def main(args):
    jobs = list_jobs(args.src_root, SEQS, args.cams, args.subjects)
    jobs = jobs[args.shard_id::args.num_shards]
    print(f'shard {args.shard_id}/{args.num_shards}: {len(jobs)} videos', flush=True)

    lt = getattr(face_alignment.LandmarksType, 'TWO_D', None) or getattr(face_alignment.LandmarksType, '_2D')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    fa = face_alignment.FaceAlignment(lt, flip_input=False, device=device)

    if args.preview:
        # first cropped frame of each job in one grid, to check scale/shift before the full run
        tiles = []
        for name, src in jobs[:args.preview_n]:
            try:
                crops, _, info = process(fa, name, src, args)
                t = cv2.resize(crops[len(crops) // 2], (256, 256))
                cv2.putText(t, name, (4, 14), 0, 0.4, (0, 0, 255), 1)
                tiles.append(t)
                print(info, flush=True)
            except Exception as e:
                print('ERR', name, e, flush=True)
        tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % 5)
        grid = np.concatenate([np.concatenate(tiles[i:i + 5], 1) for i in range(0, len(tiles), 5)], 0)
        out = osp.join(osp.dirname(args.out_dir.rstrip('/')), 'preview.jpg')
        os.makedirs(osp.dirname(out), exist_ok=True)
        cv2.imwrite(out, grid)
        print('saved', out)
        return

    os.makedirs(args.out_dir, exist_ok=True)
    log_dir = osp.join(osp.dirname(args.out_dir.rstrip('/')), 'logs')
    os.makedirs(log_dir, exist_ok=True)
    with open(osp.join(log_dir, f'crop_shard_{args.shard_id:04d}.jsonl'), 'a') as log:
        for i, (name, src) in enumerate(jobs):
            out = osp.join(args.out_dir, name + '.mp4')
            if osp.exists(out):
                continue
            part = out[:-4] + '.part.mp4'
            try:
                crops, fps, info = process(fa, name, src, args)
                write_video(crops, part, fps, args.crf)
                os.replace(part, out)
                log.write(json.dumps(dict(status='ok', **info)) + '\n')
            except Exception as e:
                log.write(json.dumps(dict(status='err', name=name, err=f'{type(e).__name__}: {e}')) + '\n')
                traceback.print_exc()
                if osp.exists(part):
                    os.remove(part)
            log.flush()
            if i % 20 == 0:
                print(f'[{i}/{len(jobs)}] {name}', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--src_root', required=True)
    p.add_argument('--out_dir', required=True, help='e.g. .../nersemble_512/videos')
    p.add_argument('--cams', nargs='+', default=CAMS)
    p.add_argument('--subjects', nargs='*', default=None, help='only these subject ids (for testing)')
    p.add_argument('--stride', type=int, default=3, help='73 fps / 3 = 24.3 fps')
    p.add_argument('--size', type=int, default=512)
    p.add_argument('--scale', type=float, default=2.0, help='crop side = scale * landmark box size')
    p.add_argument('--shift', type=float, default=0.15, help='move crop center up by shift * landmark box size')
    p.add_argument('--keep_scale', type=float, default=0.5, help='frames are kept at this scale in memory')
    p.add_argument('--det_scale', type=float, default=0.5, help='extra downscale for landmark detection')
    p.add_argument('--n_det', type=int, default=8, help='frames used for the crop box')
    p.add_argument('--crf', type=int, default=15)
    p.add_argument('--num_shards', type=int, default=1)
    p.add_argument('--shard_id', type=int, default=0)
    p.add_argument('--preview', action='store_true')
    p.add_argument('--preview_n', type=int, default=20)
    main(p.parse_args())