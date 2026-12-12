import os
import sys
import argparse
import shutil
import subprocess
import tempfile
import traceback

import cv2
import numpy as np
import torch
import imageio_ffmpeg  # pip install imageio-ffmpeg (bundles an ffmpeg binary)

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
from deca_env import get_render  # builds DECA + SMIRK from $DECA_ROOT

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()


def to_uint8(t):
    # t: (C, H, W) in [0, 1], same conversion as torchvision save_image
    if t.shape[0] == 1:
        t = t.repeat(3, 1, 1)
    return (t.clamp(0, 1) * 255 + 0.5).to(torch.uint8).permute(1, 2, 0).cpu().numpy()


def open_writer(path, w, h, fps, crf):
    cmd = [
        FFMPEG, "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", f"{fps}",
        "-i", "-",
        "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
        "-c:v", "libx264rgb", "-crf", str(crf), "-preset", "medium",
        path,
    ]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def process_video(video_path, out_root, maps, tmp_root, crf, stride):
    name = os.path.splitext(os.path.basename(video_path))[0]
    final_paths = {m: os.path.join(out_root, m, name + ".mp4") for m in maps}
    if all(os.path.exists(p) for p in final_paths.values()):
        return "skip", 0, 0
    part_paths = {m: p[:-4] + ".part.mp4" for m, p in final_paths.items()}

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    fps = fps / stride
    frame_dir = tempfile.mkdtemp(dir=tmp_root)
    writers = {}
    n_frames, n_fail, idx = 0, 0, -1
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            idx += 1
            if idx % stride != 0:
                continue
            h, w = frame.shape[:2]
            if not writers:
                writers = {m: open_writer(part_paths[m], w, h, fps, crf) for m in maps}

            fp = os.path.join(frame_dir, f"{idx:06d}.jpg")
            cv2.imwrite(fp, frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            try:
                with torch.no_grad():
                    batch = get_render(fp)
                arrs = {m: to_uint8(batch[m][0]) for m in maps}
            except Exception:
                n_fail += 1
                arrs = {m: np.zeros((h, w, 3), dtype=np.uint8) for m in maps}
            os.remove(fp)

            for m in maps:
                a = arrs[m]
                if a.shape[:2] != (h, w):
                    a = cv2.resize(a, (w, h))
                writers[m].stdin.write(np.ascontiguousarray(a).tobytes())
            n_frames += 1
    finally:
        cap.release()
        shutil.rmtree(frame_dir, ignore_errors=True)
        for p in writers.values():
            p.stdin.close()
            p.wait()

    if n_frames == 0:
        raise RuntimeError("no frames decoded")
    for m in maps:
        if writers[m].returncode != 0:
            raise RuntimeError(f"ffmpeg failed for {m}")
        os.replace(part_paths[m], final_paths[m])
    return "done", n_frames, n_fail


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video_dir", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--maps", nargs="+", default=["rendered"],
                        help="any of: rendered depth normal albedo")
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--shard_id", type=int, default=0)
    parser.add_argument("--crf", type=int, default=0, help="0 = lossless")
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--tmp_root", default=os.environ.get("TMPDIR", "/tmp"))
    args = parser.parse_args()

    for m in args.maps:
        os.makedirs(os.path.join(args.out_dir, m), exist_ok=True)
    log_dir = os.path.join(args.out_dir, "logs")
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, f"shard_{args.shard_id:04d}.log")

    videos = sorted(f for f in os.listdir(args.video_dir)
                    if f.lower().endswith((".mp4", ".avi", ".mov", ".mkv")))
    videos = videos[args.shard_id::args.num_shards]
    print(f"shard {args.shard_id}/{args.num_shards}: {len(videos)} videos")

    with open(log_path, "a") as log:
        for i, v in enumerate(videos):
            vp = os.path.join(args.video_dir, v)
            try:
                status, n, nf = process_video(vp, args.out_dir, args.maps,
                                              args.tmp_root, args.crf, args.stride)
                if status == "done":
                    log.write(f"OK\t{v}\tframes={n}\tfailed={nf}\n")
            except Exception as e:
                log.write(f"ERR\t{v}\t{type(e).__name__}: {e}\n")
                traceback.print_exc()
            log.flush()
            if i % 50 == 0:
                print(f"[{i}/{len(videos)}] {v}", flush=True)


if __name__ == "__main__":
    main()