"""
Same output as extract_render_videos.py (<out_dir>/<map>/<name>.mp4), but temporally smoothed per video
instead of estimating every frame independently:

  pass 0  FAN face box on every frame -> smooth box center/size over time -> fixed crops per frame
  pass 1  DECA/SMIRK encode every frame with the smoothed crop
  pass 2  shape/tex averaged over the clip, pose/cam/light smoothed (sigma_pose),
          expression/jaw lightly smoothed (sigma_exp), then decode + render

--save_codes also writes <out_dir>/codes/<name>.npz: the smoothed codes and the FLAME 68-point landmarks,
one row per render frame, so new guidance maps (lip contours, normals, ...) can be made later without running
the encoders again. --codes_only writes only the .npz (no videos). With the same arguments as the original
run (stride, sigmas) the codes are the ones the existing renders were made from.

    python extract_render_videos_smooth.py --video_dir .../videos --out_dir .../render_videos \
        --maps rendered --num_shards 96 --shard_id $SID
    # codes for videos that are already rendered (same out_dir, existing videos are not touched):
    python extract_render_videos_smooth.py --video_dir .../videos --out_dir .../render_videos \
        --codes_only --num_shards 96 --shard_id $SID
    # test on a few videos:
    python extract_render_videos_smooth.py --video_dir ... --out_dir /tmp/test_render --only 018_EMO-2_222200036

npz contents (T = number of render frames):
  code_<key>   smoothed codes, (T, ...) per frame; shape/tex (constant over the clip) stored once as (1, ...)
  valid        (T,) encoder succeeded on this frame (otherwise its codes are interpolated)
  drawn        (T,) decode/render succeeded (otherwise the render frame is black and its landmarks are NaN)
  lmk2d_raw    (T, 68, 2) opdict['landmarks2d'] as returned by deca.decode
  tform        (T, 3, 3) the tform passed to deca.decode (inverse crop transform, transposed)
  ffhq_center  per-frame ffhq_center from deca.decode(return_ffhq_center=True), if it is a tensor
  crop_size, orig_hw, hw, fps
  -> pixel coordinates in the render frames: lmk_utils.lmk_pixels(np.load(path))
"""
import os
import sys
import argparse
import shutil
import tempfile
import traceback

import cv2
import numpy as np
import torch
from skimage.io import imread
from skimage.transform import resize

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
from deca_env import deca                                 # builds DECA + SMIRK once from $DECA_ROOT
from data_utils import get_image_dict, face_detector      # same module object as deca_env uses
from extract_render_videos import open_writer, to_uint8

MEAN_KEYS = {'shape', 'tex'}            # identity / albedo: constant within a clip
POSE_KEYS = {'cam', 'light'}            # slow: camera and lighting


def gsmooth(x, sigma):
    """Gaussian smoothing along time. x: (T, d)"""
    if sigma <= 0 or len(x) < 3:
        return x
    r = max(1, int(3 * sigma + 0.5))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    xp = np.pad(x, ((r, r), (0, 0)), mode='edge')
    return np.stack([np.convolve(xp[:, j], k, mode='valid') for j in range(x.shape[1])], 1)


def fill_invalid(x, valid):
    """Replace rows of invalid frames by linear interpolation of valid ones. x: (T, d)"""
    if valid.all() or not valid.any():
        return x
    t = np.arange(len(x))
    return np.stack([np.interp(t, t[valid], x[valid, j]) for j in range(x.shape[1])], 1)


def detect_boxes(frame_paths):
    """FAN landmark box per frame, in the 512x512 coordinates get_image_dict uses."""
    boxes, valid = [], []
    for fp in frame_paths:
        im = imread(fp)
        im = (resize(im, (512, 512), anti_aliasing=True) * 255.).astype(np.uint8)
        try:
            bbox, _ = face_detector.run(im)
        except Exception:
            bbox = [0]
        ok = len(bbox) >= 4
        boxes.append(bbox[:4] if ok else [0, 0, 0, 0])
        valid.append(ok)
    return np.array(boxes, dtype=np.float64), np.array(valid)


def smooth_boxes(boxes, valid, sigma):
    l, t, r, b = boxes.T
    cs = np.stack([(l + r) / 2, (t + b) / 2, r - l, b - t], 1)  # center x, center y, width, height
    cs = gsmooth(fill_invalid(cs, valid), sigma)
    cx, cy, w, h = cs.T
    return np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)


def is_code(v):
    """per-frame codes are (1, d) or (1, a, b) (light is (1, 9, 3)); images (1, 3, H, W) etc. are not"""
    return torch.is_tensor(v) and v.dim() in (2, 3) and v.shape[0] == 1 and v.is_floating_point()


def smooth_codes(codes, valid, sigma_pose, sigma_exp):
    """codes: list of dicts of (1, d) tensors -> list of smoothed dicts."""
    out = [dict(c) for c in codes]
    for k, v0 in codes[0].items():
        if not is_code(v0):
            continue
        x = torch.cat([c[k].reshape(1, -1) for c in codes], 0).float().cpu().numpy()  # (T, d)
        x = fill_invalid(x, valid)
        if k in MEAN_KEYS:
            x = np.repeat(x[valid].mean(0, keepdims=True), len(x), 0)
        elif k == 'pose':  # 0:3 global rotation, 3:6 jaw
            x = np.concatenate([gsmooth(x[:, :3], sigma_pose), gsmooth(x[:, 3:], sigma_exp)], 1)
        elif k in POSE_KEYS:
            x = gsmooth(x, sigma_pose)
        else:  # exp and any other per-frame code (eyelids, detail, ...)
            x = gsmooth(x, sigma_exp)
        for i in range(len(out)):
            out[i][k] = torch.from_numpy(x[i:i + 1]).reshape(v0.shape).to(v0.device, v0.dtype)
    return out


def code_arrays(codes):
    """smoothed codes -> {key: (T, ...) float32}; clip-constant keys (shape, tex) stored once as (1, ...)"""
    out = {}
    for k, v0 in codes[0].items():
        if not is_code(v0):
            continue
        if k in MEAN_KEYS:
            out[k] = v0.float().cpu().numpy()
        else:
            out[k] = torch.cat([c[k] for c in codes], 0).float().cpu().numpy()
    return out


def stack_or_nan(rows):
    """list of equal-shape arrays or None -> (T, ...) float32 with NaN rows for None; None if all are None"""
    ref = next((r for r in rows if r is not None), None)
    if ref is None:
        return None
    return np.stack([r if r is not None else np.full_like(ref, np.nan) for r in rows]).astype(np.float32)


def slim_code(c, d, state):
    """Keep a code on CPU for the whole clip. 'images' (1, 3, 224, 224) is dropped when it is just the encoder
    input (rebuilt from get_image_dict in pass 2), otherwise kept as fp16. Memory no longer grows with GPU/HD frames."""
    im = c.get("images")
    if torch.is_tensor(im) and state.get("same") is None:
        ref = d["image"].unsqueeze(0)
        state["same"] = im.shape == ref.shape and torch.allclose(im.float().cpu(), ref.float(), atol=1e-4)
    out = {}
    for k, v in c.items():
        if k == "images" and torch.is_tensor(v):
            if not state.get("same"):
                out[k] = v.detach().half().cpu()
        else:
            out[k] = v.detach().cpu() if torch.is_tensor(v) else v
    return out


def process_video(video_path, out_root, maps, tmp_root, crf, stride, args, log_keys=False):
    name = os.path.splitext(os.path.basename(video_path))[0]
    final_paths = {m: os.path.join(out_root, m, name + ".mp4") for m in maps}
    codes_path = os.path.join(out_root, "codes", name + ".npz") if args.save_codes else None
    targets = list(final_paths.values()) + ([codes_path] if codes_path else [])
    if all(os.path.exists(p) for p in targets):
        return "skip", 0, 0
    part_paths = {m: p[:-4] + ".part.mp4" for m, p in final_paths.items()}

    frame_dir = tempfile.mkdtemp(dir=tmp_root)
    writers = {}
    try:
        # read frames to jpg (same as extract_render_videos.py)
        cap = cv2.VideoCapture(video_path)
        fps = (cap.get(cv2.CAP_PROP_FPS) or 25) / stride
        paths, idx, (h, w) = [], -1, (0, 0)
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            idx += 1
            if idx % stride != 0:
                continue
            h, w = frame.shape[:2]
            fp = os.path.join(frame_dir, f"{idx:06d}.jpg")
            cv2.imwrite(fp, frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            paths.append(fp)
        cap.release()
        if not paths:
            raise RuntimeError("no frames decoded")

        # pass 0: smoothed face boxes, handed to get_image_dict as a 2-point kpt .txt
        boxes, det_ok = detect_boxes(paths)
        if det_ok.any():
            for fp, (l, t, r, b) in zip(paths, smooth_boxes(boxes, det_ok, args.sigma_bbox)):
                np.savetxt(os.path.splitext(fp)[0] + ".txt", np.array([[l, t], [r, b]]))

        # pass 1: encode
        codes, valid, state = [], [], {}
        for fp in paths:
            try:
                d = get_image_dict(fp, 512, True)
                with torch.no_grad():
                    c = deca.encode(d["image"].unsqueeze(0).to("cuda"), fp)
                codes.append(slim_code(c, d, state)); valid.append(True)
            except Exception:
                codes.append(None); valid.append(False)
            d = c = None
        valid = np.array(valid)
        if not valid.any():
            raise RuntimeError("encode failed on all frames")
        first = codes[int(np.argmax(valid))]
        codes = [c if c is not None else first for c in codes]  # placeholders, filled by interpolation
        if log_keys:
            print({k: tuple(v.shape) for k, v in first.items() if torch.is_tensor(v)}, flush=True)
        codes = smooth_codes(codes, valid, args.sigma_pose, args.sigma_exp)
        code_np = code_arrays(codes) if codes_path else None

        # pass 2: decode + render (and collect landmarks for the .npz)
        T = len(paths)
        drawn = np.zeros(T, dtype=bool)
        lmks, tforms, centers, orig_hw = [None] * T, [None] * T, [None] * T, None
        logged = False
        writers = {m: open_writer(part_paths[m], w, h, fps, crf) for m in maps}
        n_fail = 0
        for i, (fp, code, ok) in enumerate(zip(paths, codes, valid)):
            arrs = None
            if ok:
                try:
                    d = get_image_dict(fp, 512, True)  # same crop as pass 1 (kpt .txt is still there)
                    with torch.no_grad():
                        code = {k: (v.to("cuda").float() if k == "images" else v.to("cuda"))
                                if torch.is_tensor(v) else v for k, v in code.items()}
                        if "images" not in code:
                            code["images"] = d["image"].unsqueeze(0).to("cuda")
                        ffhq_center = deca.decode(code, return_ffhq_center=True)
                        code["tform"] = torch.inverse(d["tform"].unsqueeze(0)).transpose(1, 2).to("cuda")
                        opdict, _ = deca.decode(code, render_orig=True,
                                                original_image=d["original_image"].unsqueeze(0).to("cuda"),
                                                tform=code["tform"], align_ffhq=False,
                                                ffhq_center=ffhq_center, imgpath=fp)
                    if maps:
                        batch = {"rendered": opdict["rendered_images"], "normal": opdict["normal_images"],
                                 "albedo": opdict["albedo_images"], "depth": opdict["depth_images"]}
                        arrs = {m: to_uint8(batch[m][0]) for m in maps}
                    drawn[i] = True
                except Exception:
                    traceback.print_exc()
            if drawn[i] and codes_path:
                try:
                    lm = opdict.get("landmarks2d")
                    if torch.is_tensor(lm):
                        lmks[i] = lm[0, :, :2].float().cpu().numpy()
                    tforms[i] = code["tform"][0].float().cpu().numpy()
                    if torch.is_tensor(ffhq_center):
                        centers[i] = ffhq_center.reshape(-1).float().cpu().numpy()
                    if orig_hw is None:
                        orig_hw = tuple(int(s) for s in d["original_image"].shape[-2:])
                    if log_keys and not logged:
                        logged = True
                        print("opdict keys:", sorted(opdict.keys()), flush=True)
                        if lmks[i] is not None:
                            print(f"landmarks2d {tuple(lm.shape)} range x [{lmks[i][:, 0].min():.3f}, "
                                  f"{lmks[i][:, 0].max():.3f}] y [{lmks[i][:, 1].min():.3f}, "
                                  f"{lmks[i][:, 1].max():.3f}], original_image {orig_hw}, video {(h, w)}",
                                  flush=True)
                except Exception:
                    traceback.print_exc()
            if not drawn[i]:
                n_fail += 1
                arrs = {m: np.zeros((h, w, 3), dtype=np.uint8) for m in maps}
            for m in maps:
                a = arrs[m]
                if a.shape[:2] != (h, w):
                    a = cv2.resize(a, (w, h))
                writers[m].stdin.write(np.ascontiguousarray(a).tobytes())
    finally:
        shutil.rmtree(frame_dir, ignore_errors=True)
        for p in writers.values():
            p.stdin.close()
            p.wait()

    for m in maps:
        if writers[m].returncode != 0:
            raise RuntimeError(f"ffmpeg failed for {m}")
        os.replace(part_paths[m], final_paths[m])

    if codes_path:
        arrays = {f"code_{k}": v for k, v in code_np.items()}
        arrays.update(valid=valid, drawn=drawn, fps=np.float32(fps), hw=np.array([h, w]),
                      crop_size=np.int32(getattr(deca, "image_size", 224)),
                      orig_hw=np.array(orig_hw if orig_hw is not None else (h, w)))
        for key, rows in (("lmk2d_raw", lmks), ("tform", tforms), ("ffhq_center", centers)):
            a = stack_or_nan(rows)
            if a is not None:
                arrays[key] = a
        part = codes_path[:-4] + ".part.npz"
        np.savez_compressed(part, **arrays)
        os.replace(part, codes_path)
    return "done", len(paths), n_fail


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video_dir", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--maps", nargs="+", default=["rendered"], help="any of: rendered depth normal albedo")
    parser.add_argument("--save_codes", action="store_true", help="also write <out_dir>/codes/<name>.npz")
    parser.add_argument("--codes_only", action="store_true", help="write only the .npz, no videos")
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--shard_id", type=int, default=0)
    parser.add_argument("--crf", type=int, default=0, help="0 = lossless")
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--tmp_root", default=os.environ.get("TMPDIR", "/tmp"))
    parser.add_argument("--sigma_bbox", type=float, default=2.0, help="frames; face box smoothing")
    parser.add_argument("--sigma_pose", type=float, default=2.0, help="frames; head rotation, camera, light")
    parser.add_argument("--sigma_exp", type=float, default=0.7, help="frames; expression, jaw (keep small for blinks)")
    parser.add_argument("--only", nargs="*", default=None, help="process only these video names (testing)")
    args = parser.parse_args()
    if args.codes_only:
        args.save_codes = True
    maps = [] if args.codes_only else args.maps

    for m in maps:
        os.makedirs(os.path.join(args.out_dir, m), exist_ok=True)
    if args.save_codes:
        os.makedirs(os.path.join(args.out_dir, "codes"), exist_ok=True)
    log_dir = os.path.join(args.out_dir, "logs")
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, f"{'codes_' if args.codes_only else ''}shard_{args.shard_id:04d}.log")

    videos = sorted(f for f in os.listdir(args.video_dir) if f.lower().endswith((".mp4", ".avi", ".mov", ".mkv")))
    if args.only:
        videos = [v for v in videos if os.path.splitext(v)[0] in set(args.only)]
    videos = videos[args.shard_id::args.num_shards]
    print(f"shard {args.shard_id}/{args.num_shards}: {len(videos)} videos", flush=True)

    with open(log_path, "a") as log:
        for i, v in enumerate(videos):
            vp = os.path.join(args.video_dir, v)
            try:
                status, n, nf = process_video(vp, args.out_dir, maps, args.tmp_root, args.crf,
                                              args.stride, args, log_keys=(i == 0))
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