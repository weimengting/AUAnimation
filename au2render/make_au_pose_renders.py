"""
AU sequence -> FLAME render video (step 1 of AU-driven animation; run in the DECA env).

Identity, camera and light come from the input face image (DECA + SMIRK); the AU intensities are turned into
FLAME expression / jaw offsets with the AU basis and added to the input expression (--base_exp input) or to the
FLAME neutral face (--base_exp zero). The head pose is that of the input image, or taken from a pose video.

Writes:
    <out_dir>/render/<name>.mp4                lossless render video (512 x 512 for the usual square input)
    <out_dir>/params/<name>.npz                per-frame au / exp / pose and lmk (T, 68, 2) render pixels
    <out_dir>/render_<parts>/<name>.mp4        with --line_sets: the same render with face contours drawn,
                                               e.g. --line_sets lips+brows+eyes -> render_lips_brows_eyes/
                                               (used by our line-conditioned experiments)
    <out_dir>/render_lips/<name>.mp4           with --lip_lines (= --line_sets lips)
    <out_dir>/depth/<name>.mp4, normal/<name>.mp4   with --maps render depth normal (MagicPortrait conditions;
                                               same 8-bit conversion as torchvision save_image)
--lines_only: no DECA; draw the line sets on an existing <out_dir>/render/<name>.mp4 using params/<name>.npz.

AU sequences: .csv (header row with the AUs used, e.g. "AU6,AU12"), .pt or .npy; see au_io.py.

Settings used for the v2 demo (MagicPortrait):
    export DECA_ROOT=/path/to/diffusion-rig            # with au2render/decalib_patch applied
    python make_au_pose_renders.py --basis <ckpt>/v2/au_basis_clean.pt \
        --image face.png --au ../demo/au_seqs/smile_open.csv --base_exp input \
        --au_gain 1=5 2=8 4=3 5=2.5 6=5 9=5 15=5 17=5 20=3 25=1.5 \
        --maps render depth normal --out_dir out
    head motion from a video (optional): --pose head.mp4 --pose_mode relative --pose_sigma 2 --pose_max_deg 15
Batch: --img_dir (<name>.png) --au_dir (<name>.csv/.pt/.npy) [--pose_dir (<name>.mp4)] instead of --image/--au,
or --list rows.csv (name,image,au[,pose,pose_start]: any image x AU sequence x pose clip per row).
"""
import os
os.environ.setdefault('TORCHDYNAMO_DISABLE', '1')  # face_alignment calls torch.compile; fails without a C compiler
import os.path as osp
import sys
import argparse
import csv
import subprocess
import tempfile

import cv2
import numpy as np
import torch
import torch as th
from tqdm import tqdm

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
from fit_au_basis import au_to_flame
from lmk_utils import lmk_to_pixels, draw_face_lines, parse_parts, lines_dir
from au_io import load_au, SUFFIXES

DISFA_AUS = [1, 2, 4, 5, 6, 9, 12, 15, 17, 20, 25, 26]


def to_uint8(t):
    """(C, H, W) tensor -> HxWx3 uint8, as torchvision save_image (negative normal components clip to 0)."""
    if t.shape[0] == 1:
        t = t.repeat(3, 1, 1)
    return (t.float().clamp(0, 1) * 255 + 0.5).to(torch.uint8).permute(1, 2, 0).cpu().numpy()


def write_video(frames, path, fps):
    """frames: list of HxWx3 uint8 RGB. Lossless, odd sizes padded to even (crop back with [:h, :w])."""
    h, w = frames[0].shape[:2]
    tmp = path[:-4] + '.part.mp4'
    cmd = ['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{w}x{h}',
           '-r', str(fps), '-i', '-', '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2',
           '-c:v', 'libx264rgb', '-crf', '0', tmp]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(np.ascontiguousarray(f).tobytes())
    p.stdin.close()
    if p.wait() != 0:
        raise RuntimeError(f'ffmpeg failed for {path}')
    os.replace(tmp, path)


def read_video_frames(path):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 20
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    return frames, fps


def face_center(deca, code):
    """3D face centre (between the eyes, a little towards the mouth; as DiffusionRig's align_ffhq) in FLAME space."""
    with torch.no_grad():
        _, lm, _ = deca.flame(shape_params=code['shape'], expression_params=code['exp'], pose_params=code['pose'])
    eye = (lm[:, 36:42].mean(1) + lm[:, 42:48].mean(1)) / 2
    mouth = (lm[:, 48] + lm[:, 54]) / 2
    return eye + 0.1 * (mouth - eye)                                              # (1, 3)


def smooth_time(x, sigma):
    """Gaussian smoothing over the first (time) axis of a (T, D) tensor, edges reflected."""
    if sigma <= 0 or len(x) < 3:
        return x
    r = int(3 * sigma)
    k = torch.exp(-0.5 * (torch.arange(-r, r + 1, dtype=torch.float32) / sigma) ** 2)
    k = (k / k.sum()).to(x)
    idx = torch.arange(-r, len(x) + r).abs()
    idx = torch.where(idx >= len(x), 2 * (len(x) - 1) - idx, idx).clamp(0, len(x) - 1)
    xp = x[idx.to(x.device)]                                          # (T + 2r, D)
    return torch.stack([(xp[t:t + 2 * r + 1] * k[:, None]).sum(0) for t in range(len(x))])


def line_sets(args):
    """[('lips',), ('lips', 'brows', 'eyes'), ...] from --lip_lines and --line_sets, without duplicates"""
    sets = [('lips',)] if args.lip_lines else []
    for s in args.line_sets:
        p = parse_parts(s)
        if p and p not in sets:
            sets.append(p)
    return sets


def draw_sets(frames, lmks, sets, name, out_dir, thickness, fps, overwrite=True):
    for parts in sets:
        path = osp.join(out_dir, lines_dir(parts), f'{name}.mp4')
        if osp.exists(path) and not overwrite:
            continue
        os.makedirs(osp.dirname(path), exist_ok=True)
        write_video([draw_face_lines(f, p, parts, thickness) for f, p in zip(frames, lmks)], path, fps)


def lines_only(args, sets):
    """draw the line sets on existing renders, using the landmarks saved in params/<name>.npz"""
    if not sets:
        raise SystemExit('--lines_only needs --lip_lines or --line_sets')
    if args.name or args.image:
        names = [args.name or osp.splitext(osp.basename(args.image))[0]]
    else:
        names = sorted(f[:-4] for f in os.listdir(osp.join(args.out_dir, 'render'))
                       if f.endswith('.mp4') and not f.endswith('.part.mp4'))
    for name in names:
        src = osp.join(args.out_dir, 'render', f'{name}.mp4')
        prm = osp.join(args.out_dir, 'params', f'{name}.npz')
        if not (osp.exists(src) and osp.exists(prm)):
            print(f'[skip] {name}: missing {src} or {prm}')
            continue
        z = np.load(prm)
        if 'lmk' not in z:
            print(f'[skip] {name}: {prm} has no lmk (made by an old make_au_pose_renders.py, render it again)')
            continue
        frames_bgr, fps = read_video_frames(src)
        frames = [np.ascontiguousarray(f[..., ::-1]) for f in frames_bgr]   # lossless render -> exact RGB
        T = min(len(frames), len(z['lmk']))
        if len(frames) != len(z['lmk']):
            print(f'[warn] {name}: {len(frames)} render frames vs {len(z["lmk"])} landmark frames -> using {T}')
        draw_sets(frames[:T], z['lmk'][:T], sets, name, args.out_dir, args.lip_thickness, fps, args.overwrite)
        print(f'{name}: {T} frames -> ' + ', '.join(lines_dir(p) for p in sets))


def main(args):
    sets = line_sets(args)
    if args.lines_only:
        return lines_only(args, sets)
    if not (args.deca_root and args.basis):
        raise SystemExit('--deca_root (or $DECA_ROOT) and --basis are required (except with --lines_only)')
    if not osp.exists(osp.join(args.deca_root, 'decalib', 'deca_with_smirk.py')):
        raise SystemExit(f'{args.deca_root}/decalib has no deca_with_smirk.py: copy au2render/decalib_patch/* into it')
    sys.path.insert(0, args.deca_root)
    from decalib.deca_with_smirk import DECA
    from decalib.utils.config import cfg as deca_cfg
    from data_utils import get_image_dict

    deca_cfg.model.use_tex = True
    deca_cfg.model.tex_path = osp.join(args.deca_root, 'data', 'FLAME_texture.npz')
    deca_cfg.model.tex_type = 'FLAME'
    deca = DECA(config=deca_cfg, device='cuda')

    ck = torch.load(args.basis, map_location='cpu')
    # per-AU geometric gain: scales that AU's FLAME offset directly (not clamped to intensity 5)
    for item in args.au_gain:
        a, g = item.split('=')
        i = list(ck['aus']).index(int(a))
        ck['B'][i] *= float(g)
        ck['Bj'][i] *= float(g)
        print(f'AU{a}: geometric gain x{float(g):g}')
    # load_au returns DISFA order -> order of the AU basis
    perm = [DISFA_AUS.index(int(a)) for a in ck['aus']]

    os.makedirs(osp.join(args.out_dir, 'render'), exist_ok=True)
    extra_maps = [m for m in args.maps if m != 'render']
    for m in extra_maps:
        os.makedirs(osp.join(args.out_dir, m), exist_ok=True)
    os.makedirs(osp.join(args.out_dir, 'params'), exist_ok=True)
    for parts in sets:
        os.makedirs(osp.join(args.out_dir, lines_dir(parts)), exist_ok=True)
    crop_size = getattr(deca, 'image_size', 224)
    au_files = {} if (args.image or args.list) else {osp.splitext(f)[0]: osp.join(args.au_dir, f)
                                                     for f in sorted(os.listdir(args.au_dir)) if f.lower().endswith(SUFFIXES)}
    names = sorted(au_files)

    def encode(path, smirk):
        d = get_image_dict(path, 512, True)
        with th.no_grad():
            code = deca.encode(d['image'].unsqueeze(0).cuda(), path if smirk else None)
        return code, d

    def process(name, img_path, au_path, pose_path, fps=args.fps):
        out_path = osp.join(args.out_dir, 'render', f'{name}.mp4')
        targets = ([out_path] + [osp.join(args.out_dir, lines_dir(p), f'{name}.mp4') for p in sets] +
                   [osp.join(args.out_dir, m, f'{name}.mp4') for m in extra_maps])
        if all(osp.exists(p) for p in targets) and not args.overwrite:
            return
        au = load_au(au_path, args.pt_au_order)[:, perm]

        # identity from the input image
        src_code, src_dict = encode(img_path, smirk=True)
        tform = th.inverse(src_dict['tform'].unsqueeze(0)).transpose(1, 2).cuda()
        src_image = src_dict['original_image'].unsqueeze(0).cuda()
        ffhq_center = deca.decode(src_code, return_ffhq_center=True)

        if pose_path:
            # head pose from the pose video (DECA only, no SMIRK needed)
            pose_frames, fps = read_video_frames(pose_path)
            pose_frames = pose_frames[args.pose_start::args.pose_stride]
            fps = fps / args.pose_stride
            T = min(len(au), len(pose_frames))
            if T < len(au):
                print(f'[warn] {name}: {len(au)} AU frames but only {len(pose_frames)} pose frames '
                      f'(from frame {args.pose_start}, stride {args.pose_stride}) -> using {T}')
            glob = []
            # temporary frames next to the output (/tmp may not be writable on clusters)
            with tempfile.TemporaryDirectory(dir=args.out_dir) as td:
                for t in range(T):
                    p = osp.join(td, f'{t:05d}.png')
                    cv2.imwrite(p, pose_frames[t])
                    code, _ = encode(p, smirk=False)
                    glob.append(code['pose'][:, :3].clone())
            glob = smooth_time(torch.cat(glob), args.pose_sigma)               # (T, 3)
            if args.pose_mode == 'relative':
                rel = glob - glob[:1]
                big = float(rel.norm(dim=1).max())                              # radians
                scale = args.pose_scale
                if args.pose_max_deg > 0 and big * scale > np.radians(args.pose_max_deg):
                    scale = np.radians(args.pose_max_deg) / big
                print(f'{name}: head rotation up to {np.degrees(big):.1f} deg in the pose video, '
                      f'x{scale:.2f} -> {np.degrees(big * scale):.1f} deg')
                glob = src_code['pose'][:, :3] + scale * rel
        else:
            # no pose video: keep the input image's head pose
            T = len(au)
            glob = src_code['pose'][:, :3].repeat(T, 1)

        base_exp = src_code['exp'].clone() if args.base_exp == 'input' else torch.zeros_like(src_code['exp'])
        base_jaw = src_code['pose'][:, 3:].clone() if args.base_exp == 'input' else torch.zeros(1, 3, device='cuda')

        frames, exps, poses, lmks = [], [], [], []
        mframes = {m: [] for m in extra_maps}
        tform_np = tform[0].float().cpu().numpy()[None]
        orig_hw = tuple(src_image.shape[-2:])
        for t in range(T):
            d_exp, d_jaw = au_to_flame(ck, au[t] * args.au_scale)
            code = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in src_code.items()}
            code['exp'] = base_exp + d_exp.cuda()[None, :base_exp.shape[1]]
            code['pose'] = torch.cat([glob[t:t + 1], base_jaw + d_jaw.cuda()[None]], 1)
            code['tform'] = tform
            if pose_path and args.pose_anchor:
                # FLAME rotates the head about the neck, so a turned head also moves across the image; shift the
                # camera so that the face centre stays where it is with the input image's head pose
                ref = dict(code, pose=torch.cat([src_code['pose'][:, :3], code['pose'][:, 3:]], 1))
                code['cam'] = code['cam'].clone()
                code['cam'][:, 1:] += (face_center(deca, ref) - face_center(deca, code))[:, :2]
            with th.no_grad():
                opdict, _ = deca.decode(code, render_orig=True, original_image=src_image, tform=tform,
                                        align_ffhq=False, ffhq_center=ffhq_center, imgpath=img_path)
            r = opdict['rendered_images'][0].clamp(0, 1).permute(1, 2, 0).cpu().numpy()
            frames.append((r * 255).round().astype(np.uint8))
            for m in extra_maps:
                mframes[m].append(to_uint8(opdict[f'{m}_images'][0]))
            exps.append(code['exp'][0].cpu().numpy())
            poses.append(code['pose'][0].cpu().numpy())
            lm = opdict['landmarks2d'][0, :, :2].float().cpu().numpy()[None]
            lmks.append(lmk_to_pixels(lm, tform_np, crop_size, orig_hw, r.shape[:2])[0])

        # framing check (README, "Input images"): eye distance / frame width at frame 0. CelebV-HQ training data:
        # about 0.18 (10-90 %: 0.13-0.23); clearly worse at ~0.32
        l0 = lmks[0]
        if np.isfinite(l0).all():
            iod = float(np.linalg.norm(l0[42:48].mean(0) - l0[36:42].mean(0))) / frames[0].shape[1]
            if iod > 0.25:
                print(f'[warn] {name}: the face is large (eye distance {iod:.2f} of the frame width; training data ~0.18, '
                      f'works up to ~0.25). Expect weaker expressions and artifacts; crop the image with demo/crop_face.py.')
            elif iod < 0.13:
                print(f'[warn] {name}: the face is small (eye distance {iod:.2f} of the frame width; training data ~0.18). '
                      f'Fine details may be lost; crop the image with demo/crop_face.py.')
        write_video(frames, out_path, fps)
        for m in extra_maps:
            write_video(mframes[m], osp.join(args.out_dir, m, f'{name}.mp4'), fps)
        draw_sets(frames, lmks, sets, name, args.out_dir, args.lip_thickness, fps)
        np.savez(osp.join(args.out_dir, 'params', f'{name}.npz'), au=au[:T], exp=np.stack(exps), pose=np.stack(poses),
                 lmk=np.stack(lmks))
        print(f'{name}: {T} frames -> {out_path}')

    if args.image:
        name = args.name or osp.splitext(osp.basename(args.image))[0]
        process(name, args.image, args.au, args.pose)
        return

    if args.list:
        # one row per render: name,image,au[,pose,pose_start]; DECA is loaded once for all rows
        with open(args.list) as f:
            rows = [r for r in csv.DictReader(f) if (r.get('name') or '').strip() and not r['name'].startswith('#')]
        for r in tqdm(rows):
            pose = (r.get('pose') or '').strip() or None
            args.pose_start = int((r.get('pose_start') or '0').strip() or 0)
            try:
                process(r['name'].strip(), r['image'].strip(), r['au'].strip(), pose)
            except Exception as e:                     # keep going: one bad image should not stop a long job
                print(f'[error] {r["name"]}: {e}')
        return

    for name in tqdm(names):
        img_path = osp.join(args.img_dir, f'{name}.png')
        pose_path = osp.join(args.pose_dir, f'{name}.mp4') if args.pose_dir else None
        if not osp.exists(img_path) or (pose_path and not osp.exists(pose_path)):
            print(f'[skip] {name}: missing {img_path}' + (f' or {pose_path}' if pose_path else ''))
            continue
        process(name, img_path, au_files[name], pose_path)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--deca_root', default=os.environ.get('DECA_ROOT'),
                   help='DiffusionRig root (decalib/ with au2render/decalib_patch applied, data/); default $DECA_ROOT')
    p.add_argument('--basis', help='au_basis.pt from fit_au_basis.py; required unless --lines_only')
    p.add_argument('--list', help='list mode: csv with columns name,image,au[,pose,pose_start] (one render per row)')
    p.add_argument('--img_dir', help='batch mode: <name>.png')
    p.add_argument('--au_dir', help='batch mode: <name>.csv / .pt / .npy (au_io.py)')
    p.add_argument('--pose_dir', default=None, help='batch mode: <name>.mp4 head pose videos (optional)')
    p.add_argument('--image', help='single mode: input face image (any format)')
    p.add_argument('--au', help='single mode: AU sequence, .csv / .pt / .npy (see au_io.py)')
    p.add_argument('--pose', default=None, help='single mode: pose video (optional)')
    p.add_argument('--name', default=None, help='single mode: output name (default: image file name)')
    p.add_argument('--fps', type=float, default=20, help='output fps when no pose video is given')
    p.add_argument('--out_dir', required=True)
    p.add_argument('--pt_au_order', nargs=12, default=DISFA_AUS,
                   help='AU number of each column in .pt / .npy files (.csv files name their columns)')
    p.add_argument('--pose_start', type=int, default=0, help='first frame of the pose video to use')
    p.add_argument('--pose_stride', type=int, default=1, help='use every n-th frame of the pose video')
    p.add_argument('--pose_sigma', type=float, default=2.0,
                   help='Gaussian smoothing of the estimated head pose over time, in frames (0 = off)')
    p.add_argument('--pose_scale', type=float, default=1.0,
                   help='relative mode: scales the head rotation taken from the pose video')
    p.add_argument('--pose_max_deg', type=float, default=0,
                   help='relative mode: scale the rotation down so that it never exceeds this many degrees (0 = off)')
    p.add_argument('--no_pose_anchor', dest='pose_anchor', action='store_false',
                   help='with a pose video: let the face move with the head rotation about the neck '
                        '(default: the face centre stays in place)')
    p.add_argument('--pose_mode', default='absolute', choices=['absolute', 'relative'],
                   help='absolute: pose video head pose as is; relative: its change from frame 0, added to the input pose')
    p.add_argument('--base_exp', default='zero', choices=['zero', 'input'],
                   help='expression the AU offsets are added to: FLAME neutral, or the input image expression')
    p.add_argument('--au_scale', type=float, default=1.0,
                   help='multiplies AU intensities; intensities are clamped to 5 by the basis')
    p.add_argument('--au_gain', nargs='*', default=[],
                   help='per-AU geometric gain, e.g. 1=2.5 2=2.5 4=2 (not clamped)')
    p.add_argument('--lip_lines', action='store_true',
                   help='also write <out_dir>/render_lips/ with the lip contours drawn (lmk_utils.draw_lip_lines)')
    p.add_argument('--maps', nargs='*', default=['render'], choices=['render', 'depth', 'normal'],
                   help='condition videos to write; MagicPortrait needs render depth normal')
    p.add_argument('--line_sets', nargs='*', default=[],
                   help="extra line sets, one render directory each, e.g. 'lips+brows+eyes' -> render_lips_brows_eyes/ "
                        "(parts: lips, brows, eyes; --lip_lines is the set 'lips')")
    p.add_argument('--lip_thickness', '--line_thickness', dest='lip_thickness', type=float, default=2.0,
                   help='line width in px at 512 px; must match lip_thickness / line_thickness in the training config')
    p.add_argument('--lines_only', action='store_true',
                   help='no DECA: draw the line sets on the existing render/<name>.mp4 with params/<name>.npz lmk')
    p.add_argument('--overwrite', action='store_true')
    main(p.parse_args())