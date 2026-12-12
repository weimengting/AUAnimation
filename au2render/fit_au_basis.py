"""
Fit a per-AU FLAME expression basis on DISFA.

Model (per frame, relative to the subject's neutral state):
    d_exp ~= sum_i f_i(a_i) * B_i  +  sum_{(i,j) in pairs} f_i(a_i) f_j(a_j) * C_ij
    d_jaw ~= sum_{i in JAW_AUS} f_i(a_i) * Bj_i
  - B_i   : direction of AU i in FLAME expression space (50-d)
  - f_i   : monotone intensity response, f_i(0)=0, f_i(5)=1 (piecewise linear over 0..5)
  - region prior: the vertex displacement of B_i is penalised outside the
    anatomical region of AU i (upper / mid / lower face, defined from FLAME landmarks)

Inputs
  --deca_dir   one <subject>.npz per DISFA subject (e.g. SN001.npz) with
               exp   (N, >=50)  FLAME expression params
               pose  (N, 6)     [global(3), jaw(3)] axis-angle
               valid (N,)       optional, False where DECA failed
               frames (N,)      optional frame indices (else row k = frame k+1)
  --label_dir  SNxxx.csv per subject (columns Frames, au1, ...): original DISFA labels
               or the output of relabel_disfa_geometry.py (labels/)
  --flame_path FLAME generic_model.pkl (needs chumpy to unpickle -> run in the DECA env)
  --lmk_path   DECA data/landmark_embedding.npy
  --mask_path  optional FLAME_masks.pkl; without it the face region is taken from the landmarks
  --deca_root  optional; if given, meshes are exported with DECA's FLAME layer (includes jaw)
"""
import os
import os.path as osp
import sys
import csv
import json
import pickle
import argparse

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

AUS = [1, 2, 4, 5, 6, 9, 12, 15, 17, 20, 25, 26]
# U = upper face (brows, eyes, forehead), M = mid face (cheeks, nose), L = lower face (mouth, chin)
AU_REGIONS = {1: 'U', 2: 'U', 4: 'U', 5: 'U', 6: 'UM', 9: 'UM',
              12: 'ML', 15: 'ML', 17: 'L', 20: 'ML', 25: 'L', 26: 'L'}
JAW_AUS = {25, 26}
# local mode: anatomical anchors (68-landmark indices) and spread (m) per AU; vertex displacement
# of an AU's basis is penalised by 1 - exp(-d^2 / 2 sigma^2), d = distance to the nearest anchor.
# Needed to separate AUs that co-occur in DISFA (1/2, 6/12, 15/17).
AU_ANCHORS = {
    1: ([20, 21, 22, 23], 0.015),                    # inner brows
    2: ([17, 18, 25, 26], 0.015),                    # outer brows
    4: ([19, 20, 21, 22, 23, 24, 27], 0.015),        # brows + glabella
    5: ([37, 38, 43, 44], 0.010),                    # upper lids
    6: ([40, 41, 46, 47, 2, 14], 0.020),             # lower lids + cheeks
    9: ([27, 28, 29, 30, 31, 33, 35], 0.015),        # nose
    12: ([48, 54, 3, 13], 0.025),                    # lip corners + cheeks
    15: ([48, 54, 59, 55], 0.015),                   # lip corners and below
    17: ([57, 58, 56, 7, 8, 9], 0.015),              # lower lip centre + chin
    20: ([48, 54, 4, 12], 0.020),                    # lip corners + lateral
    25: (list(range(48, 68)), 0.015),                # lips
    26: (list(range(48, 68)) + list(range(5, 12)), 0.025),  # lower face
}
# exclusion zones: landmarks an AU must NOT move (strong penalty, small radius). Separates AUs that
# always co-occur in DISFA, which the data alone cannot split (1/2, 6/12, 15/17).
MOUTH = [48, 54, 57, 8]                  # lip corners, lower lip, chin
AU_EXCLUDE = {
    1: [17, 18, 25, 26] + MOUTH,         # outer brows -> AU2; mouth (surprise co-occurs with AU26)
    2: [20, 21, 22, 23] + MOUTH,         # inner brows -> AU1
    4: MOUTH,
    5: MOUTH,
    6: [48, 54, 51, 57],                 # lip corners / lips -> AU12
    12: [40, 41, 46, 47],                # lower lids -> AU6
    15: [57, 58, 56, 7, 8, 9],           # lower lip centre + chin -> AU17
    17: [48, 54],                        # lip corners -> AU15
}


# ----------------------------------------------------------------------------- data

def load_au_labels(label_dir, subj):
    """<label_dir>/<subj>.csv with columns Frames, au1, au2, ... (original DISFA csv or relabelled).
    Returns frame indices (M,) and intensities (M, 12)."""
    frames, rows = [], []
    with open(osp.join(label_dir, f'{subj}.csv'), newline='') as f:
        for r in csv.DictReader(f):
            frames.append(int(r['Frames']))
            rows.append([float(r[f'au{a}']) for a in AUS])
    return np.array(frames), np.array(rows, np.float32)


def load_subject(args, subj):
    d = np.load(osp.join(args.deca_dir, f'{subj}.npz'))
    exp = d['exp'][:, :args.n_exp].astype(np.float32)
    jaw = d['pose'][:, 3:6].astype(np.float32)
    valid = d['valid'].astype(bool) if 'valid' in d.files else np.ones(len(exp), bool)
    # frame index of each row; without 'frames', row k is assumed to be DISFA frame k+1
    frames = d['frames'] if 'frames' in d.files else np.arange(1, len(exp) + 1)
    lab_frames, lab = load_au_labels(args.label_dir, subj)

    lab_map = {f: k for k, f in enumerate(lab_frames.tolist())}
    rows = [k for k, f in enumerate(frames.tolist()) if f in lab_map]
    if not rows:
        raise ValueError(f'{subj}: no overlap between image frame indices and label frames '
                         f'(images {frames[:3]}..., labels {lab_frames[:3]}...)')
    exp, jaw, valid = exp[rows], jaw[rows], valid[rows]
    au = lab[[lab_map[f] for f in frames[rows].tolist()]]
    valid = valid & np.isfinite(au).all(1)  # relabelled csv marks excluded frames as nan
    au = np.nan_to_num(au)
    n = len(rows)

    # neutral = mean of frames with all AUs at 0
    neu = valid & (au.sum(1) == 0)
    if neu.sum() < 10:
        order = np.argsort(au.sum(1) + (~valid) * 1e6)[:50]
        neu = np.zeros(n, bool)
        neu[order] = True
    exp_n, jaw_n = exp[neu].mean(0), jaw[neu].mean(0)

    return dict(
        d_exp=exp[valid] - exp_n,
        d_jaw=jaw[valid] - jaw_n,
        au=au[valid].astype(np.float32),
        n_neutral=int(neu.sum()),
    )


def collect(args, subjects):
    parts = [load_subject(args, s) for s in subjects]
    for s, p in zip(subjects, parts):
        print(f'  {s}: {len(p["au"])} frames, {p["n_neutral"]} neutral')
    return {k: torch.from_numpy(np.concatenate([p[k] for p in parts])) for k in ['d_exp', 'd_jaw', 'au']}


# ----------------------------------------------------------------------------- FLAME / regions

def load_flame(flame_path, n_exp):
    with open(flame_path, 'rb') as f:
        m = pickle.load(f, encoding='latin1')
    v = np.array(m['v_template'], np.float32)
    faces = np.array(m['f'], np.int64)
    E = np.array(m['shapedirs'], np.float32)[:, :, 300:300 + n_exp]  # (V, 3, n_exp)
    return v, faces, E


def build_exclude_weights(v, lmk, sigma=0.006):
    """Per-AU, per-vertex weight in [0, 1]: 1 at landmarks the AU must not move."""
    ex = np.zeros((len(AUS), len(v)), np.float32)
    for i, au in enumerate(AUS):
        if au in AU_EXCLUDE:
            d = np.linalg.norm(v[:, None] - lmk[AU_EXCLUDE[au]][None], axis=-1).min(1)
            ex[i] = np.exp(-d ** 2 / (2 * sigma ** 2))
    return ex


def build_out_weights(v, faces, lmk_path, mask_path=None, margin=0.005, soft=0.003, face_radius=0.025,
                      mode='local'):
    """Per-AU, per-vertex weight in [0, 1]: 1 = outside the AU's region (penalised)."""
    lm = np.load(lmk_path, allow_pickle=True, encoding='latin1')[()]
    fidx = np.asarray(lm['full_lmk_faces_idx']).reshape(-1).astype(np.int64)
    bary = np.asarray(lm['full_lmk_bary_coords']).reshape(-1, 3)
    lmk = (v[faces[fidx]] * bary[:, :, None]).sum(1)  # (68, 3)

    if mask_path:
        with open(mask_path, 'rb') as f:
            masks = pickle.load(f, encoding='latin1')
        face_idx = np.asarray(masks['face']).astype(np.int64)
    else:
        # no FLAME_masks.pkl: face = vertices within face_radius of any of the 68 landmarks
        d = np.linalg.norm(v[:, None] - lmk[None], axis=-1).min(1)
        face_idx = np.where(d < face_radius)[0]
        print(f'face region from landmarks: {len(face_idx)} / {len(v)} vertices')

    out_w = np.ones((len(AUS), len(v)), np.float32)
    if mode == 'local':
        for i, au in enumerate(AUS):
            idx, sigma = AU_ANCHORS[au]
            d = np.linalg.norm(v[:, None] - lmk[idx][None], axis=-1).min(1)
            out_w[i] = 1.0 - np.exp(-d ** 2 / (2 * sigma ** 2))
        return out_w, face_idx, lmk

    y = v[:, 1]
    y_eye_low = lmk[[40, 41, 46, 47], 1].mean()
    y_nose_low = lmk[33, 1]
    y_mouth_top = lmk[51, 1]
    sig = lambda x: 1.0 / (1.0 + np.exp(-x / soft))

    member = {
        'U': sig(y - (y_eye_low - margin)),
        'M': sig(y - (y_mouth_top - margin)) * sig((y_eye_low + margin) - y),
        'L': sig((y_nose_low + margin) - y),
    }
    for i, au in enumerate(AUS):
        inside = np.max([member[r] for r in AU_REGIONS[au]], 0)
        out_w[i] = 1.0 - inside
    return out_w, face_idx, lmk


# ----------------------------------------------------------------------------- model

class AUBasis(nn.Module):
    def __init__(self, n_exp=50, pairs=()):
        super().__init__()
        n_au = len(AUS)
        self.B = nn.Parameter(torch.zeros(n_au, n_exp))
        self.Bj = nn.Parameter(torch.zeros(n_au, 3))
        self.register_buffer('jaw_mask', torch.tensor([float(a in JAW_AUS) for a in AUS])[:, None])
        self.w = nn.Parameter(torch.zeros(n_au, 5))  # increments for levels 1..5
        self.pairs = [(AUS.index(i), AUS.index(j)) for i, j in pairs]
        self.C = nn.Parameter(torch.zeros(len(self.pairs), n_exp))

    def table(self):
        t = torch.cumsum(F.softplus(self.w), 1)
        t = t / t[:, -1:]
        return torch.cat([torch.zeros_like(t[:, :1]), t], 1)  # (12, 6), f(0)=0, f(5)=1

    def response(self, a):
        a = a.clamp(0, 5)
        lo = a.floor().long().clamp(max=4)
        frac = a - lo
        tab = self.table()
        idx = torch.arange(len(AUS), device=a.device)[None].expand_as(lo)
        return tab[idx, lo] * (1 - frac) + tab[idx, lo + 1] * frac

    def forward(self, a):
        f = self.response(a)
        d_exp = f @ self.B
        for k, (i, j) in enumerate(self.pairs):
            d_exp = d_exp + (f[:, i] * f[:, j])[:, None] * self.C[k]
        d_jaw = f @ (self.Bj * self.jaw_mask)
        return d_exp, d_jaw


# ----------------------------------------------------------------------------- train / eval

@torch.no_grad()
def solve_basis(model, au, d_exp, E_face, E_all, out_w, w_region, ridge=1e-6):
    """Exact minimiser of rec + w_region * region over B (and C) with the response f fixed.
    rec    = mean_{n,d} ((F B - Y) E_face^T)^2
    region = mean_{i,v} out_w[i,v] * |B_i E_v^T|^2
    """
    f = model.response(au)
    cols = [f] + [(f[:, i] * f[:, j])[:, None] for i, j in model.pairs]
    F_ = torch.cat(cols, 1).double()                      # (N, K)
    N, K = F_.shape
    n_au, n_exp = model.B.shape
    D, V = E_face.shape[0], E_all.shape[0] // 3
    G = (E_face.T @ E_face).double()                      # (n_exp, n_exp)
    A = torch.kron(F_.T @ F_, G)                          # (K*n_exp, K*n_exp)
    rhs = ((F_.T @ d_exp.double()) @ G).reshape(-1)
    lam = w_region * N * D / (n_au * V)
    w3 = out_w.repeat_interleave(3, dim=1).double()       # (n_au, V*3)
    Ea = E_all.double()
    for i in range(n_au):
        R = Ea.T @ (w3[i][:, None] * Ea)
        s = slice(i * n_exp, (i + 1) * n_exp)
        A[s, s] += lam * R
    A += ridge * torch.trace(A) / A.shape[0] * torch.eye(A.shape[0], dtype=A.dtype, device=A.device)
    sol = torch.linalg.solve(A, rhs).reshape(K, n_exp).float()
    model.B.data = sol[:n_au]
    if model.pairs:
        model.C.data = sol[n_au:]


def vertex_err(diff, E_face, bs=4096):
    """Mean per-vertex L2 error (mm) of exp-space differences."""
    errs = []
    for k in range(0, len(diff), bs):
        d = diff[k:k + bs] @ E_face.T
        errs.append(d.view(len(d), -1, 3).norm(dim=-1).mean(1))
    return torch.cat(errs)


@torch.no_grad()
def evaluate(model, data, E_face, device):
    au = data['au'].to(device)
    d_exp = data['d_exp'].to(device)
    d_jaw = data['d_jaw'].to(device)
    p_exp, p_jaw = model(au)
    err = vertex_err(p_exp - d_exp, E_face)
    base = vertex_err(d_exp, E_face)  # predicting "neutral"
    res = {'all': dict(err_mm=err.mean().item(), neutral_baseline_mm=base.mean().item(),
                       jaw_err_deg=float(np.degrees((p_jaw - d_jaw).norm(dim=-1).mean().item())))}
    for i, a in enumerate(AUS):
        sel = au[:, i] >= 2
        if sel.any():
            res[f'AU{a}'] = dict(n=int(sel.sum()), err_mm=err[sel].mean().item(),
                                 neutral_baseline_mm=base[sel].mean().item())
    return res


def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(args.out_dir, exist_ok=True)

    subjects = sorted(osp.splitext(f)[0] for f in os.listdir(args.label_dir) if f.endswith('.csv')
                      and osp.isfile(osp.join(args.deca_dir, osp.splitext(f)[0] + '.npz')))
    val_subj = [s for s in subjects if s in args.val_subjects]
    tr_subj = [s for s in subjects if s not in val_subj]
    print(f'train subjects: {len(tr_subj)}, val subjects: {len(val_subj)}')
    tr = collect(args, tr_subj)
    va = collect(args, val_subj) if val_subj else None

    v, faces, E = load_flame(args.flame_path, args.n_exp)
    out_w, face_idx, lmk = build_out_weights(v, faces, args.lmk_path, args.mask_path, mode=args.region_mode)
    # combined per-vertex penalty: soft region prior + strong exclusion zones
    out_w = args.w_region * out_w + args.w_exclude * build_exclude_weights(v, lmk)
    E_mm = torch.from_numpy(E * 1000.0).to(device)                    # (V, 3, n_exp), mm
    E_face = E_mm[face_idx].reshape(-1, args.n_exp)                     # (Vf*3, n_exp)
    E_all = E_mm.reshape(-1, args.n_exp)                                # (V*3, n_exp)
    out_w = torch.from_numpy(out_w).to(device)                          # (12, V)

    pairs = [tuple(int(x) for x in p.split('-')) for p in args.pairs] if args.pairs else []
    model = AUBasis(args.n_exp, pairs).to(device)

    n = len(tr['au'])
    au_all, exp_all, jaw_all = tr['au'].to(device), tr['d_exp'].to(device), tr['d_jaw'].to(device)

    # init: exact B (with region prior) for the initial (linear) response, least-squares jaw
    X = tr['au'] / 5.0
    model.Bj.data = torch.linalg.lstsq(X, tr['d_jaw']).solution.to(device)
    solve_basis(model, au_all, exp_all, E_face, E_all, out_w, 1.0)

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    for ep in range(args.epochs):
        perm = torch.randperm(n, device=device)
        tot = tot_rec = tot_reg = 0.0
        for k in range(0, n, args.batch_size):
            idx = perm[k:k + args.batch_size]
            p_exp, p_jaw = model(au_all[idx])
            rec = ((p_exp - exp_all[idx]) @ E_face.T).pow(2).mean()
            jaw = (p_jaw - jaw_all[idx]).pow(2).mean()
            disp = (model.B @ E_all.T).view(len(AUS), -1, 3).pow(2).sum(-1)   # (12, V)
            region = (out_w * disp).mean()
            loss = rec + args.w_jaw * jaw + region
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
            tot_rec += rec.item() * len(idx)
            tot_reg += region.item() * len(idx)
        if (ep + 1) % args.log_every == 0 or ep == 0:
            msg = f'epoch {ep + 1}: loss {tot / n:.4f} (rec {tot_rec / n:.4f}, region {tot_reg / n:.4f})'
            if va is not None:
                r = evaluate(model, va, E_face, device)['all']
                msg += f' | val err {r["err_mm"]:.3f} mm (neutral {r["neutral_baseline_mm"]:.3f}), jaw {r["jaw_err_deg"]:.2f} deg'
            print(msg)

    # final: exact B for the learned response curves
    solve_basis(model, au_all, exp_all, E_face, E_all, out_w, 1.0)
    if va is not None:
        r = evaluate(model, va, E_face, device)['all']
        print(f'after exact solve | val err {r["err_mm"]:.3f} mm (neutral {r["neutral_baseline_mm"]:.3f})')

    ckpt = dict(aus=AUS, B=model.B.detach().cpu(), Bj=(model.Bj * model.jaw_mask).detach().cpu(),
                table=model.table().detach().cpu(), pairs=pairs, C=model.C.detach().cpu(), n_exp=args.n_exp)
    torch.save(ckpt, osp.join(args.out_dir, 'au_basis.pt'))

    report = {'train': evaluate(model, tr, E_face, device)}
    if va is not None:
        report['val'] = evaluate(model, va, E_face, device)
    with open(osp.join(args.out_dir, 'report.json'), 'w') as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report.get('val', report['train'])['all'], indent=2))

    export_meshes(model, args, v, faces, E, device)


# ----------------------------------------------------------------------------- export / inference

def write_obj(path, verts, faces):
    with open(path, 'w') as f:
        for p in verts:
            f.write(f'v {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}\n')
        for t in faces + 1:
            f.write(f'f {t[0]} {t[1]} {t[2]}\n')


@torch.no_grad()
def export_meshes(model, args, v, faces, E, device):
    out = osp.join(args.out_dir, 'meshes')
    os.makedirs(out, exist_ok=True)

    flame = None
    if args.deca_root:
        sys.path.insert(0, args.deca_root)
        from decalib.models.FLAME import FLAME
        from decalib.utils.config import cfg as deca_cfg
        flame = FLAME(deca_cfg.model).to(device)

    def mesh(d_exp, d_jaw):
        if flame is None:  # linear expression only, no jaw rotation
            return v + (E @ d_exp[0].cpu().numpy())
        exp = torch.zeros(1, deca_cfg.model.n_exp, device=device)
        exp[:, :args.n_exp] = d_exp
        pose = torch.cat([torch.zeros(1, 3, device=device), d_jaw], 1)
        shape = torch.zeros(1, deca_cfg.model.n_shape, device=device)
        return flame(shape_params=shape, expression_params=exp, pose_params=pose)[0][0].cpu().numpy()

    zero = torch.zeros(1, len(AUS), device=device)
    write_obj(osp.join(out, 'neutral.obj'), mesh(*model(zero)), faces)
    for i, au in enumerate(AUS):
        for lvl in args.export_levels:
            a = zero.clone()
            a[0, i] = lvl
            write_obj(osp.join(out, f'AU{au:02d}_{lvl}.obj'), mesh(*model(a)), faces)
    print(f'meshes written to {out}')


def au_to_flame(ckpt, au_vec, exp_neutral=None, jaw_neutral=None):
    """au_vec: (12,) intensities in [0, 5], ordered as ckpt['aus'].
    Returns FLAME exp (n_exp,) and jaw pose (3,) = neutral + AU offsets."""
    m = AUBasis(ckpt['n_exp'], ckpt['pairs'])  # pairs are stored as AU numbers, e.g. (6, 12)
    m.B.data, m.Bj.data, m.C.data = ckpt['B'], ckpt['Bj'], ckpt['C']
    t = ckpt['table'][:, 1:]
    inc = torch.diff(torch.cat([torch.zeros_like(t[:, :1]), t], 1), dim=1).clamp_min(1e-6)
    m.w.data = torch.log(torch.expm1(inc))  # inverse softplus
    with torch.no_grad():
        d_exp, d_jaw = m(torch.as_tensor(au_vec, dtype=torch.float32)[None])
    exp = d_exp[0] + (0 if exp_neutral is None else torch.as_tensor(exp_neutral))
    jaw = d_jaw[0] + (0 if jaw_neutral is None else torch.as_tensor(jaw_neutral))
    return exp, jaw


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--deca_dir', required=True)
    p.add_argument('--label_dir', required=True)
    p.add_argument('--flame_path', required=True)
    p.add_argument('--lmk_path', required=True)
    p.add_argument('--mask_path', default=None, help='FLAME_masks.pkl (optional; else face region from landmarks)')
    p.add_argument('--deca_root', default=None)
    p.add_argument('--out_dir', default='au_basis_out')
    p.add_argument('--n_exp', type=int, default=50)
    p.add_argument('--val_subjects', nargs='*', default=['SN028', 'SN029', 'SN030', 'SN031', 'SN032'])
    p.add_argument('--pairs', nargs='*', default=[], help='interaction terms, e.g. 6-12 1-2')
    p.add_argument('--epochs', type=int, default=60)
    p.add_argument('--batch_size', type=int, default=4096)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--w_jaw', type=float, default=100.0)
    p.add_argument('--w_region', type=float, default=0.03, help='soft per-AU region prior')
    p.add_argument('--w_exclude', type=float, default=3.0, help='exclusion zones (AU_EXCLUDE); 0 = off')
    p.add_argument('--region_mode', default='local', choices=['local', 'coarse'],
                   help='local: per-AU anatomical anchors (AU_ANCHORS); coarse: upper / mid / lower face')
    p.add_argument('--log_every', type=int, default=5)
    p.add_argument('--export_levels', type=int, nargs='*', default=[2, 5])
    main(p.parse_args())