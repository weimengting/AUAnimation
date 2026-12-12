"""
Clean single AU directions of an AU basis (au_basis.pt from fit_au_basis.py) in FLAME vertex space,
and report how every AU moves the face.

For an AU to clean: its vertex displacement D = E @ B_au (FLAME expression blendshapes, mm, at intensity 5,
gain 1) is turned into a target T that keeps D only inside the AU's region (soft mask around anchor
landmarks, exclusion zones removed) and, if asked, without the vertical component inside the region.
B_au is then re-solved by weighted least squares so that E @ b matches T over the whole head, i.e.
displacement outside the region is pulled towards zero. Everything else in the checkpoint is copied.

Run in the DECA env (the FLAME pkl needs chumpy) from au2render/, with DECA_ROOT set (FLAME model, landmarks):
    python clean_au_basis.py --basis au_basis.pt --report_only               # motion of every AU, no output
    python clean_au_basis.py --basis au_basis.pt --out au_basis_clean.pt     # clean AU6 and AU20 (RULES)
    python clean_au_basis.py --basis au_basis.pt --out ... --aus 20          # only AU20
Then render with make_au_pose_renders.py --basis au_basis_clean.pt.

Report columns (mm at intensity 5, gain 1; FLAME template, linear expression only, jaw rotation ignored):
    brow  = mean dy of 19, 24 (+ up)        uplid / lolid = dy of 37,43 / 41,46
    nose  = |d| at 27-30                    cornr_out / cornr_up = mouth corners 48, 54 outward / up
    up_lip / lo_lip = dy of 51 / 57         chin = dy of 8           contour = |d| at 0-16
    out_rms = rms displacement of vertices outside the AU's region (mask < 0.1)
    flip_x = gain at which the lower inner lip (66) passes the lower outer lip (57) or the upper inner
             lip (62) passes the upper outer lip (51), estimated linearly (inf = never)
"""
import argparse
import os
import json
import os.path as osp

import numpy as np
import torch

from fit_au_basis import AUS, AU_ANCHORS, load_flame

# what to keep for each AU that can be cleaned. Anchors: 68-landmark indices or 'cheekR' / 'cheekL'.
RULES = {
    6: dict(anchors=[40, 41, 46, 47, 'cheekR', 'cheekL'], sigma=0.015,
            exclude=list(range(17, 27)) + [27, 28, 29, 30] + [37, 38, 43, 44] + list(range(48, 68)) + [0, 1, 15, 16],
            vertical='keep'),
    20: dict(anchors=AU_ANCHORS[20][0], sigma=AU_ANCHORS[20][1],
             exclude=[40, 41, 46, 47] + list(range(27, 36)),
             vertical='zero'),
}


def landmarks(v, faces, lmk_path):
    lm = np.load(lmk_path, allow_pickle=True, encoding='latin1')[()]
    fidx = np.asarray(lm['full_lmk_faces_idx']).reshape(-1).astype(np.int64)
    bary = np.asarray(lm['full_lmk_bary_coords']).reshape(-1, 3)
    return (v[faces[fidx]] * bary[:, :, None]).sum(1)  # (68, 3)


def anchor_points(lmk, anchors):
    pts = []
    for a in anchors:
        if a == 'cheekR':      # image-left cheek: between lower lid, mouth corner and jaw line
            pts.append(0.4 * lmk[[40, 41]].mean(0) + 0.3 * lmk[48] + 0.3 * lmk[2])
        elif a == 'cheekL':
            pts.append(0.4 * lmk[[46, 47]].mean(0) + 0.3 * lmk[54] + 0.3 * lmk[14])
        else:
            pts.append(lmk[a])
    return np.stack(pts)


def soft_near(v, pts, sigma):
    d = np.linalg.norm(v[:, None] - pts[None], axis=-1).min(1)
    return np.exp(-d ** 2 / (2 * sigma ** 2))


def lmk_disp(disp, lmk_vid):
    """displacement (68, 3) at the landmarks, via their nearest vertices"""
    return disp[lmk_vid]


def report_row(name, disp, lmk_vid, lmk, mask=None):
    d = lmk_disp(disp, lmk_vid)
    out_l = -d[48, 0] if lmk[48, 0] < lmk[54, 0] else d[48, 0]
    out_r = d[54, 0] if lmk[48, 0] < lmk[54, 0] else -d[54, 0]
    # gaps on the template (m -> mm) and their change per unit gain
    lo_gap, lo_ch = (lmk[66, 1] - lmk[57, 1]) * 1000, d[66, 1] - d[57, 1]
    up_gap, up_ch = (lmk[51, 1] - lmk[62, 1]) * 1000, d[51, 1] - d[62, 1]
    flips = [g / -c for g, c in ((lo_gap, lo_ch), (up_gap, up_ch)) if g > 0 and c < -1e-6]
    r = dict(
        brow=d[[19, 24], 1].mean(), uplid=d[[37, 43], 1].mean(), lolid=d[[41, 46], 1].mean(),
        nose=np.linalg.norm(d[27:31], axis=1).mean(),
        cornr_out=(out_l + out_r) / 2, cornr_up=d[[48, 54], 1].mean(),
        up_lip=d[51, 1], lo_lip=d[57, 1], chin=d[8, 1],
        contour=np.linalg.norm(d[0:17], axis=1).mean(),
        out_rms=float(np.sqrt((np.linalg.norm(disp, axis=1)[mask < 0.1] ** 2).mean())) if mask is not None else float('nan'),
        flip_x=min(flips) if flips else float('inf'),
    )
    print(f'{name:14s} ' + ' '.join(f'{k}={v:6.2f}' for k, v in r.items()))
    return {k: float(v) for k, v in r.items()}


def main(a):
    ck = torch.load(a.basis, map_location='cpu', weights_only=False)
    assert list(ck['aus']) == AUS, ck['aus']
    n_exp = int(ck['n_exp'])
    v, faces, E = load_flame(a.flame_path, n_exp)          # E: (V, 3, n_exp), metres
    E = E.astype(np.float64) * 1000.0                       # mm
    V = len(v)
    lmk = landmarks(v, faces, a.lmk_path)
    lmk_vid = np.linalg.norm(v[:, None] - lmk[None], axis=-1).argmin(0)   # nearest vertex per landmark
    B = ck['B'].double().numpy()
    Ef = E.reshape(V * 3, n_exp)

    report = {}
    print(f'basis {a.basis}: motion at intensity 5, gain 1 (mm)')
    for i, au in enumerate(AUS):
        mask = soft_near(v, anchor_points(lmk, RULES[au]['anchors']), RULES[au]['sigma']) if au in RULES \
            else soft_near(v, lmk[AU_ANCHORS[au][0]], AU_ANCHORS[au][1])
        report[f'AU{au}'] = report_row(f'AU{au}', (E @ B[i]), lmk_vid, lmk, mask)
    if a.report_only:
        return

    aus = a.aus or sorted(RULES)
    newB = B.copy()
    print('\ncleaned:')
    for au in aus:
        if au not in RULES:
            raise SystemExit(f'no cleaning rule for AU{au}; rules exist for {sorted(RULES)}')
        rule, i = RULES[au], AUS.index(au)
        D = E @ B[i]                                                       # (V, 3)
        keep = soft_near(v, anchor_points(lmk, rule['anchors']), rule['sigma'])
        ex = soft_near(v, lmk[rule['exclude']], a.exclude_sigma) if rule['exclude'] else np.zeros(V)
        keep = keep * (1 - ex)
        T = D * keep[:, None]
        if rule['vertical'] == 'zero':
            T[:, 1] = 0.0
        elif rule['vertical'] == 'no_up':
            T[:, 1] = np.minimum(T[:, 1], 0.0)
        w = np.repeat(1.0 + a.w_exclude * ex, 3)                           # (V*3,)
        A = Ef.T @ (w[:, None] * Ef)
        A += a.ridge * np.trace(A) / n_exp * np.eye(n_exp)
        b = np.linalg.solve(A, Ef.T @ (w * T.reshape(-1)))
        fit = np.linalg.norm(Ef @ b - T.reshape(-1)) / max(np.linalg.norm(T), 1e-9)
        newB[i] = b
        r_old = report[f'AU{au}']
        report[f'AU{au}_clean'] = report_row(f'AU{au} clean', (E @ b), lmk_vid, lmk, keep)
        report[f'AU{au}_clean']['fit_residual'] = float(fit)
        print(f'{"":14s} |B| {np.linalg.norm(B[i]):.2f} -> {np.linalg.norm(b):.2f}, target residual {fit:.2f}, '
              f'outside rms {r_old["out_rms"]:.2f} -> {report[f"AU{au}_clean"]["out_rms"]:.2f} mm')

    out = dict(ck)
    out['B'] = torch.from_numpy(newB).float()
    out['cleaned'] = {int(au): dict(RULES[au], anchors=[str(x) for x in RULES[au]['anchors']]) for au in aus}
    torch.save(out, a.out)
    with open(osp.splitext(a.out)[0] + '_report.json', 'w') as f:
        json.dump(report, f, indent=1)
    print(f'\nwrote {a.out} (AU{", AU".join(map(str, aus))} cleaned, other AUs unchanged) and its _report.json')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--basis', required=True, help='au_basis.pt (released: v2/au_basis.pt, before cleaning)')
    p.add_argument('--out', default=None)
    p.add_argument('--aus', type=int, nargs='*', default=None, help=f'AUs to clean (default: {sorted(RULES)})')
    p.add_argument('--flame_path', default=os.path.join(os.environ.get('DECA_ROOT', '..'), 'data', 'generic_model.pkl'))
    p.add_argument('--lmk_path', default=os.path.join(os.environ.get('DECA_ROOT', '..'), 'data', 'landmark_embedding.npy'))
    p.add_argument('--report_only', action='store_true')
    p.add_argument('--exclude_sigma', type=float, default=0.006)
    p.add_argument('--w_exclude', type=float, default=20.0, help='extra weight that pins excluded landmarks')
    p.add_argument('--ridge', type=float, default=1e-6)
    a = p.parse_args()
    if not a.report_only and not a.out:
        p.error('--out is required unless --report_only')
    main(a)
