"""Build DECA + SMIRK once (imported by extract_render_videos*.py).

DECA_ROOT must point to a DiffusionRig checkout (it contains DECA as decalib/ and its data/ folder) with
au2render/decalib_patch copied over decalib/ (see the README):

    export DECA_ROOT=/path/to/diffusion-rig
"""
import os
import sys

import torch as th

HERE = os.path.dirname(os.path.abspath(__file__))
DECA_ROOT = os.environ.get('DECA_ROOT')
if not DECA_ROOT or not os.path.isdir(os.path.join(DECA_ROOT, 'decalib')):
    raise SystemExit('set DECA_ROOT to the DiffusionRig root (decalib/, data/) with au2render/decalib_patch applied')
if not os.path.exists(os.path.join(DECA_ROOT, 'decalib', 'deca_with_smirk.py')):
    raise SystemExit(f'{DECA_ROOT}/decalib has no deca_with_smirk.py: copy au2render/decalib_patch/* into it')
sys.path.insert(0, DECA_ROOT)
sys.path.insert(0, HERE)

from decalib.deca_with_smirk import DECA                 # noqa: E402
from decalib.utils.config import cfg as deca_cfg         # noqa: E402
from data_utils import get_image_dict                    # noqa: E402

deca_cfg.model.use_tex = True
deca_cfg.model.tex_path = os.path.join(DECA_ROOT, 'data', 'FLAME_texture.npz')
deca_cfg.model.tex_type = 'FLAME'
deca = DECA(config=deca_cfg, device='cuda')


def get_render(source):
    """Single image -> DECA / SMIRK render maps at the image resolution (resized to 512).
    Returns dict of (1, C, H, W) tensors in [0, 1]: rendered, normal, albedo, depth."""
    src_dict = get_image_dict(source, 512, True)
    with th.no_grad():
        src_code = deca.encode(src_dict['image'].unsqueeze(0).to('cuda'), source)
    ffhq_center = deca.decode(src_code, return_ffhq_center=True)

    tform = th.inverse(src_dict['tform'].unsqueeze(0)).transpose(1, 2).to('cuda')
    src_image = src_dict['original_image'].unsqueeze(0).to('cuda')
    src_code['tform'] = tform
    code = {k: v.clone() for k, v in src_code.items()}
    opdict, _ = deca.decode(code, render_orig=True, original_image=src_image, tform=code['tform'],
                            align_ffhq=False, ffhq_center=ffhq_center, imgpath=source)
    return {'rendered': opdict['rendered_images'].detach(),
            'normal': opdict['normal_images'].detach(),
            'albedo': opdict['albedo_images'].detach(),
            'depth': opdict['depth_images'].detach()}
