"""
Step 2 of AU-driven animation (AUAnimation env): animate a face image with FLAME condition videos.

The condition videos come from au2render/make_au_pose_renders.py (AU sequence). The default model is
MagicPortrait (configs/inference/magicportrait.yaml), which uses three conditions per frame: depth, normal and
render (make_au_pose_renders.py --maps render depth normal). Configs with a single condition (e.g. the v1
inference.yaml, guidance_types: ['render']) work the same way.

    # single image: pass the render video; depth/ and normal/ are taken from the same output folder
    python animate_batch.py --config configs/inference/magicportrait.yaml \
        --image face.png --render out/render/smile.mp4 --out_dir out/videos --save_grid
    # batch: every <name>.mp4 found in all <guid_root>/<type>/ folders is paired with <img_dir>/<name>.png
    python animate_batch.py --config configs/inference/magicportrait.yaml \
        --img_dir images --guid_root out --out_dir out/videos [--guid_scale normal=1.2]
    # one-condition config: --render_dir instead of --guid_root
    python animate_batch.py --config configs/inference/inference.yaml \
        --img_dir images --render_dir out/render --out_dir out/videos

The reference image should be the same square face crop that the conditions were made from (512 x 512).
Models are loaded once; the `data:` section of the config is not used.
"""
import os
import os.path as osp
import argparse
import logging

import numpy as np
import torch
from torchvision import transforms
from diffusers import AutoencoderKL, DDIMScheduler
from omegaconf import OmegaConf
from PIL import Image
from decord import VideoReader, cpu
from transformers import CLIPTokenizer, CLIPTextModel

from models.unet_2d_condition import UNet2DConditionModel
from models.unet_3d import UNet3DConditionModel
from models.mutual_self_attention import ReferenceAttentionControl
from models.animation_model import AnimationModel
from inference import inference, setup_guidance_encoder
from utils.video_utils import resize_tensor_frames, save_videos_grid, pil_list_to_tensor


def load_models(cfg):
    weight_dtype = torch.float32
    sched_kwargs = OmegaConf.to_container(cfg.noise_scheduler_kwargs)
    if cfg.enable_zero_snr:
        sched_kwargs.update(rescale_betas_zero_snr=True, timestep_spacing="trailing", prediction_type="v_prediction")
    scheduler = DDIMScheduler(**sched_kwargs)

    vae = AutoencoderKL.from_pretrained(cfg.vae_model_path).to(dtype=weight_dtype, device="cuda")
    denoising_unet = UNet3DConditionModel.from_pretrained_2d(
        cfg.base_model_path, cfg.motion_module_path, subfolder="unet",
        unet_additional_kwargs=cfg.unet_additional_kwargs).to(dtype=weight_dtype, device="cuda")
    reference_unet = UNet2DConditionModel.from_pretrained(cfg.base_model_path, subfolder="unet").to(
        device="cuda", dtype=weight_dtype)
    text_encoder = CLIPTextModel.from_pretrained(cfg.base_model_path, subfolder="text_encoder").to(device="cuda")
    tokenizer = CLIPTokenizer.from_pretrained(cfg.base_model_path, subfolder="tokenizer")
    guidance_encoder_group = setup_guidance_encoder(cfg)

    load = lambda f: torch.load(osp.join(cfg.ckpt_dir, f), map_location="cpu")
    denoising_unet.load_state_dict(load("denoising_unet.pth"), strict=False)
    reference_unet.load_state_dict(load("reference_unet.pth"), strict=False)
    for g, m in guidance_encoder_group.items():
        m.load_state_dict(load(f"guidance_encoder_{g}.pth"), strict=False)

    writer = ReferenceAttentionControl(reference_unet, do_classifier_free_guidance=False, mode="write", fusion_blocks="full")
    reader = ReferenceAttentionControl(denoising_unet, do_classifier_free_guidance=False, mode="read", fusion_blocks="full")
    model = AnimationModel(reference_unet=reference_unet, denoising_unet=denoising_unet,
                       reference_control_writer=writer, reference_control_reader=reader,
                       guidance_encoder_group=guidance_encoder_group).to("cuda", dtype=weight_dtype)
    if cfg.enable_xformers_memory_efficient_attention:
        reference_unet.enable_xformers_memory_efficient_attention()
        denoising_unet.enable_xformers_memory_efficient_attention()
    return vae, text_encoder, tokenizer, model, scheduler, weight_dtype


def main(args):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")
    cfg = OmegaConf.load(args.config)
    if args.ckpt_dir:
        cfg.ckpt_dir = args.ckpt_dir
    if args.motion_module_path:
        cfg.motion_module_path = args.motion_module_path
    gtypes = list(cfg.guidance_types)
    if args.guid_scale:
        cfg.guid_scales = {k: float(v) for k, v in (x.split('=') for x in args.guid_scale)}
    vae, text_encoder, tokenizer, model, scheduler, dtype = load_models(cfg)
    os.makedirs(args.out_dir, exist_ok=True)

    # a file passed as --img_dir / --render_dir means single mode
    if not args.image and args.img_dir and osp.isfile(args.img_dir):
        args.image, args.img_dir = args.img_dir, None
    if not args.render and args.render_dir and osp.isfile(args.render_dir):
        args.render, args.render_dir = args.render_dir, None
    if args.image and not args.render:
        raise SystemExit('single mode needs --render <render mp4> together with --image')
    # folder of each condition: --render_dir (one condition), or <guid_root>/<type>, overridden by --guid_dir type=dir
    if args.image:
        root = osp.dirname(osp.dirname(osp.abspath(args.render)))
        dirs = {g: osp.join(root, g) for g in gtypes}
        dirs[gtypes[0] if len(gtypes) == 1 else 'render'] = osp.dirname(osp.abspath(args.render))
    elif args.guid_root:
        dirs = {g: osp.join(args.guid_root, g) for g in gtypes}
    else:
        if len(gtypes) > 1 and not args.guid_dir:
            raise SystemExit(f'the config has {len(gtypes)} conditions {gtypes}: use --guid_root (or --guid_dir)')
        dirs = {gtypes[0]: args.render_dir}
    for x in args.guid_dir:
        k, v = x.split('=', 1)
        dirs[k] = v
    missing = [g for g in gtypes if not dirs.get(g) or not osp.isdir(dirs[g])]
    if missing:
        raise SystemExit(f'no folder for condition(s) {missing}: {dirs}')
    if args.image:
        names = [osp.splitext(osp.basename(args.render))[0]]
        imgs = {names[0]: args.image}
    else:
        ls = lambda d: {osp.splitext(f)[0] for f in os.listdir(d) if f.endswith('.mp4') and '.part' not in f}
        names = sorted(set.intersection(*[ls(dirs[g]) for g in gtypes]))
        imgs = {n: osp.join(args.img_dir, f'{n}.png') for n in names}
    show = 'render' if 'render' in gtypes else gtypes[0]
    logging.info(f'{len(names)} videos; conditions ' + ', '.join(f'{g}: {dirs[g]}' for g in gtypes) +
                 (f'; scales {dict(cfg.guid_scales)}' if cfg.get('guid_scales') else ''))
    for name in names:
        img_path = imgs[name]
        out_path = osp.join(args.out_dir, f'{name}.mp4')
        if osp.exists(out_path) and not args.overwrite:
            continue
        ref = Image.open(img_path).convert('RGB')
        w, h = ref.size
        guid = {}
        for g in gtypes:
            vr = VideoReader(osp.join(dirs[g], f'{name}.mp4'), ctx=cpu(0))
            frames = vr.get_batch(list(range(len(vr)))).asnumpy()
            guid[g] = [Image.fromarray(np.ascontiguousarray(f[:h, :w])) for f in frames]  # undo even padding
        T = min(len(v) for v in guid.values())
        guid = {g: v[:T] for g, v in guid.items()}

        # short clips: the context window must not be longer than the clip
        cfg.context_frames = min(args.context_frames, T)
        cfg.context_overlap = min(args.context_overlap, max(cfg.context_frames - 1, 0))
        cfg.expr_guidance_scale = args.expr_scale
        cfg.expr_guidance_until = args.expr_until
        cfg.expr_guidance_scale_lower = args.expr_scale_lower
        cfg.expr_split = args.expr_split

        video = inference(cfg=cfg, vae=vae, text_encoder=text_encoder, tokenizer=tokenizer, model=model,
                          scheduler=scheduler, ref_image_pil=ref, guidance_pil_group=guid, video_length=T,
                          width=cfg.width, height=cfg.height, device="cuda", dtype=dtype)
        video = resize_tensor_frames(video, (h, w))
        save_videos_grid(video, out_path, fps=args.fps)

        if args.save_grid:
            ref_t = transforms.ToTensor()(ref)[None, :, None].repeat(1, 1, T, 1, 1)
            guid_t = pil_list_to_tensor(guid[show], size=(h, w))[None]
            save_videos_grid(torch.cat([ref_t, video, guid_t], 0), osp.join(args.out_dir, f'{name}_grid.mp4'), fps=args.fps)
        logging.info(f'{name}: {T} frames -> {out_path}')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='configs/inference/magicportrait.yaml', help='inference yaml (data: is ignored)')
    p.add_argument('--img_dir', help='batch mode: <name>.png per render video')
    p.add_argument('--render_dir', help='batch mode: folder of render mp4s')
    p.add_argument('--image', help='single mode: reference image (any format)')
    p.add_argument('--render', help='single mode: render mp4; other conditions are read from its sibling folders')
    p.add_argument('--guid_root', help='batch mode, several conditions: <guid_root>/<type>/<name>.mp4')
    p.add_argument('--guid_dir', nargs='*', default=[], help='type=folder, overrides the folder of one condition')
    p.add_argument('--guid_scale', nargs='*', default=[], help='type=scale, strength of a condition (1 = as trained)')
    p.add_argument('--out_dir', required=True)
    p.add_argument('--ckpt_dir', default=None, help='override ckpt_dir of the config (stage 1 weights)')
    p.add_argument('--motion_module_path', default=None, help='override motion_module_path of the config')
    p.add_argument('--context_frames', type=int, default=12, help='= stage 2 sample_frames')
    p.add_argument('--context_overlap', type=int, default=4)
    p.add_argument('--expr_scale', type=float, default=1.0, help='expression guidance; 1.0 = off')
    p.add_argument('--expr_until', type=float, default=1.0, help='apply expression guidance in the first fraction of steps')
    p.add_argument('--expr_scale_lower', type=float, default=None, help='expression guidance below --expr_split; default = --expr_scale')
    p.add_argument('--expr_split', type=float, default=0.55, help='upper/lower face split, fraction of image height')
    p.add_argument('--fps', type=int, default=20)
    p.add_argument('--save_grid', action='store_true', help='also save reference | result | render')
    p.add_argument('--overwrite', action='store_true')
    main(p.parse_args())