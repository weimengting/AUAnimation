"""
Sampling loop of the video diffusion model (MagicPortrait architecture), used by animate_batch.py.
"""
import argparse
import logging
import os
import os.path as osp
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.utils.checkpoint
from torchvision import transforms
from diffusers import AutoencoderKL, DDIMScheduler
from diffusers.utils.import_utils import is_xformers_available
from omegaconf import OmegaConf
from PIL import Image
from transformers import CLIPVisionModelWithProjection

from models.unet_2d_condition import UNet2DConditionModel
from models.unet_3d import UNet3DConditionModel
from models.mutual_self_attention import ReferenceAttentionControl
from models.guidance_encoder import GuidanceEncoder
from models.animation_model import AnimationModel
from models.exp_encoder import ExpEncoder
from pipelines.pipeline_aggregation import MultiGuidance2LongVideoPipeline
from transformers import CLIPTokenizer, CLIPTextModel
from utils.video_utils import resize_tensor_frames, save_videos_grid, pil_list_to_tensor


def tokenize_captions(tokenizer, captions):
    inputs = tokenizer(
        captions,
        max_length=tokenizer.model_max_length,
        padding="max_length",
        truncation=True,
        return_tensors="pt"
    )
    return inputs.input_ids


def setup_guidance_encoder(cfg):
    guidance_encoder_group = dict()

    if cfg.weight_dtype == "fp16":
        weight_dtype = torch.float16
    else:
        weight_dtype = torch.float32
    weight_dtype = torch.float32
    
    for guidance_type in cfg.guidance_types: # 每一种pose的条件都有一个guidance encoder
        guidance_encoder_group[guidance_type] = GuidanceEncoder(
            guidance_embedding_channels=cfg.guidance_encoder_kwargs.guidance_embedding_channels,
            guidance_input_channels=cfg.guidance_encoder_kwargs.guidance_input_channels,
            block_out_channels=cfg.guidance_encoder_kwargs.block_out_channels,
        ).to(device="cuda", dtype=weight_dtype)

    return guidance_encoder_group



def inference(
    cfg,
    vae,
    text_encoder,
    tokenizer,
    model,
    scheduler,
    ref_image_pil,
    guidance_pil_group,
    video_length,
    width,
    height,
    device="cuda",
    dtype=torch.float16,
):
    reference_unet = model.reference_unet
    denoising_unet = model.denoising_unet
    guidance_types = cfg.guidance_types
    guidance_encoder_group = {
        f"guidance_encoder_{g}": getattr(model, f"guidance_encoder_{g}")
        for g in guidance_types
    }

    generator = torch.Generator(device=device)
    generator.manual_seed(cfg.seed)
    pipeline = MultiGuidance2LongVideoPipeline(
        vae=vae,
        reference_unet=reference_unet,
        denoising_unet=denoising_unet,
        **guidance_encoder_group,
        scheduler=scheduler,
        guidance_process_size=(cfg.get("data") or {}).get("guidance_process_size", None)
    )
    pipeline = pipeline.to(device, dtype)
    pipeline.guid_scales = dict(cfg.get("guid_scales") or {})

    prompt = "A close up of a person."
    prompt_embeds = text_encoder(tokenize_captions(tokenizer, [prompt]).to('cuda'))[0]

    video = pipeline(
        ref_image_pil,
        prompt_embeds,
        guidance_pil_group,
        width,
        height,
        video_length,
        num_inference_steps=cfg.num_inference_steps,
        guidance_scale=cfg.guidance_scale,
        generator=generator,
        context_frames=cfg.get("context_frames", 12),
        context_overlap=cfg.get("context_overlap", 4),
        expr_guidance_scale=cfg.get("expr_guidance_scale", 1.0),
        expr_guidance_until=cfg.get("expr_guidance_until", 1.0),
        expr_guidance_scale_lower=cfg.get("expr_guidance_scale_lower", None),
        expr_split=cfg.get("expr_split", 0.55),
        context_schedule=cfg.get("context_schedule", "sliding"),
    ).videos

    del pipeline
    torch.cuda.empty_cache()

    return video
