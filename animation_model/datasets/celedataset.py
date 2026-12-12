import os
import random
from typing import List

import numpy as np
import torch
import torchvision.transforms as transforms
import torchvision.transforms.functional as F
from PIL import Image
from torch.utils.data import Dataset
from decord import VideoReader, cpu

try:
    from .lmk_utils import lmk_pixels, draw_face_lines, parse_parts
except ImportError:  # run as a script
    from lmk_utils import lmk_pixels, draw_face_lines, parse_parts


class CeleDataset(Dataset):
    def __init__(
            self,
            video_dirs: list,             # original video directory，for example [".../videos"]
            render_dirs: list,            # corresponding render directory，for example [".../render_videos"], share the same video names
            image_size: int = 768,
            sample_margin: int = 30,
            guids: list = ["render", "depth", "normal"],
            bbox_crop=True,
            bbox_resize_ratio=(0.8, 1.2),
            aug_type: str = "Resize",  # "Resize" or "Padding"
            select_face=False,
            max_retry: int = 5,
            repeats: list = None,  # per (video_dir, render_dir) pair, to balance datasets
            lip_lines: bool = False,  # draw FLAME lip contours on the "render" guidance (needs <render_dir>/codes/*.npz)
            lip_thickness: float = 2.0,  # line width in px at 512 px; must match make_au_pose_renders.py
            face_lines=None,  # parts to draw, e.g. ["lips", "brows", "eyes"]; overrides lip_lines (lip_lines: true == ["lips"])
            line_thickness: float = None,  # line width for face_lines; default lip_thickness
    ):
        super().__init__()
        assert len(video_dirs) == len(render_dirs)
        self.video_dirs = video_dirs
        self.render_dirs = render_dirs
        self.image_size = image_size
        self.sample_margin = sample_margin
        self.guids = guids
        self.bbox_crop = bbox_crop
        self.bbox_resize_ratio = bbox_resize_ratio
        self.aug_type = aug_type
        self.select_face = select_face
        self.max_retry = max_retry
        self.repeats = repeats or [1] * len(video_dirs)
        self.line_parts = parse_parts(face_lines) if face_lines else (("lips",) if lip_lines else ())
        self.line_thickness = float(lip_thickness if line_thickness is None else line_thickness)
        self.lip_lines = bool(self.line_parts)  # "draw lines at all"; kept under the old name
        self.lip_thickness = self.line_thickness
        if self.line_parts:
            assert "render" in guids, "face lines are drawn on the 'render' guidance"
            print(f"CeleDataset: drawing {'+'.join(self.line_parts)} lines, thickness {self.line_thickness:g}")

        self.data_lst = self.generate_data_lst()
        self.pixel_transform, self.guid_transform = self.setup_transform()

    def generate_data_lst(self):
        data_lst = []
        for video_dir, render_dir, rep in zip(self.video_dirs, self.render_dirs, self.repeats):
            n0 = len(data_lst)
            valid = None
            for guid in self.guids:
                names = set(f for f in os.listdir(os.path.join(render_dir, guid))
                            if f.endswith(".mp4") and not f.endswith(".part.mp4"))
                valid = names if valid is None else valid & names
            if self.lip_lines:  # only videos whose landmarks exist
                codes = set(f[:-4] + ".mp4" for f in os.listdir(os.path.join(render_dir, "codes"))
                            if f.endswith(".npz") and not f.endswith(".part.npz"))
                print(f"  {render_dir}: {len(valid - codes)} renders without codes are skipped")
                valid &= codes
            for name in sorted(os.listdir(video_dir)):
                if name in valid:
                    data_lst.append((os.path.join(video_dir, name), render_dir, name))
            data_lst += data_lst[n0:] * (int(rep) - 1)
            print(f"  {video_dir}: {(len(data_lst) - n0) // max(int(rep), 1)} videos x{rep}")
        print(f"CeleDataset: {len(data_lst)} videos")
        return data_lst

    def resize_long_edge(self, img):
        img_W, img_H = img.size
        long_edge = max(img_W, img_H)
        scale = self.image_size / long_edge
        new_W, new_H = int(img_W * scale), int(img_H * scale)

        img = F.resize(img, (new_H, new_W))
        return img

    def padding_short_edge(self, img):
        img_W, img_H = img.size
        width, height = self.image_size, self.image_size
        padding_left = (width - img_W) // 2
        padding_right = width - img_W - padding_left
        padding_top = (height - img_H) // 2
        padding_bottom = height - img_H - padding_top

        img = F.pad(img, (padding_left, padding_top, padding_right, padding_bottom), 0, "constant")
        return img

    def setup_transform(self):
        if self.bbox_crop:
            if self.aug_type == "Resize":
                pixel_transform = transforms.Compose([
                    transforms.Resize((self.image_size, self.image_size)),
                    transforms.ToTensor(),
                    transforms.Normalize([0.5], [0.5]),
                ])
                guid_transform = transforms.Compose([
                    transforms.Resize((self.image_size, self.image_size)),
                    transforms.ToTensor(),
                ])

            elif self.aug_type == "Padding":
                pixel_transform = transforms.Compose([
                    transforms.Lambda(self.resize_long_edge),
                    transforms.Lambda(self.padding_short_edge),
                    transforms.ToTensor(),
                    transforms.Normalize([0.5], [0.5]),
                ])
                guid_transform = transforms.Compose([
                    transforms.Lambda(self.resize_long_edge),
                    transforms.Lambda(self.padding_short_edge),
                    transforms.ToTensor(),
                ])
            else:
                raise NotImplementedError("Do not support this augmentation")

        else:
            pixel_transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize([0.5], [0.5]),
            ])
            guid_transform = transforms.Compose([
                transforms.ToTensor(),
            ])

        return pixel_transform, guid_transform

    def augmentation(self, images, transform, state=None):
        if state is not None:
            torch.set_rng_state(state)
        if isinstance(images, List):
            transformed_images = [transform(img) for img in images]
            ret_tensor = torch.cat(transformed_images, dim=0)  # (c*n, h, w)
        else:
            ret_tensor = transform(images)  # (c, h, w)
        return ret_tensor

    def set_tgt_idx(self, ref_img_idx, video_length):  
        margin = self.sample_margin
        if ref_img_idx + margin < video_length:
            tgt_img_idx = random.randint(ref_img_idx + margin, video_length - 1)
        elif ref_img_idx - margin >= 0:
            tgt_img_idx = random.randint(0, ref_img_idx - margin)
        else:
            tgt_img_idx = random.randint(0, video_length - 1)

        return tgt_img_idx

    def lip_points(self, render_dir, name, idx):
        """(68, 2) render pixels of frame idx, or None if that frame has no landmarks"""
        z = np.load(os.path.join(render_dir, "codes", name[:-4] + ".npz"))
        if idx >= len(z["drawn"]) or not z["drawn"][idx]:
            return None
        return lmk_pixels(z, [idx])[0]

    def __len__(self):
        return len(self.data_lst)

    def __getitem__(self, idx):
        video_path, render_dir, name = self.data_lst[idx]

        src_vr = VideoReader(video_path, ctx=cpu(0), num_threads=1)
        guid_vrs = [VideoReader(os.path.join(render_dir, guid, name), ctx=cpu(0), num_threads=1)
                    for guid in self.guids]
        video_length = min([len(src_vr)] + [len(vr) for vr in guid_vrs])

        for _ in range(self.max_retry):
            ref_img_idx = random.randint(0, video_length - 1)
            tgt_img_idx = self.set_tgt_idx(ref_img_idx, video_length)
            guid_frames = [vr[tgt_img_idx].asnumpy() for vr in guid_vrs]
            if all(f.max() > 0 for f in guid_frames):
                break

        ref_guid_frames = [vr[ref_img_idx].asnumpy() for vr in guid_vrs]
        src_frames = src_vr.get_batch([ref_img_idx, tgt_img_idx]).asnumpy()  # (2, H, W, 3) RGB
        h, w = src_frames.shape[1:3]
        ref_img_pil = Image.fromarray(src_frames[0])
        tgt_img_pil = Image.fromarray(src_frames[1])
        tgt_guid_arrs = [np.ascontiguousarray(f[:h, :w]) for f in guid_frames]
        tgt_plain_pil = None
        if self.lip_lines:
            # the model sees the render with face lines; the region-weighted loss keeps using the plain render
            gi = self.guids.index("render")
            tgt_plain_pil = Image.fromarray(tgt_guid_arrs[gi])
            tgt_guid_arrs[gi] = draw_face_lines(tgt_guid_arrs[gi], self.lip_points(render_dir, name, tgt_img_idx),
                                                self.line_parts, self.line_thickness)
        tgt_guid_pil_lst = [Image.fromarray(f) for f in tgt_guid_arrs]
        ref_guid_pil_lst = [Image.fromarray(np.ascontiguousarray(f[:h, :w])) for f in ref_guid_frames]

        # augmentation
        state = torch.get_rng_state()

        tgt_img = self.augmentation(tgt_img_pil, self.pixel_transform, state)  
        tgt_guid = self.augmentation(tgt_guid_pil_lst, self.guid_transform, state)  
        ref_img_vae = self.augmentation(ref_img_pil, self.pixel_transform, state)  
        ref_guid = self.augmentation(ref_guid_pil_lst, self.guid_transform, state)  # for the region-weighted loss
        prompt = 'A close up of a person.'

        sample = dict(
            tgt_img=tgt_img,
            tgt_guid=tgt_guid,
            ref_img=ref_img_vae,
            ref_guid=ref_guid,
            prompt=prompt,
        )
        if tgt_plain_pil is not None:  # (3, H, W) render without the lines, for region_weight_map
            sample["tgt_guid_plain"] = self.augmentation(tgt_plain_pil, self.guid_transform, state)

        return sample


if __name__ == '__main__':
    from torchvision.utils import save_image

    train_dataset = CeleDataset(
        video_dirs=['/scratch/cs/faceedit/mengting/data/CelebV-HQ/videos'],
        render_dirs=['/scratch/cs/faceedit/mengting/data/CelebV-HQ/render_videos'],
        image_size=512,
        sample_margin=30,
        guids=["render"],
        bbox_crop=True,
        aug_type="Resize",
    )
    out_dir = "check_samples"
    os.makedirs(out_dir, exist_ok=True)
    bad_lst = []

    for i in range(len(train_dataset)):
        video_path, render_dir, name = train_dataset.data_lst[i]
        src_vr = VideoReader(video_path, ctx=cpu(0), num_threads=1)
        h, w = src_vr[0].shape[:2]
        reasons = []
        if (h, w) != (512, 512):
            reasons.append(f"src {w}x{h}")

        for guid in train_dataset.guids:
            vr = VideoReader(os.path.join(render_dir, guid, name), ctx=cpu(0), num_threads=1)
            gh, gw = vr[0].shape[:2]
            if gh < h or gw < w:
                reasons.append(f"{guid} {gw}x{gh} smaller than src")
            if len(vr) != len(src_vr):
                reasons.append(f"{guid} len={len(vr)} vs src len={len(src_vr)}")
            idxs = list(range(0, len(vr), max(1, len(vr) // 10)))
            n_black = sum(int(vr[j].asnumpy().max() == 0) for j in idxs)
            if n_black > 0:
                reasons.append(f"{guid} black {n_black}/{len(idxs)}")

        item = train_dataset[i]
        guid_imgs = item["tgt_guid"].split(3, dim=0)
        row = [item["ref_img"] * 0.5 + 0.5, item["tgt_img"] * 0.5 + 0.5] + list(guid_imgs)
        tag = "BAD" if reasons else "ok"
        # save_image(torch.stack(row), os.path.join(out_dir, f"{i:03d}_{tag}_{name[:-4]}.jpg"), nrow=len(row))

        print(f"[{i:03d}] {tag:3s} {name}  src {w}x{h} len={len(src_vr)}  {'; '.join(reasons)}")
        if reasons:
            bad_lst.append((name, reasons))

    print(f"\n{len(bad_lst)} / 50 have problems:")
    for name, reasons in bad_lst:
        print(f"  {name}: {'; '.join(reasons)}")