# AUAnimation: Semantically-controllable Facial Animation from a Static Image

Official implementation of **AUAnimation**, accepted to *IEEE Transactions on Affective Computing* (TAC).

**Mengting Wei, Yante Li, Licai Sun, Yan Jiang, Ali Salar, Guoying Zhao**

[[Paper]](https://ieeexplore.ieee.org/abstract/document/11702529)

<p align="center">
  <img src="assets/demo_people.gif" width="70%" alt="AU-driven animation of nine faces">
</p>
<p align="center">
  <img src="assets/demo_one_person.gif" width="70%" alt="one face with six AU combinations">
</p>
<p align="center"><em>Every clip starts from a single image and is driven only by the AU
combination written under it plus a small head motion taken from a driving video. Input images are frames from
CelebV-HQ. MP4 versions: <a href="assets/demo_people.mp4">nine faces</a>, <a href="assets/demo_one_person.mp4">one face</a>.</em></p>

## Overview

AUAnimation animates a single face image under semantic control from facial Action Units (AUs).

We release **v2**, an improved version of our original framework. We refine the AU-to-FLAME mapping to reduce coupling between AU-induced deformations and suppress frame-to-frame jitter. We also integrate **MagicPortrait** to enable facial animation from a single image and an AU sequence.

- **AU → FLAME** (`au2render/`): a per-AU FLAME expression basis fitted on DISFA. AU6 and AU20 are restricted to
  their face regions (`v2/au_basis_clean.pt`).
- **FLAME → video**: the AU-driven FLAME face is rendered as three condition videos (shaded render, depth, normal)
  that drive [MagicPortrait](https://github.com/weimengting/MagicPortrait), our face reenactment model: a
  reference-guided video diffusion model built on Stable Diffusion v1.5 with AnimateDiff motion modules and a
  guidance encoder per condition. In our tests it gave more stable results, especially around the eyes.

## Repository Structure

```
animation_model/        # video diffusion model (MagicPortrait architecture)
├── configs/inference/magicportrait.yaml
├── models/
├── pipelines/
├── utils/
├── inference.py        # sampling loop
└── animate_batch.py    # face image + condition videos -> video
au2render/              # AU sequence -> FLAME condition videos (DECA + SMIRK env)
├── decalib_patch/      # files to copy into DiffusionRig's decalib/
├── examples/au_seqs/   # example AU sequences (.csv)
├── make_au_pose_renders.py
├── fit_au_basis.py     # fits the AU basis on DISFA
├── clean_au_basis.py   # restricts AU6 / AU20 to their face regions
└── ...
run_au_v2.sh            # both steps in one command
demo/                   # README demo: AU sequences, face crops, batch run, GIF grid
assets/                 # demo GIF / MP4
```

## Installation

```bash
git clone https://github.com/weimengting/AUAnimation.git
cd AUAnimation/animation_model
conda create -n auanimation python=3.10 -y
conda activate auanimation
pip install torch==2.12.1 torchvision==0.27.1 --index-url https://download.pytorch.org/whl/cu126
pip install -r ../requirements.txt
```

The condition videos are made with DECA + SMIRK in a separate environment; see
[Setup of the DECA environment](#setup-of-the-deca-environment). `ffmpeg` must be available on the system.

## Checkpoints

v2 needs the AU basis, the [MagicPortrait](https://huggingface.co/mengtingwei/MagicPortrait) weights
(`ckpts/`: denoising and reference UNets, guidance encoders for depth / normal / render, motion module),
Stable Diffusion v1.5 and the SD VAE. From `animation_model/`, these paths match
`configs/inference/magicportrait.yaml` and `run_au_v2.sh`:

```bash
hf download mengtingwei/AUAnimation v2/au_basis_clean.pt --local-dir checkpoints/AUAnimation
hf download mengtingwei/MagicPortrait --include "ckpts/*" --local-dir checkpoints/MagicPortrait
hf download stable-diffusion-v1-5/stable-diffusion-v1-5 --local-dir checkpoints/stable-diffusion-v1-5
hf download stabilityai/sd-vae-ft-mse --local-dir checkpoints/sd-vae-ft-mse
```

## AU-driven animation

Two steps, in two environments:

1. **AU sequence → condition videos** (`au2render/`, DECA env): the face image is encoded with DECA + SMIRK, the
   AU intensities are mapped to FLAME expression / jaw offsets with the AU basis and added to the image's own
   expression, and every frame is rendered as a shaded render, a depth map and a normal map.
2. **Conditions + image → video** (`animation_model/animate_batch.py`, AUAnimation env) with MagicPortrait.

### Setup of the DECA environment

The renders use DECA as shipped with [DiffusionRig](https://github.com/adobe-research/diffusion-rig), with the
expression from [SMIRK](https://github.com/georgeretsi/smirk):

```bash
git clone https://github.com/adobe-research/diffusion-rig.git
cp -r au2render/decalib_patch/* diffusion-rig/decalib/
export DECA_ROOT=$(pwd)/diffusion-rig
```

- Environment: follow DiffusionRig's *Environment Setup* (PyTorch, pytorch3d, face_alignment, chumpy, ...), then
  `pip install mediapipe timm imageio-ffmpeg`.
- DECA / FLAME files: follow DiffusionRig's *DECA Setup* to fill `$DECA_ROOT/data/` (`deca_model.tar`,
  FLAME 2020 `generic_model.pkl`, `FLAME_texture.npz` and DECA's data files). FLAME needs a (free) account.
- SMIRK files (see SMIRK's `quick_install.sh`): `SMIRK_em1.pt` → `$DECA_ROOT/decalib/smirk/pretrained_models/`,
  MediaPipe `face_landmarker.task` → `$DECA_ROOT/decalib/smirk/` (or set `SMIRK_CKPT` / `MEDIAPIPE_FACE_TASK`).

Licenses: DiffusionRig and DECA are for non-commercial research only; see `au2render/decalib_patch/NOTICE.md`.

### Run

From the repository root:

```bash
export DECA_PY=/path/to/deca_env/bin/python ANIM_PY=/path/to/auanimation_env/bin/python
# crop the photo like the training data first (see "Input images"); this matters for the result
$DECA_PY demo/crop_face.py photo.jpg --out_dir inputs               # -> inputs/photo.png
# animate
bash run_au_v2.sh inputs/photo.png demo/au_seqs/smile_open.csv out
# -> out/videos/smile_open.mp4 and out/videos/smile_open_grid.mp4 (reference | result | render)
# optional head motion: POSE=head_motion.mp4 bash run_au_v2.sh ...
```

For a first test, use a roughly neutral, frontal face on a plain background and one of the sequences that work for
almost every face: `laugh`, `smile_open`, `surprise`, `mouth_open`, `disgust`. See
[Known limitations](#known-limitations) for the weak ones.

`run_au_v2.sh` runs these two steps with the v2 settings:

```bash
# 1. DECA env
cd au2render
python make_au_pose_renders.py --basis ../animation_model/checkpoints/AUAnimation/v2/au_basis_clean.pt \
    --image face.png --au ../demo/au_seqs/smile_open.csv --base_exp input \
    --au_gain 1=5 2=8 4=3 5=2.5 6=5 9=5 15=5 17=5 20=3 25=1.5 \
    --maps render depth normal --out_dir out
# 2. AUAnimation env
cd ../animation_model
python animate_batch.py --config configs/inference/magicportrait.yaml \
    --image face.png --render ../au2render/out/render/smile_open.mp4 --out_dir out/videos --save_grid
```

Both scripts also have a batch mode (`--img_dir` / `--au_dir` or `--list` for the renders, `--img_dir` /
`--guid_root` for the animation; see the script headers).

### Input images

Use a **square crop (512 × 512) framed like the training data**. The model was trained on CelebV-HQ, where the
distance between the two eye centres is about **18 % of the frame width** (≈ 92 px at 512). How the face size in
the input affects the result (eye distance / frame width, measured with the same FLAME landmarks):

| eye distance | at 512 px | |
|---|---|---|
| 0.13–0.23 | 68–118 px | 10–90 % of the training videos (median 0.18) |
| up to ≈ 0.25 | up to ≈ 128 px | still works (FFHQ-aligned images are about 0.24) |
| ≈ 0.32 | ≈ 165 px | **clearly weaker expressions and artifacts** (the same FFHQ images zoomed ×1.33) |

Make the crops with `demo/crop_face.py` (face_alignment, in the DECA env); it prints the eye distance of every
crop and warns outside 0.13–0.25. Where the crop extends past the photo (e.g. a face that fills a portrait), it
pads the photo instead of shrinking the crop, so the face keeps its size (`--pad replicate`, `white`, `black`,
`reflect`; `--pad none` shrinks the crop as before):

```bash
python demo/crop_face.py photo.jpg --out_dir inputs                  # -> inputs/photo.png
python demo/crop_face.py portrait.png --out_dir inputs --pad white   # photo on a white background
```

`make_au_pose_renders.py` prints the same warning when an input face is outside this range. The person should
also look roughly neutral and frontal: the AU offsets are added to the image's own expression
(`--base_exp input`), so an open mouth or a frown in the image stays in every frame; `--base_exp zero` starts
from the FLAME neutral face instead.

### AU sequences

The 12 DISFA AUs are supported: 1, 2, 4, 5, 6, 9, 12, 15, 17, 20, 25, 26, with intensities 0–5. A sequence is a
`.csv` file with one row per frame and a header naming the AUs used (other AUs are 0):

```
AU6,AU12
0.000,0.000
0.256,0.342
...
```

`(T, 12)` arrays in `.pt` / `.npy` files (DISFA column order) also work.

- `demo/au_seqs/`: the 25 sequences of the demo (64 frames: 16 rising, 32 holding, 16 falling; level 5, AU5 4):
  the 12 single AUs and `brows_up` 1+2, `worry` 1+4, `glare` 4+5, `surprise` 1+2+5+25+26, `duchenne` 6+12,
  `smile_open` 6+12+25, `laugh` 6+12+25+26, `sad` 1+4+15, `lip_corner_down` 15+17, `fear` 1+2+4+5+20+25,
  `anger` 4+5+17, `disgust` 4+9+15, `mouth_open` 25+26.
- `au2render/examples/au_seqs/`: shorter test sequences (40 frames, peak 3–4).

Make your own with `au2render/make_au_combos.py`, e.g. with the demo timing:

```bash
python au2render/make_au_combos.py --out my_seqs --like demo/au_seqs/duchenne.csv --level 5 \
    worry=1+4 smile=6:3+12:4 jaw_drop=26
```

### AU gains

`--au_gain AU=g` multiplies that AU's FLAME offset by `g`. It is a geometric gain, separate from the 0–5
intensity. The v2 setting was chosen by comparing several settings on FFHQ and CelebV-HQ faces:

| AU | gain | note |
|---|---|---|
| 1, 2, 4, 5 | 5, 8, 3, 2.5 | the FLAME brow and lid movements are small |
| 6 | 5 | cleaned basis (lower lids and cheeks only); subtle |
| 9, 15, 17 | 5 | 10 made the mouth larger but brought fangs, O-shaped mouths and teeth artifacts; AU15 / AU17 did not get clearly stronger at 10 or 15 |
| 20 | 3 | cleaned basis (no lip-corner raise) |
| 25 | 1.5 | |
| 12, 26 | 1 | |

### Head motion

`make_au_pose_renders.py --pose <video>` takes the head rotation from a video of a moving head (a square face
crop, e.g. made with `demo/crop_face.py`). With `--pose_mode relative` the rotation relative to the first used
frame is added to the input image's head pose; `--pose_start` / `--pose_stride` choose the part of the video,
`--pose_scale` scales the rotation, `--pose_max_deg` limits it and `--pose_sigma` smooths it (frames). The AU
sequence and the pose video are aligned frame by frame. The demo uses `--pose_sigma 2 --pose_max_deg 15`.

### Demo

`demo/run_demo.sh` makes a demo grid from a list (one row per tile: image, AU sequence, pose video, start frame,
label, AUs; see `demo/demo_list.example.csv`): condition videos for each row, one animation run for all, then
`demo/make_demo_grid.py` tiles the videos into an MP4 and a GIF. For the GIFs above we animated 48 CelebV-HQ
faces (the most neutral, frontal frame of each clip) with all 25 sequences of `demo/au_seqs/` and picked clips
by eye.

### Known limitations

- **Weak AUs**: AU6 (cheek raiser), AU15 (lip corner depressor) and AU17 (chin raiser) are subtle. The cheek
  bulge, crow's feet and chin boss are not part of the FLAME geometry, and small lip-corner movements are not
  followed; larger gains did not help. As a result, `sad` (1+4+15) looks much like `worry` (1+4).
- **Brow-only sequences** (e.g. AU1+2) often lower or close the eyes.
- `fear`, `anger` and AU9 alone come out weak or look like speech.
- **Open mouths** can show artifacts for a few frames: a white blob filling the mouth, fang-like teeth, dark gaps
  between the teeth.
- **Busy backgrounds** (foliage, patterned wallpaper) flicker; plain backgrounds are stable.
- **Framing**: faces much larger than in the training data (eye distance above ≈ 0.25 of the frame width) give
  clearly weaker expressions (see [Input images](#input-images)).
- Tested with 64-frame clips at 20 fps and head rotations up to about 15°.

### Other code in this release

- `au2render/fit_au_basis.py` fits the AU basis on DISFA (per-frame SMIRK expressions, AU labels re-estimated
  from the 3D geometry; these preprocessing scripts are not included); `au2render/clean_au_basis.py` restricts
  AU6 and AU20 to their face regions and reports how far every AU moves the face.

## Citation

```bibtex
@article{wei2026auanimation,
  title   = {AUAnimation: Semantically-controllable Facial Animation from a Static Image},
  author  = {Wei, Mengting and Li, Yante and Sun, Licai and Jiang, Yan and Salar, Ali and Zhao, Guoying},
  journal = {IEEE Transactions on Affective Computing},
  year    = {2026}
}
```

v2 uses MagicPortrait:

```bibtex
@article{wei2025magicportrait,
  title   = {MagicPortrait: Temporally Consistent Face Reenactment with 3D Geometric Guidance},
  author  = {Wei, Mengting and Li, Yante and Varanka, Tuomas and Jiang, Yan and Zhao, Guoying},
  journal = {arXiv preprint arXiv:2504.21497},
  year    = {2025}
}
```

## Acknowledgements

This code builds on [Champ](https://github.com/fudan-generative-vision/champ), [Moore-AnimateAnyone](https://github.com/MooreThreads/Moore-AnimateAnyone), [MagicAnimate](https://github.com/magic-research/magic-animate), [AnimateDiff](https://github.com/guoyww/AnimateDiff), [DECA](https://github.com/yfeng95/DECA), [DiffusionRig](https://github.com/adobe-research/diffusion-rig), [SMIRK](https://github.com/georgeretsi/smirk) and [FLAME](https://flame.is.tue.mpg.de/). The AU basis is fitted on [DISFA](http://mohammadmahoor.com/disfa/), and the demo uses images from [CelebV-HQ](https://github.com/CelebV-HQ/CelebV-HQ). We thank the authors for releasing their code and data.
