# AUAnimation: Semantically-controllable Facial Animation from a Static Image

This repository contains the official implementation of **AUAnimation**, accepted for publication in *IEEE Transactions on Affective Computing* (TAC).

**Mengting Wei, Yante Li, Licai Sun, Yan Jiang, Ali Salar, Guoying Zhao**

[[Paper]](https://ieeexplore.ieee.org/abstract/document/11702529)

<p align="center">
  <img src="assets/demo_people.gif" width="70%" alt="AU-driven animation of nine faces">
</p>
<p align="center">
  <img src="assets/demo_one_person.gif" width="70%" alt="The same face animated with six different AU combinations">
</p>

<p align="center"><em>
  We animate each face from a single frame of a CelebV-HQ video. The AUs listed below each clip control the expression.
  We also transfer subtle head movements from a driving video.
</em></p>

<p align="center">
  <a href="assets/demo_people.mp4">Nine faces (MP4)</a> ·
  <a href="assets/demo_one_person.mp4">One face, six AU combinations (MP4)</a>
</p>

## Overview

With AUAnimation, you can animate a single portrait by controlling the intensity of facial action units (AUs) over time. For example, combine AU6 (cheek raiser) and AU12 (lip corner puller) to create a smile. Add AU25 to part the lips.

We release **v2** with an improved AU-to-FLAME mapping. In this version, we reduce coupling between the movements driven by different AUs and suppress frame-to-frame jitter. We also integrate [MagicPortrait](https://github.com/weimengting/MagicPortrait), our face reenactment model. In our tests, MagicPortrait produced more stable animations, especially around the eyes.

### How it works

1. **Generate conditioning videos from the AU sequence.** We use DECA and SMIRK to estimate the facial parameters of the input image. For each frame, we map AU intensities to offsets in FLAME expression and jaw pose using a basis fitted on DISFA. We add these offsets to the parameters estimated from the photo. We then render the mesh in three ways to produce a shaded video, a depth video, and a surface normal video.

2. **Animate the input image with MagicPortrait.** We use the input image as the appearance reference and the three videos to guide facial motion. MagicPortrait builds on Stable Diffusion v1.5 and uses AnimateDiff motion modules and a separate guidance encoder for each type of conditioning video.

[Installation](#installation) · [Checkpoints](#checkpoints) · [Run your first animation](#run) · [AU sequences](#au-sequences) · [Known limitations](#known-limitations)

## Repository structure

```text
animation_model/        # MagicPortrait video diffusion model
├── configs/inference/magicportrait.yaml
├── models/
├── pipelines/
├── utils/
├── inference.py        # Diffusion sampling loop
└── animate_batch.py    # Animates a face using the three conditioning videos
au2render/              # Generates conditioning videos from AU sequences
├── decalib_patch/      # Files to copy into DiffusionRig's decalib/ directory
├── examples/au_seqs/   # Short example sequences in CSV format
├── make_au_pose_renders.py
├── fit_au_basis.py     # Fits the AU basis on DISFA
├── clean_au_basis.py   # Restricts AU6 and AU20 to their target regions
└── ...
run_au_v2.sh            # Runs both stages with the v2 settings
demo/                   # Demo sequences, face cropping, batch processing, and video grids
assets/                 # Demo GIFs and MP4s
```

## Installation

The two stages run in separate Python environments. Use the **AUAnimation environment** to run MagicPortrait and the [**DECA environment**](#setup-of-the-deca-environment) to generate conditioning videos with DECA and SMIRK. Make sure `ffmpeg` is installed and available on your system's `PATH`.

### Set up the AUAnimation environment

Clone the repository and install the dependencies for MagicPortrait.

```bash
git clone https://github.com/weimengting/AUAnimation.git
cd AUAnimation/animation_model
conda create -n auanimation python=3.10 -y
conda activate auanimation
pip install torch==2.12.1 torchvision==0.27.1 --index-url https://download.pytorch.org/whl/cu126
pip install -r ../requirements.txt
```

## Checkpoints

To run **v2**, download the following resources from Hugging Face.

- The **AU basis** (`v2/au_basis_clean.pt`) maps AU intensities to FLAME expression and jaw pose offsets. In this basis, we restrict the effects of AU6 and AU20 to their respective facial regions.
- The **[MagicPortrait checkpoints](https://huggingface.co/mengtingwei/MagicPortrait)** (`ckpts/`) include the denoising UNet, the reference UNet, the guidance encoders for shaded renders, depth maps, and normal maps, and the motion module.
- **Stable Diffusion v1.5** and the **Stable Diffusion VAE** provide the base model and autoencoder for MagicPortrait.

Run these commands from `animation_model/` to save the files where `configs/inference/magicportrait.yaml` and `run_au_v2.sh` expect them.

```bash
hf download mengtingwei/AUAnimation v2/au_basis_clean.pt --local-dir checkpoints/AUAnimation
hf download mengtingwei/MagicPortrait --include "ckpts/*" --local-dir checkpoints/MagicPortrait
hf download stable-diffusion-v1-5/stable-diffusion-v1-5 --local-dir checkpoints/stable-diffusion-v1-5
hf download stabilityai/sd-vae-ft-mse --local-dir checkpoints/sd-vae-ft-mse
```

## AU-driven animation

### Setup of the DECA environment

We use the version of DECA included in [DiffusionRig](https://github.com/adobe-research/diffusion-rig) and estimate the input expression with [SMIRK](https://github.com/georgeretsi/smirk).

**1. Set up DiffusionRig.** 

If you just downloaded the checkpoints, run `cd ..` to return to the AUAnimation repository root. Then clone DiffusionRig and copy our changes into its `decalib/` directory.

```bash
git clone https://github.com/adobe-research/diffusion-rig.git
cp -r au2render/decalib_patch/* diffusion-rig/decalib/
export DECA_ROOT=$(pwd)/diffusion-rig
```

**2. Install the dependencies.** 

 Follow the *Environment Setup* instructions in DiffusionRig to create a separate environment with PyTorch, PyTorch3D, `face_alignment`, `chumpy`, and the other dependencies. Activate that environment and install the additional packages.

```bash
pip install mediapipe timm imageio-ffmpeg
```

**3. Download the DECA and FLAME files.** 

Follow DiffusionRig's *DECA Setup* instructions to place `deca_model.tar`, the FLAME 2020 model (`generic_model.pkl`), `FLAME_texture.npz`, and the remaining DECA data files in `$DECA_ROOT/data/`. You will need a free FLAME account to download the model.

**4. Download the SMIRK and MediaPipe files.** 

See SMIRK's `quick_install.sh` for download instructions. Place each file in the directory below or set the corresponding environment variable to its full path.

| File | Default directory | Environment variable |
|---|---|---|
| `SMIRK_em1.pt` | `$DECA_ROOT/decalib/smirk/pretrained_models/` | `SMIRK_CKPT` |
| `face_landmarker.task` | `$DECA_ROOT/decalib/smirk/` | `MEDIAPIPE_FACE_TASK` |



### Run

For your first animation, choose a front-facing photo with a neutral expression and a plain background. The example below uses `smile_open`, which combines AU6, AU12, and AU25. In our tests, `laugh`, `surprise`, `mouth_open`, and `disgust` also worked well across a wide range of faces.

From the repository root, set `DECA_PY` and `ANIM_PY` to the Python executables in your two environments. Replace the example paths with your own.

```bash
export DECA_PY=/path/to/deca_env/bin/python ANIM_PY=/path/to/auanimation_env/bin/python
```

Crop your photo to match the [framing used during training](#input-images), then run both stages with a single command.

```bash
"$DECA_PY" demo/crop_face.py photo.jpg --out_dir inputs
bash run_au_v2.sh inputs/photo.png demo/au_seqs/smile_open.csv out
```

The script saves two videos in `out/videos/`.

- `smile_open.mp4` shows the animated face.
- `smile_open_grid.mp4` shows the reference image, the animation, and the shaded render side by side.

To add [head motion](#head-motion) from a driving video, set `POSE` when you run the script.

```bash
POSE=head_motion.mp4 bash run_au_v2.sh inputs/photo.png demo/au_seqs/smile_open.csv out
```

#### Run the stages separately

You can also run each stage independently to inspect the conditioning videos or adjust the AU gains. Both commands below use the same cropped image, `inputs/photo.png`. Each stage writes its output to an `out/` directory under its own working directory.

**Stage 1. Generate the conditioning videos.**

 Start in the repository root with the DECA environment active.

```bash
cd au2render
python make_au_pose_renders.py --basis ../animation_model/checkpoints/AUAnimation/v2/au_basis_clean.pt \
    --image ../inputs/photo.png --au ../demo/au_seqs/smile_open.csv --base_exp input \
    --au_gain 1=5 2=8 4=3 5=2.5 6=5 9=5 15=5 17=5 20=3 25=1.5 \
    --maps render depth normal --out_dir out
```

**Stage 2. Animate the image.** 

From `au2render/`, switch to the AUAnimation environment and run the following commands.

```bash
cd ../animation_model
python animate_batch.py --config configs/inference/magicportrait.yaml \
    --image ../inputs/photo.png --render ../au2render/out/render/smile_open.mp4 --out_dir out/videos --save_grid
```

For batch processing, use `--img_dir` and `--au_dir` together, or pass `--list` to `make_au_pose_renders.py`. For `animate_batch.py`, use `--img_dir` and `--guid_root`. See the header of each script for details.

### Input images

Use a **512 × 512 square crop** with the centers of the eyes about **92 pixels apart**. This corresponds to 18% of the image width, the median eye spacing in the CelebV-HQ training videos.

We measured the distance between the eye centers using the same FLAME landmarks across datasets. The table shows how the size of the face in the crop affects the animation.

| Eye distance as a share of image width | Eye distance at 512 px | Observations |
|---|---|---|
| 13–23% | 68–118 px | This range spans the 10th to 90th percentiles of the training videos. |
| Up to about 25% | Up to about 128 px | The model still works well at this scale. FFHQ-aligned images typically measure about 24%. |
| About 32% | About 165 px | Zooming in on the same FFHQ images by a factor of 1.33 led to visibly weaker expressions and more artifacts. |

Run `demo/crop_face.py` from the repository root in the DECA environment. The script uses `face_alignment` to measure eye spacing for each crop and warns you if it falls outside the 13–25% range. The rendering script, `make_au_pose_renders.py`, also checks this range.

```bash
python demo/crop_face.py photo.jpg --out_dir inputs                  # -> inputs/photo.png
python demo/crop_face.py portrait.png --out_dir inputs --pad white   # photo on a white background
```

If the crop extends beyond the photo, the script pads the image to preserve the intended face size. Choose `replicate`, `white`, `black`, or `reflect` with `--pad`. Use `--pad none` to shrink the crop to fit the photo.

**The starting expression matters.** With `--base_exp input`, we add the AU offsets to the expression in the photo. If the person is frowning or has their mouth open, that expression can persist throughout the animation. Use `--base_exp zero` to start from a neutral FLAME expression.

### AU sequences

We support all 12 AUs in DISFA, with intensities ranging from **0 to 5**.

To specify a sequence in a CSV file, list the AUs in the header and add one row per frame. The script sets any omitted AUs to zero. For example, the first two frames of a smile might look like this.

```csv
AU6,AU12
0.000,0.000
0.256,0.342
```

You can also supply a `.pt` or `.npy` file containing an array of shape `(T, 12)`, where `T` is the number of frames. Arrange the columns in DISFA order (`1, 2, 4, 5, 6, 9, 12, 15, 17, 20, 25, 26`).

#### Example sequences

The `demo/au_seqs/` directory contains **25 sequences**. Twelve activate a single AU each, and the remaining 13 combine multiple AUs. Each sequence lasts 64 frames. The intensity rises for 16 frames, holds for 32, and falls for 16. All active AUs peak at 5 except AU5, which peaks at 4.

| Sequence | Active AUs |
|---|---|
| `brows_up` | 1 + 2 |
| `worry` | 1 + 4 |
| `glare` | 4 + 5 |
| `surprise` | 1 + 2 + 5 + 25 + 26 |
| `duchenne` | 6 + 12 |
| `smile_open` | 6 + 12 + 25 |
| `laugh` | 6 + 12 + 25 + 26 |
| `sad` | 1 + 4 + 15 |
| `lip_corner_down` | 15 + 17 |
| `fear` | 1 + 2 + 4 + 5 + 20 + 25 |
| `anger` | 4 + 5 + 17 |
| `disgust` | 4 + 9 + 15 |
| `mouth_open` | 25 + 26 |

For shorter tests, use the 40-frame sequences in `au2render/examples/au_seqs/`. Their peak intensities range from 3 to 4.

#### Create your own sequences

Use `au2render/make_au_combos.py` to combine AUs and set their peak intensities. This example creates three sequences with the same timing as the `duchenne` demo. The `smile` sequence sets AU6 to peak at 3 and AU12 at 4.

```bash
python au2render/make_au_combos.py --out my_seqs --like demo/au_seqs/duchenne.csv --level 5 \
    worry=1+4 smile=6:3+12:4 jaw_drop=26
```

### AU gains

Use `--au_gain AU=g` to multiply the FLAME offset for a given AU by `g`. This changes the magnitude of the facial movement while keeping the input intensity on the original 0–5 scale. For example, `--au_gain 6=5` multiplies the offset for AU6 by five.

We selected the following gains for **v2** after comparing several settings on FFHQ and CelebV-HQ images.

| AU | Gain | Observations |
|---|---:|---|
| 1 | 5 | FLAME produces small inner brow movements. |
| 2 | 8 | FLAME produces small outer brow movements. |
| 4 | 3 | Brow lowering is subtle in FLAME. |
| 5 | 2.5 | Upper eyelid movement is subtle in FLAME. |
| 6 | 5 | We restrict the movement to the lower eyelids and cheeks. The effect remains subtle. |
| 9, 15, 17 | 5 | At a gain of 10, the mouth sometimes formed an exaggerated O shape and the teeth could appear fang-like. Gains of 10 or 15 did little to strengthen AU15 or AU17. |
| 20 | 3 | We remove the upward movement of the lip corners from the basis for AU20. |
| 25 | 1.5 | We slightly increase lip separation. |
| 12, 26 | 1 | We use the original offsets. |

### Head motion

To transfer head rotation from a driving video, pass `--pose <video>` to `make_au_pose_renders.py`. Use a square face crop, which you can prepare with `demo/crop_face.py`. The script aligns the pose video with the AU sequence frame by frame.

| Option | Effect |
|---|---|
| `--pose_mode relative` | Adds the change in rotation since the first selected video frame to the head pose in the input image. |
| `--pose_start` | Selects the first frame of the driving video. |
| `--pose_stride` | Sets the interval between sampled frames. |
| `--pose_scale` | Scales the rotation. |
| `--pose_max_deg` | Limits the rotation in degrees. |
| `--pose_sigma` | Controls temporal smoothing of the rotation, measured in frames. |

For the demos above, we used `--pose_sigma 2 --pose_max_deg 15`.


### Known limitations

We observed the following limitations when testing 64-frame clips at 20 fps.

- AU6 (cheek raiser), AU15 (lip corner depressor), and AU17 (chin raiser) can be difficult to see. The FLAME geometry we use does not capture cheek bulges, crow's feet, or the raised contour of the chin. Small movements at the corners of the mouth can also disappear in the final animation. As a result, `sad` (AU1 + AU4 + AU15) often looks similar to `worry` (AU1 + AU4).
- Moving only the brows, as in `brows_up` (AU1 + AU2), can cause the eyelids to droop or the eyes to close.
- Fine details such as foliage or patterned wallpaper can flicker. Plain backgrounds tend to remain stable.
- Expressions become visibly weaker when the distance between the eyes exceeds about 25% of the image width. See [Input images](#input-images) for cropping guidance.

### Fitting and refining the AU basis

We include two scripts for working with the AU basis.

- `au2render/fit_au_basis.py` fits the basis on DISFA using per-frame SMIRK expression estimates and AU labels that we re-estimated from 3D geometry. This release does not include the preprocessing scripts that generate these inputs.
- `au2render/clean_au_basis.py` restricts the effects of AU6 and AU20 to their target regions and reports the magnitude of the facial displacement for each AU.

## Citation

If you use AUAnimation in your research, please cite our paper.

```bibtex
@article{wei2026auanimation,
  title   = {AUAnimation: Semantically-controllable Facial Animation from a Static Image},
  author  = {Wei, Mengting and Li, Yante and Sun, Licai and Jiang, Yan and Salar, Ali and Zhao, Guoying},
  journal = {IEEE Transactions on Affective Computing},
  year    = {2026}
}
```

If you use **v2**, please also cite MagicPortrait.

```bibtex
@article{wei2025magicportrait,
  title   = {MagicPortrait: Temporally Consistent Face Reenactment with 3D Geometric Guidance},
  author  = {Wei, Mengting and Li, Yante and Varanka, Tuomas and Jiang, Yan and Zhao, Guoying},
  journal = {arXiv preprint arXiv:2504.21497},
  year    = {2025}
}
```

## Acknowledgements

Our implementation builds on [Champ](https://github.com/fudan-generative-vision/champ), [Moore-AnimateAnyone](https://github.com/MooreThreads/Moore-AnimateAnyone), [MagicAnimate](https://github.com/magic-research/magic-animate), [AnimateDiff](https://github.com/guoyww/AnimateDiff), [DECA](https://github.com/yfeng95/DECA), [DiffusionRig](https://github.com/adobe-research/diffusion-rig), [SMIRK](https://github.com/georgeretsi/smirk), and [FLAME](https://flame.is.tue.mpg.de/). We fit the AU basis on [DISFA](http://mohammadmahoor.com/disfa/) and use images from [CelebV-HQ](https://github.com/CelebV-HQ/CelebV-HQ) for the demos. We thank the authors of these projects for sharing their code and datasets.
