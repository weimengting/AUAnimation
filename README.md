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

1. **Generate conditioning videos from the AU sequence.** 

   We use DECA and SMIRK to estimate the facial parameters of the input image. For each frame, we map AU intensities to offsets in FLAME expression and jaw pose using a basis fitted on DISFA. We add these offsets to the parameters estimated from the photo. We then render the mesh in three ways to produce a shaded video, a depth video, and a surface normal video.

2. **Animate the input image with MagicPortrait.** 

   We use the input image as the appearance reference and the three videos to guide facial motion. MagicPortrait builds on Stable Diffusion v1.5 and uses AnimateDiff motion modules and a separate guidance encoder for each type of conditioning video.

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

See [AU gains](#au-gains) for an explanation of the `--au_gain` values used above.

**Stage 2. Animate the image.** 

From `au2render/`, switch to the AUAnimation environment and run the following commands.

```bash
cd ../animation_model
python animate_batch.py --config configs/inference/magicportrait.yaml \
    --image ../inputs/photo.png --render ../au2render/out/render/smile_open.mp4 --out_dir out/videos --save_grid
```

For batch processing, use `--img_dir` and `--au_dir` together, or pass `--list` to `make_au_pose_renders.py`. For `animate_batch.py`, use `--img_dir` and `--guid_root`. See the header of each script for details.

### Input images

We found that the size of the face relative to the input image affects the quality of the animation. When the face occupies too much of the image, the generated expressions tend to be weaker, and visual artifacts are more likely to appear.

To measure the relative face size, we use the distance between the centers of the eyes divided by the image width. We use the same FLAME landmarks across datasets and summarize our observations below.

| Eye distance / image width | Eye distance at 512 px | Observations |
|---|---|---|
| 13–23% | 68–118 px | This range covers the middle 80% of our training videos on CelebV-HQ, with a median of 18%. |
| Up to ~25% | Up to ~128 px | The model still produces good results. For reference, FFHQ-aligned images typically have a ratio of around 24%. |
| ~32% | ~165 px | When we zoomed in on the same FFHQ images by a factor of 1.33, we observed noticeably weaker expressions and more visual artifacts. |

Based on these observations, we recommend using a **512 × 512 square crop** with an eye distance of approximately **92 pixels (18% of the image width)**, which matches the median of our training data.

We provide a cropping script to help you prepare your input images. Run the following commands from the repository root in the DECA environment.

```bash
python demo/crop_face.py photo.jpg --out_dir inputs                  # -> inputs/photo.png
python demo/crop_face.py portrait.png --out_dir inputs --pad white   # photo on a white background
```

The script uses `face_alignment` to measure the relative eye distance and displays a warning if it falls outside the 13–25% range. We also include the same check in `make_au_pose_renders.py`.

If the crop extends beyond the original image, the script automatically pads the image to maintain the desired face size. You can choose from `replicate`, `white`, `black`, and `reflect` using `--pad`, or use `--pad none` to shrink the crop to fit the original image.

In addition to the face size, the facial expression in the input image also affects the animation. By default (`--base_exp input`), we apply the AU offsets to the original expression in the image. For example, if the person is frowning or has their mouth open, these features may persist throughout the animation. So we recommend using an image with a neutral expression. Alternatively, you can use `--base_exp zero` to start from a neutral FLAME expression.

### AU sequences

An AU sequence describes how the facial expression changes over time by specifying the intensity of each AU at every frame. We support all 12 AUs in DISFA, with intensities ranging from **0 to 5**, where 0 indicates no activation and 5 indicates the maximum intensity.

You can define your own AU sequence using a `.csv` file, where each column represents an AU and each row corresponds to a video frame. You only need to include the AUs you want to control. We set the intensities of all remaining AUs to zero.

For example, to generate a smile, you can gradually increase the intensities of AU6 (cheek raiser) and AU12 (lip corner puller). The first two frames of such a sequence could look like this.

```csv
AU6,AU12
0.000,0.000
0.256,0.342
```

We also support `.pt` and `.npy` files containing an array of shape `(T, 12)`, where `T` is the number of frames. For these formats, all 12 AUs must be included in the following DISFA order.

```text
AU1, AU2, AU4, AU5, AU6, AU9, AU12, AU15, AU17, AU20, AU25, AU26
```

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

We provide a script, `au2render/make_au_combos.py`, to help you create your own AU sequences by combining different AUs and specifying their peak intensities.

For example, the following command generates three AU sequences using the same timing as the `duchenne` demo.

```bash
python au2render/make_au_combos.py --out my_seqs --like demo/au_seqs/duchenne.csv --level 5 \
    worry=1+4 smile=6:3+12:4 jaw_drop=26
```

Here, `--like` specifies the reference sequence for the timing of AU activation, and `--level` sets the default peak intensity. You can also specify a different peak intensity for each AU using the `AU:intensity` format.

- `worry=1+4` combines AU1 and AU4, both with a peak intensity of 5.
- `smile=6:3+12:4` combines AU6 and AU12 with peak intensities of 3 and 4, respectively.
- `jaw_drop=26` activates AU26 alone with a peak intensity of 5.

The generated sequences are saved in the `my_seqs/` directory.

### AU gains

In our experiments, we found that different AUs produced different amounts of facial movement when mapped to FLAME, even at the same intensity. For example, brow movements were often too subtle to be clearly visible in the generated videos, while mouth opening was already noticeable at the original scale.

To address this, we introduce an individual gain for each AU to adjust the magnitude of its corresponding FLAME deformation. This allows us to amplify subtle facial movements while keeping the original AU intensities within the 0–5 range.

You can adjust the gain for each AU using `--au_gain AU=g`. For example, `--au_gain 6=5` scales the FLAME offset associated with AU6 by a factor of five without changing its input intensity.

We experimented with different gain settings on images from FFHQ and CelebV-HQ and selected the following values for **v2**.

| AU | Gain | Observations |
|---|---:|---|
| 1 | 5 | The original inner brow movement was relatively small. |
| 2 | 8 | The outer brow required greater amplification to produce a visible movement. |
| 4 | 3 | Brow lowering was relatively subtle at the original scale. |
| 5 | 2.5 | A moderate gain improved the visibility of upper eyelid movement. |
| 6 | 5 | We restricted the deformation to the lower eyelids and cheeks. The resulting movement remained relatively subtle. |
| 9, 15, 17 | 5 | Increasing the gain to 10 sometimes produced exaggerated O-shaped mouths and unnatural teeth. Further increasing the gains for AU15 and AU17 to 10 or 15 did not noticeably improve their visibility. |
| 20 | 3 | We removed the unintended upward movement of the lip corners from the AU20 basis. |
| 25 | 1.5 | A small gain helped increase lip separation. |
| 12, 26 | 1 | The original deformations were sufficiently visible without amplification. |

These values serve as a starting point. You can adjust them according to the desired strength of each facial movement, but larger gains do not necessarily produce better results and may introduce visual artifacts.

### Head motion

In addition to controlling facial expressions through AU sequences, you can optionally introduce head motion from a driving video to make the animation more natural. The AU sequence controls the facial expression, and the driving video provides the head rotation.

To enable head motion, pass `--pose <video>` to `make_au_pose_renders.py`. We recommend using a square face crop for the driving video, which you can prepare with `demo/crop_face.py`. The script aligns the head rotations with the AU sequence frame by frame.

You can further adjust the head motion using the following options.

| Option | Description |
|---|---|
| `--pose_mode relative` | Transfers head rotation relative to the first selected frame of the driving video while preserving the initial head pose of the input image. |
| `--pose_start` | Specifies the starting frame of the driving video. |
| `--pose_stride` | Sets the sampling interval between frames of the driving video. |
| `--pose_scale` | Adjusts the magnitude of the head rotation. |
| `--pose_max_deg` | Limits the maximum head rotation in degrees. |
| `--pose_sigma` | Controls the temporal smoothing of head rotations, with the smoothing parameter specified in frames. |

For the demos shown above, we used `--pose_sigma 2 --pose_max_deg 15` to smooth the head motion and limit the rotation to 15 degrees. If `--pose_max_deg` is not set, the head rotation follows the driving video without any limit.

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

```bibtex
@article{wei2026auanimation,
  title   = {AUAnimation: Semantically-controllable Facial Animation from a Static Image},
  author  = {Wei, Mengting and Li, Yante and Sun, Licai and Jiang, Yan and Salar, Ali and Zhao, Guoying},
  journal = {IEEE Transactions on Affective Computing},
  year    = {2026}
}
```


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
