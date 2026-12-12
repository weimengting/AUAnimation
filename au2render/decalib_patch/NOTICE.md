# decalib_patch

Files to copy over the `decalib/` folder of a [DiffusionRig](https://github.com/adobe-research/diffusion-rig)
checkout (DiffusionRig ships [DECA](https://github.com/yfeng95/DECA) as `decalib/`):

```bash
cp -r au2render/decalib_patch/* /path/to/diffusion-rig/decalib/
```

| File | What it is | Origin / license |
|---|---|---|
| `deca_with_smirk.py` | DECA, with the expression and jaw pose replaced by the [SMIRK](https://github.com/georgeretsi/smirk) encoder's | modified from DiffusionRig's `decalib/deca.py` (Adobe Research License, DECA license) |
| `smirk/` | SMIRK encoder (`smirk_encoder.py`, `utils/`) and the MediaPipe face landmarker wrapper | from SMIRK, MIT License (`smirk/LICENSE`); only the model paths were changed |
| `datasets/detectors.py` | `face_alignment.LandmarksType.TWO_D` (newer face_alignment) | modified DiffusionRig / DECA file |
| `utils/renderer.py` | also returns depth maps at the output resolution | modified DiffusionRig / DECA file |

The DiffusionRig and DECA licenses allow **non-commercial research use only**; the modified files keep those
terms. FLAME, DECA and SMIRK model files are not included and must be downloaded from their sources (see the
main README).

Model files expected next to the code:
- `decalib/smirk/pretrained_models/SMIRK_em1.pt` (or set `SMIRK_CKPT`)
- `decalib/smirk/face_landmarker.task` (or set `MEDIAPIPE_FACE_TASK`)
- DiffusionRig's `data/` folder: `deca_model.tar`, `generic_model.pkl` (FLAME 2020), `FLAME_texture.npz`,
  and the other DECA data files.
