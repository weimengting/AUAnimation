#!/bin/bash
# AU-driven animation (v2), both steps:
#   1. AU sequence -> FLAME condition videos: render, depth, normal   (DECA env)
#   2. conditions + face image -> video with MagicPortrait             (AUAnimation env)
#
#   bash run_au_v2.sh <face image> <AU sequence .csv/.pt/.npy> <out_dir>
#   e.g. bash run_au_v2.sh face.png demo/au_seqs/smile_open.csv out
#
# Environment variables:
#   DECA_ROOT  DiffusionRig root with au2render/decalib_patch applied (decalib/, data/)
#   DECA_PY    python of the DECA env            (default: python)
#   ANIM_PY    python of the AUAnimation env     (default: python)
#   CKPT       AUAnimation checkpoints, for the AU basis   (default: animation_model/checkpoints/AUAnimation)
#   MGP        MagicPortrait ckpts/ folder       (default: animation_model/checkpoints/MagicPortrait/ckpts)
#   GAIN       per-AU geometric gains            (default: the v2 setting below)
#   POSE       optional face video with head motion; its rotation is added to the image's head pose
# Writes <out_dir>/{render,depth,normal,params}/<name>.* and
# <out_dir>/videos/<name>.mp4 (+ <name>_grid.mp4: reference | result | render).
set -e
[ $# -eq 3 ] || { sed -n '2,18p' "$0"; exit 1; }
IMG=$(readlink -f "$1"); AU=$(readlink -f "$2"); OUT=$(readlink -f -m "$3")
NAME=$(basename "${AU%.*}")
HERE=$(cd "$(dirname "$0")" && pwd)
DECA_PY=${DECA_PY:-python}; ANIM_PY=${ANIM_PY:-python}
CKPT=${CKPT:-$HERE/animation_model/checkpoints/AUAnimation}
MGP=${MGP:-$HERE/animation_model/checkpoints/MagicPortrait/ckpts}
GAIN=${GAIN:-"1=5 2=8 4=3 5=2.5 6=5 9=5 15=5 17=5 20=3 25=1.5"}
: "${DECA_ROOT:?set DECA_ROOT to the DiffusionRig root (see README)}"
test -f "$CKPT/v2/au_basis_clean.pt" || { echo "missing $CKPT/v2/au_basis_clean.pt (download the checkpoints, see README)"; exit 1; }
test -f "$MGP/denoising_unet.pth" || { echo "missing $MGP/denoising_unet.pth (download MagicPortrait, see README)"; exit 1; }
PA=()
[ -n "$POSE" ] && PA=(--pose "$(readlink -f "$POSE")" --pose_mode relative --pose_sigma 2 --pose_max_deg 15)

cd "$HERE/au2render"
DECA_ROOT=$DECA_ROOT $DECA_PY make_au_pose_renders.py --basis "$CKPT/v2/au_basis_clean.pt" \
    --image "$IMG" --au "$AU" --name "$NAME" --base_exp input --au_gain $GAIN "${PA[@]}" \
    --maps render depth normal --out_dir "$OUT"

cd "$HERE/animation_model"
$ANIM_PY animate_batch.py --config configs/inference/magicportrait.yaml \
    --ckpt_dir "$MGP" --motion_module_path "$MGP/motion_module-47360.pth" \
    --image "$IMG" --render "$OUT/render/$NAME.mp4" --out_dir "$OUT/videos" --save_grid
echo "done: $OUT/videos/$NAME.mp4"
