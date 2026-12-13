#!/bin/bash
# README demo: several faces, each animated with its own AU sequence (and optional head motion), tiled into one
# MP4 + GIF.
#
#   bash demo/run_demo.sh demo/demo_list.csv demo/out
#
# demo_list.csv, one row per tile (paths relative to the csv; pose_video, pose_start and aus may be empty):
#   image,au_sequence,pose_video,pose_start,label,aus
#   inputs/anna.png,au_seqs/laugh.csv,inputs/head_motion.mp4,0,Laugh,6+12+25+26
# Images: square face crops framed like the training data (demo/crop_face.py: eye distance about 0.18 of the width;
# faces above ~0.25 give clearly worse results). Pose video: a square face video with head motion; its rotation
# relative to its first used frame is added to the image's head pose (--pose_mode relative).
#
# Environment variables:
#   DECA_ROOT, DECA_PY, ANIM_PY, CKPT, MGP, GAIN   as in run_au_v2.sh
#   POSE_MAX_DEG (15) max head rotation, degrees  POSE_SIGMA (2)  pose smoothing in frames
#   POSE_SCALE (1.0)  scales the head rotation (before the POSE_MAX_DEG limit)
#   FPS (20)  COLS (3)  TILE (256)                 video fps and grid layout (demo/make_demo_grid.py)
#   OVERWRITE=1       redo renders and videos that already exist
# Writes <out>/{render,depth,normal,params}, <out>/videos/<NN_name>.mp4 and <out>/demo.mp4 + demo.gif.
set -e
[ $# -eq 2 ] || { sed -n '2,22p' "$0"; exit 1; }
LIST=$(readlink -f "$1"); LDIR=$(dirname "$LIST"); OUT=$(readlink -f -m "$2")
HERE=$(cd "$(dirname "$0")/.." && pwd)
DECA_PY=${DECA_PY:-python}; ANIM_PY=${ANIM_PY:-python}
CKPT=${CKPT:-$HERE/animation_model/checkpoints/AUAnimation}
MGP=${MGP:-$HERE/animation_model/checkpoints/MagicPortrait/ckpts}
GAIN=${GAIN:-"1=5 2=8 4=3 5=2.5 6=5 9=5 15=5 17=5 20=3 25=1.5"}
POSE_SCALE=${POSE_SCALE:-1.0}; POSE_MAX_DEG=${POSE_MAX_DEG:-15}; POSE_SIGMA=${POSE_SIGMA:-2}; FPS=${FPS:-20}
COLS=${COLS:-3}; TILE=${TILE:-256}
OW=""; [ "$OVERWRITE" = 1 ] && OW="--overwrite"
: "${DECA_ROOT:?set DECA_ROOT to the DiffusionRig root (see README)}"
test -f "$CKPT/v2/au_basis_clean.pt" || { echo "missing $CKPT/v2/au_basis_clean.pt"; exit 1; }
test -f "$MGP/denoising_unet.pth" || { echo "missing $MGP/denoising_unet.pth"; exit 1; }
abspath() { case "$1" in /*) echo "$1";; *) readlink -f -m "$LDIR/$1";; esac; }
trim() { local s="${1//$'\r'/}"; s="${s#"${s%%[![:space:]]*}"}"; printf '%s' "${s%"${s##*[![:space:]]}"}"; }

TODO="$OUT/.todo"; rm -rf "$TODO"; mkdir -p "$OUT/images" "$TODO"/{images,render,depth,normal}
names=(); labels=(); aus_=(); i=0
while IFS=, read -r img au pose pstart label aus <&3; do
    img=$(trim "$img"); [ -z "$img" ] && continue
    case "$img" in \#*|image) continue;; esac
    au=$(trim "$au"); pose=$(trim "$pose"); pstart=$(trim "$pstart"); label=$(trim "$label"); aus=$(trim "$aus")
    i=$((i + 1)); name=$(printf "%02d" $i)_$(basename "${au%.*}")
    img=$(abspath "$img"); au=$(abspath "$au")
    PA=()
    if [ -n "$pose" ]; then
        PA=(--pose "$(abspath "$pose")" --pose_mode relative --pose_start "${pstart:-0}" \
            --pose_sigma $POSE_SIGMA --pose_scale $POSE_SCALE --pose_max_deg $POSE_MAX_DEG)
    fi
    echo "=== $name: $(basename "$img") + $(basename "$au")${pose:+ + pose $(basename "$pose") from frame ${pstart:-0}}"
    (cd "$HERE/au2render" && DECA_ROOT=$DECA_ROOT $DECA_PY make_au_pose_renders.py --basis "$CKPT/v2/au_basis_clean.pt" \
        --image "$img" --au "$au" --name "$name" --base_exp input --au_gain $GAIN --fps $FPS "${PA[@]}" \
        --maps render depth normal --out_dir "$OUT" $OW)
    $ANIM_PY -c "import sys; from PIL import Image; Image.open(sys.argv[1]).convert('RGB').save(sys.argv[2])" \
        "$img" "$OUT/images/$name.png"
    for g in render depth normal; do ln -s "$OUT/$g/$name.mp4" "$TODO/$g/$name.mp4"; done
    ln -s "$OUT/images/$name.png" "$TODO/images/$name.png"
    names+=("$name"); labels+=("${label:-$name}"); aus_+=("$aus")
done 3< "$LIST"
[ $i -gt 0 ] || { echo "no rows in $LIST"; exit 1; }

# animate only this list's rows (models are loaded once)
(cd "$HERE/animation_model" && $ANIM_PY animate_batch.py --config configs/inference/magicportrait.yaml \
    --ckpt_dir "$MGP" --motion_module_path "$MGP/motion_module-47360.pth" \
    --img_dir "$TODO/images" --guid_root "$TODO" --out_dir "$OUT/videos" --save_grid --fps $FPS $OW)
rm -rf "$TODO"

vids=(); for n in "${names[@]}"; do vids+=("$OUT/videos/$n.mp4"); done
$ANIM_PY "$HERE/demo/make_demo_grid.py" --videos "${vids[@]}" --labels "${labels[@]}" --aus "${aus_[@]}" \
    --cols $COLS --tile $TILE --fps $FPS --out "$OUT/demo"
