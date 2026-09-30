#!/bin/bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate genai
cd ~/RJ/SAM-RNet-exp26-boundaryweight
export CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export LD_LIBRARY_PATH=/usr/local/cuda/lib64

for D in CAMO COD10K NC4K; do
  python3 eval_plain_generic.py --dataset $D --arch pvt \
    --ckpt snapshots/SAM_RNet_Exp26/Net_epoch_best.pth \
    --input_size 448 --out_dir results
done
for D in CAMO COD10K NC4K; do
  python3 detect_then_zoom_exp26.py --dataset $D
done
echo EXP26_EVAL_DONE
