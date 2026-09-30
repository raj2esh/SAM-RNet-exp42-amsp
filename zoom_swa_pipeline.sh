#!/bin/bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate genai
cd ~/RJ/SAM-RNet-exp18-res448
export CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

for D in CAMO COD10K NC4K; do
  python3 detect_then_zoom_swa.py --dataset $D
  python3 eval_zoom_swa.py --dataset $D
done
echo ZOOM_SWA_PIPELINE_DONE
