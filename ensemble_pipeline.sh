#!/bin/bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate genai
cd ~/RJ/SAM-RNet-exp18-res448

for D in CAMO COD10K NC4K; do
  python3 ensemble_eval.py --dataset $D
done
echo ENSEMBLE_DONE
