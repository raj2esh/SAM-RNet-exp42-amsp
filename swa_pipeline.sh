#!/bin/bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate genai
cd ~/RJ/SAM-RNet-exp18-res448
export CUDA_VISIBLE_DEVICES=1

python3 build_swa_continue_avg_exp18.py && \
python3 recalibrate_bn_swacont_exp18.py && \
python3 eval_swa_exp18.py --dataset CAMO && \
python3 eval_swa_exp18.py --dataset COD10K && \
python3 eval_swa_exp18.py --dataset NC4K
echo PIPELINE_DONE
