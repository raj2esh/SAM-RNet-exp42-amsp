#!/bin/bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate genai

echo '=== tree_filter kernel importable? ==='
cd ~/RJ/SAM-RNet-exp18-res448/losses
python3 check_treefilter.py

echo '=== CamoFormer.py forward/class signature ==='
grep -n 'class \|def forward\|def __init__' ~/RJ/SAM-RNet-exp18-res448/lib/VIT/CamoFormer.py | head -30

echo '=== CamoFormer encoder/decoder dirs ==='
ls ~/RJ/SAM-RNet-exp18-res448/lib/VIT/encoder/ ~/RJ/SAM-RNet-exp18-res448/lib/VIT/decoder/ 2>/dev/null

echo '=== any pretrained CamoFormer/backbone weights around? ==='
find ~/RJ/SAM-RNet-exp18-res448/pretrained -iname '*.pth' 2>/dev/null

echo '=== is CamoFormer imported/used anywhere in any experiment dir? ==='
grep -rl "CamoFormer" --include='*.py' ~/RJ/SAM-RNet-*/ 2>/dev/null | grep -v "lib/VIT/CamoFormer.py"
echo GREP_DONE
