#!/bin/bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate genai
export PATH=/usr/local/cuda/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64
export CUDA_HOME=/usr/local/cuda

cd ~/RJ/SAM-RNet-exp18-res448/losses/kernels/lib_tree_filter
mkdir -p /tmp/treefilter_py38_backup
cp -n build/lib.linux-x86_64-3.8/*.so tree_filter_cuda.cpython-38-x86_64-linux-gnu.so /tmp/treefilter_py38_backup/ 2>/dev/null
mv build build_py38_bak 2>/dev/null
mv tree_filter_cuda.cpython-38-x86_64-linux-gnu.so /tmp/treefilter_py38_backup/ 2>/dev/null
python3 setup.py build_ext --inplace
echo BUILD_EXIT_CODE=$?
