#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_HOME="$HOME/miniconda3/envs/det-mmdet"
export PATH=$CUDA_HOME/bin:$PATH
export TORCH_CUDA_ARCH_LIST="12.0" MMCV_WITH_OPS=1 MAX_JOBS=10
export CFLAGS="-O2 -g0" CXXFLAGS="-O2 -g0"
export CPATH="$CUDA_HOME/targets/x86_64-linux/include:$(find "$CUDA_HOME"/lib/python3.11/site-packages/nvidia -name include -type d | paste -sd:)"
export LIBRARY_PATH="$CUDA_HOME/targets/x86_64-linux/lib:$CUDA_HOME/lib"
python -c 'import torch;print(torch.__version__, torch.cuda.get_device_capability())'
(cd build/mmcv && python setup.py build_ext --inplace)
python -m pip install --no-deps --no-build-isolation -e build/mmcv -e ../mmdetection --config-settings editable_mode=compat
