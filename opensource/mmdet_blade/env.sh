export BLADE_DIR=/home/cw0032/thesis/opensource/mmdet_blade
export CONDA_PREFIX=/home/cw0032/miniconda3/envs/det-mmdet
export PATH="$CONDA_PREFIX/bin:$PATH"
export PYTHONPATH="$BLADE_DIR:$BLADE_DIR/../mmdetection:$BLADE_DIR/build/mmcv"
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$BLADE_DIR" || exit 1
