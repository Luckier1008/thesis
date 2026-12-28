set -e
uv pip install --python "$E/bin/python" --offline --index-url https://download.pytorch.org/whl/cu128 --no-deps torch==2.7.1 torchvision==0.22.1 triton==3.3.1 $(grep -e '^Requires-Dist: nvidia-' ~/.cache/uv/archive-v0/_CHaRqDtCt77BBgL/torch-*/METADATA|awk -F '[ ;]' '{print $2}' |grep -vE 'cudnn|cublas') build/wheels/*.whl
uv pip install --python "$E/bin/python" -r requirements.txt filelock typing_extensions sympy networkx jinja2 fsspec --index-url https://pypi.tuna.tsinghua.edu.cn/simple
python -m pip check
bash build.sh >logs/build.log 2>&1
