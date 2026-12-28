#!/bin/bash
set -e
export UV_HTTP_TIMEOUT=180
uv pip install --python "$E/bin/python" --target build/site311 -r requirements.txt --index-url https://pypi.tuna.tsinghua.edu.cn/simple
while kill -0 172695 2>/dev/null; do sleep 4;done
uv pip install --python "$E/bin/python" -r requirements.txt --index-url https://pypi.tuna.tsinghua.edu.cn/simple
bash build.sh >logs/build.log 2>&1
