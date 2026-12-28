#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
python report.py
python verify.py "$@"
