#!/bin/bash
set -e
cd "$(dirname "$0")"
source env.sh
exec python -u run_queue.py "$@"
