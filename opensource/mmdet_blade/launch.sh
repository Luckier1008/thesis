#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
while systemctl --user is-active --quiet blade-probes.service; do sleep 5;done
exec ./start.sh
