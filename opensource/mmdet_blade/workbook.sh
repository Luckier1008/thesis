#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
runtime=$HOME/.cache/codex-runtimes/codex-primary-runtime/dependencies
tools=$HOME/.codex/plugins/cache/openai-primary-runtime/spreadsheets/26.1130.10127/skills/spreadsheets/container_tools
[[ -e node_modules ]] || ln -s "$runtime/node/node_modules" node_modules
unset PYTHONPATH
"$runtime/node/bin/node" workbook.mjs
py=$runtime/python/bin/python3
file=build/check.xlsx
roles=();checks=()
while read -r s;do roles+=(--print-output "$s");checks+=(--title "$s!B2:K2" --gutter "$s!A");done < <(jq -r '.dims[]' build/table-layout.json)
while read -r h;do checks+=(--neutral-header "$h");done < <(jq -r '.headers[]' build/table-layout.json)
"$py" "$tools/set_default_font.py" "$file" --middle "${roles[@]}"
"$py" "$tools/check_style.py" "$file" --middle "${roles[@]}" "${checks[@]}"
"$py" "$tools/check_formulas.py" "$file"
mv "$file" reports/comparison.xlsx
