#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if (( $# < 1 || $# > 2 )); then
    echo "Usage: bash run_ensemble.sh RUN_DIR ['YYYY-MM-DD HH:00']" >&2
    exit 2
fi
python=.venv/bin/python
if [[ ! -x "$python" ]]; then
    python=.venv/Scripts/python.exe
fi
if [[ ! -x "$python" ]]; then
    echo "找不到项目的 .venv，请先安装项目依赖。" >&2
    exit 1
fi
run=$1
device=${DEVICE:-auto}
out="$run/ensemble-$(date +%Y%m%d-%H%M%S)"
if [[ -e "$out" || -e "$out.zip" ]]; then
    echo "结果已存在，请稍后重试。已保留 $out" >&2
    exit 1
fi
"$python" -u ensemble_periodic.py "$run" --device "$device" --output "$out"
if (( $# == 2 )); then
    "$python" -u ensemble_periodic.py "$run" --device "$device" --origin "$2" --output "$out/single"
fi
"$python" -m zipfile -c "$out.zip" "$out"
"$python" -m zipfile -t "$out.zip"
echo "Report: $out/report.html"
echo "ZIP: $out.zip"
