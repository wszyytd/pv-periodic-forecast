#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

mode=raw
if [[ $# == 1 && $1 == --normalized ]]; then
    mode=normalized
elif [[ $# != 0 ]]; then
    echo "Usage: bash train_cuda.sh [--normalized]" >&2
    exit 2
fi

python=.venv/bin/python
"$python" -c 'import torch
if not torch.cuda.is_available():
    raise SystemExit("当前虚拟环境无法使用 CUDA，请检查 PyTorch 和 GPU")
print(torch.__version__, torch.cuda.get_device_name(0))'

root="results/$mode-$(date +%Y%m%d-%H%M%S)"
mkdir -p results
mkdir "$root"
echo "Experiment: $root"
for seed in 42 43 44; do
    "$python" -u pv_pipeline_periodic.py --device cuda --epochs 200 --seed "$seed" \
        --output "$root/seed$seed" "$@" 2>&1 | tee "$root/seed$seed.log"
    cat "$root/seed$seed/comparison.csv"
done

"$python" - "$root" <<'PY'
from pathlib import Path
import sys
import pandas as pd

root = Path(sys.argv[1])
runs = pd.concat([pd.read_csv(root / f"seed{seed}" / "comparison.csv").assign(seed=seed)
                  for seed in (42, 43, 44)], ignore_index=True)
runs.to_csv(root / "all_seeds.csv", index=False)
means = runs.groupby("model", sort=False)[["MAE", "RMSE", "MAPE", "R2"]].mean()
means.to_csv(root / "mean.csv")
print(means.to_string())
print(f"Results: {root}")
print(f"Test: .venv/bin/python predict_periodic.py {root}/seed42 --device cuda")
PY
