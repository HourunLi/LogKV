#!/usr/bin/env bash
# ModelArts: one GPU, the existing torch218 environment and the PG19 mount.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export MPLBACKEND=Agg
export LOGKV_ROUTE_OVERLAP=0

case "$*" in
    "") mode=paired ;;
    --identity) mode=identity ;;
    --plan) exec bash diag.sh analyze_logkv_figure5.py --plan ;;
    *) printf 'Usage: bash run_figure5_128k.sh [--plan|--identity]\n' >&2; exit 2 ;;
esac

dir="/home/ma-user/work/bucket-pangu-green/lihourun/figure5"
out=${FIGURE5_OUTPUT:-"$dir/128k-$mode-$(date +%Y%m%d-%H%M%S)-$$"}
printf 'Figure 5 output: %s\n' "$out"
bash diag.sh analyze_logkv_figure5.py --length 128k --documents 1 --layers 0,17,35 --queries 32 \
    --seed 51429 --output "$out" "$@"
cat "$out/fig5a.csv" "$out/fig5b.csv"
bash diag.sh plot_logkv_figure5.py "$out"
