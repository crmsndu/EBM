#!/bin/bash
set -euo pipefail

MODES=(none cross_step)
STEPS=(16 32 64 128)
BATCH="${BATCH:-16}"
PY="${PY:-/home/zheng/projects/EBM/EqM/.venv/bin/python}"

for mode in "${MODES[@]}"; do
    for steps in "${STEPS[@]}"; do
        out="bench_cmp_${mode}_b${BATCH}_s${steps}"
        extra=""
        [[ "${mode}" != "none" ]] && extra="--compare-baseline --save-trace"
        echo "=== mode=${mode} steps=${steps} batch=${BATCH} ==="
        "${PY}" cross_step_demo.py \
            --num-steps "${steps}" \
            --batch-size "${BATCH}" \
            --cross-step-mode "${mode}" \
            --benchmark ${extra} \
            --folder "${out}"
    done
done
