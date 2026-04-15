#!/bin/bash
set -euo pipefail

CKPT="${CKPT:-checkpoints/EqM-B-2.pt}"
MODEL="${MODEL:-EqM-B/2}"
MODES=(none cross_step)
STEPS=(16 32 64)
PORT_BASE="${PORT_BASE:-29700}"

if [[ ! -f "${CKPT}" ]]; then
    echo "Checkpoint not found: ${CKPT}" >&2
    exit 1
fi

port="${PORT_BASE}"
for mode in "${MODES[@]}"; do
    for steps in "${STEPS[@]}"; do
        out_dir="bench_${mode}_nocfg_s${steps}"
        echo "========================================"
        echo "mode=${mode} steps=${steps} cfg=1.0 port=${port}"
        echo "output=${out_dir}"
        echo "========================================"

        MASTER_PORT="${port}" CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" \
        torchrun --nnodes=1 --nproc_per_node=1 sample_gd.py \
            --model "${MODEL}" \
            --ckpt "${CKPT}" \
            --ebm dot \
            --sampler gd \
            --num-fid-samples 2 \
            --global-batch-size 2 \
            --num-sampling-steps "${steps}" \
            --cross-step-mode "${mode}" \
            --cfg-scale 1.0 \
            --benchmark \
            --save-cross-step-trace \
            --skip-save \
            --skip-npz \
            --folder "${out_dir}" \
            $( [[ "${mode}" != "none" ]] && echo "--compare-baseline" )

        port=$((port + 1))
        echo
    done
done

echo "No-CFG cross-step benchmark sweep completed."
