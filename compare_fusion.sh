#!/bin/bash
set -eu
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 STACK_WORKERS=1
for script in pool value_codes screen_bank nested_codes robustness fusion verify_fusion paired_bank; do python "$script.py"; done
