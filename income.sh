#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 WORKERS=2
python models.py
for model in MLP RealMLP TabM; do python networks.py "$model"; done
python -c 'import staircase; staircase.run(True)'
for script in prepare add eng joint signals neighbors tails candidates stability build_candidate uncertainty alternatives; do
    python "$script.py"
done
