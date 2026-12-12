#!/bin/bash
# mlpack single/dual-tree baselines, after the main chain (needs data/bin/*_selfq from run_experiments.sh)
cd "$(dirname "$0")"
until grep -q CHAINDONE data/chain.log 2>/dev/null; do sleep 120; done
PY="venv_mlpack/Scripts/python.exe -I"
OMP_NUM_THREADS=1 $PY mlpack_bench.py query fashion --nq 1000 2>&1 | tee data/exp_mlpack.log
for n in sift deep glove gist; do OMP_NUM_THREADS=1 timeout 7200 $PY mlpack_bench.py query $n --nq 200; done 2>&1 | tee -a data/exp_mlpack.log
for n in fashion sift deep glove gist; do OMP_NUM_THREADS=32 timeout 7200 $PY mlpack_bench.py query $n --nq 1000 --algos dual_tree single_tree; done 2>&1 | tee -a data/exp_mlpack.log
for n in fashion sift deep gist; do OMP_NUM_THREADS=32 timeout 10800 $PY mlpack_bench.py allknn $n; done 2>&1 | tee -a data/exp_mlpack.log
echo MLPACKDONE
