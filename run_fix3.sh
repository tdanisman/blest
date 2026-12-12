#!/bin/bash
# Consolidated re-runs with the rebuilt binaries (fanout fix, box-bound tail fix, memory report, PAT QNAME).
cd "$(dirname "$0")"
T=cpp/ptrie.exe
DS="fashion sift deep glove gist"
S="deep1m deep2m deep5m deep10m bigann1m bigann2m bigann5m bigann10m"
for n in $DS $S; do SKIP=sfb REPS=1 $T data/bin $n 16 256 0 1; done 2>&1 | tee data/fix3_mem.log
for n in $S; do SKIP=f $T data/bin $n 16 256 0 1; done 2>&1 | tee data/fix3_scale.log
for n in $S; do K=100 SKIP=fs $T data/bin $n 16 256 0 1; done 2>&1 | tee -a data/fix3_scale.log
for n in fashion sift deep gist; do QNAME=${n}_selfq NQ=5000 cpp/pat_bench.exe data/bin $n 16 64 0 1; done 2>&1 | tee data/fix3_allknn_pat.log
for n in sift deep gist; do
  for M in 4 8 16 32; do BOXM=$M SKIP=f $T data/bin $n 16 256 0 1; done
  for L in 64 128 512 1024; do SKIP=f $T data/bin $n 16 $L 0 1; done
done 2>&1 | tee data/fix3_ablation.log
PY="venv_mlpack/Scripts/python.exe -I"
OMP_NUM_THREADS=1 $PY mlpack_bench.py query fashion --nq 1000 2>&1 | tee data/exp_mlpack.log
for n in sift deep glove gist; do OMP_NUM_THREADS=1 timeout 7200 $PY mlpack_bench.py query $n --nq 200; done 2>&1 | tee -a data/exp_mlpack.log
for n in fashion sift deep glove gist; do OMP_NUM_THREADS=32 timeout 7200 $PY mlpack_bench.py query $n --nq 1000; done 2>&1 | tee -a data/exp_mlpack.log
for n in fashion sift deep gist; do OMP_NUM_THREADS=32 timeout 10800 $PY mlpack_bench.py allknn $n; done 2>&1 | tee -a data/exp_mlpack.log
echo FIX3DONE
