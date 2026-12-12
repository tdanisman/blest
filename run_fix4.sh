#!/bin/bash
# Timing re-runs of everything that overlapped with the stray run_fix2.sh (14:35-16:20).
cd "$(dirname "$0")"
until grep -q FIX3DONE data/fix3_chain.log 2>/dev/null; do sleep 120; done
T=cpp/ptrie.exe
S="deep1m deep2m deep5m deep10m bigann1m bigann2m bigann5m bigann10m"
for n in $S; do SKIP=f $T data/bin $n 16 256 0 1; done 2>&1 | tee data/fix4_scale.log
for n in $S; do K=100 SKIP=fs $T data/bin $n 16 256 0 1; done 2>&1 | tee -a data/fix4_scale.log
for n in fashion sift deep gist; do QNAME=${n}_selfq NQ=5000 cpp/pat_bench.exe data/bin $n 16 64 0 1; done 2>&1 | tee data/fix4_allknn_pat.log
for n in sift deep gist; do
  for M in 4 8 16 32; do BOXM=$M SKIP=f $T data/bin $n 16 256 0 1; done
  for L in 64 128 512 1024; do SKIP=f $T data/bin $n 16 $L 0 1; done
done 2>&1 | tee data/fix4_ablation.log
OMP_NUM_THREADS=1 venv_mlpack/Scripts/python.exe -I mlpack_bench.py query fashion sift --nq 200 2>&1 | tee data/fix4_mlpack_check.log
echo FIX4DONE
