#!/bin/bash
# After run_fix.sh: rebuild (box-bound tail fix), M / L ablations with the fanout fix, then mlpack.
cd "$(dirname "$0")"
until grep -q FIXDONE data/fix_chain.log 2>/dev/null; do sleep 120; done
cmd //c "cpp\build.bat" 2>&1 | grep -iv "vswhere\|operable"
T=cpp/ptrie.exe
for n in sift deep gist; do
  for M in 4 8 16 32; do BOXM=$M SKIP=f $T data/bin $n 16 256 0 1; done
  for L in 64 128 512 1024; do SKIP=f $T data/bin $n 16 $L 0 1; done
done 2>&1 | tee data/fix2_ablation.log
PY="venv_mlpack/Scripts/python.exe -I"
OMP_NUM_THREADS=1 $PY mlpack_bench.py query fashion --nq 1000 2>&1 | tee data/exp_mlpack.log
for n in sift deep glove gist; do OMP_NUM_THREADS=1 timeout 7200 $PY mlpack_bench.py query $n --nq 200; done 2>&1 | tee -a data/exp_mlpack.log
for n in fashion sift deep glove gist; do OMP_NUM_THREADS=32 timeout 7200 $PY mlpack_bench.py query $n --nq 1000; done 2>&1 | tee -a data/exp_mlpack.log
for n in fashion sift deep gist; do OMP_NUM_THREADS=32 timeout 10800 $PY mlpack_bench.py allknn $n; done 2>&1 | tee -a data/exp_mlpack.log
echo FIX2DONE
