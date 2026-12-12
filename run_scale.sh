#!/bin/bash
# WP4: scaling in N (Deep and BIGANN/SIFT at 1M, 2M, 5M, 10M)
cd "$(dirname "$0")"
python export_scale.py deep bigann 2>&1 | tee data/exp_scale.log
S="deep1m deep2m deep5m deep10m bigann1m bigann2m bigann5m bigann10m"
for n in $S; do SKIP=f cpp/ptrie.exe data/bin $n 16 256 0 1; done 2>&1 | tee -a data/exp_scale.log
for n in $S; do K=100 SKIP=fs cpp/ptrie.exe data/bin $n 16 256 0 1; done 2>&1 | tee -a data/exp_scale.log
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python faiss_scale.py $S --threads 1 2>&1 | tee -a data/exp_scale.log
python faiss_scale.py $S --threads 32 2>&1 | tee -a data/exp_scale.log
python export_pdx.py $S --kind ivf 2>&1 | tee -a data/exp_scale.log
for n in $S; do cpp/pdx_bench.exe data/bin $n ivf 0; done 2>&1 | tee -a data/exp_scale.log
for n in $S; do NQ=300 cpp/pat_bench.exe data/bin $n 16 64 0 1; done 2>&1 | tee -a data/exp_scale.log
echo ALLDONE
