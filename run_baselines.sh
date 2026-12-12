#!/bin/bash
# Sequential baseline runs (one at a time so timings do not interfere). Logs: data/bench_baselines_*.log
cd "$(dirname "$0")"
DS="fashion sift deep glove gist"
# 1) PAT parameter sweep on SIFT (300 queries, 1 rep), then best settings on all datasets
for nc in 2 4 8 16; do for lf in 16 64 256; do NQ=300 cpp/pat_bench.exe data/bin sift $nc $lf 0 1; done; done 2>&1 | tee data/bench_baselines_pat_sweep.log
for n in $DS; do for nc in 4 16; do cpp/pat_bench.exe data/bin $n $nc 64 0 3; done; done 2>&1 | tee data/bench_baselines_pat.log
# 2) Panorama (FAISS), single-core then 32 threads
for n in $DS; do OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python panorama_bench.py $n --threads 1; python panorama_bench.py $n --threads 32; done 2>&1 | tee data/bench_baselines_panorama.log
# 3) nanoflann k-d tree (200 queries)
for n in $DS; do cpp/kd_bench.exe data/bin $n 32 0 200; done 2>&1 | tee data/bench_baselines_kd.log
# 4) sklearn BallTree (100 queries)
OMP_NUM_THREADS=1 python balltree_bench.py $DS --nq 100 2>&1 | tee data/bench_baselines_balltree.log
# 5) Chiang 2026 (work counts, exactness; NumPy)
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -I chiang_bench.py $DS --nq 100 2>&1 | tee data/bench_baselines_chiang.log
echo ALLDONE
