#!/bin/sh
# FAISS IndexFlatL2 main-comparison numbers (Table "main"): 1 thread (OpenMP and BLAS restricted to one thread,
# BLAS threshold 20) and all 32 threads (best of BLAS threshold 20 and FAISS's default), best of 3 each.
cd "$(dirname "$0")"
DS="fashion sift deep glove gist"
LOG=data/faiss_main.log; : > $LOG
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python faiss_scale.py $DS --threads 1 2>&1 | tee -a $LOG
python faiss_scale.py $DS --threads 32 --blas_threshold 20 2>&1 | tee -a $LOG
python faiss_scale.py $DS --threads 32 --blas_threshold 128000 2>&1 | tee -a $LOG
echo FAISSMAINDONE | tee -a $LOG
