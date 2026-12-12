#!/bin/bash
# Re-run of all measurements of our method with the rigorous floating-point margins (STRICT=1, default).
# Baselines are unchanged. Logs: data/strict_*.log
cd "$(dirname "$0")"
T=cpp/ptrie.exe
DS="fashion sift deep glove gist"
for n in $DS; do REPS=5 SKIP=f $T data/bin $n 16 256 0 1; done 2>&1 | tee data/strict_main.log
for n in sift gist deep; do for th in 8 16; do SKIP=f $T data/bin $n 16 256 $th 1; done; done 2>&1 | tee data/strict_threads.log
for n in $DS; do for k in 1 100; do K=$k SKIP=f $T data/bin $n 16 256 0 1; done; done 2>&1 | tee data/strict_k.log
for n in $DS; do for B in 1 10 100; do B=$B SKIP=fs $T data/bin $n 16 256 0 1; done; done 2>&1 | tee data/strict_B.log
for n in sift deep gist; do
  TAIL=1 SKIP=f $T data/bin $n 16 256 0 1
  NOBOX=1 SKIP=fs $T data/bin $n 16 256 0 1
  BST0=100000 SKIP=fs $T data/bin $n 16 256 0 1
  for M in 4 8 32; do BOXM=$M SKIP=f $T data/bin $n 16 256 0 1; done
  for b in 4 8 32; do SKIP=f $T data/bin $n $b 256 0 1; done
  for L in 64 128 512 1024; do SKIP=f $T data/bin $n 16 $L 0 1; done
  SKIP=f $T data/bin $n 16 256 0 0
done 2>&1 | tee data/strict_ablation.log
S="deep1m deep2m deep5m deep10m bigann1m bigann2m bigann5m bigann10m"
for n in $S; do SKIP=f $T data/bin $n 16 256 0 1; done 2>&1 | tee data/strict_scale.log
for n in $S; do K=100 SKIP=fs $T data/bin $n 16 256 0 1; done 2>&1 | tee -a data/strict_scale.log
for n in fashion sift deep gist; do SELF=1 K=9 $T data/bin $n 16 256 0 1; done 2>&1 | tee data/strict_allknn.log
echo STRICTDONE
