#!/bin/bash
# Work packages 3-7 after the baselines. Sequential; each section logs to data/exp_*.log
cd "$(dirname "$0")"
for b in build build_pat build_pdx; do cmd //c "cpp\\$b.bat" 2>&1 | grep -iv "vswhere\|operable"; done
T=cpp/ptrie.exe
DS="fashion sift deep glove gist"
# WP5: main table, 5 repeats, mean +- sd, memory, build time
for n in $DS; do REPS=5 SKIP=f $T data/bin $n 16 256 0 1; done 2>&1 | tee data/exp_main.log
# WP5: thread scaling (batch + single)
for n in sift gist deep; do for th in 8 16; do SKIP=f $T data/bin $n 16 256 $th 1; done; done 2>&1 | tee data/exp_threads.log
# WP4: k and batch-size sweeps
for n in $DS; do for k in 1 100; do K=$k SKIP=f $T data/bin $n 16 256 0 1; done; done 2>&1 | tee data/exp_k.log
for n in $DS; do for B in 1 10 100; do B=$B SKIP=fs $T data/bin $n 16 256 0 1; done; done 2>&1 | tee data/exp_B.log
# WP3: ablations (batch mode; sift, deep, gist)
for n in sift deep gist; do
  TAIL=1 SKIP=f $T data/bin $n 16 256 0 1
  NOBOX=1 SKIP=fs $T data/bin $n 16 256 0 1
  BST0=100000 SKIP=fs $T data/bin $n 16 256 0 1          # no staged early abandon (one stage = full Dp)
  BSTG=4 SKIP=fs $T data/bin $n 16 256 0 1
  BST0=16 SKIP=fs $T data/bin $n 16 256 0 1
  for M in 4 8 32; do BOXM=$M SKIP=f $T data/bin $n 16 256 0 1; done
  for b in 4 8 32; do SKIP=f $T data/bin $n $b 256 0 1; done
  for L in 64 128 512 1024; do SKIP=f $T data/bin $n 16 $L 0 1; done
  SKIP=f $T data/bin $n 16 256 0 0                       # row layout (single-query mode ablation)
done 2>&1 | tee data/exp_ablation.log
# WP6: spectral twins, our method on twins, cost model
python make_twins.py $DS 2>&1 | tee data/exp_twins.log
for n in $DS; do SKIP=f $T data/bin ${n}_twin 16 256 0 1; done 2>&1 | tee -a data/exp_twins.log
python cost_model.py $DS --nq 50 2>&1 | tee data/exp_costmodel.log
# WP7: exact kNN graph (10 NN incl. self)
python allknn_faiss.py prep fashion sift deep gist 2>&1 | tee data/exp_allknn.log
python allknn_faiss.py faiss fashion sift deep gist 2>&1 | tee -a data/exp_allknn.log
for n in fashion sift deep gist; do SELF=1 K=9 $T data/bin $n 16 256 0 1; done 2>&1 | tee -a data/exp_allknn.log
for n in fashion sift deep gist; do QNAME=${n}_selfq cpp/pdx_bench.exe data/bin $n ivf 0; done 2>&1 | tee -a data/exp_allknn.log
for n in fashion sift deep gist; do QNAME=${n}_selfq NQ=2000 cpp/pat_bench.exe data/bin ${n} 16 64 0 1; done 2>&1 | tee -a data/exp_allknn.log
echo ALLDONE
