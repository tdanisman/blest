#!/bin/bash
# Re-runs after the fanout fix / failed rebuild; starts after the mlpack chain.
cd "$(dirname "$0")"
until grep -q MLPACKDONE data/mlpack_chain.log 2>/dev/null; do sleep 120; done
cmd //c "cpp\build.bat" 2>&1 | grep -iv "vswhere\|operable"
cmd //c "cpp\build_pat.bat" 2>&1 | grep -iv "vswhere\|operable"
cmd //c "cpp\build_pdx.bat" 2>&1 | grep -iv "vswhere\|operable"
T=cpp/ptrie.exe
DS="fashion sift deep glove gist"
S="deep1m deep2m deep5m deep10m bigann1m bigann2m bigann5m bigann10m"
python gt100.py $DS 2>&1 | tee data/fix_gt100.log
# memory + build (no search)
for n in $DS $S; do SKIP=sfb REPS=1 $T data/bin $n 16 256 0 1; done 2>&1 | tee data/fix_mem.log
# scaling with the fanout fix
for n in $S; do SKIP=f $T data/bin $n 16 256 0 1; done 2>&1 | tee data/fix_scale.log
for n in $S; do K=100 SKIP=fs $T data/bin $n 16 256 0 1; done 2>&1 | tee -a data/fix_scale.log
# k = 100 on the main sets
for n in $DS; do K=100 SKIP=f $T data/bin $n 16 256 0 1; done 2>&1 | tee data/fix_k100.log
# kNN graph: PDX-BOND and PAT on the 20,000 self-queries
for n in fashion sift deep gist; do QNAME=${n}_selfq cpp/pdx_bench.exe data/bin $n ivf 0; done 2>&1 | tee data/fix_allknn.log
for n in fashion sift deep gist; do QNAME=${n}_selfq NQ=5000 cpp/pat_bench.exe data/bin $n 16 64 0 1; done 2>&1 | tee -a data/fix_allknn.log
echo FIXDONE
