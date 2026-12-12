#!/bin/bash
cd "$(dirname "$0")"
until grep -q ALLDONE data/bench_baselines_all.log 2>/dev/null; do sleep 60; done
./run_experiments.sh > data/exp_all.log 2>&1
./run_scale.sh > data/exp_scale_all.log 2>&1
echo CHAINDONE
