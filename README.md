# BLEST — Batched Leaf-sharing Exact Search over a PCA Trie

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25121349.svg)](https://doi.org/10.5281/zenodo.25121349)

Code, experiment scripts and raw result logs for the paper

> T. Danışman, *BLEST: Batched exact nearest-neighbour search that executes index pruning as dense tiled computation*, submitted to Pattern Recognition.

BLEST answers exact k-nearest-neighbour queries in batches. Points are organised in a trie over PCA coordinates whose
nodes keep bounding boxes; a batch of queries is advanced in best-first rounds, the (leaf, query) pairs of a round
are regrouped by leaf, and each leaf is scanned for all its queries by a register-tiled AVX2 kernel with staged
prefix lower bounds. Pruning tests carry rigorous floating-point error margins, so results are exact.

## Contents

| Path | What |
|---|---|
| `cpp/ptrie.cpp` | BLEST (single-query and batched search, exact k-NN graph) — C++17, AVX2, OpenMP |
| `cpp/pat_bench.cpp`, `cpp/kd_bench.cpp`, `cpp/pdx_bench.cpp` | PAT re-implementation, nanoflann k-d tree, PDX-BOND driver |
| `cpp/build*.bat`, `cpp/pdx_port.sh` | Build scripts (MSVC 2022) and the MSVC port of the PDX headers |
| `export_bin.py`, `export_scale.py`, `gt100.py`, `export_pdx.py` | Data preparation: PCA rotation, binary export, exact ground truth |
| `faiss_bench.py`, `faiss_scale.py`, `panorama_bench.py`, `mlpack_bench.py`, `balltree_bench.py`, `chiang_bench.py`, `allknn_faiss.py`, … | Baselines |
| `make_twins.py`, `cost_model.py` | Gaussian spectral twins and the spectral cost model |
| `pca_timing.py` | Timing of the PCA step reported in the paper |
| `run_*.sh` | Experiment chains (Git Bash on Windows); `run_strict.sh` produces all BLEST numbers of the paper |
| `data/*.log` | Raw logs of all runs |
| `paper/make_*.py` | Figures and graphical abstract of the paper, generated from the logs |

## Which log feeds which result

| Result in the paper | Log(s) in `data/` | Produced by |
|---|---|---|
| BLEST, all tables and figures (`STRICT=1`, the default) | `strict_main.log` (main table, 5 runs), `strict_threads.log`, `strict_k.log`, `strict_B.log`, `strict_ablation.log`, `strict_scale.log`, `strict_allknn.log` (3 runs; graphs 1 run) | `run_strict.sh` |
| FAISS Flat, main table | `faiss_main.log` | `run_faiss_main.sh` |
| PDX-BOND, main table | `bench_pdx_bond.log` | `cpp/pdx_bench.exe` |
| Panorama, main table | `bench_baselines_panorama.log` | `panorama_bench.py` |
| PAT, main table (best of `nc` 4/16, leaf 64) | `bench_baselines_all.log` | `cpp/pat_bench.exe` |
| k-d tree, ball tree, Chiang | `bench_baselines_kd.log`, `bench_baselines_balltree.log`, `bench_baselines_chiang.log` | `kd_bench.exe`, `balltree_bench.py`, `chiang_bench.py` |
| mlpack, main table (best of four) | `fix4_mlpack_check.log`, `exp_mlpack.log` | `mlpack_bench.py` |
| Scaling (FAISS, PDX-BOND, PAT) | `exp_scale.log`, `fix_scale.log` | `run_scale.sh` |
| k-NN graph: FAISS / PDX-BOND / PAT / mlpack | `exp_allknn.log` / `fix_allknn.log` / `fix4_allknn_pat.log` / `exp_mlpack.log` | `allknn_faiss.py`, `pdx_bench.exe`, `run_fix4.sh`, `mlpack_bench.py` |
| Cost model and Gaussian twins | `exp_costmodel.log` | `cost_model.py`, `make_twins.py` |

Other logs are development runs, kept for completeness; some contain superseded measurements.

## Reproducing

Tested on Windows 11, Intel Core i9-13900K, MSVC 14.44, Python 3.11.

1. **Data** (public benchmarks, not redistributed here). Put into `data/`:
   * ANN-Benchmarks HDF5 files: `sift-128-euclidean.hdf5`, `gist-960-euclidean.hdf5`, `glove-100-angular.hdf5`,
     `fashion-mnist-784-euclidean.hdf5`, `deep-image-96-angular.hdf5` (http://ann-benchmarks.com).
   * BIGANN (big-ann-benchmarks): the first 10M vectors of `base.1B.u8bin` as `data/bigann/base.10M.u8bin.part`
     and `data/bigann/query.public.10K.u8bin`.
2. **Third-party code**: see `THIRD_PARTY.md`; then `sh cpp/pdx_port.sh`.
3. **Python**: `pip install -r requirements.txt`; mlpack 4.8 in a separate environment `venv_mlpack`
   (`pip install mlpack==4.8.0`).
4. **Export**: `python export_bin.py sift gist glove fashion deep`, `python export_scale.py deep bigann`,
   `python gt100.py ...`, `python make_twins.py ...` (see each script's header).
5. **Build**: `cmd /c cpp\build.bat` (and `build_pat.bat`, `build_kd.bat`, `build_pdx.bat`).
6. **Run**: `bash run_strict.sh` (BLEST), `bash run_faiss_main.sh` (FAISS, main table), `bash run_baselines.sh`, `bash run_scale.sh`, `bash run_mlpack.sh`.
7. **Figures**: `python paper/make_figs.py` (reads `data/*.log`).

`cpp/ptrie.exe` usage: `ptrie <bin_dir> <name> [b=16] [L=256] [threads=0 (all)] [mode=1]`; environment variables
`K`, `B` (batch size), `REPS`, `STRICT`, `SELF=1` (exact k-NN graph) and the ablation switches documented in the source.

## Citation

See `CITATION.cff`. Archived on Zenodo. The paper uses v1.1.0: https://doi.org/10.5281/zenodo.25122682. The concept DOI https://doi.org/10.5281/zenodo.25121349 always resolves to the latest version.

## Licence

MIT (see `LICENSE`). Third-party components keep their own licences (`THIRD_PARTY.md`).
