# Third-party code (not included; clone into `third_party/`)

| Directory | Source | Commit | Licence | Used for |
|---|---|---|---|---|
| `third_party/PDX_sigmod` | https://github.com/cwida/PDX (SIGMOD 2025 code) | `fdc62f2` (branch `sigmod`) | MIT | PDX-BOND baseline; `cpp/pdx_port.sh` makes the MSVC copy `third_party/PDX_sigmod_msvc` (portability changes only) |
| `third_party/nanoflann` | https://github.com/jlblancoc/nanoflann | `d5ccb31` (v2.0.2) | BSD | k-d tree baseline |
| `third_party/chiang_hpca` | https://github.com/taiwuchiang-gmail/hierarchical-pca-search | `9b7fffe` | MIT | Chiang baseline (work counts) |

FAISS (incl. Panorama), scikit-learn and mlpack are used as installed packages (`requirements.txt`).
