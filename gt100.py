"""Exact top-100 ground truth (_gt100.i32/.f32, Euclidean) for existing binary datasets."""
import os, sys
import faiss
import numpy as np
BIN = "data/bin"
for name in sys.argv[1:]:
    with open(os.path.join(BIN, f"{name}.txt")) as fh:
        N, D, nq = map(int, fh.read().split())
    X = np.fromfile(os.path.join(BIN, f"{name}_base.f32"), np.float32).reshape(N, D)
    Q = np.fromfile(os.path.join(BIN, f"{name}_query.f32"), np.float32).reshape(nq, D)
    index = faiss.IndexFlatL2(D); index.add(X)
    GD, GI = index.search(Q, 100)
    np.sqrt(np.maximum(GD, 0)).astype(np.float32).tofile(os.path.join(BIN, f"{name}_gt100.f32"))
    GI.astype(np.int32).tofile(os.path.join(BIN, f"{name}_gt100.i32"))
    print(f"{name} gt100 written", flush=True)
