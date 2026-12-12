import numpy as np, time
rng=np.random.default_rng(0)
for D in (96,128,960):
    X=rng.standard_normal((1_000_000,D),dtype=np.float32)
    Xr=np.empty_like(X); best=1e9
    for r in range(2):
        t=time.perf_counter()
        S=X[rng.choice(len(X),100_000,replace=False)].astype(np.float64)
        mu=S.mean(0); C=(S-mu).T@(S-mu)/(len(S)-1); w,V=np.linalg.eigh(C); V=np.ascontiguousarray(V[:,::-1]).astype(np.float32)
        t1=time.perf_counter()
        mu32=mu.astype(np.float32)
        for i in range(0,len(X),65536):
            np.matmul(X[i:i+65536]-mu32,V,out=Xr[i:i+65536])
        best=min(best,time.perf_counter()-t); fit=t1-t
    print(D, 'total',round(best,2),'fit',round(fit,2)); del X,Xr
