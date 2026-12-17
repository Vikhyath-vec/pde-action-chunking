"""Input history on the linear separation example. Least-squares linear surrogates with k past frames in and c frames
out, fitted on the first k+c frames, 61 frames or 401 frames of 1024 records. Reports teacher-forced error, spectral
radius of the history map and rollout error, and checks whether k observed frames determine the full state.

  python experiments/separation_example/history_theory.py"""
import json
import numpy as np
from scipy.linalg import expm
NU,B,K,SIG,NM,DT,NF=1.0,1.5,1.0,0.1,48,0.05,401
n=np.arange(1,NM+1); L=np.diag(-NU*n**2.0)+B*(np.eye(NM,k=1)+np.eye(NM,k=-1)); M=expm(DT*L)
rng=np.random.default_rng(0); N=1280
a=np.zeros((N,NM)); z=rng.standard_normal(N); a[:,0]=z; a[:,1]=K*z+SIG*rng.standard_normal(N); a[:,2]=SIG*rng.standard_normal(N)
X=np.zeros((N,NF)); s=a.copy()
for f in range(NF):
    X[:,f]=s[:,0]; s=s@M.T
tr,te=X[:1024],X[1024:]
def fit(k,c,frames):
    # windows: inputs frames t..t+k-1, outputs t+k..t+k+c-1, t=0..frames-k-c
    I=np.concatenate([tr[:,t:t+k] for t in range(frames-k-c+1)]); O=np.concatenate([tr[:,t+k:t+k+c] for t in range(frames-k-c+1)])
    W=np.linalg.lstsq(I,O,rcond=1e-12)[0].T   # c x k
    ev=np.linalg.eigvalsh(I.T@I/len(I))
    tf=np.sqrt(np.mean((I@W.T-O)**2))/np.sqrt(np.mean(O**2))
    return W,ev[0],tf
def callmap(W,k,c):
    # history (k) -> new history after one call
    A=np.vstack([np.eye(k),W]) if False else None
    T=np.zeros((k,k))
    full=np.vstack([np.eye(k),W])          # (k+c) x k: old history then outputs
    return full[-k:]
def roll(W,k,c):
    h=te[:,:k].copy(); out=[h]
    while sum(o.shape[1] for o in out)<NF:
        o=h@W.T; out.append(o); h=np.concatenate([h,o],1)[:,-k:]
    P=np.concatenate(out,1)[:,:NF]
    return np.sqrt(np.mean((P-te)**2,0))/np.sqrt(np.mean(te[:,0]**2))
OUT={}
for name,fr in (("init",None),("rec3",61),("full",401)):
    print("==",name)
    for k in (1,2,3,4,6):
        for c in (1,max(k,8),16):
            frames=fr or k+c
            W,lmin,tf=fit(k,c,frames)
            rho=max(abs(np.linalg.eigvals(callmap(W,k,c))))
            e=roll(W,k,c)
            OUT[f"{name}_k{k}_c{c}"]=dict(tf=float(tf),lam_min=float(lmin),radius_call=float(rho),radius_frame=float(rho**(1/c)),err_t5=float(e[100]),err_t20=float(e[400]))
            print(f"k={k} c={c:2d}: tf {tf:.1e}  lam_min {lmin:.1e}  radius/call {rho:.4f} per-frame {rho**(1/c):.4f}  err@t=5 {e[100]:.2e} @20 {e[400]:.2e}")

# observability: rank of [P; PS; ...; PS^(k-1)] for the leading m modes (numerical rank at 1e-12 of the largest)
for m in (4, 6, 8):
    n=np.arange(1,m+1); Lm=np.diag(-NU*n**2.0)+B*(np.eye(m,k=1)+np.eye(m,k=-1)); Sm=expm(DT*Lm)
    O=np.array([np.linalg.matrix_power(Sm,j)[0] for j in range(m)]); sv=np.linalg.svd(O,compute_uv=False)
    OUT[f"obs_m{m}"]=dict(sigma_min=float(sv[-1]),sigma_max=float(sv[0]))
    print(f"m={m}: singular values of the {m}-frame observation map from {sv[0]:.2g} down to {sv[-1]:.2g}")
json.dump(OUT,open("experiments/separation_example/results/history_theory.json","w"),indent=1)
print("saved experiments/separation_example/results/history_theory.json")
