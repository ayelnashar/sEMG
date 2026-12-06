"""Within Dataset C (Cote-Allard et al., signed Myo recordings with documented ethics approval): ten participant
splits, rectified-input training, three encoders, seven classes. Sign mismatch and attenuation on the same test windows.
Windows hold 960 samples (48 tokens for the transformer)."""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
RES = os.environ.get("EMG_RES", os.path.join(HERE, "results"))
import time, pickle
import numpy as np
from v4_ext import *
import core
C = np.load(os.path.join(core.DATA, "d3.npz")); X3, y3, s3 = C["X"], C["y"], C["subj"]
K7, NT = 7, X3.shape[1]; N_TOK_C = NT // PATCH
OUT = os.path.join(RES, "v5_c"); os.makedirs(OUT, exist_ok=True)

def run_C(kind, seed):
    fn = f"{OUT}/C_{kind}_{seed}.pkl"
    if os.path.exists(fn): return
    t0 = time.time()
    pids = np.unique(s3); perm = np.random.RandomState(100 + seed).permutation(pids)
    n_tr = int(round(len(pids) * 26 / 38)); tr_p, te_p = perm[:n_tr], perm[n_tr:]; cal_p = tr_p[-4:]
    itr = np.where(np.isin(s3, tr_p))[0]; ite = np.where(np.isin(s3, te_p))[0]
    cal = np.isin(s3[itr], cal_p); fit, cl = itr[~cal], itr[cal]
    Xtr = np.abs(X3[itr]); mu, sd = norm_fit(Xtr); lo, hi = float(Xtr.min()), float(Xtr.max())
    N = lambda X: ((X - mu) / sd).astype(np.float32)
    if kind == "transformer": model, _ = pretrain(N(Xtr), seed=seed, n_tok=N_TOK_C); model = model.cpu().eval()
    elif kind == "cnn": model = train_cnn(N(np.abs(X3[fit])), y3[fit], K7, seed)
    else: model = tinymyo(NT)
    F = lambda Xin: feats(kind, model, Xin)
    Ztr = F(N(Xtr)); m0, s0 = Ztr.mean(0), Ztr.std(0) + 1e-6
    Zs = lambda Xin: ((F(Xin) - m0) / s0).astype(np.float32)
    Zf, Zc = Zs(N(np.abs(X3[fit]))), Zs(N(np.abs(X3[cl])))
    base = fit_probe(Zf, y3[fit], Zc, y3[cl], K7, seed); gate = Gate().fit(Zf, y3[fit], K7)
    yt = y3[ite]; R = dict(kind=kind, seed=seed, n_train=len(itr), n_test=len(ite), n_test_participants=len(te_p), cond={})
    conds = {"matched": lambda X: N(np.abs(X)), "signed": lambda X: N(X), "gain x0.1": lambda X: N(np.abs(X) * 0.1)}
    ref = None
    for nm, f in conds.items():
        Xin = f(X3[ite]); Z = Zs(Xin); p, sc = pstats(base, gate, Z)
        sc["range check"] = contract_score(Xin, mu, sd, lo, hi)
        r = summary(p, yt, K7, gate, Z); pr = p.argmax(1)
        r["rest_frac"] = float((pr == 0).mean()); r["rest_frac_active"] = float((pr[yt != 0] == 0).mean())
        if nm == "matched": ref = sc
        else: r["auroc"] = {k: auroc(ref[k], sc[k]) for k in ["density", "confidence", "range check"]}
        R["cond"][nm] = r
    pickle.dump(R, open(fn, "wb"))
    c, g = R["cond"]["signed"], R["cond"]["gain x0.1"]
    print(f"[C {kind} {seed}] {time.time()-t0:.0f}s matched {R['cond']['matched']['bal']:.3f} | signed bal {c['bal']:.3f} "
          f"conf {c['conf']:.3f} msp {c['auroc']['confidence']:.3f} dens {c['auroc']['density']:.3f} rest {c['rest_frac']:.3f} | "
          f"x0.1 bal {g['bal']:.3f} msp {g['auroc']['confidence']:.3f} dens {g['auroc']['density']:.3f}", flush=True)

def run_C_lda(seed):
    """Classical pipeline on the same splits: time-domain features with shrinkage LDA."""
    fn = f"{OUT}/C_lda_{seed}.pkl"
    if os.path.exists(fn): return
    from lib2 import td_features, LDABaseline
    pids = np.unique(s3); perm = np.random.RandomState(100 + seed).permutation(pids)
    n_tr = int(round(len(pids) * 26 / 38)); tr_p, te_p = perm[:n_tr], perm[n_tr:]; cal_p = tr_p[-4:]
    itr = np.where(np.isin(s3, tr_p))[0]; ite = np.where(np.isin(s3, te_p))[0]; fit = itr[~np.isin(s3[itr], cal_p)]
    lb = LDABaseline().fit(td_features(np.abs(X3[fit])), y3[fit], K7); yt = y3[ite]
    R = dict(kind="lda", seed=seed, n_train=len(itr), n_test=len(ite), cond={}); ref = None
    for nm, Xraw in [("matched", np.abs(X3[ite])), ("signed", X3[ite]), ("gain x0.1", np.abs(X3[ite]) * 0.1)]:
        p, sc = lb.run(td_features(Xraw)); pr = p.argmax(1)
        r = dict(bal=float(balanced_accuracy_score(yt, pr)), conf=float(p.max(1).mean()), rest_frac=float((pr == 0).mean()),
                 rest_frac_active=float((pr[yt != 0] == 0).mean()))
        if ref is None: ref = sc
        else: r["auroc"] = {k: auroc(ref[k], sc[k]) for k in sc}
        R["cond"][nm] = r
    pickle.dump(R, open(fn, "wb"))

if __name__ == "__main__":
    for s in [int(v) for v in os.environ.get("SEEDS", "0,1,2,3,4,5,6,7,8,9").split(",")]: run_C_lda(s)
    for kind in ENCS:
        for s in [int(v) for v in os.environ.get("SEEDS", "0,1,2,3,4,5,6,7,8,9").split(",")]: run_C(kind, s)
    print("C DONE", flush=True)
