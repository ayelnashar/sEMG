"""200 ms decision windows, ten seeds: three-class ladder (as v3_200.py) and the layered checks of Section IV-H at the
control timescale. Faults are applied to the 5 s cross-participant recordings by the procedure of v4_ext.py and the result is
cut into 200 ms windows; per-window standardization, when drawn, is applied to each 200 ms window. Thresholds are set on
the calibration participants."""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
RES = os.environ.get("EMG_RES", os.path.join(HERE, "results"))
import time, pickle
from v4_ext import *
import core
OUT = os.path.join(RES, "v5_w"); os.makedirs(OUT, exist_ok=True)
WIN = N_TOK_S * PATCH_S; NSUB = N_T // WIN
cut = lambda X: X[:, :NSUB * WIN].reshape(len(X) * NSUB, WIN, N_CH)
rep = lambda v: np.repeat(v, NSUB)
Xs1, ys1, sj1, se1 = cut(X1), rep(y1), rep(s1), rep(ss1); Xs2, ys2 = cut(X2), rep(y2)
keepS = np.isin(ys1, list(D1_MAP)); ymS = np.array([D1_MAP.get(v, -1) for v in ys1])
itr = np.where(np.isin(sj1, range(1, 21)) & np.isin(se1, [1, 2, 3, 4]))[0]
ite = np.where(np.isin(sj1, range(1, 21)) & (se1 == 5))[0]; itg = np.where(sj1 > 20)[0]
mu_, sd_ = norm_fit(Xs1[itr]); nz = lambda X: ((X - mu_) / sd_).astype(np.float32); XN = nz(Xs1)
LO, HI = float(X1[ST].min()), float(X1[ST].max()); TG = IDX["target"]
def perwin(X):
    m = X.mean(1, keepdims=True); s = X.std(1, keepdims=True) + 1e-6; return ((X - m) / s).astype(np.float32)

def run(seed):
    fn = f"{OUT}/w_{seed}.pkl"
    if os.path.exists(fn): return
    t0 = time.time(); core.RNG = np.random.RandomState(seed)
    enc, _ = pretrain(XN[itr], seed=seed, n_tok=N_TOK_S, patch=PATCH_S)
    Zr = embed(enc, XN); a0, b0 = Zr[itr].mean(0), Zr[itr].std(0) + 1e-6
    Zn = lambda A_: ((A_ - a0) / b0).astype(np.float32); ZS = Zn(Zr)
    # three-class ladder
    tr3 = itr[keepS[itr]]; cal = np.isin(sj1[tr3], CALIB_SUBJECTS)
    b = fit_probe(ZS[tr3[~cal]], ymS[tr3[~cal]], ZS[tr3[cal]], ymS[tr3[cal]], KC, seed)
    g = Gate().fit(ZS[tr3[~cal]], ymS[tr3[~cal]], KC)
    R = dict(seed=seed, n_windows=dict(A=len(Xs1), B=len(Xs2)), cond={}); ref = None
    for nm, Zq, yq in [("source_test", ZS[ite[keepS[ite]]], ymS[ite[keepS[ite]]]),
                       ("cross-participant", ZS[itg[keepS[itg]]], ymS[itg[keepS[itg]]]),
                       ("cross-dataset", Zn(embed(enc, nz(np.abs(Xs2)))), ys2),
                       ("mismatch", Zn(embed(enc, nz(Xs2))), ys2)]:
        p, sc = pstats(b, g, Zq); r = summary(p, yq, KC, g, Zq); r["n"] = len(yq)
        r["rest_frac"] = float((p.argmax(1) == 0).mean())
        if ref is None: ref = sc
        else: r["auroc"] = {k: auroc(ref[k], sc[k]) for k in STATS}
        R["cond"][nm] = r
    # six-class probe and layered checks on cross-participant windows
    c6 = np.isin(sj1[itr], CALIB_SUBJECTS); FIT, CAL = itr[~c6], itr[c6]
    base = fit_probe(ZS[FIT], ys1[FIT], ZS[CAL], ys1[CAL], K6, seed); gate = Gate().fit(ZS[FIT], ys1[FIT], K6)
    thr_cal = float(np.percentile(gate.score(ZS[CAL]), OOD_PCT))
    p_te, _ = pstats(base, gate, ZS[ite]); p_tg, _ = pstats(base, gate, ZS[itg]); ytg = ys1[itg]
    R["six"] = dict(source_test=float(balanced_accuracy_score(ys1[ite], p_te.argmax(1))),
                    target=float(balanced_accuracy_score(ytg, p_tg.argmax(1))), thr_cal=thr_cal, thr_fit=float(gate.thr))
    POOLF = dict(core.FAULTS); CONDS = make_conditions(lambda X: X, MU, SD, False, True)
    POOL = list(POOLF) + ["gain x4", "gain x0.25", "envelope 150 ms", "per-window z-score", "400 Hz stream"]
    rng = np.random.RandomState(seed + 7); n5 = len(TG)
    combos = [list(rng.choice(POOL, rng.randint(1, 3), replace=False)) for _ in range(n5)]
    Xf = np.empty((n5 * NSUB, WIN, N_CH), np.float32)
    for i in range(n5):
        X = X1[TG][i:i + 1].copy(); post = False
        for nm in combos[i]:
            if nm in POOLF: X = POOLF[nm](X)
            elif nm == "per-window z-score": post = True
            else: X = CONDS[nm](X) * SD + MU
        Xc = cut(X.astype(np.float32)); Xf[i * NSUB:(i + 1) * NSUB] = perwin(Xc) if post else nz(Xc)
    assert np.array_equal(itg, np.concatenate([np.arange(j * NSUB, (j + 1) * NSUB) for j in TG]))
    Zf = Zn(embed(enc, Xf)); pf, _ = pstats(base, gate, Zf)
    chk_f = contract_score(Xf, mu_, sd_, LO, HI) > 0; chk_c = contract_score(XN[itg], mu_, sd_, LO, HI) > 0
    pc, _ = pstats(base, gate, ZS[CAL]); cthr = np.percentile(pc.max(1), 10)
    gs_c, gs_f = gate.score(ZS[itg]), gate.score(Zf); n = len(itg)
    R["cascade"] = {}; R["cascade_runs"] = {}
    for prev in PREV:
        out = {}
        for rp in range(20):
            r2 = np.random.RandomState(seed * 100 + rp); faulty = np.repeat(r2.rand(n5) < prev, NSUB)
            pm = np.where(faulty[:, None], pf, p_tg); gsc = np.where(faulty, gs_f, gs_c); chk = np.where(faulty, chk_f, chk_c)
            c = cascade(pm, gsc, thr_cal, pm.max(1) >= cthr, chk, faulty, ytg)
            for pol, d in c.items():
                for m_, v in d.items(): out.setdefault(pol, {}).setdefault(m_, []).append(v)
        R["cascade"][prev] = {pol: {m_: float(np.nanmean(v)) for m_, v in d.items()} for pol, d in out.items()}
    pickle.dump(R, open(fn, "wb"))
    m = R["cond"]["mismatch"]; cc = R["cascade"][0.1]
    print(f"[200ms {seed}] {time.time()-t0:.0f}s mismatch bal {m['bal']:.3f} conf {m['conf']:.4f} AUROC conf {m['auroc']['confidence']:.3f} "
          f"dens {m['auroc']['density']:.3f} | six-class tgt {R['six']['target']:.3f} | p=0.1 harm {cc['none']['harmful']:.4f}->"
          f"{cc['range + density + confidence']['harmful']:.4f} clean acc {cc['range + density + confidence']['cov_clean']:.3f}", flush=True)

if __name__ == "__main__":
    for s in [int(v) for v in os.environ.get("SEEDS", "42,43,44,45,46,47,48,49,50,51").split(",")]: run(s)
    print("W DONE", flush=True)
