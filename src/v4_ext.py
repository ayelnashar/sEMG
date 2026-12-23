"""Extension experiments: three encoders, held-out thresholds, mixed faults and the amplitude analysis.

TASK=A : Dataset A main split, ten seeds, three encoders (masked-reconstruction transformer from v3_a,
         supervised 1-D CNN, frozen pretrained TinyMyo). Ladder, attenuation, faults, held-out thresholds,
         mixed faults at several prevalences, amplitude/rest mechanism.
TASK=B : within Dataset B, ten participant splits, rectified-input training, three encoders. Sign mismatch and
         sensor faults injected before or after rectification.
"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
RES = os.environ.get("EMG_RES", os.path.join(HERE, "results"))
import time, pickle
from core import *
import core
from lib2 import make_conditions, contract_score
from lib3 import *
import torch.nn as nn

def gap(p, y, ref):
    """Accepted-minus-refused balanced accuracy in percentage points at a given refusal mask."""
    pr = p.argmax(1)
    if ref.sum() <= 5 or (~ref).sum() <= 5: return float("nan")
    return 100 * float(balanced_accuracy_score(y[~ref], pr[~ref]) - balanced_accuracy_score(y[ref], pr[ref]))
import torch.nn.functional as Fn

TASK = os.environ.get("TASK", "A")
ENCS = os.environ.get("ENCS", "transformer,cnn,tinymyo").split(",")
OUT = os.path.join(RES, "v4"); os.makedirs(OUT, exist_ok=True)
V3A = os.environ.get("V3A", os.path.join(RES, "v3_a"))   # saved transformer encoders of the main run
PREV = [0.05, 0.10, 0.20, 0.50]
GAINS = [0.1, 0.25, 0.5, 1.0, 2.0, 4.0]


# ------------------------------------------------------------------ encoders
class CNN(nn.Module):
    """Four strided 1-D convolution blocks and global average pooling (96-d features)."""
    def __init__(s, k, ch=(32, 64, 96, 96)):
        super().__init__(); L = []; c0 = N_CH
        for c in ch:
            L += [nn.Conv1d(c0, c, 9, stride=2, padding=4), nn.BatchNorm1d(c), nn.ReLU()]; c0 = c
        s.body = nn.Sequential(*L); s.drop = nn.Dropout(0.1); s.head = nn.Linear(c0, k)
    def feat(s, x): return s.body(x.transpose(1, 2)).mean(2)
    def forward(s, x): return s.head(s.drop(s.feat(x)))

def train_cnn(X, y, k, seed, epochs=EPOCHS, bs=BATCH):
    seed_all(seed); m = CNN(k).to(DEV)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=0.01)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    Xt, Yt = torch.from_numpy(X), torch.from_numpy(y.astype(np.int64)); n = len(Xt)
    for ep in range(epochs):
        m.train(); perm = torch.randperm(n)
        for i in range(0, n, bs):
            b = perm[i:i + bs]
            if len(b) < 2: continue
            loss = Fn.cross_entropy(m(Xt[b].to(DEV)), Yt[b].to(DEV)); opt.zero_grad(); loss.backward(); opt.step()
        sch.step()
    return m.eval()

_TM = None
TINYMYO_REV = "b655ba12aba69af8f4c4f1b7452d3a18ddb3929b"  # pinned Hugging Face revision
def tinymyo(n_times=1000):
    global _TM
    if _TM is None or _TM[0] != n_times:
        from braindecode.models import TinyMyo
        _TM = (n_times, TinyMyo.from_pretrained("braindecode/tinymyo-pretrained", revision=TINYMYO_REV, n_chans=8, n_outputs=2, n_times=n_times).eval())
    return _TM[1]

@torch.no_grad()
def feats(kind, model, X, bs=128):
    out = []; dev = next(model.parameters()).device
    for i in range(0, len(X), bs):
        xb = torch.from_numpy(np.ascontiguousarray(X[i:i + bs])).to(dev)
        if kind == "transformer": out.append(model(xb)[0].mean(1).cpu().numpy())
        elif kind == "cnn": out.append(model.feat(xb).cpu().numpy())
        else: out.append(model(xb.transpose(1, 2), return_features=True)["features"].mean(2).flatten(1).cpu().numpy())
    return np.concatenate(out).astype(np.float32)

_CACHE = {}
def cached(kind, key, fn):
    """Frozen TinyMyo features of fixed inputs are identical across seeds; compute them once."""
    if kind != "tinymyo": return fn()
    if key not in _CACHE: _CACHE[key] = fn()
    return _CACHE[key]

def n_params(kind, model):
    if kind == "tinymyo": return int(sum(p.numel() for n_, p in model.named_parameters() if not n_.startswith("final_layer")))
    return int(sum(p.numel() for p in model.parameters()))


# ------------------------------------------------------------------ helpers
def cascade(pm, gate_score, gthr, conf_ok, chk, faulty, y):
    dens_ok = gate_score <= gthr; pred = pm.argmax(1)
    pol = {"none": np.ones(len(y), bool), "confidence": conf_ok, "density": dens_ok, "range check": ~chk,
           "range + density": ~chk & dens_ok, "range + density + confidence": ~chk & dens_ok & conf_ok}
    C = {}
    for k, a in pol.items():
        C[k] = dict(cov_clean=float(a[~faulty].mean()), cov_faulty=float(a[faulty].mean()) if faulty.any() else np.nan,
                    bal_accepted=float(balanced_accuracy_score(y[a], pred[a])) if a.sum() > 5 else np.nan,
                    harmful=float((a & (pred != y) & faulty).mean()),
                    err_accepted=float((pred[a] != y[a]).mean()) if a.any() else np.nan)
    return C

def amp(Xin, mu, sd):
    """Window mean in conditioned source units (mean over time and channels)."""
    return (Xin * sd + mu).mean(axis=(1, 2)).astype(np.float32)


# ------------------------------------------------------------------ Dataset A
def run_A(kind, seed):
    fn = f"{OUT}/A_{kind}_{seed}.pkl"
    if os.path.exists(fn): return
    t0 = time.time(); core.RNG = np.random.RandomState(seed)
    is_cal = np.isin(s1[ST], CALIB_SUBJECTS); FIT, CAL = ST[~is_cal], ST[is_cal]
    TE, TG = IDX["source_test"], IDX["target"]
    LO, HI = float(X1[ST].min()), float(X1[ST].max())
    Xn1 = norm(X1)
    if kind == "transformer":
        model = EMGEncoder().to(DEV); model.load_state_dict(torch.load(f"{V3A}/enc_{seed}.pt", map_location=DEV)); model.eval()
    elif kind == "cnn":
        model = train_cnn(Xn1[FIT], y1[FIT], K6, seed)
    else:
        model = tinymyo()
    F = lambda Xin: feats(kind, model, Xin)
    Zr = cached(kind, "A", lambda: F(Xn1)); m0, s0 = Zr[ST].mean(0), Zr[ST].std(0) + 1e-6
    S = lambda Z: ((Z - m0) / s0).astype(np.float32)
    Z = S(Zr); Zs = lambda Xin: S(F(Xin))
    base = fit_probe(Z[FIT], y1[FIT], Z[CAL], y1[CAL], K6, seed); gate = Gate().fit(Z[FIT], y1[FIT], K6)
    thr_cal = float(np.percentile(gate.score(Z[CAL]), OOD_PCT))
    R = dict(kind=kind, seed=seed, params=n_params(kind, model), dim=int(Z.shape[1]), thr_fit=float(gate.thr), thr_cal=thr_cal)
    p_te, sc_te = pstats(base, gate, Z[TE]); sc_te["range check"] = contract_score(Xn1[TE], MU, SD, LO, HI)
    p_tg, sc_tg = pstats(base, gate, Z[TG])
    for nm, p, v in [("source_test", p_te, TE), ("target", p_tg, TG)]:
        R[nm] = summary(p, y1[v], K6, gate, Z[v]); R[nm]["refusal_cal"] = float((gate.score(Z[v]) > thr_cal).mean())
        R[nm]["gap_cal"] = gap(p, y1[v], gate.score(Z[v]) > thr_cal)
    corr = (p_tg.argmax(1) == y1[TG]).astype(float)
    R["target"]["aurc"] = {k: aurc(sc_tg[k], corr) for k in STATS}

    # faults (six-class source test)
    R["faults"] = {}
    for nm, f in core.FAULTS:
        Xin = norm(f(X1[TE])); Zo = Zs(Xin); po, so = pstats(base, gate, Zo)
        so["range check"] = contract_score(Xin, MU, SD, LO, HI)
        R["faults"][nm] = dict(bal=float(balanced_accuracy_score(y1[TE], po.argmax(1))),
                               auroc={k: auroc(sc_te[k], so[k]) for k in ["density", "confidence", "range check"]})
    # gain sweep (six-class source test): mechanism and attenuation
    R["gain"] = {}
    for g in GAINS:
        Xin = norm(X1[TE] * g); Zo = S(cached(kind, ("gain", g), lambda: F(Xin))) if g != 1.0 else Z[TE]
        po, so = pstats(base, gate, Zo)
        so["range check"] = contract_score(Xin, MU, SD, LO, HI); pr = po.argmax(1)
        R["gain"][g] = dict(bal=float(balanced_accuracy_score(y1[TE], pr)), conf=float(po.max(1).mean()),
                            rest_frac=float((pr == 0).mean()), rest_frac_active=float((pr[y1[TE] != 0] == 0).mean()),
                            auroc=({k: auroc(sc_te[k], so[k]) for k in ["density", "confidence", "range check"]}
                                   if g != 1.0 else None))
    # three-class ladder
    st3 = sub3("source_train"); ic = np.isin(s1[st3], CALIB_SUBJECTS)
    b3 = fit_probe(Z[st3[~ic]], ym[st3[~ic]], Z[st3[ic]], ym[st3[ic]], KC, seed)
    g3 = Gate().fit(Z[st3[~ic]], ym[st3[~ic]], KC); thr3_cal = float(np.percentile(g3.score(Z[st3[ic]]), OOD_PCT))
    L = {}; ref = None; AMP = {}
    for nm, Xin, yq, Zq in [("source_test", None, ym[sub3("source_test")], Z[sub3("source_test")]),
                            ("cross-participant", None, ym[sub3("target")], Z[sub3("target")]),
                            ("cross-dataset", norm(np.abs(X2)), y2, None), ("mismatch", norm(X2), y2, None)]:
        if Zq is None: Zq = S(cached(kind, ("ladder", nm), lambda: F(Xin)))
        else: Xin = Xn1[sub3(nm if nm == "source_test" else "target")]
        p3, s3 = pstats(b3, g3, Zq); s3["range check"] = contract_score(Xin, MU, SD, LO, HI)
        r = summary(p3, yq, KC, g3, Zq); r["refusal_cal"] = float((g3.score(Zq) > thr3_cal).mean())
        r["gap_cal"] = gap(p3, yq, g3.score(Zq) > thr3_cal)
        r["rest_frac"] = float((p3.argmax(1) == 0).mean())
        if ref is None: ref = s3
        else: r["auroc"] = {k: auroc(ref[k], s3[k]) for k in ["density", "confidence", "energy", "range check"]}
        L[nm] = r
        if kind == "transformer" and seed == 42:
            a = amp(Xin, MU, SD); AMP[nm] = dict(rest=a[yq == 0], active=a[yq != 0])
    R["ladder3"] = L
    if AMP:
        a = amp(norm(X1[TE] * 0.1), MU, SD); AMP["gain x0.1"] = dict(rest=a[y1[TE] == 0], active=a[y1[TE] != 0])
        R["amp"] = AMP

    # mixed faults at several prevalences; each target window has a clean and one faulty version
    POOLF = dict(core.FAULTS)
    CONDS = make_conditions(lambda X: X, MU, SD, False, True)
    POOL = list(POOLF) + ["gain x4", "gain x0.25", "envelope 150 ms", "per-window z-score", "400 Hz stream"]
    def apply_pool(Xraw, names):
        X = Xraw.copy(); post = False
        for nm in names:
            if nm in POOLF: X = POOLF[nm](X)
            elif nm == "per-window z-score": post = True
            else: X = CONDS[nm](X) * SD + MU
        return CONDS["per-window z-score"](X) if post else norm(X)
    rng = np.random.RandomState(seed + 7); n = len(TG)
    combos = [list(rng.choice(POOL, rng.randint(1, 3), replace=False)) for _ in range(n)]
    Xf = np.stack([apply_pool(X1[TG][i:i + 1], combos[i])[0] for i in range(n)])
    Zf = Zs(Xf); pf, _ = pstats(base, gate, Zf)
    chk_f = contract_score(Xf, MU, SD, LO, HI) > 0; chk_c = contract_score(Xn1[TG], MU, SD, LO, HI) > 0
    pc, _ = pstats(base, gate, Z[CAL]); cthr = np.percentile(pc.max(1), 10)
    gs_c, gs_f = gate.score(Z[TG]), gate.score(Zf)
    R["cascade"] = {}
    for prev in PREV:
        out = {}
        for rep in range(20):
            r2 = np.random.RandomState(seed * 100 + rep); faulty = r2.rand(n) < prev
            pm = np.where(faulty[:, None], pf, p_tg); gsc = np.where(faulty, gs_f, gs_c); chk = np.where(faulty, chk_f, chk_c)
            conf_ok = pm.max(1) >= cthr
            for tname, thr in [("fit", gate.thr), ("cal", thr_cal)]:
                c = cascade(pm, gsc, thr, conf_ok, chk, faulty, y1[TG])
                for pol, d in c.items():
                    for m_, v in d.items(): out.setdefault(tname, {}).setdefault(pol, {}).setdefault(m_, []).append(v)
        R["cascade"][prev] = {t: {pol: {m_: float(np.nanmean(v)) for m_, v in d.items()} for pol, d in o.items()}
                              for t, o in out.items()}
    pickle.dump(R, open(fn, "wb"))
    mm = L["mismatch"]; cc = R["cascade"][0.1]["cal"]
    print(f"[A {kind} {seed}] {time.time()-t0:.0f}s src {R['source_test']['bal']:.3f} tgt {R['target']['bal']:.3f} | "
          f"mismatch bal {mm['bal']:.3f} conf {mm['conf']:.3f} msp {mm['auroc']['confidence']:.3f} dens {mm['auroc']['density']:.3f} "
          f"| x0.1 bal {R['gain'][0.1]['bal']:.3f} msp {R['gain'][0.1]['auroc']['confidence']:.3f} dens {R['gain'][0.1]['auroc']['density']:.3f} "
          f"| p=0.1 harm {cc['none']['harmful']:.3f}->{cc['range + density + confidence']['harmful']:.3f} "
          f"clean acc {cc['range + density + confidence']['cov_clean']:.3f}", flush=True)


# ------------------------------------------------------------------ within Dataset B
def run_B(kind, seed):
    fn = f"{OUT}/B_{kind}_{seed}.pkl"
    if os.path.exists(fn): return
    t0 = time.time(); core.RNG = np.random.RandomState(1000 + seed)
    pids = np.unique(s2); perm = np.random.RandomState(100 + seed).permutation(pids)
    tr_p, te_p = perm[:26], perm[26:]; cal_p = tr_p[-4:]
    itr = np.where(np.isin(s2, tr_p))[0]; ite = np.where(np.isin(s2, te_p))[0]
    cal = np.isin(s2[itr], cal_p); fit, cl = itr[~cal], itr[cal]
    Xtr = np.abs(X2[itr]); mu, sd = norm_fit(Xtr); lo, hi = float(Xtr.min()), float(Xtr.max())
    N = lambda X: ((X - mu) / sd).astype(np.float32)
    if kind == "transformer": model, _ = pretrain(N(Xtr), seed=seed); model = model.cpu().eval()
    elif kind == "cnn": model = train_cnn(N(np.abs(X2[fit])), y2[fit], KC, seed)
    else: model = tinymyo()
    F = lambda Xin: feats(kind, model, Xin)
    Ztr = F(N(Xtr)); m0, s0 = Ztr.mean(0), Ztr.std(0) + 1e-6
    Zs = lambda Xin: ((F(Xin) - m0) / s0).astype(np.float32)
    Zf, Zc = Zs(N(np.abs(X2[fit]))), Zs(N(np.abs(X2[cl])))
    base = fit_probe(Zf, y2[fit], Zc, y2[cl], KC, seed); gate = Gate().fit(Zf, y2[fit], KC)
    yt = y2[ite]; R = dict(kind=kind, seed=seed, cond={})
    sd_ch = np.abs(X2[itr]).std((0, 1)); R["rect_sd_range"] = (float(sd_ch.min()), float(sd_ch.max()))
    sds = X2[itr].std((0, 1)); R["signed_sd_range"] = (float(sds.min()), float(sds.max()))
    conds = {"matched": lambda X: N(np.abs(X)), "signed": lambda X: N(X), "gain x0.1": lambda X: N(np.abs(X) * 0.1)}
    for nm, f in core.FAULTS:
        conds[f"{nm} | after rectification"] = (lambda f: lambda X: N(f(np.abs(X))))(f)
        if nm in ("broadband noise", "motion artefact"):
            conds[f"{nm} | before rectification"] = (lambda f: lambda X: N(np.abs(f(X))))(f)
    ref = None
    for nm, f in conds.items():
        Xin = f(X2[ite]); Z = Zs(Xin); p, sc = pstats(base, gate, Z)
        sc["range check"] = contract_score(Xin, mu, sd, lo, hi)
        r = summary(p, yt, KC, gate, Z); r["rest_frac"] = float((p.argmax(1) == 0).mean())
        if nm == "matched": ref = sc
        else: r["auroc"] = {k: auroc(ref[k], sc[k]) for k in ["density", "confidence", "range check"]}
        R["cond"][nm] = r
    pickle.dump(R, open(fn, "wb"))
    c = R["cond"]["signed"]; nb = R["cond"]["broadband noise | before rectification"]
    print(f"[B {kind} {seed}] {time.time()-t0:.0f}s matched {R['cond']['matched']['bal']:.3f} | signed bal {c['bal']:.3f} "
          f"conf {c['conf']:.3f} msp {c['auroc']['confidence']:.3f} dens {c['auroc']['density']:.3f} | noise pre-rect "
          f"range {nb['auroc']['range check']:.3f} dens {nb['auroc']['density']:.3f}", flush=True)


if __name__ == "__main__":
    SEEDS = [int(s) for s in os.environ.get("SEEDS", "42,43,44,45,46,47,48,49,50,51" if TASK == "A" else "0,1,2,3,4,5,6,7,8,9").split(",")]
    for kind in ENCS:
        for s in SEEDS:
            (run_A if TASK == "A" else run_B)(kind, s)
    print(f"{TASK} DONE", flush=True)
