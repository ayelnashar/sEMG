"""Aggregate the Dataset C control (v5_c.py) and the 200 ms experiment (v5_200.py) into v5_numbers.json, and recompute
the multiple-comparison table with the layered-check test taken from the prevalence design (10 percent faulty windows,
calibration thresholds, all three checks against confidence alone, paired over seeds)."""
import sys, os, glob, json, pickle
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
RES = os.environ.get("EMG_RES", os.path.join(HERE, "results"))
import numpy as np
from scipy.stats import ttest_rel
ENCS = os.environ.get("ENCS", "transformer,cnn,tinymyo").split(",")
ms = lambda v: [float(np.nanmean(v)), float(np.nanstd(v))]
mm = lambda v: [float(np.min(v)), float(np.max(v))]
def load(pat, n=None):
    fs = sorted(glob.glob(os.path.join(RES, pat)))
    if n is not None and len(fs) != n: raise SystemExit(f"{pat}: expected {n} runs, found {len(fs)}")
    return [pickle.load(open(f, "rb")) for f in fs]
NC = len(os.environ.get("SEEDS_B", "0,1,2,3,4,5,6,7,8,9").split(","))   # Dataset C uses the split seeds of Dataset B
NA = len(os.environ.get("SEEDS_A", "42,43,44,45,46,47,48,49,50,51").split(",")); NW = NA  # 200 ms runs use the seeds of the main split
OUT = {"C": {}, "w200": {}}
for kind in ENCS + ["lda"]:
    rs = load(f"v5_c/C_{kind}_*.pkl", NC); C = dict(n_train=rs[0]["n_train"], n_test=rs[0]["n_test"])
    for c in rs[0]["cond"]:
        d = {m: ms([r["cond"][c][m] for r in rs]) for m in ["bal", "conf", "rest_frac", "rest_frac_active"]}
        if "auroc" in rs[0]["cond"][c]:
            d["auroc"] = {k: ms([r["cond"][c]["auroc"][k] for r in rs]) for k in rs[0]["cond"][c]["auroc"]}
            d["auroc_range"] = {k: mm([r["cond"][c]["auroc"][k] for r in rs]) for k in rs[0]["cond"][c]["auroc"]}
            d["msp_below_half"] = int(sum(r["cond"][c]["auroc"]["confidence"] < 0.5 for r in rs))
        C[c] = d
    OUT["C"][kind] = C
W = load("v5_w/w_*.pkl", NW)
OUT["w200"]["n_windows"] = W[0]["n_windows"]
OUT["w200"]["ladder"] = {}
for c in W[0]["cond"]:
    d = {m: ms([r["cond"][c][m] for r in W]) for m in ["bal", "acc", "conf", "rest_frac"]}
    if "auroc" in W[0]["cond"][c]:
        d["auroc"] = {k: ms([r["cond"][c]["auroc"][k] for r in W]) for k in W[0]["cond"][c]["auroc"]}
        d["msp_below_half"] = int(sum(r["cond"][c]["auroc"]["confidence"] < 0.5 for r in W))
    OUT["w200"]["ladder"][c] = d
OUT["w200"]["six"] = {m: ms([r["six"][m] for r in W]) for m in ["source_test", "target"]}
OUT["w200"]["cascade"] = {str(p): {pol: {m: ms([r["cascade"][p][pol][m] for r in W]) for m in W[0]["cascade"][p][pol]}
                                   for pol in W[0]["cascade"][p]} for p in W[0]["cascade"]}
h = lambda rs, pol, f: np.array([f(r)[pol]["harmful"] for r in rs])
a, b = (h(W, p, lambda r: r["cascade"][0.1]) for p in ["range + density + confidence", "none"])
OUT["w200"]["harmful_all_vs_none_pp"] = dict(mean=float(100 * (b - a).mean()), sd=float(100 * (b - a).std()), range=mm(100 * (b - a)),
                                             n_reduced=int((a < b).sum()))
# layered-check test on the prevalence design (5 s windows)
A = load("v4/A_transformer_*.pkl", NA); f5 = lambda r: r["cascade"][0.1]["cal"]
a, b, c0 = (h(A, p, f5) for p in ["range + density + confidence", "confidence", "none"])
OUT["layered_test"] = dict(p=float(ttest_rel(a, b).pvalue), diff_vs_confidence_pp=ms(100 * (b - a)) + mm(100 * (b - a)),
                           diff_vs_none_pp=ms(100 * (c0 - a)) + mm(100 * (c0 - a)), n_reduced_vs_confidence=int((a < b).sum()))
N = json.load(open(os.path.join(RES, "numbers.json")))
tests = {t["name"]: t["p"] for t in N["tests"]}
old = "Harmful acceptance, layered vs confidence"; assert old in tests
tests[old] = OUT["layered_test"]["p"]
names = list(tests); p = np.array([tests[k] for k in names]); m = len(p); o = np.argsort(p); q = np.empty(m); prev = 1.0
for rank, i in reversed(list(enumerate(o, 1))):
    prev = min(prev, p[i] * m / rank); q[i] = prev
OUT["tests"] = [dict(name=names[i], p=float(p[i]), bonf=float(min(1, p[i] * m)), q=float(q[i])) for i in o]
json.dump(OUT, open(os.path.join(RES, "v5_numbers.json"), "w"), indent=1)
print("written", os.path.join(RES, "v5_numbers.json"))
