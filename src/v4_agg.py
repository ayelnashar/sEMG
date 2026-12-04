"""Aggregate the extension experiments into ext_numbers.json and write the extension tables and figures."""
import sys, os, glob, json, pickle
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
RES = os.environ.get("EMG_RES", os.path.join(HERE, "results"))
import numpy as np
D = os.path.join(RES, "v4")
ENCS = os.environ.get("ENCS", "transformer,cnn,tinymyo").split(",")
NA = len(os.environ.get("SEEDS_A", "42,43,44,45,46,47,48,49,50,51").split(","))
NB = len(os.environ.get("SEEDS_B", "0,1,2,3,4,5,6,7,8,9").split(","))
ms = lambda v: [float(np.nanmean(v)), float(np.nanstd(v))] + ([int(np.sum(~np.isnan(v)))] if np.isnan(v).any() else [])

def load(prefix, kind, n):
    fs = sorted(glob.glob(f"{D}/{prefix}_{kind}_*.pkl"))
    if len(fs) != n:
        raise SystemExit(f"{prefix} {kind}: expected {n} runs, found {len(fs)}")
    return [pickle.load(open(f, "rb")) for f in fs]

def agg(rs, path):
    """Mean and std over runs of a nested key path (list of keys)."""
    vals = []
    for r in rs:
        x = r
        for k in path: x = x[k]
        vals.append(x)
    return ms(vals)

OUT = {"A": {}, "B": {}}
for kind in ENCS:
    rs = load("A", kind, NA); A = {}
    A["params"], A["dim"] = rs[0]["params"], rs[0]["dim"]
    for nm in ["source_test", "target"]:
        A[nm] = {m: agg(rs, [nm, m]) for m in ["bal", "acc", "conf", "refusal", "refusal_cal"]}
        if all("gap_cal" in r[nm] for r in rs): A[nm]["gap_cal"] = agg(rs, [nm, "gap_cal"])
    A["target"]["aurc"] = {k: agg(rs, ["target", "aurc", k]) for k in rs[0]["target"]["aurc"]}
    A["ladder3"] = {}
    for c in rs[0]["ladder3"]:
        d = {m: agg(rs, ["ladder3", c, m]) for m in ["bal", "acc", "conf", "refusal", "refusal_cal", "rest_frac"]}
        for m in ["gap_cal", "bal_accepted", "bal_refused"]:
            if all(m in r["ladder3"][c] for r in rs): d[m] = agg(rs, ["ladder3", c, m])
        if "auroc" in rs[0]["ladder3"][c]:
            d["auroc"] = {k: agg(rs, ["ladder3", c, "auroc", k]) for k in rs[0]["ladder3"][c]["auroc"]}
            d["msp_below_half"] = int(sum(r["ladder3"][c]["auroc"]["confidence"] < 0.5 for r in rs))
        A["ladder3"][c] = d
    A["gain"] = {}
    for g in rs[0]["gain"]:
        d = {m: agg(rs, ["gain", g, m]) for m in ["bal", "conf", "rest_frac", "rest_frac_active"]}
        if rs[0]["gain"][g]["auroc"] is not None:
            d["auroc"] = {k: agg(rs, ["gain", g, "auroc", k]) for k in rs[0]["gain"][g]["auroc"]}
        A["gain"][str(g)] = d
    A["faults"] = {f: {"bal": agg(rs, ["faults", f, "bal"]),
                       "auroc": {k: agg(rs, ["faults", f, "auroc", k]) for k in rs[0]["faults"][f]["auroc"]}}
                   for f in rs[0]["faults"]}
    A["cascade"] = {str(p): {t: {pol: {m: agg(rs, ["cascade", p, t, pol, m]) for m in rs[0]["cascade"][p][t][pol]}
                                 for pol in rs[0]["cascade"][p][t]} for t in rs[0]["cascade"][p]} for p in rs[0]["cascade"]}
    if kind == "transformer":
        amp = [r for r in rs if "amp" in r][0]["amp"]
        A["amp"] = {c: {g: [float(np.mean(v)), float(np.percentile(v, 25)), float(np.percentile(v, 75)), int(len(v))]
                        for g, v in d.items() if len(v)} for c, d in amp.items()}
    OUT["A"][kind] = A
    rb = load("B", kind, NB); B = {"rect_sd_range": rb[0]["rect_sd_range"], "signed_sd_range": rb[0]["signed_sd_range"]}
    for c in rb[0]["cond"]:
        d = {m: agg(rb, ["cond", c, m]) for m in ["bal", "conf", "rest_frac"]}
        if "auroc" in rb[0]["cond"][c]:
            d["auroc"] = {k: agg(rb, ["cond", c, "auroc", k]) for k in rb[0]["cond"][c]["auroc"]}
            d["msp_below_half"] = int(sum(r["cond"][c]["auroc"]["confidence"] < 0.5 for r in rb))
        B[c] = d
    OUT["B"][kind] = B
json.dump(OUT, open(os.path.join(RES, "ext_numbers.json"), "w"), indent=1)
print("written", os.path.join(RES, "ext_numbers.json"))
