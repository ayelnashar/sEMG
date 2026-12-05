"""Figures 2, 5 and 6 of the revised manuscript, from N.pkl (main run) and ext_numbers.json (extension run)."""
import pickle, json, os, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
RES = os.environ.get("EMG_RES", os.path.join(os.path.dirname(os.path.abspath(__file__)), "results"))
MAIN = os.environ.get("MAIN_RES", RES)
N = pickle.load(open(os.path.join(MAIN, "N.pkl"), "rb"))
E = json.load(open(os.path.join(RES, "ext_numbers.json")))
OUT = os.path.join(RES, "figures"); os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["DejaVu Serif"],
    "font.size": 8.5, "axes.labelsize": 8.5, "axes.titlesize": 8.5,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "figure.dpi": 300, "savefig.dpi": 300, "savefig.bbox": "tight"})
CD, CC, CN, CB, CO = "#b02418", "#1a7a4c", "#6b6b6b", "#2a5d9c", "#c98a00"
W = 3.3
ENC = [("transformer", "masked-reconstruction transformer", CB), ("cnn", "supervised CNN", CO), ("tinymyo", "TinyMyo (frozen)", CC)]

# ---- Fig. 2: ladder, refusal at the held-out threshold ------------------------------
L = N["ladder3"]; LE = E["A"]["transformer"]["ladder3"]
conds = ["source_test", "cross-participant", "cross-dataset", "mismatch"]
lbl = ["source\ntest", "cross-\nparticipant", "cross-\ndataset", "conditioning\nmismatch"]
x = np.arange(4)
fig, ax = plt.subplots(3, 1, figsize=(W, 4.3), sharex=True)
ax[0].errorbar(x, [L[c]["acc"][0] for c in conds], [L[c]["acc"][1] for c in conds], marker="o", ms=3.5, ls="--", color=CN, capsize=2, label="pooled accuracy")
ax[0].errorbar(x, [L[c]["bal"][0] for c in conds], [L[c]["bal"][1] for c in conds], marker="s", ms=3.5, color=CD, capsize=2, label="balanced accuracy")
ax[0].axhline(1/3, color="k", ls=":", lw=0.7); ax[0].set_ylabel("accuracy"); ax[0].set_title("(a) pooled and balanced accuracy")
ax[0].legend(loc="lower left", frameon=False)
ax[1].errorbar(x, [L[c]["conf"][0] for c in conds], [L[c]["conf"][1] for c in conds], marker="o", ms=3.5, color=CC, capsize=2, label="mean confidence")
ax[1].errorbar(x, [L[c]["bal"][0] for c in conds], [L[c]["bal"][1] for c in conds], marker="s", ms=3.5, color=CD, capsize=2, label="balanced accuracy")
ax[1].set_ylabel("value"); ax[1].set_title("(b) mean confidence and balanced accuracy"); ax[1].legend(loc="lower left", frameon=False)
ax[2].bar(x, [LE[c]["refusal_cal"][0] * 100 for c in conds], 0.6, yerr=[LE[c]["refusal_cal"][1] * 100 for c in conds],
          color="#8fa9c9", edgecolor="#333", lw=0.4, capsize=2)
ax[2].set_ylabel("refusal rate (%)"); ax[2].set_title("(c) density refusal at the calibration threshold")
for a in ax: a.set_xticks(x); a.grid(alpha=0.25, axis="y")
ax[2].set_xticklabels(lbl, fontsize=8)
fig.tight_layout(h_pad=0.5); fig.savefig(f"{OUT}/fig2.png"); plt.close(fig)

# ---- Fig. 5: window level and amplitude, then rest predictions versus gain -------------
AJ = json.load(open(os.path.join(RES, "amp.json")))
rows = [("A rest", AJ["A, unit gain"]["rest"]), ("A active", AJ["A, unit gain"]["active"]),
        ("A active ×0.1", AJ["A, gain 0.1"]["active"]), ("B rest, rectified", AJ["B, rectified"]["rest"]),
        ("B active, rectified", AJ["B, rectified"]["active"]), ("B active, signed", AJ["B, signed"]["active"])]
fig, ax = plt.subplots(2, 1, figsize=(W, 4.15), gridspec_kw=dict(height_ratios=[1.1, 1]))
y = np.arange(len(rows))[::-1]; dy = 0.19
for yi, (nm, r) in zip(y, rows):
    for k, off, col, mk in (("mean", dy, CD, "o"), ("mav", -dy, CB, "s")):
        ax[0].plot([r[k]["q25"], r[k]["q75"]], [yi + off, yi + off], color=col, lw=2.0, solid_capstyle="butt")
        ax[0].plot(r[k]["mean"], yi + off, mk, color=col, ms=4, mec="white", mew=0.5)
ax[0].plot([], [], "o-", color=CD, ms=4, lw=2, label="signed mean"); ax[0].plot([], [], "s-", color=CB, ms=4, lw=2, label="mean absolute value")
ax[0].axvline(AJ["A, unit gain"]["rest"]["mav"]["mean"], color=CN, ls=":", lw=0.8)
ax[0].set_yticks(y); ax[0].set_yticklabels([r[0] for r in rows])
ax[0].set_xlabel("source units (mean, interquartile range)"); ax[0].set_title("(a) window level and amplitude")
ax[0].legend(frameon=False, loc="upper center", bbox_to_anchor=(0.35, -0.24), ncol=2, columnspacing=0.8, handlelength=1.5); ax[0].grid(alpha=0.25, axis="x")
g = sorted(float(k) for k in E["A"]["transformer"]["gain"])
for key, lab, col in ENC:
    G = E["A"][key]["gain"]
    ax[1].errorbar(g, [100 * G[str(v)]["rest_frac_active"][0] for v in g], [100 * G[str(v)]["rest_frac_active"][1] for v in g],
                   marker="o", ms=3, color=col, capsize=2, label=lab)
ax[1].set_xscale("log"); ax[1].xaxis.set_minor_locator(matplotlib.ticker.NullLocator()); ax[1].set_xticks(g); ax[1].set_xticklabels([f"{v:g}" for v in g])
ax[1].set_xlabel("gain applied to Dataset A windows"); ax[1].set_ylabel("active windows\npredicted rest (%)")
ax[1].set_title("(b) rest predictions under attenuation"); ax[1].grid(alpha=0.25)
h, _ = ax[1].get_legend_handles_labels(); ax[1].legend(h, ["transformer", "CNN", "TinyMyo"], frameon=False, loc="upper right")
fig.tight_layout(h_pad=1.0); fig.savefig(f"{OUT}/fig5.png"); plt.close(fig)

# ---- Fig. 6: layered checks at several prevalences ------------------------------------
C = E["A"]["transformer"]["cascade"]; prev = sorted(C, key=float)
pols = [("none", "no gate", CN, "o", "--"), ("confidence", "max softmax", CC, "s", "-"), ("density", "density", CD, "^", "-"),
        ("range check", "range check", CO, "D", "-"), ("range + density + confidence", "all three", CB, "o", "-")]
fig, ax = plt.subplots(2, 1, figsize=(W, 4.0))
px = [100 * float(p) for p in prev]
for k, lab, col, mk, ls in pols:
    ax[0].errorbar(px, [100 * C[p]["cal"][k]["harmful"][0] for p in prev], [100 * C[p]["cal"][k]["harmful"][1] for p in prev],
                   marker=mk, ms=3, ls=ls, color=col, capsize=2, label=lab)
ax[0].set_xscale("log"); ax[0].xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
ax[0].set_xticks(px); ax[0].set_xticklabels([f"{v:g}" for v in px])
ax[0].set_xlabel("faulty windows (%)"); ax[0].set_ylabel("faulty, accepted and\nmisclassified (%)")
ax[0].set_title("(a) harmful acceptance"); ax[0].grid(alpha=0.25); ax[0].legend(frameon=False, ncol=2)
P0 = C["0.1"]["cal"]; ks = [p[0] for p in pols]; labs = ["no\ngate", "max\nsoftmax", "density", "range\ncheck", "all\nthree"]
xx = np.arange(len(ks)); w = 0.38
ax[1].bar(xx - w / 2, [100 * (1 - P0[k]["cov_clean"][0]) for k in ks], w, color=CB, label="clean rejected")
ax[1].bar(xx + w / 2, [100 * P0[k]["cov_faulty"][0] for k in ks], w, color="#d9a29b", label="faulty accepted")
ax[1].set_xticks(xx); ax[1].set_xticklabels(labs, fontsize=8); ax[1].set_ylabel("windows (%)")
ax[1].set_title("(b) clean rejected and faulty accepted, 10% faulty"); ax[1].grid(alpha=0.25, axis="y"); ax[1].set_ylim(0, 128); ax[1].legend(frameon=False, loc="upper center", ncol=2, columnspacing=0.8, handlelength=1.2)
fig.tight_layout(h_pad=0.8); fig.savefig(f"{OUT}/fig6.png"); plt.close(fig)
print("figures written to", OUT)
