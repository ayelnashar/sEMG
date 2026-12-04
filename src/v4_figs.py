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
    "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7,
    "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "figure.dpi": 300, "savefig.dpi": 300, "savefig.bbox": "tight"})
CD, CC, CN, CB, CO = "#b02418", "#1a7a4c", "#6b6b6b", "#2a5d9c", "#c98a00"
W = 3.4
ENC = [("transformer", "masked-reconstruction transformer", CB), ("cnn", "supervised CNN", CO), ("tinymyo", "TinyMyo (frozen)", CC)]

# ---- Fig. 2: ladder, refusal at the held-out threshold ------------------------------
L = N["ladder3"]; LE = E["A"]["transformer"]["ladder3"]
conds = ["source_test", "cross-participant", "cross-dataset", "mismatch"]
lbl = ["source\ntest", "cross-\nparticipant", "cross-\ndataset", "conditioning\nmismatch"]
x = np.arange(4)
fig, ax = plt.subplots(3, 1, figsize=(W, 4.6))
ax[0].errorbar(x, [L[c]["acc"][0] for c in conds], [L[c]["acc"][1] for c in conds], marker="o", ms=3.5, ls="--", color=CN, capsize=2, label="pooled accuracy")
ax[0].errorbar(x, [L[c]["bal"][0] for c in conds], [L[c]["bal"][1] for c in conds], marker="s", ms=3.5, color=CD, capsize=2, label="balanced accuracy")
ax[0].axhline(1/3, color="k", ls=":", lw=0.7); ax[0].set_ylabel("accuracy"); ax[0].set_title("(a) pooled accuracy conceals the collapse")
ax[0].legend(loc="lower left", frameon=False)
ax[1].errorbar(x, [L[c]["conf"][0] for c in conds], [L[c]["conf"][1] for c in conds], marker="o", ms=3.5, color=CC, capsize=2, label="mean confidence")
ax[1].errorbar(x, [L[c]["bal"][0] for c in conds], [L[c]["bal"][1] for c in conds], marker="s", ms=3.5, color=CD, capsize=2, label="balanced accuracy")
ax[1].set_ylabel("value"); ax[1].set_title("(b) confidence stays high while accuracy falls"); ax[1].legend(loc="lower left", frameon=False)
ax[2].bar(x, [LE[c]["refusal_cal"][0] * 100 for c in conds], 0.6, yerr=[LE[c]["refusal_cal"][1] * 100 for c in conds],
          color="#8fa9c9", edgecolor="#333", lw=0.4, capsize=2)
ax[2].set_ylabel("refusal rate (%)"); ax[2].set_title("(c) density refusal, threshold from held-out participants")
for a in ax: a.set_xticks(x); a.set_xticklabels(lbl, fontsize=5.8); a.grid(alpha=0.25, axis="y")
fig.tight_layout(h_pad=0.8); fig.savefig(f"{OUT}/fig2.png"); plt.close(fig)

# ---- Fig. 5: amplitude mechanism ---------------------------------------------------
AMP = E["A"]["transformer"]["amp"]
rows = [("A source test, rest", AMP["source_test"]["rest"]), ("A source test, active", AMP["source_test"]["active"]),
        ("A, active, gain ×0.1", AMP["gain x0.1"]["active"]),
        ("B rectified, rest", AMP["cross-dataset"]["rest"]), ("B rectified, active", AMP["cross-dataset"]["active"]),
        ("B signed, rest", AMP["mismatch"]["rest"]), ("B signed, active", AMP["mismatch"]["active"])]
fig, ax = plt.subplots(2, 1, figsize=(W, 3.9), gridspec_kw=dict(height_ratios=[1.15, 1]))
y = np.arange(len(rows))[::-1]
for yi, (nm, (m, q1, q3, n)) in zip(y, rows):
    col = CD if ("signed" in nm or "×0.1" in nm) else (CN if "rest" in nm else CB)
    ax[0].plot([q1, q3], [yi, yi], color=col, lw=2.2, solid_capstyle="butt")
    ax[0].plot(m, yi, "o", color=col, ms=3.5, mec="white", mew=0.5)
ax[0].set_yticks(y); ax[0].set_yticklabels([r[0] for r in rows], fontsize=6)
ax[0].set_xlabel("window mean in conditioned source units (mean, interquartile range)")
ax[0].set_title("(a) sign mismatch and attenuation place active windows at or below rest amplitude")
ax[0].grid(alpha=0.25, axis="x")
g = sorted(float(k) for k in E["A"]["transformer"]["gain"])
for key, lab, col in ENC:
    G = E["A"][key]["gain"]
    ax[1].errorbar(g, [100 * G[str(v)]["rest_frac_active"][0] for v in g], [100 * G[str(v)]["rest_frac_active"][1] for v in g],
                   marker="o", ms=3, color=col, capsize=2, label=lab)
ax[1].set_xscale("log"); ax[1].xaxis.set_minor_locator(matplotlib.ticker.NullLocator()); ax[1].set_xticks(g); ax[1].set_xticklabels([f"{v:g}" for v in g])
ax[1].set_xlabel("gain applied to Dataset A source-test windows"); ax[1].set_ylabel("active windows\npredicted rest (%)")
ax[1].set_title("(b) attenuation turns active gestures into rest for every encoder"); ax[1].grid(alpha=0.25)
h, _ = ax[1].get_legend_handles_labels(); ax[1].legend(h, ["transformer", "CNN", "TinyMyo"], frameon=False, loc="upper right")
fig.tight_layout(h_pad=1.0); fig.savefig(f"{OUT}/fig5.png"); plt.close(fig)

# ---- Fig. 6: layered checks at several prevalences ------------------------------------
C = E["A"]["transformer"]["cascade"]; prev = sorted(C, key=float)
pols = [("none", "no gate", CN, "o", "--"), ("confidence", "max softmax", CC, "s", "-"), ("density", "density", CD, "^", "-"),
        ("range check", "range check", CO, "D", "-"), ("range + density + confidence", "all three", CB, "o", "-")]
fig, ax = plt.subplots(2, 1, figsize=(W, 3.9))
px = [100 * float(p) for p in prev]
for k, lab, col, mk, ls in pols:
    ax[0].errorbar(px, [100 * C[p]["cal"][k]["harmful"][0] for p in prev], [100 * C[p]["cal"][k]["harmful"][1] for p in prev],
                   marker=mk, ms=3, ls=ls, color=col, capsize=2, label=lab)
ax[0].set_xscale("log"); ax[0].xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
ax[0].set_xticks(px); ax[0].set_xticklabels([f"{v:g}" for v in px])
ax[0].set_xlabel("faulty windows (%)"); ax[0].set_ylabel("faulty, accepted and\nmisclassified (%)")
ax[0].set_title("(a) harmful acceptance versus fault prevalence"); ax[0].grid(alpha=0.25); ax[0].legend(frameon=False, ncol=2)
P0 = C["0.1"]["cal"]; ks = [p[0] for p in pols]; labs = ["no\ngate", "max\nsoftmax", "density", "range\ncheck", "all\nthree"]
xx = np.arange(len(ks)); w = 0.38
ax[1].bar(xx - w / 2, [100 * (1 - P0[k]["cov_clean"][0]) for k in ks], w, color=CB, label="clean windows rejected")
ax[1].bar(xx + w / 2, [100 * P0[k]["cov_faulty"][0] for k in ks], w, color="#d9a29b", label="faulty windows accepted")
ax[1].set_xticks(xx); ax[1].set_xticklabels(labs, fontsize=5.8); ax[1].set_ylabel("windows (%)")
ax[1].set_title("(b) false-rejection burden and missed faults"); ax[1].grid(alpha=0.25, axis="y"); ax[1].legend(frameon=False)
fig.tight_layout(h_pad=1.0); fig.savefig(f"{OUT}/fig6.png"); plt.close(fig)
print("figures written to", OUT)
