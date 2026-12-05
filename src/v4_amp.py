"""Window level and amplitude of the same windows under each conditioning (data only, no model).
For every window: signed mean, mean absolute value (MAV) and root mean square (RMS) over time and channels, in the
conditioned source units seen by a decoder before normalization. Dataset A: six-class source-test windows at unit gain
and gain 0.1. Dataset B: all windows, rectified and signed. Writes amp.json to EMG_RES."""
import os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
from core import X1, y1, X2, y2, IDX

RES = os.environ.get("EMG_RES", os.path.join(HERE, "results")); os.makedirs(RES, exist_ok=True)
def stats(X):
    X = X.astype(np.float64)
    return dict(mean=X.mean(axis=(1, 2)), mav=np.abs(X).mean(axis=(1, 2)), rms=np.sqrt((X ** 2).mean(axis=(1, 2))))
TE = IDX["source_test"]
conds = {
    "A, unit gain": (X1[TE], y1[TE]),
    "A, gain 0.1": (X1[TE] * 0.1, y1[TE]),
    "B, rectified": (np.abs(X2.astype(np.float64)), y2),
    "B, signed": (X2.astype(np.float64), y2),
}
OUT = {}
for nm, (X, y) in conds.items():
    s = stats(X); OUT[nm] = {}
    for grp, m in [("rest", y == 0), ("active", y != 0)]:
        OUT[nm][grp] = {k: dict(mean=float(v[m].mean()), q25=float(np.percentile(v[m], 25)),
                                q75=float(np.percentile(v[m], 75)), n=int(m.sum())) for k, v in s.items()}
json.dump(OUT, open(os.path.join(RES, "amp.json"), "w"), indent=1)
for nm in OUT:
    for g in OUT[nm]:
        print(f"{nm:14s} {g:6s} n={OUT[nm][g]['mean']['n']:4d} " +
              " ".join(f"{k}={OUT[nm][g][k]['mean']:7.2f}" for k in ("mean", "mav", "rms")))
