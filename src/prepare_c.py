"""Parse Dataset C (Cote-Allard et al., MyoArmbandDataset, signed Myo samples) into d3.npz.
Usage: python prepare_c.py <path to MyoArmbandDataset>. Each classe_i.dat file holds one recording of about 5 s
(int16, eight channels, 200 Hz); gesture = i mod 7 (0 neutral, 1 radial deviation, 2 wrist flexion, 3 ulnar deviation,
4 wrist extension, 5 hand close, 6 hand open). The first 960 samples of every recording are kept (4.8 s); recordings
with fewer samples are excluded. Participants of the two sub-datasets receive distinct identifiers."""
import os, sys, glob, re
import numpy as np
ROOT = sys.argv[1]; OUT = os.environ.get("EMG_DATA", os.path.dirname(os.path.abspath(__file__)))
N = 960; X, y, subj, sess = [], [], [], []; short = 0; pid = 0; names = []
for part in ["PreTrainingDataset", "EvaluationDataset"]:
    for p in sorted(os.listdir(os.path.join(ROOT, part)), key=lambda s: (s[0], int(re.sub(r"\D", "", s) or 0))):
        d = os.path.join(ROOT, part, p)
        if not os.path.isdir(d) or not re.fullmatch(r"(Female|Male)\d+", p): continue
        pid += 1; names.append(f"{part}/{p}")
        for si, sdir in enumerate(sorted(x for x in os.listdir(d) if os.path.isdir(os.path.join(d, x)))):
            for f in sorted(glob.glob(os.path.join(d, sdir, "classe_*.dat")), key=lambda s: int(re.findall(r"classe_(\d+)", s)[0])):
                a = np.fromfile(f, dtype=np.int16); a = a[:len(a) // 8 * 8].reshape(-1, 8)
                if len(a) < N: short += 1; continue
                X.append(a[:N].astype(np.float32)); y.append(int(re.findall(r"classe_(\d+)", f)[0]) % 7)
                subj.append(pid); sess.append(si)
X = np.stack(X); y = np.array(y); subj = np.array(subj); sess = np.array(sess)
np.savez_compressed(os.path.join(OUT, "d3.npz"), X=X, y=y, subj=subj, sess=sess, names=np.array(names))
print(f"Dataset C: {len(X)} windows of {N} samples, {len(np.unique(subj))} participants, {short} short recordings excluded, "
      f"range {X.min():.0f}..{X.max():.0f}, class counts {np.bincount(y).tolist()}")
