# Input Validation and Rejection Under Preprocessing Mismatch in Myoelectric Control

Simulation and analysis code for the manuscript of the same title by Ayman Elnashar, Khalid Elgazzar and Sherif Moussa (under review). It reproduces every computed table and figure in the paper from two public eight-channel armband datasets.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ayelnashar/sEMG/blob/main/notebooks/Reproduction_V13.ipynb)

Current version: **V13**. See [Version history](#version-history); results from V11 and V12 must not be mixed.

## What the study does

A self-supervised transformer encoder (371 584 parameters) is pretrained by masked patch reconstruction on surface EMG, and a temperature-calibrated linear probe classifies gestures on its frozen representation. Five abstention statistics (Mahalanobis density, maximum softmax probability, entropy, margin and energy), a deterministic range check and a classical time-domain feature pipeline with linear discriminant analysis are evaluated under:

- a shift ladder: held-out session, new participants, a second dataset, and conditioning mismatch (signed input to a model trained on rectified input);
- the same mismatch repeated inside one dataset, in both directions and with training on both conventions;
- further mismatches in gain, envelope smoothing, band-pass filtering, per-window standardization and sampling rate;
- five simulated sensor faults and held-out gestures excluded from pretraining;
- 200 ms decision windows;
- a mixed-fault experiment that combines the range check, density gate and confidence threshold;
- the encoder depth at which the density score is computed;
- a supervised 1-D convolutional network and the frozen pretrained TinyMyo encoder in place of the transformer;
- noise and motion artifact injected into signed Dataset B samples before rectification;
- mixed faults at 5, 10, 20 and 50 percent prevalence, with density thresholds set on held-out calibration participants, and the false-alarm rate on clean windows;
- the window amplitude of signed and attenuated input and the fraction of active gestures classified as rest.

## Data

Both datasets are downloaded from their public repositories by the notebook or `run_all.sh`, pinned to the commits cited in the paper; nothing is redistributed here.

| | Dataset | Participants | Conditioning | Commit | License |
|---|---|---|---|---|---|
| A | [Forearm sEMG Gesture Dataset](https://github.com/Hunter-qing/Forearm-sEMG-Gesture-Dataset) | 30, five sessions | stored rectified, 0 to 128 | `ff82130a8ed2` | CC BY 4.0 |
| B | [Myo readings dataset](https://github.com/aljazfrancic/myo-readings-dataset) | 38 | signed bytes, −128 to 127 | `3d98c7090b41` | MIT |

`src/prepare_data.py` parses them into 1000-sample, eight-channel windows: 3000 windows for Dataset A and 1091 for Dataset B (900 rest, 65 fist, 126 wrist deviation). Unreadable Dataset B files are excluded with a warning and listed in `parse_issues.json`.

Parsing details referred to in the manuscript: Dataset A labels are taken from the stored label, which is constant within each trial and differs from the filename in five files; a trial can still contain rest, a transition and sustained movement. Dataset B signed bytes (−128 to 127) are cast to floating point before rectification to avoid overflow at −128. Dataset B windows are non-overlapping 1000-sample windows with a constant label, including windows that end at the final sample, with at most two windows per mapped label per file; five malformed files are excluded.

## Running it

**Google Colab.** Open the notebook with the badge above and choose Runtime > Run all. CPU is the reference configuration. With `SAVE_TO_DRIVE = True` results are kept on Google Drive and a disconnected run resumes where it stopped. Set `QUICK = True` for a short smoke test.

**Locally.**

```bash
pip install -r requirements.txt
./run_all.sh              # settings used in the paper (CPU, two threads)
QUICK=1 ./run_all.sh      # smoke test, numbers will not match the paper
```

Results go to `results/run/`, with tables as CSV in `results/run/tables/` and figures in `results/run/figures/`. Every experiment writes one file per seed or split and skips files that already exist, so an interrupted run can be restarted. Use a new `EMG_RES` directory after changing code or settings. `run_all.sh` reparses the data if it finds files written by the V11 parser.

**Runtime.** About three hours run sequentially on two CPU threads for the V12 experiments and about one more hour for the extension, most of it TinyMyo feature extraction; considerably less on a GPU.

## Code

| File | Purpose | Paper |
|---|---|---|
| `src/prepare_data.py` | parse both datasets | Section III-A, Table II |
| `src/core.py` | encoder, pretraining, density gate, sensor faults, metrics | Sections III-B to III-G |
| `src/lib2.py` | conditioning mismatches, range check, time-domain features with LDA | Sections III-C, III-F |
| `src/lib3.py` | calibrated linear probe and abstention statistics | Sections III-E, III-F |
| `src/v3_a.py` | Dataset A, ten seeds: ladder, faults, mismatch family, error ranking, mixed faults, normalization factorial, timing | Tables III, IV; Figs. 2, 4; Section IV-I |
| `src/v3_b.py` | within Dataset B, ten participant splits | Tables IV, V, VI; Fig. 3 |
| `src/v3_splits.py` | ten participant splits of Dataset A, encoder depth | Fig. 3; Section IV-I |
| `src/v3_nov.py` | held-out gestures excluded from pretraining | Table IV |
| `src/v3_200.py` | 200 ms windows with an eight-token encoder | Section IV-I |
| `src/v3_lda.py` | classical time-domain features with LDA | Table VI |
| `src/v3_within.py` | within-participant control | Section IV-I |
| `src/v3_ci.py` | participant-clustered bootstrap intervals | Sections IV-A, IV-B |
| `src/v3_agg.py` | aggregation and statistical tests; refuses incomplete run sets | Section IV-I |
| `src/v3_tables.py`, `src/v3_figs.py` | CSV tables and figures | all |
| `src/v4_ext.py` | CNN and TinyMyo encoders, faults before rectification, fault prevalence, held-out thresholds, amplitude | Sections III-C, III-E, IV-E to IV-H; Tables VI, VII |
| `src/v4_agg.py` | aggregation of the extension into `ext_numbers.json` | Tables III, VI, VII |
| `src/v4_figs.py` | Figs. 2, 5 and 6 of the revised manuscript | Figs. 2, 5, 6 |

The notebook writes the same scripts; its code cells are identical to `src/`. The table and figure numbers of `v3_tables.py` and `v3_figs.py` follow the earlier, longer manuscript; `v4_figs.py` overwrites Figs. 2, 5 and 6 with the revised versions, and the remaining CSV tables and figures hold the numbers quoted in the revised text.

TinyMyo weights are downloaded from the Hugging Face Hub (`braindecode/tinymyo-pretrained`, CC BY-ND 4.0) through `braindecode` and are used frozen; they are not redistributed here.

## Reference results

`results/reference/` holds the tables, figures and `numbers.json` from the full CPU run reported in the paper (PyTorch 2.15.0, NumPy 2.3.5, scikit-learn 1.8.0, two threads). Rerunning Dataset A seed 42 and Dataset B split 0 with PyTorch 2.15.0, NumPy 2.5.3 and scikit-learn 1.9.1 reproduced them exactly. Other library versions can shift the last digit. A GPU run reproduces the findings, but individual values can differ in the third decimal because reduction order differs between processors; TF32 is disabled so that GPU arithmetic stays in full single precision.

## Version history

- **V13** (current). Adds the extension experiments (`v4_*.py`): two further encoders, faults before rectification, mixed faults at several prevalences with held-out density thresholds, and the amplitude analysis. Reference results of the extension are in `results/reference/ext/`. The V12 experiments and results are unchanged.
- **V12**. The Dataset B parser keeps the final full window of each recording, giving 1091 windows instead of 1082; all results were regenerated. AURC handles tied scores neutrally. Both bootstrap routines use 2000 resamples, with an add-one correction for bootstrap tail probabilities. Mixed-convention training runs ceil(25/2) = 13 epochs on doubled data, and optimizer-update counts are recorded because they are not exactly matched. Dataset commits are pinned and checked.
- **V11**. First public release. Superseded; its Dataset B parser dropped the last full window of each recording.

## Citation

If you use this code, please cite the manuscript:

> A. Elnashar, K. Elgazzar, and S. Moussa, "Input Validation and Rejection Under Preprocessing Mismatch in Myoelectric Control," manuscript under review, 2026.
