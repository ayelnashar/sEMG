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
- mixed faults at 5, 10, 20 and 50 percent prevalence, with density thresholds set on calibration participants excluded from probe and density fitting, the false-alarm rate on clean windows and the error rate among accepted windows;
- the signed window mean and mean absolute value of signed and attenuated input, and the fraction of active gestures classified as rest.

## Data

The three datasets are downloaded from their public repositories by the notebook or `run_all.sh`, pinned to the commits cited in the paper; nothing is redistributed here.

| | Dataset | Participants | Conditioning | Commit | License |
|---|---|---|---|---|---|
| A | [Forearm sEMG Gesture Dataset](https://github.com/Hunter-qing/Forearm-sEMG-Gesture-Dataset) | 30, five sessions | stored rectified, 0 to 128 | `ff82130a8ed2` | CC BY 4.0 |
| B | [Myo readings dataset](https://github.com/aljazfrancic/myo-readings-dataset) | 38 | signed bytes, −128 to 127 | `3d98c7090b41` | MIT |
| C | [MyoArmbandDataset](https://github.com/UlysseCoteAllard/MyoArmbandDataset) (Côté-Allard et al., IEEE TNSRE 2019) | 40 in the repository, 39 used | signed, −128 to 127 | `4de3efef8535` | GPL-3.0 |

`src/prepare_data.py` parses them into 1000-sample, eight-channel windows: 3000 windows for Dataset A and 1091 for Dataset B (900 rest, 65 fist, 126 wrist deviation). Unreadable Dataset B files are excluded with a warning and listed in `parse_issues.json`. `src/prepare_c.py` keeps the first 960 samples of each Dataset C recording (2098 windows, seven classes); recordings shorter than 960 samples are excluded, which removes one participant.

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

| File | Purpose | Manuscript |
|---|---|---|
| `src/prepare_data.py` | parse both datasets | Section III-A, Table I |
| `src/core.py` | encoder, pretraining, density gate, sensor faults, metrics | Section III |
| `src/lib2.py` | conditioning mismatches, range check, time-domain features with LDA | Sections III-B, III-D |
| `src/lib3.py` | calibrated linear probe and abstention statistics | Section III-D |
| `src/v3_a.py` | Dataset A, ten seeds: ladder, faults, mismatch family, error ranking, original mixed-fault design, normalization, timing | Tables II, III; Figs. 2, 3; Sections IV-A to IV-D, IV-J, IV-K |
| `src/v3_b.py` | within Dataset B, ten participant splits | Tables III, IV; Fig. 2; Section IV-C |
| `src/v3_splits.py` | ten participant splits of Dataset A, encoder depth | Table VII; Figs. 2, 6; Section IV-L |
| `src/v3_nov.py` | held-out gestures excluded from pretraining | Table III |
| `src/v3_200.py` | 200 ms windows with an eight-token encoder | Section IV-K |
| `src/v3_lda.py` | classical time-domain features with LDA | Table V |
| `src/v3_within.py` | within-participant control | Section IV-N |
| `src/v3_ci.py` | participant-clustered bootstrap intervals | Sections IV-A, IV-B |
| `src/v3_agg.py` | aggregation and statistical tests; refuses incomplete run sets | Tables VIII, IX |
| `src/v3_tables.py`, `src/v3_figs.py` | CSV tables and Figs. 2, 3 and 6 | see the map below |
| `src/v4_ext.py` | CNN and TinyMyo encoders, faults before rectification, fault prevalence, calibration thresholds | Tables II, V, VI; Sections IV-E to IV-H |
| `src/v4_agg.py` | aggregation of the extension into `ext_numbers.json` | Tables II, V, VI |
| `src/v4_amp.py` | signed mean, mean absolute value and RMS of the same windows under each conditioning (`amp.json`) | Fig. 4(a); Section IV-E |
| `src/v4_figs.py` | Figs. 1, 4 and 5 of the manuscript | Figs. 1, 4, 5 |
| `src/prepare_c.py` | parse Dataset C (Côté-Allard et al., signed armband recordings, 960-sample windows) | Section III-A |
| `src/v5_c.py` | within Dataset C, ten participant splits: sign mismatch and attenuation, three encoders and the classical pipeline | Table V; Section IV-C |
| `src/v5_200.py` | 200 ms windows, ten seeds: ladder and layered checks at four fault prevalences | Section IV-K |
| `src/v5_agg.py` | aggregation into `v5_numbers.json`; multiple-comparison table with the layered-check test on the prevalence design | Table IX; Sections IV-C, IV-K, IV-O |

The notebook writes the same scripts; its code cells are identical to `src/`. File names of the CSV tables and figures follow an earlier, longer manuscript. They map to the manuscript as follows.

| Manuscript | Source |
|---|---|
| Table I | `tables/table02_counts.csv` |
| Table II | `tables/table03_ladder.csv`; refused gap at the calibration threshold in `ext_numbers.json` |
| Table III | `tables/table04_detection.csv`, `tables/table06_mismatch_family.csv`; energy AUROC of each mismatch in `N.pkl` |
| Table IV | `tables/table05_within_B.csv` |
| Table V | `ext_numbers.json`, `tables/table07_classical_lda.csv`; Dataset C rows in `v5_numbers.json` |
| Table VI | `ext_numbers.json` (cascade); original mixed-fault design in `tables/table08_layered_checks.csv` |
| Table VII | `tables/table09_depth.csv` |
| Table VIII | `tables/table10_per_class.csv`, `tables/table11_per_participant.csv` |
| Table IX | `v5_numbers.json` (`tests`); the same table with the original mixed-fault design is in `numbers.json` |
| Figs. 1, 4, 5 | `figures/fig2.png`, `fig5.png`, `fig6.png`, written by `v4_figs.py` over the earlier files of the same name (reference copies in `results/reference/ext/figures/`) |
| Figs. 2, 3, 6 | `figures/fig3.png`, `fig4.png`, `fig10.png`, written by `v3_figs.py` |

TinyMyo weights are downloaded from the Hugging Face Hub (`braindecode/tinymyo-pretrained`, CC BY-ND 4.0, revision `b655ba12aba6` pinned in `v4_ext.py`) through `braindecode` and are used frozen; they are not redistributed here.

## Reference results

`results/reference/` holds the tables, figures and `numbers.json` from the full CPU run reported in the paper (PyTorch 2.15.0, NumPy 2.3.5, scikit-learn 1.8.0, two threads). Rerunning Dataset A seed 42 and Dataset B split 0 with PyTorch 2.15.0, NumPy 2.5.3 and scikit-learn 1.9.1 reproduced them exactly. Other library versions can shift the last digit. A GPU run reproduces the findings, but individual values can differ in the third decimal because reduction order differs between processors; TF32 is disabled so that GPU arithmetic stays in full single precision.

## Version history

- **V13** (current). Adds the extension experiments (`v4_*.py`): two further encoders, faults before rectification, mixed faults at several prevalences with density thresholds set on calibration participants, and the amplitude analysis. Reference results of the extension are in `results/reference/ext/`. The V12 experiments and results are unchanged. Revision of December 2026: `v4_amp.py` computes the signed mean and mean absolute value of identical windows for Fig. 4(a); all figures use text of at least 8 pt at column width; feature extraction and CNN training move tensors to the model device, so `USE_GPU=1` works; the TinyMyo revision is pinned. Numerical results are unchanged. Second revision of December 2026: Dataset C (`prepare_c.py`, `v5_c.py`) adds a within-dataset control on published signed recordings, `v5_200.py` repeats the 200 ms experiment over ten seeds with the layered checks, and `v5_agg.py` takes the layered-check test from the prevalence design. Earlier results are unchanged; reference outputs are in `results/reference/v5/`.
- **V12**. The Dataset B parser keeps the final full window of each recording, giving 1091 windows instead of 1082; all results were regenerated. AURC handles tied scores neutrally. Both bootstrap routines use 2000 resamples, with an add-one correction for bootstrap tail probabilities. Mixed-convention training runs ceil(25/2) = 13 epochs on doubled data, and optimizer-update counts are recorded because they are not exactly matched. Dataset commits are pinned and checked.
- **V11**. First public release. Superseded; its Dataset B parser dropped the last full window of each recording.

## Citation

If you use this code, please cite the manuscript:

> A. Elnashar, K. Elgazzar, and S. Moussa, "Input Validation and Rejection Under Preprocessing Mismatch in Myoelectric Control," manuscript under review, 2026.
