# SIEEG_analysis

When does the lateral visual stream represent social actions? This repository
links EEG recorded while people watched short videos of social actions to fMRI
responses to the same videos (McMahon et al., 2023, *Current Biology*). It asks
when each brain region's response, and each visual and social feature within it,
can be predicted from the EEG.

The active branch is `touchstone`, which starts from the code behind the submitted
manuscript (6d4e387). `BUGFIXES.md` lists every change since then: bugs first, then
methodological changes. `elife-revisions` keeps the earlier revision attempt for
reference.

## Data

| Data | Source | Location |
|---|---|---|
| EEG, 20 participants (sub-07 excluded), 64 channels | this study | `data/raw/SIdyads_EEG`, trial files in `data/raw/SIdyads_trials` |
| fMRI betas of 4 participants, test-set reliability masks, localizer ROI masks | McMahon et al. (2023), [OSF](https://osf.io/4j29y/) | `data/raw/fmri_betas`, `data/raw/reliability_mask`, `data/raw/localizers` |
| Feature ratings of the 250 videos | McMahon et al. (2023) | `data/raw/annotations` |
| Videos (500 ms and 3 s) | Moments in Time subset | `data/raw/videos_*` |

The videos are split into 200 training and 50 test videos, as in McMahon et al.
(2023). In the EEG, training videos were shown 4 times and test videos 16 times.

`data/` is git-ignored. Each step writes to its own folder in `data/interim/`,
named after the step (e.g. `fMRIRegression`). A folder containing `OUTDATED.txt`
needs a rerun.

## Pipeline

`make help` lists every step. The makefile submits the cluster jobs
(`scripts/run_*.sbatch`) and runs the short plotting steps. Stages run in order;
wait for a stage's SLURM jobs to finish before starting the next.

**0. Inputs**
- **EEG preprocessing:** MATLAB cleaning (`scripts/eeg_preprocessing/`), then
  `eeg_preprocessing.py`. This epochs, resamples to 2.5 ms, and applies a centered
  5-sample moving average → `eegPreprocessing/all_trials/sub-XX.parquet`.
- **fMRI reorganization:** `reorganize_fmri.py` keeps the reliable voxels and labels
  each one with its localizer ROI → `ReorganizefMRI`.
  - A voxel that falls in two or more localizer ROIs of a hemisphere is dropped from
    all of them, as in McMahon et al. (2023).
  - The ROIs are EVC, MT, LOC, EBA, FFA, PPA, pSTS-SI, face-pSTS and aSTS-SI.
- **Video features:** `motion_energy_activations.py` and `alexnet_activations.py`
  (AlexNet conv2) give the two low-level features used in back-to-back.

**1. Reliability**
- `eeg_reliability.py`: split-half reliability of the EEG for the test and training
  sets. 100 random splits of each video's repetitions, Spearman-Brown corrected.
- `plot_reliability.py`, `plot_reliability_topo.py`: time course and scalp
  topography.
- `rating_reliability.py`: split-half reliability of the feature ratings.

**2. ROI decoding** (EEG → mean response of each fMRI ROI)
- `fmri_regression.py`: at every time point, ridge regression from the 64 channels
  (EEG averaged over repetitions) to each ROI's mean response. It is fit on the
  training videos and scored on the test videos (Pearson r). Chance is a refit
  permutation null with 1,000 shuffles.
- `plot_roi_decoding.py`: group statistics and time courses (Figure 2, ROI
  supplements).
- **Onset latency:**
  - `latency_bootstrap.py` gives each ROI's onset with a 95% CI. It resamples EEG
    participants 1,000 times, rerunning the group test each time.
  - `latency_permutation.py` tests the pre-specified orderings in
    `scripts/latency_pairs_roi.txt` (one-sided, label-swap permutation,
    peak-normalized, BH within the list).
- `roi_betas.py`: decoding weights and activation patterns (Haufe et al., 2014).
  - `plot_roi_betas_topo.py` draws their topographies.
  - `evc_pattern_similarity.py` and `plot_evc_pattern_similarity.py` compare each
    ROI's pattern with EVC's.
- `plot_roi_set_comparison.py`: MT and EBA from the original and from the revised
  (GLMsingle) ROIs (response to reviewers).
- `plot_roi_surfaces.py`: the analysed ROIs on each fMRI participant's cortex
  (`nilearn` environment).

**3. Whole-brain prediction**
- `fmri_regression.py --no-roi_mean --smoothing`: the same regression to every
  reliable voxel, with 12 mm smoothed betas. `fmri_whole_brain.py` averages over EEG
  participants and writes one NIfTI map per time point.
- `plot_whole_brain.py`: the maps on the inflated right hemisphere, every 50 ms from
  50 to 300 ms (Figure 3, fMRI participant 2; Figure S7, participants 1, 3 and 4;
  `nilearn` environment).
- `voxel_beta_dimensionality.py`, `voxel_beta_dimensionality_null.py` and
  `stats_voxel_beta_dimensionality.py`: effective dimensionality of the voxelwise
  EEG weights against the pre-stimulus baseline (Figure S8).

**4. Back-to-back regression** (EEG → fMRI ROI → feature)
- `back_to_back.py` (one job per feature × EEG participant):
  1. Stage 1 predicts each ROI's response from the EEG.
  2. Stage 2 predicts the response from one feature, using the EEG-predicted
     response.
  - The features are AlexNet conv2, motion energy, spatial expanse, object
    directedness, agent distance, facingness, joint action, communication, valence
    and arousal.
  - Chance is a refit null of stage 2 with 1,000 shuffles.
- `plot_back2back.py`, `plot_b2b_heatmap.py`: time courses and the significance
  heatmap (Figure 5).
- Onset latency as for ROI decoding: `latency_bootstrap.py --analysis b2b`, and
  `latency_permutation.py` with `scripts/latency_pairs_b2b.txt`.

**Optional:** feature decoding (EEG → ratings, `feature_regression.py`,
`plot_feature_decoding.py`). It isn't in the current manuscript and hasn't been
updated to the touchstone conventions.

## Shared conventions

- **Regression:** ridge with alpha chosen per target by leave-one-out Pearson r over
  `logspace(-1, 7, 33)`. Inputs are z-scored with the training videos' mean and SD.
  Fits run on CPU.
- **Group test:**
  - one-tailed sign-flip test over EEG participants (10,000 flips) of the score
    minus each participant's permutation-null mean;
  - cluster-corrected over time (p < .05);
  - scores averaged over fMRI participants first.
- **Plots:** 95% bootstrap CI over EEG participants (10,000 resamples). Time courses
  are smoothed for display only (centered 11-sample average).
- **Onset:** start of the first significant cluster from 0 ms.

## Repository layout

```
scripts/            one script per step; run_*.sbatch submit the cluster steps
scripts/eeg_preprocessing/   MATLAB EEG cleaning
src/                shared code (loading, regression, statistics, latency, plotting)
reports/figures/    figure outputs; reports/writing/ (manuscript, response) and
                    reports/papers/ are git-ignored
makefile            the pipeline
BUGFIXES.md         changes since the submitted manuscript
```

`SIfmri_preprocessing/` (git-ignored) is a private copy of the fMRI preprocessing
code of McMahon et al. (2023): localizer GLMs and ROI definition. It is not part of
this repository.

## Environment

Python 3 in the `eeg` conda environment (`environment.yml`). Run scripts from the
repository root with `PYTHONPATH=.:scripts`. The cluster jobs use the
`ou_bcs_normal` partition.
