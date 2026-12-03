# TODO

## Open

### Rerun the single-trial repeated CV with the corrected null (added 2026-12-03)

Repeated CV over all 250 videos (5 folds x 10 repeats), single-trial training
(every trial weighted 1/its video's trial count), 5,000-shuffle permutation null.
The first run (outputs in `data/interim/*CV`) used a per-fold null that is too
narrow (pre-stimulus z SD 2.47 features / 2.18 ROIs; 22.5% / 14.8% of p < .05),
so its significance is invalid. Peaks and SEs are fine.

Code is ready and tested (not run on all participants):
- Null: each shuffle relabels all 250 videos once (`cv_perms`), the same in every
  fold and repeat; held-out videos are scored against the relabeled targets. On
  simulated null data: z SD 1.03, 6.3% p < .05 (old design: 1.54, 10.0%).
- Main score: R^2 pooled over each repeat's 250 held-out predictions, averaged
  over repeats (full null saved). Per-fold R^2 kept as `r2_fold` (with its null
  mean): it is hurt by chance differences between a fold's mean rating and the
  training mean (sub-06, object, repeat 0: per-fold -0.089 vs pooled -0.018).

To do:
- Submit: `SCHEME=cv STAGES="fit merge plots" scripts/submit_cv_decoding.sh`
  (trial caches exist in `data/interim/CVDecoding/cache`). 200 GPU fit tasks;
  `ou_bcs_normal` allows 256 queued jobs and 8 A100s per user, so with other
  arrays queued use `ARRAY=0-55` etc. in chunks. Outputs replace the `...CV` folders.
- Then `data/interim/TrialPrototype/null_calibration.py CV` (expect z SD ~1, ~5%)
  and add it to `compare_cv_vs_fixed.py` next to current, fixed-split
  single-trial (`...ST`) and 4-trial-average CV (`...CVA4`).
- Submitted once on 2026-12-03 (job 31490315, tasks 0-55) and cancelled before
  any task started.

### Voxelwise (whole-brain) decoding: more permutations (added 2026-12-03)

`scripts/voxelwise_regression.py` uses `--n_perm 1000` (default); the feature,
ROI and back-to-back time courses use 5000. With 1000 the smallest possible
cluster p is ~.001 and the max-cluster-mass null is coarser.

Already the same as the other analyses (no change needed): the null is pooled
over EEG participants. Every EEG participant uses the same shuffles
(`resample_indices(n_train, n_perm, 'perm')`), and each shuffle's chance-corrected
R^2 is averaged over the 20 EEG participants (`null_sum` in `run`) before the
voxelwise p and the 3D cluster-mass correction.

To do:
- Rerun with `--n_perm 5000`, decoding and back2back, all 7 windows (77 tasks in
  `data/interim/VoxelwiseRegression/logs/run_voxelwise.sbatch`), then
  `plot_voxelwise.py` and `plot_baguette.py`.
- Cost: tasks took ~13–31 min with 1000 shuffles, and most of that is the
  shuffles, so expect up to ~5x as long. `_null.npy` is ~360 MB per window at 1000
  (float16, voxels x shuffles), so ~1.8 GB at 5000, ~140 GB for all 77 outputs.
  The group filesystem is 95% full: consider `--no-save_null` unless the saved
  null is needed later. Memory: `null_sum` is float64 (all voxels x shuffles),
  ~7 GB at 5000.
- Still different from the time courses, and worth deciding: (1) no bootstrap
  over EEG participants, so the maps have no CI; (2) statistics are per fMRI
  participant (no averaging over fMRI participants, which would need a common
  space); (3) no correction across the 7 windows.

### EEG reliability: match it to the CV scheme if we switch (added 2026-12-03)

The reliability is currently the split-half reliability of the **test set only**
(50 videos, ~16 reps each; `scripts/eeg_reliability.py`, written up in
`reports/analysis_report/index.html` and the manuscript methods). This fits the
current train/test decoding, where models are evaluated on the test set.

If we switch to the repeated cross-validation over all videos
(`src/cv_decoding.py`, `scripts/cv_decoding.py`), the models are evaluated on
videos from both sets. Then the test-set-only reliability no longer describes
the data being evaluated. To do in that case:
- Compute reliability over all 250 videos (or over each CV fold's held-out
  videos). The training videos have only ~4 reps, so the split halves are ~2 reps
  each and the reliability will be lower than in the test set.
- Update the reliability methods, captions and report text: they currently say
  "test set".

### Feature decoding latency: run the bootstrap (added 2026-12-02)

Approach, reasoning and references: `reports/latency_methods.md`. The code is
ready but the full run hasn't been done: it was started on 2026-12-02 and stopped
after ~25 min. Nothing was written; `data/interim/LatencyBootstrap/` holds only
logs.

Ready in the code:
- `scripts/latency_bootstrap.py --analysis feature` bootstraps the 8 features of
  `plot_feature_decoding.FEATURES`.
- `src/latency.latencies` fixes: onsets are no longer clipped to tmin, and the
  threshold uses `alpha`.
- `scripts/plot_latency.py` covers features and adds BH-FDR to the paired
  comparisons.
- Tested end to end on 5 resamples. The fast cluster correction matches
  `src/stats.cluster_correction`.

Full-sample onsets (ms): expanse 107.5, agent distance 120, object 170,
valence 192.5, communication 225, joint action 242.5, arousal 377.5, facingness
not significant.

To do:
- Run 1000 resamples. Each takes ~4 s, so 1000 is ~65 min on one core. Use
  chunks: `--boot_start -1 --boot_stop 250`, `250 500`, … (sample b is seeded by
  b, so chunks combine). Submit to SLURM instead of the login/interactive node,
  with ~8 GB memory per chunk and `OMP_NUM_THREADS=1`.
- Consider adding a progress bar (tqdm) over the bootstrap samples; there is
  no progress output at the moment.
- `python scripts/plot_latency.py`, then check `frac_none`. The weak features
  (joint action, valence) often have no cluster in a resample, or start with a
  late chance cluster.
- Robustness: Rousselet (2025) per-participant change-point onsets, and the SNR
  control (does the onset order survive matched decodability?).
- Then the ROI / stream / back-to-back analyses with the same code.
- Write it up with the Sassenhagen & Draschkow framing (draft wording in
  `reports/latency_methods.md`).

### Track down the source of the 500 ms communication ratings (added 2026-11-24)

Two files hold 500 ms communication ratings, and they disagree (r = 0.77 with
each other, mean absolute difference 0.12, max 0.36 on a 0–1 scale):

| File | Column | Origin | r with 3 s ratings | Train/test offset cost (R²) |
|---|---|---|---|---|
| `data/raw/annotations/annotations_w_500ms_ratings.csv` | `communication_500ms` | unknown | 0.75 | −0.005 |
| `data/raw/CaptionData/stimulus_data_w_500ms_ratings.csv` | `rating-communication_500ms` | written by `scripts/behavior_summary.py` (identical to `data/interim/BehaviorSummary/annotations.csv`) | 0.71 | −0.028 |

**Currently used:** the `annotations` version (user's choice, 2026-11-24), in
`scripts/feature_regression.py` (`--ratings_500ms`) as feature
`communication_500ms`.

To do:
- Find where `annotations_w_500ms_ratings.csv` came from: which raters, which
  exclusions (catch trials, loading errors), which rescaling (1–5 → 0–1, flipped).
- Compare with `behavior_summary.py`: it drops raters who fail catch trials
  (`clean_data`), averages per video, rescales `(rating - 1) / 4`, and flips the
  scale. Check whether the other file skips or changes one of these steps.
- Decide which file is canonical, delete or rename the other, and rerun
  `feature_regression.py` / `plot_feature_decoding.py` if the choice changes.

### Noise ceiling for the feature decoding (added 2026-11-24)

Question: can the chance-corrected R² of the feature decoding be expressed as a
fraction of the explainable variance?

Not by dividing by the EEG split-half reliability:
- The decoder predicts the **ratings** from the EEG, so the ceiling on R² is the
  Spearman-Brown reliability of the **ratings** (van Bree, Styrnal & Hebart,
  OSF gjk45_v2: r_SB bounds R², √r_SB bounds r), not of the EEG.
- EEG noise attenuates the relation, but the relevant EEG reliability is that of
  the decoded signal (the weighted channel combination), not the channel-averaged
  reliability; the training EEG (~4 reps/video) is also noisier than the test
  EEG (~16 reps/video) the reliability was measured on.
- Chance-corrected R² (a difference from a null) over a reliability of another
  variable is not bounded by 1.

To do:
- Find how `data/raw/CaptionData/test_rating_noise_ceiling.csv` (and the
  `train_` version) were computed: split-half r, Spearman-Brown corrected, or
  squared? That decides whether they bound R² or r. No script in this repo
  writes them.
- Otherwise compute split-half (Spearman-Brown) reliabilities of the ratings
  from the individual rater data (`data/raw/annotations/individual_subject_ratings.csv`),
  including the 500 ms communication ratings (none exist yet; depends on the
  500 ms source question above).
- Report chance-corrected R² against the rating ceiling (R² / r_SB of the ratings).
- Optional: disattenuated R² = R² / (rel(decoded EEG signal) × rel(ratings)),
  with rel(decoded signal) from applying each participant's decoder weights to
  the even- and odd-repetition test EEG. Report next to, not instead of, R².
