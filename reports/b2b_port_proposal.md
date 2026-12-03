# Back-to-back (two-step) regression: porting it to the touchstone conventions

Proposal only. No analysis script has been changed and no job has been run. The sources are:

- **MS**: the manuscript-era code, touchstone `scripts/back_to_back.py` and `scripts/plot_back2back.py` (6d4e387).
- **EL**: `elife-revisions` (f0efaf5): `scripts/back_to_back.py`, `scripts/plot_back2back.py` (stats from `plot_feature_decoding.group_stats`), `plot_b2b_overview.py`, `plot_b2b_betas_topo.py`, `src/regression.ridge_gcv_permuted`, `src/decoding.py`, `data/interim/Back2Back/logs/run_back_to_back.sbatch`, and report §5.
- **TS**: the touchstone conventions: `scripts/fmri_regression.py`, `scripts/plot_roi_decoding.py`, `src/stats.group_signflip_stats`, `src/latency.py`, `scripts/latency_bootstrap.py` and `BUGFIXES.md`.

Timing and sanity checks were run on the interactive node node3806 with 2 CPU threads (`torch.set_num_threads(2)`, `CUDA_VISIBLE_DEVICES=`). They used EEG sub-10, `data/interim/ReorganizefMRI` (36 targets) and three time points (−100, 150 and 300 ms). Scripts: `/tmp/claude-124348/s/779044681855/scratchpad/b2b_timing.py` and `b2b_timing2.py`.

---

## 0. The key finding: with Pearson, a one-column feature only contributes a sign

Stage 2 fits a model from the feature to the EEG-based predictions. When the feature is a single rating, the prediction for the test videos is `a + b·rating_test`. Pearson r with the real test fMRI is therefore `sign(b) · corr(rating_test, fMRI_test)`. Its size does not depend on the EEG, the time point, OLS versus ridge, or alpha. The EEG only sets the sign. I checked this two ways:

- **On the eLife outputs** (`data/interim/Back2Back/sub-10_feature-communication.parquet`, column `r`): `|r|` is exactly constant over all 480 time points for every fMRI participant × ROI (SD = 0.0). For example, aSTS (fMRI participant 1) is 0.4383 at every time point. For AlexNet, `|r|` varies between 0.0001 and 0.52.
- **In the timing check**: for expanse, agent distance and communication, `|score| == |corr(rating_test, fMRI_test)|` held (`allclose` was True at all three time points). Only the signs changed (for example communication had 17/36 positive at −100 ms and 10/36 at 150 ms).

What this means:

- For the 8 ratings, the manuscript's Pearson time course is the consistency of that sign across EEG (and fMRI) participants, scaled by the fixed `|corr(rating, test fMRI)|` of each ROI. The same holds for any Pearson port.
- For AlexNet and motion energy (25 PCs and more), the EEG sets the direction of the stage-2 weights. Pearson still ignores their overall size, so a strong and a weak EEG→fMRI stage 1 count the same.

eLife's R² does not have this problem, because R² keeps the scale of the stage-1 predictions. That may be one reason eLife switched. This is the main open question (§6, Q1) and needs a decision before the port runs.

---

## 1. What eLife changed relative to the manuscript

| Item | MS (touchstone `back_to_back.py`) | EL (`elife-revisions`) |
|---|---|---|
| **Null** | Shuffle at scoring, with the model fit once: `reg2_scores_null.append(torch.unsqueeze(perm_gpu(y_test, yhat, n_perm=self.n_perm), 2))` (l.161), `--n_perm` default `5000` | Refit stage 2 on shuffled data, stage 1 unchanged: `perm_inds = resample_indices(n_train, n_perm=self.n_perm, kind='perm')`, then `null = ridge_gcv_permuted(F_train[None], y2, F_test[None], y_test2, alphas, perm_inds, score=self.scoring, chunk=25)[0]` (l.180–182), 5000 shuffles |
| **CI** | Bootstrap over the 50 test videos: `bootstrap_gpu(y_test, yhat, n_perm=self.n_perm)` (l.162), saved as `var_perm_*` | No per-participant CI. The CI is a bootstrap over EEG participants at group level (`group_stats`, `n_boot=5000`) |
| **Stage-1 CV and scaling** | `for train_index, test_index in KFold(n_splits=5).split(X1):` with `X1_train, X1_test = feature_scaler(X1[train_index], X1[test_index])` and `y_train_cv, y_test_cv = feature_scaler(train['fmri'][train_index], train['fmri'][test_index])` (l.135–137) | Same scheme in numpy: `for tr, te in KFold(n_splits=self.n_folds).split(np.arange(n_train)):`, `Xa, Xb = standardize(X_train[:, tr], X_train[:, te], axis=1)`, `Ya, Yb = standardize(Y_train[tr], Y_train[te], axis=0)` (l.123–125), with `--n_folds` default 5. Folds are unchanged: no shuffle, videos in alphabetical order |
| **Stage-1 model** | deepjuice: `ridge(X1_train, y_train_cv, X1_test, alpha_start=..., alpha_stop=..., device=self.device, rotate_x=True)` (l.138–142). No intercept; alpha by leave-one-out (LOO) Pearson | `yhat, _ = ridge_gcv_batched(Xa, Ya, Xb, alphas, scoring=self.scoring)` (l.126): intercept, alpha per target by LOO squared error (`scoring='r2'`), all time points batched |
| **Alpha grid** | `--alpha_start` −5, `--alpha_stop` 30, and `ridge()`'s default `n_alphas=50`, i.e. `logspace(-5, 30, 50)` | `np.logspace(self.alpha_start, self.alpha_stop, self.n_alphas)` with −1, 7, 33 (l.147; l.225–230) |
| **Stage-2 model** | Ridge if there is more than one column, otherwise OLS: `if X2_train.size()[-1] > 1: yhat = ridge(X2_train, yhat_train, X2_test, ..., rotate_x=False)['yhat']` / `else: yhat = ols(X2_train, yhat_train, X2_test, rotate_x=False)['yhat']` (l.149–157) | Always ridge with LOO-R² alpha, all (time, target) columns at once: `yhat, best_alpha, coef = ridge_gcv_batched(F_train[None], y2, F_test[None], alphas, scoring=self.scoring, return_coef=True)` (l.161) |
| **Intercept** | None in either stage (`fit_intercept=False` inside `ridge()`, and `ols` "without an intercept") | Unpenalized intercept in both stages (`ridge_gcv_batched` centers X and y) |
| **Scoring** | Pearson: `reg2_scores[time_ind] = compute_score(y_test, yhat)` (l.160; `--scoring` is parsed but never used) | `--scoring` default `'r2'`: `scores = BATCHED_SCORES[self.scoring](y_test2, yhat)`. Also saves `r2` and `r` (l.172–174), and stage-1 `cv_score` as fold R² (l.128) |
| **Feature PCA** | `feature_scaler` and then `regression.pca_rotation` for alexnet and moten, fit on the training videos, knee-selected number of components (l.121–123) | Same: `Ftr, Fte = feature_scaler(F[is_train], F[~is_train])`, then `regression.pca_rotation(Ftr, Fte)` (l.108–110). Log: "alexnet PCs: 25" |
| **Device** | `self.device = 'cuda' if torch.cuda.is_available() else 'cpu'` (l.47). Automatic GPU (BUGFIXES bug 8) | numpy, plus torch on CPU in `ridge_gcv_permuted` (`device='cpu'` default). sbatch on `mit_preemptable`, 8 CPUs |
| **Data and loading** | `loading.load_fmri(self.fmri_dir, roi_mean=self.roi_mean)`, `check_videos` (sort by name), positional `train_test_split`. fMRI = `ReorganizefMRI` (original, 9 ROIs, 36 targets) | `load_eeg_array`, `align_stimuli` and `load_fmri_rois`, all matched by video name. Default and actual fMRI: `ReorganizefMRI_glmsingle` (8 ROIs, no face-pSTS, 32 targets) |
| **Features** | One feature per job (`-x '["<feature>"]'`); the same 10 features | Same 10, one per job. Adds a check: `unknown = set(self.feature) - set(RATED) - set(MODELS)` |
| **Outputs** | `score`, `cv_score`, `null_perm_0..4999`, `var_perm_0..4999` → `Back2Back/sub-XX_feature-F.parquet` | `value`, `r2`, `r`, `cv_score`, `alpha`, `null_perm_0..4999` (l.188–195). Also EEG channel patterns → `B2BBetas/…_b2b_betas.parquet` (`channel_correlation`, l.168–171), voxelwise b2b, and an overview raster and topographic maps |
| **Group stats** | MS plot: mean over EEG and fMRI participants, then `ps = calculate_p(scores_null, scores, 5000, 'greater')` and `cluster_correction(scores.T, ps.T, scores_null.T)` (l.150–151). Fixed effects; CI = percentiles of the averaged video bootstrap; `np.convolve(..., np.ones(10)/10, mode='same')` smoothing (bug 6) | `group_stats`: chance-corrected score = `values - subj_null_mean`; test = group mean against the group-mean null (`calculate_p(null_corrected[f].T, score[f], n_perm, 'greater')`, then `cluster_correction`). Still fixed effects, but with a refit null and a bootstrap over participants |

## 2. What each null shuffles, and what it costs

**MS null (shuffle at scoring).** The stage-2 model is fit once per time point. `perm_gpu` permutes the rows of the 50 test predictions `yhat`, with seed i = 0…4999 so the shuffles are the same at every time point and for every target, and scores them against the unshuffled `y_test`. Nothing is refit. It tests whether the test predictions correlate with test fMRI beyond chance, conditional on the fitted model.

Cost: 5000 Pearson computations (50×36) per time point for the null, plus 5000 for the bootstrap. That is 4.8 M small torchmetrics calls per participant × feature, i.e. minutes. The real cost was stage 1, which was redone for every feature (10× per participant): the makefile job had 16 CPUs, 2:45 h, and a GPU if one was visible.

**EL null (refit stage 2, feature shuffled).** It shuffles the training-video rows of the stage-2 targets `y2` (the out-of-fold EEG-based predictions) relative to the feature. In the code it is `Yc[P]` in `ridge_gcv_permuted`. The comment says "reordering the feature rows by a permutation is the same fit as reordering the targets by its inverse". For each shuffle it refits stage 2 (centering, LOO-R² alpha choice per column, fit) and scores R² against the real test fMRI. Stage 1 is not redone. The same 5000 permutations (`resample_indices(200, 5000, 'perm')`) are used for every time point, target and EEG participant.

Cost: 5000 shuffles × 480 time points × 32 targets = 76.8 M stage-2 refits per participant × feature, sharing one SVD of `F_train`. They run in chunks of 25 shuffles (384,000 columns) × 33 alphas. Measured (sacct, 8 CPUs, `mit_preemptable`): the median per job was 19–42 min depending on the feature, and the range 12–93 min, over 200 jobs (about 110 job-hours, or about 900 CPU-hours). Storage is about 440 MB per parquet.

## 3. Bugs and leakage

**No leakage was found in either version.**

- The fMRI scaler for stage 1 is fit inside each fold (MS l.137; EL l.125).
- The features are z-scored and PCA-rotated with training-video statistics only. The knee is also chosen on the training videos (MS l.122–123; EL l.108–110). Fitting the feature scaler outside the stage-1 folds is correct, because features only enter stage 2, which is fit on all training videos.
- Stage 2 is trained on out-of-fold stage-1 predictions for the training videos only. The test fMRI is used only for scoring. The test-video EEG is never used in either version, by design: the test prediction comes from the features alone, which matches the manuscript's description.
- `y_test` is scaled with training statistics (`_, y_test = feature_scaler(train['fmri'], test['fmri'])`). This is harmless: Pearson does not depend on it, and for R² it is the correct convention.

**MS bugs and issues:**

1. **The script cannot run in the `eeg` environment (Python 3.11).** Line 50 nests the same quotes inside an f-string: `f'{self.out_dir}/{self.eeg_file.split('/')[-1]...}_feature-{'-'.join(self.feature)}.parquet'`. This is BUGFIXES bug 9; `fmri_regression.py` was fixed, `back_to_back.py` was not.
2. **Automatic GPU** (l.47, bug 8). deepjuice ran in GPU numerics while the scalers ran on the CPU. This is a reproducibility issue; the CPU should be forced.
3. **OLS for one-column features versus ridge otherwise** (l.149–157). With Pearson this makes no difference (see §0), so the switch has no effect, but it is an unnecessary second code path. OLS without an intercept is fine here because the rating is centered on the training videos.
4. **Stage-2 target not centered.** Out-of-fold predictions have a nonzero mean per fold, and deepjuice has no intercept. The fitted weights are unaffected (the feature columns are centered, so X'1 = 0). The LOO predictions get a leverage-dependent offset of about −m·hᵢ/(1−hᵢ), where m is the mean of the stage-2 target and hᵢ the leverage of training video i. This can slightly change the alpha choice. It is minor, and centering `yhat_train` fixes it without changing any Pearson score.
5. **Plot statistics.** They used the old `calculate_p`, which had no +1 (bug 4; already fixed in touchstone `src/stats.py`), zero-padded smoothing over an even window (bug 6), and a fixed-effects test. In `_calculate_timecourse` the first `mean_df = ...groupby(['time','fmri_subj_id','roi_name'])` line is overwritten by the next. This is harmless because the design is balanced.
6. **Manuscript text versus code.** The Methods say the clusters were corrected "across time windows *and regressions performed*". The code (`_process_roi_stats`) corrects within each feature × ROI only.

**MS and EL in common (not bugs, but worth knowing):**

- `KFold(n_splits=5)` without a shuffle splits videos in alphabetical order. The names are YouTube IDs (for example `-YwZOeyAQC8_15.mp4`), so the order is effectively arbitrary and deterministic. I would keep it.
- Each fold's predictions are in that fold's z-units and come from that fold's alpha, so `yhat_train` is a patchwork of 5 slightly different scalings. This is acceptable.

**EL-specific issues:**

- R² scoring mixes stage-1 shrinkage into the score: both stages shrink, so R² is tiny and its null is below 0. This is why chance has to be subtracted.
- The group test is still fixed effects (group mean against the group-mean null), not the touchstone sign-flip test.
- fMRI = glmsingle, whereas touchstone ROI decoding uses the original `ReorganizefMRI`.
- The stage-2 alpha often sits at the edge of the grid (prestimulus, `alpha = 1e7` in the log head). This is harmless for Pearson.
- I found no code errors in EL. The column orders of `y2`, `y_test2` and the null reshape (`(n_time, n_target, n_perm)`) are consistent.

## 4. Minimal port (touchstone `scripts/back_to_back.py`): concrete changes, not yet made

Keep the MS structure (touchstone loaders, `train_test_split`, one feature per output file) and change only the following:

1. Fix the l.50 f-string (bug 9) and set `self.device = 'cpu'` (bug 8). Write the comment as in `fmri_regression.py`.
2. argparse: `--alpha_start -1 --alpha_stop 7`, a new `--n_alphas 33`, `--n_perm 1000`, `--fmri_dir data/interim/ReorganizefMRI`, `--out_dir data/interim/Back2BackTS`. Remove the unused `--scoring` and `--y_names`, or make `--scoring` actually do something.
3. Stage 1 (l.135–144): keep `KFold(n_splits=5)` and the per-fold `feature_scaler`. Call `ridge(X1_train, y_train_cv, X1_test, alpha_start=-1, alpha_stop=7, n_alphas=33, device='cpu', rotate_x=False)`. With all components kept, `rotate_x` is an orthogonal rotation, so dropping it changes nothing (as noted in `fmri_regression.py`).
4. Center the columns of `yhat_train` before stage 2 (MS issue 4). This changes no Pearson score.
5. Stage 2 (l.149–157): drop the OLS branch and always use `ridge(..., rotate_x=False)` with the same grid. Fit the shuffles as extra target columns, as in `fmri_regression.standard_regression`. Compute `perm_inds = resample_indices(n_train, n_perm=1000, kind='perm')` once, before the time loop, then:
   `Y2 = torch.cat([yhat_train] + [yhat_train[torch.from_numpy(p)] for p in perm_inds], dim=1)`
   `yhat = ridge(X2_train, Y2, X2_test, ...)['yhat']`
   `score = compute_score(y_test.repeat(1, 1 + n_perm), yhat)`
   The first `n_target` values are the observed score; the rest give a null of shape `(n_perm, n_target)`. This is null (a); see §5.
6. Remove `perm_gpu` and `bootstrap_gpu` and the `var_perm_*` columns. The CI comes from the participant bootstrap at group level.
7. Output: reuse `fMRIRegression.reorganize_results`-style code so that the columns are `time, fmri_subj_id, roi_name, value, cv_score, null_perm_0..999`. Use `value`, not `score`, so that `plot_roi_decoding.load_roi_arrays` reads it unchanged. Files: `data/interim/Back2BackTS/sub-XX_feature-F.parquet`, about 150 MB each.
8. Optional speed-up: replace the deepjuice calls with `src.regression.ridge_loo_pearson_batched`. It is the same model and was checked against deepjuice: stage 1 max |Δŷ| was 1e-11 to 5e-11. Stage 2 with 36,036 columns was 1e-7 (AlexNet) and 1e-5 (rating), which looks like alpha ties; Pearson for a rating does not depend on alpha. It is 2.6× faster in stage 2.

**Plot:** new touchstone `scripts/plot_back2back.py`, keeping the MS figure layout.

- For each feature, `values, null_means, rois, times = load_roi_arrays(glob(f'{in}/sub-*_feature-{feature}.parquet'))`, using the exact pattern instead of MS's `*{feature}*`.
- Then use `load_timecourse` and `load_latency` from `plot_roi_decoding`: `group_signflip_stats(..., cluster=True/False, n_flip=10000, n_boot=10000, subtract_chance=False)`.
- Use `smooth(window_size=11)` for display. Select the 6 manuscript ROIs; `ReorganizefMRI` also has FFA, PPA and face-pSTS.
- Output `data/interim/PlotBack2BackTS/` with `joint_decoding_timecourse.csv`, `joint_decoding_latency.csv`, `joint_timecourse.pdf/png` (Figure 4), `supplemental_<ROI>_timecourse.pdf` and `supplemental_joint_latency.pdf`.

**Onsets (optional):** add a `--pattern/--labels` option to `latency_bootstrap.py`, or write a small wrapper, to call `bootstrap_onsets` on `d = values − null_means` for each feature × ROI. That is 60 labels, against 6 for ROI decoding, so roughly 10× the cost of `run_latency_bootstrap.sbatch`. Output: `LatencyBootstrapB2BTS/`.

**sbatch** `scripts/run_back_to_back.sbatch`, modelled on `run_roi_decoding.sbatch`:

```
#SBATCH --partition=ou_bcs_normal  --cpus-per-task=8  --mem=32G  --time=3:00:00
#SBATCH --output=.../data/interim/Back2BackTS/logs/%x-sub-%a.out
export CUDA_VISIBLE_DEVICES=   # CPU only
for each: FEATURE=<f> sbatch --export=ALL --job-name=b2b_<f> --array=1-6,8-21 scripts/run_back_to_back.sbatch
$PY scripts/back_to_back.py -e .../sub-$S.parquet -f data/interim/ReorganizefMRI -o data/interim/Back2BackTS -x "[\"$FEATURE\"]" --n_perm 1000
```

That makes 200 tasks. Then: `python scripts/plot_back2back.py --overwrite -i data/interim/Back2BackTS -o data/interim/PlotBack2BackTS`.

**Runtime estimate** (measured with 2 threads, sub-10, 36 targets):

| Step | deepjuice | batched (`ridge_loo_pearson_batched`) |
|---|---|---|
| Load | 41 s | 41 s |
| Stage 1 (36 targets, 5 folds) | 0.16–0.18 s per time point (about 1.4 min per participant) | 0.04 s per time point |
| Stage 2 + 1000 refits (36,036 columns), AlexNet 25 PCs | 9.6–11.9 s per time point | 4.1 s |
| Stage 2 + 1000 refits, a rating | 10.9 s per time point | 4.1 s |
| **Per participant × feature (480 time points)** | **about 85–95 min** (2 threads) | **about 35 min** (2 threads) |

With 8 CPUs, expect about 2–3× faster (not measured): roughly 30–45 min (deepjuice) or 15 min (batched) per task, about the same as eLife's 5000-shuffle jobs. Total: 200 tasks, about 300 CPU-hours (deepjuice) or about 120 CPU-hours (batched). Stage 1 is the same for every feature, so one job per participant looping over the features would save only about 1.4 min per feature, which is not worth the change.

## 5. Null options

TS uses only the mean of the null (each participant's chance level). The group test is a sign-flip test on value − chance. For Pearson every option below has a mean of about 0: in the check, the (a) null mean was between −0.0019 and +0.0004 (per-column SD about 0.18), and the (b) null mean between −0.0006 and +0.0047. So the choice of null barely changes the touchstone statistic. It matters mainly for what the Methods can say, and for per-participant p-values, which are not used.

| Option | What is shuffled and refit | What it tests (H0) | Cost per participant × feature (2 threads) |
|---|---|---|---|
| **(a)** Shuffle the stage-2 training rows: features against the EEG-predicted training fMRI. Refit stage 2, including alpha | Stage 2 only | The EEG-predicted fMRI of the training videos is unrelated to the feature: the feature explains none of what the EEG predicts about the region, in a way that generalizes to test fMRI. Stage 1 is taken as given; the EEG→fMRI link is tested separately by ROI decoding | 35 min (batched) / 90 min (deepjuice) |
| **(b)** Shuffle the training fMRI, then redo the stage-1 CV and stage 2 | Both stages; shuffles as extra columns (36,036) in each fold | The EEG at time t carries no information about the region's response. The feature–test-fMRI relation stays intact, so this mostly retests the EEG→fMRI step (already covered by ROI decoding), not the feature's contribution | Stage 1: 21 s per time point (batched) or 45 s (deepjuice); stage 2 the same as (a). One job per participant looping over features: about 8 h (batched) or 21 h (deepjuice) per participant, about 1.5–2.5× (a) |
| **(c)** eLife | Same as (a): the feature rows are shuffled, which is equivalent to shuffling the stage-2 targets. The difference is 5000 shuffles and R², whose null mean is below 0 and so matters | Same as (a) | 12–93 min per job with 8 CPUs, 5000 shuffles |

**Recommendation: (a), with 1000 shuffles.** It is the direct analogue of the touchstone refit null: the training targets of the scored regression are shuffled and that regression is refit. It tests the part the b2b analysis adds beyond ROI decoding, it matches eLife's choice (the reviewers will have seen that description), and it is the cheapest. 1000 shuffles give a chance estimate with SE of about 0.006 per target (about 0.003 after averaging over the 4 fMRI participants), which is small next to the observed values (0.05–0.17 for AlexNet).

## 6. Open questions for the user

1. **Pearson versus R² for b2b (see §0).** With Pearson, a rating's b2b score is ±|corr(rating, test fMRI)|, so the time course measures sign consistency. Options:
   - (i) keep Pearson (the TS convention and the manuscript's) and describe this honestly in the Methods;
   - (ii) use R² for b2b only, as eLife did. It keeps the stage-1 strength but mixes metrics across analyses;
   - (iii) another score, for example comparing the stage-2 test prediction with the EEG-predicted test fMRI.
2. **Null (a) or (b)?** I recommend (a), as eLife did.
3. **fMRI set:** `ReorganizefMRI` (original, as in TS ROI decoding; 36 targets including face-pSTS) or `ReorganizefMRI_glmsingle` (eLife; 32 targets)?
4. **Implementation:** deepjuice (exactly the TS convention) or `ridge_loo_pearson_batched` (2.6× faster; the same up to rounding and alpha ties)?
5. **Center `yhat_train` before stage 2?** No Pearson score changes, and the alpha choice gets slightly cleaner.
6. **Multiple comparisons:** keep correcting within each feature × ROI (as the code did), or correct across the 10 × 6 regressions, as the manuscript Methods state? The text has to match whichever is chosen.
7. **Extras:** should the onset bootstrap (about 10× the ROI latency cost), the 50 ms window panel, the channel patterns (`B2BBetas`) and the voxelwise b2b be ported as well, or the ROI time courses only?
8. **Partition and walltime:** `ou_bcs_normal`, 8 CPUs, 3 h for each of the 200 tasks?
