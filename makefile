# SIEEG_analysis pipeline
#
# Each target either submits a SLURM job (cluster steps; the job script is in
# scripts/run_*.sbatch and says what it runs) or runs a short Python step here.
# SLURM jobs run in the background, so make cannot wait for them: run the targets
# of a stage in order and check that the jobs have finished (squeue) before
# starting the next stage. Steps that need other outputs check them first.
#
#   make help             list the targets
#   make <target>         run one step
#
# Run from the repository root, on a cluster node (not the login node) for the
# local steps. See README.md for what each analysis does.

ROOT      := /orcd/data/ngk/001/users/emaliem/SIEEG_analysis
PY        := /orcd/data/ngk/001/users/emaliem/miniconda3/envs/eeg/bin/python
PY_NILEARN:= /orcd/data/ngk/001/users/emaliem/miniconda3/envs/nilearn/bin/python
INTERIM   := data/interim

# EEG participants (sub-07 excluded) and the features of the back-to-back regression
EEG_ARRAY := 1,2,3,4,5,6,8,9,10,11,12,13,14,15,16,17,18,19,20,21
FEATURES  := alexnet moten expanse object agent_distance facingness joint_action communication valence arousal

# local Python step with the repo on the path
RUN       := PYTHONPATH=.:scripts $(PY)

# one-off cluster job without its own sbatch script: $(call submit,<name>,<time>,<python args>[,<array>])
submit = mkdir -p $(INTERIM)/logs && sbatch --partition=ou_bcs_normal --job-name=$(1) --time=$(2) \
	--cpus-per-task=8 --mem=48G --output=$(INTERIM)/logs/$(1)-%A_%a.out $(if $(4),--array=$(4)) \
	--wrap="cd $(ROOT) && PYTHONPATH=.:scripts CUDA_VISIBLE_DEVICES= $(PY) $(3)"

# stop with a message unless <dir> holds <n> files matching <pattern>: $(call require,<dir>,<pattern>,<n>)
require = @n=$$(ls $(1)/$(2) 2>/dev/null | wc -l); [ $$n -eq $(3) ] || \
	{ echo "need $(3) files $(1)/$(2), found $$n: run the step that makes them first"; exit 1; }

.PHONY: help
help:  ## list the targets
	@grep -E '^[a-z0-9_]+:.*## ' makefile | awk -F':.*## ' '{printf "  %-28s %s\n", $$1, $$2}'


# ---------------------------------------------------------------------------
# 0. Inputs (run once; outputs already exist)
#    The raw EEG is first cleaned in MATLAB (scripts/eeg_preprocessing/
#    preprocess_raw_eeg.m) into data/interim/SIdyads_EEG.
# ---------------------------------------------------------------------------
.PHONY: eeg_preprocess motion_energy alexnet reorganize_fmri reorganize_fmri_smoothed

eeg_preprocess:  ## EEG epochs per participant -> eegPreprocessing/all_trials
	$(call submit,eeg_preprocess,2:00:00,scripts/eeg_preprocessing.py -s \$$SLURM_ARRAY_TASK_ID -d $(ROOT)/data,$(EEG_ARRAY))

motion_energy:  ## motion energy of the 3 s videos -> MotionEnergyActivations
	$(call submit,motion_energy,5:00:00,scripts/motion_energy_activations.py --stim_data $(INTERIM)/ReorganizefMRI/stimulus_data.csv -v data/raw/videos_3000ms -o $(INTERIM)/MotionEnergyActivations)

alexnet:  ## AlexNet conv2 activations, averaged over video frames -> AlexNetActivations
	$(call submit,alexnet,1:00:00,scripts/alexnet_activations.py --stim_data $(INTERIM)/ReorganizefMRI/stimulus_data.csv -v data/raw/videos_3000ms -o $(INTERIM)/AlexNetActivations)

reorganize_fmri:  ## fMRI betas + ROI labels (overlap removed) -> ReorganizefMRI
	mkdir -p $(INTERIM)/ReorganizefMRI/logs
	sbatch scripts/run_reorganize_fmri.sbatch

reorganize_fmri_smoothed:  ## the same with 12 mm smoothed betas (whole-brain input)
	mkdir -p $(INTERIM)/ReorganizefMRI/logs
	FWHM=12 sbatch --export=ALL scripts/run_reorganize_fmri.sbatch


# ---------------------------------------------------------------------------
# 1. Reliability
# ---------------------------------------------------------------------------
.PHONY: eeg_reliability plot_reliability rating_reliability

eeg_reliability:  ## EEG split-half reliability, test and train sets -> eegReliability
	mkdir -p $(INTERIM)/eegReliability/logs
	SPLIT=test  sbatch --export=ALL --job-name=reliability_test  scripts/run_eeg_reliability.sbatch
	SPLIT=train sbatch --export=ALL --job-name=reliability_train scripts/run_eeg_reliability.sbatch

plot_reliability:  ## reliability time course and topography -> PlotReliability
	$(RUN) scripts/plot_reliability.py --overwrite
	$(RUN) scripts/plot_reliability_topo.py

rating_reliability:  ## split-half reliability of the behavioral ratings -> RatingReliability
	$(RUN) scripts/rating_reliability.py


# ---------------------------------------------------------------------------
# 2. ROI decoding (EEG -> fMRI ROI responses)
# ---------------------------------------------------------------------------
.PHONY: roi_decoding plot_roi_decoding roi_latency plot_roi_latency roi_latency_perm \
        summarize_roi_latency_perm roi_betas plot_roi_betas roi_set_comparison \
        plot_roi_set_comparison plot_roi_surfaces

roi_decoding:  ## ridge EEG -> ROI fits + refit null -> fMRIRegression
	mkdir -p $(INTERIM)/fMRIRegression/logs
	sbatch --array=$(EEG_ARRAY) scripts/run_roi_decoding.sbatch

plot_roi_decoding:  ## group statistics and time courses (Fig. 2, ROI supplements) -> PlotROIDecoding
	$(call require,$(INTERIM)/fMRIRegression,sub-*.parquet,20)
	$(RUN) scripts/plot_roi_decoding.py --overwrite -r $(INTERIM)/fMRIRegression -o $(INTERIM)/PlotROIDecoding

roi_latency:  ## onset bootstrap over EEG participants -> LatencyBootstrap
	mkdir -p $(INTERIM)/LatencyBootstrap/logs
	sbatch --array=0-19 scripts/run_latency_bootstrap.sbatch

plot_roi_latency:  ## onsets with 95% CIs -> PlotLatency
	$(RUN) scripts/plot_latency.py --analysis roi

roi_latency_perm:  ## pre-specified onset orderings (scripts/latency_pairs_roi.txt) -> LatencyPermutation
	mkdir -p $(INTERIM)/LatencyPermutation_logs
	ANALYSIS=roi sbatch --export=ALL --array=0-49 scripts/run_latency_permutation.sbatch

summarize_roi_latency_perm:  ## one-sided p, BH within the list -> LatencyPermutation/comparisons.csv
	$(RUN) scripts/latency_permutation.py --analysis roi --pairs scripts/latency_pairs_roi.txt --summarize

roi_betas:  ## decoding weights and activation patterns -> ROIBetas
	mkdir -p $(INTERIM)/ROIBetas/logs
	sbatch --array=$(EEG_ARRAY) scripts/run_roi_betas.sbatch

plot_roi_betas:  ## pattern topographies + similarity to EVC -> PlotROIBetas, EVCPatternSimilarity
	$(call require,$(INTERIM)/ROIBetas,sub-*_roi_betas.parquet,20)
	$(RUN) scripts/plot_roi_betas_topo.py
	$(RUN) scripts/evc_pattern_similarity.py
	$(RUN) scripts/plot_evc_pattern_similarity.py

roi_set_comparison:  ## MT and EBA from the revised (GLMsingle) ROIs -> fMRIRegression_glmsingle_MT-EBA
	mkdir -p $(INTERIM)/fMRIRegression_glmsingle_MT-EBA/logs
	FMRI=$(INTERIM)/ReorganizefMRI_glmsingle OUT=$(INTERIM)/fMRIRegression_glmsingle_MT-EBA ROIS="MT EBA" \
		sbatch --export=ALL --array=$(EEG_ARRAY) scripts/run_roi_decoding.sbatch

plot_roi_set_comparison:  ## original vs revised MT/EBA (Response Figure 1) -> PlotROISetComparison
	$(RUN) scripts/plot_roi_set_comparison.py

plot_roi_surfaces:  ## the analysed ROIs on each fMRI participant's cortex -> PlotROISurfaces
	PYTHONPATH=.:scripts $(PY_NILEARN) scripts/plot_roi_surfaces.py


# ---------------------------------------------------------------------------
# 3. Whole-brain voxelwise prediction
# ---------------------------------------------------------------------------
.PHONY: whole_brain whole_brain_average voxel_dimensionality voxel_dimensionality_null \
        stats_voxel_dimensionality plot_whole_brain

whole_brain:  ## ridge EEG -> every voxel (smoothed betas) -> fMRIRegressionWholeBrain
	mkdir -p $(INTERIM)/fMRIRegressionWholeBrain/logs
	sbatch --array=$(EEG_ARRAY) scripts/run_whole_brain.sbatch

whole_brain_average:  ## average over EEG participants, one NIfTI map per time point -> fMRIWholeBrain
	mkdir -p $(INTERIM)/fMRIWholeBrain/logs
	sbatch scripts/run_whole_brain_average.sbatch

plot_whole_brain:  ## maps on the inflated surface (Fig. 3, Fig. S7) -> PlotWholeBrain
	$(call require,$(INTERIM)/fMRIWholeBrain,sub-*_time-*.nii.gz,1920)
	$(PY_NILEARN) scripts/plot_whole_brain.py

voxel_dimensionality:  ## effective dimensionality of the voxelwise EEG weights -> EEGDimensionality
	mkdir -p $(INTERIM)/EEGDimensionality/logs
	sbatch --array=$(EEG_ARRAY) scripts/run_voxel_beta_dimensionality.sbatch

voxel_dimensionality_null:  ## its refit null (chance level) -> EEGDimensionality
	mkdir -p $(INTERIM)/EEGDimensionality/logs
	sbatch --array=$(EEG_ARRAY) scripts/run_voxel_beta_dimensionality_null.sbatch

stats_voxel_dimensionality:  ## test against baseline and plot (Fig. S8) -> EEGDimensionality
	$(call require,$(INTERIM)/EEGDimensionality,sub-*_voxel_beta_dimensionality.csv,20)
	$(RUN) scripts/stats_voxel_beta_dimensionality.py


# ---------------------------------------------------------------------------
# 4. Back-to-back (EEG -> fMRI ROI -> feature) regression
# ---------------------------------------------------------------------------
.PHONY: back_to_back plot_back_to_back b2b_latency plot_b2b_latency b2b_latency_perm \
        summarize_b2b_latency_perm

back_to_back:  ## one SLURM array per feature (10 x 20 jobs) -> Back2Back
	mkdir -p $(INTERIM)/Back2Back/logs
	for f in $(FEATURES); do \
		FEATURE=$$f sbatch --export=ALL --job-name=b2b_$$f --array=$(EEG_ARRAY) scripts/run_back_to_back.sbatch; \
	done

plot_back_to_back:  ## group statistics, time courses and heatmap (Fig. 5) -> PlotBack2Back
	$(call require,$(INTERIM)/Back2Back,sub-*.parquet,200)
	$(RUN) scripts/plot_back2back.py --overwrite -i $(INTERIM)/Back2Back -o $(INTERIM)/PlotBack2Back
	$(RUN) scripts/plot_b2b_heatmap.py -i $(INTERIM)/PlotBack2Back/joint_decoding_timecourse.csv \
		-o $(INTERIM)/PlotBack2Back/heatmap_significant_rowscale

b2b_latency:  ## onset bootstrap for every feature x ROI cell -> LatencyBootstrapB2B
	mkdir -p $(INTERIM)/LatencyBootstrapB2B/logs
	ANALYSIS=b2b CHUNK=25 REG_DIR=$(INTERIM)/Back2Back OUT_DIR=$(INTERIM)/LatencyBootstrapB2B \
		sbatch --export=ALL --array=0-39 scripts/run_latency_bootstrap.sbatch

plot_b2b_latency:  ## onsets with 95% CIs of the significant cells -> PlotLatencyB2B
	$(RUN) scripts/plot_latency.py --analysis b2b --in_dir $(INTERIM)/LatencyBootstrapB2B --out_dir $(INTERIM)/PlotLatencyB2B

b2b_latency_perm:  ## pre-specified onset orderings (scripts/latency_pairs_b2b.txt) -> LatencyPermutationB2B
	mkdir -p $(INTERIM)/LatencyPermutation_logs
	ANALYSIS=b2b sbatch --export=ALL --array=0-39 scripts/run_latency_permutation.sbatch

summarize_b2b_latency_perm:  ## one-sided p, BH within the list -> LatencyPermutationB2B/comparisons.csv
	$(RUN) scripts/latency_permutation.py --analysis b2b --pairs scripts/latency_pairs_b2b.txt --summarize


# ---------------------------------------------------------------------------
# Optional: feature decoding (EEG -> behavioral ratings). Not in the current
# manuscript and not yet updated to the touchstone conventions.
# ---------------------------------------------------------------------------
.PHONY: feature_decoding plot_feature_decoding

feature_decoding:  ## (optional) ridge EEG -> each rated feature -> FeatureRegression
	$(call submit,feature_decoding,3:00:00,scripts/feature_regression.py -e $(INTERIM)/eegPreprocessing/all_trials/sub-\$$(printf %02d \$$SLURM_ARRAY_TASK_ID).parquet -f $(INTERIM)/ReorganizefMRI -o $(INTERIM)/FeatureRegression,$(EEG_ARRAY))

plot_feature_decoding:  ## (optional) feature decoding time courses -> PlotFeatureDecoding
	$(RUN) scripts/plot_feature_decoding.py --overwrite -r $(INTERIM)/FeatureRegression -o $(INTERIM)/PlotFeatureDecoding -p reports/figures/FinalFigures
