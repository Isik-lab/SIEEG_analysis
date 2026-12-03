"""Copy the latest figures into the HTML analysis report (reports/analysis_report).

The report (reports/analysis_report/index.html) is written by hand; this script only
refreshes its figures from the pipeline outputs. Re-run the plotting scripts first,
then:

    python scripts/build_report.py

To add an analysis: make its plotting script also save a .png, add an entry to
FIGURES below (report subfolder -> list of source files), and add a section to
index.html that points at figures/<subfolder>/<file>.png. New analysis sections go
above the regression-procedure comparison, which is always the last section.
"""
from pathlib import Path
from shutil import copyfile

PROJECT = Path(__file__).resolve().parents[1]
INTERIM = PROJECT / 'data' / 'interim'
REPORT = PROJECT / 'reports' / 'analysis_report'

FIGURES = {
    'reliability': [
        INTERIM / 'eegReliability' / 'supplemental_reliability.png',
        INTERIM / 'PlotReliability' / 'reliability_topo_50-400ms.png',
        INTERIM / 'PlotReliability' / 'reliability_topo_50ms_bins.png',
    ],
    'feature_decoding': [
        INTERIM / 'PlotFeatureDecoding' / 'supplement_features_timecourse.png',
        INTERIM / 'PlotFeatureDecoding' / 'communication_500ms_timecourse.png',
        INTERIM / 'PlotFeatureBetas' / 'feature_pattern_topo.png',
        INTERIM / 'PlotFeatureBetas' / 'feature_beta_topo.png',
    ],
    'roi_decoding': [
        INTERIM / 'PlotROIDecoding' / 'supplement_rois_timecourse.png',
        INTERIM / 'PlotROIBetas' / 'roi_pattern_topo.png',
        INTERIM / 'PlotROIBetas' / 'roi_beta_topo.png',
        (PROJECT / 'reports' / 'writing' / 'manuscript' / 'figures' / 'supplement_rois_timecourse.pdf',
         'manuscript_rois_timecourse_pearson.pdf'),
    ],
    'voxelwise': [  # 4500 px wide sources: written as 2400 px JPEGs to keep the report small
        *[(INTERIM / 'PlotBaguette' / 'decoding' / f'sub-0{s}_baguette_plot.png',
           f'sub-0{s}_decoding_baguette.jpg') for s in range(1, 5)],
        (PROJECT / 'reports' / 'writing' / 'manuscript' / 'figures' / 'supplemental_whole_brain.pdf',
         'manuscript_whole_brain.pdf'),
    ],
    'back2back': [
        INTERIM / 'PlotBack2Back' / 'overview' / 'b2b_roi_raster.png',
        INTERIM / 'PlotBack2Back' / 'overview' / 'b2b_roi_selected.png',
        INTERIM / 'PlotBack2Back' / 'overview' / 'b2b_vox_percent_sig.png',
        *[INTERIM / 'PlotBack2Back' / 'overview' / f'b2b_vox_grid_sub-0{s}.jpg' for s in range(1, 5)],
        *[INTERIM / 'PlotBack2Back' / f'supplemental_{roi}_timecourse.png'
          for roi in ['EVC', 'MT', 'LOC', 'EBA', 'pSTS', 'aSTS']],
        (PROJECT / 'reports' / 'writing' / 'manuscript' / 'figures' / 'Figure4.png',
         'manuscript_Figure4_pearson.png'),
    ],
    # Procedure comparison: always the LAST section of the report
    'procedures': [
        INTERIM / 'PlotProcedureComparison' / 'feature_procedure_comparison.png',
        (INTERIM / 'PlotFeatureDecodingCV' / 'supplement_features_timecourse.png',
         'cv_features_timecourse_INVALID_SIG.png'),
        INTERIM / 'PlotProcedureComparison' / 'single_trial_vs_average.png',
        INTERIM / 'PlotProcedureComparison' / 'single_trial_minus_average.png',
        # Publication version (previous pipeline, Pearson r), as compiled in the manuscript
        (PROJECT / 'reports' / 'writing' / 'manuscript' / 'figures' / 'Figure2.png',
         'publication_Figure2_pearson.png'),
        (PROJECT / 'reports' / 'writing' / 'manuscript' / 'figures' / 'supplement_features_timecourse.pdf',
         'publication_features_timecourse_pearson.pdf'),
    ],
}


def shrink_to_jpeg(src, dst, max_width=2400, quality=88):
    from PIL import Image
    img = Image.open(src).convert('RGB')
    if img.width > max_width:
        img = img.resize((max_width, round(img.height * max_width / img.width)), Image.LANCZOS)
    img.save(dst, quality=quality)


def main():
    missing = []
    for section, files in FIGURES.items():
        out_dir = REPORT / 'figures' / section
        out_dir.mkdir(parents=True, exist_ok=True)
        for src in files:
            src, name = src if isinstance(src, tuple) else (src, src.name)  # (source, new name)
            if not src.is_file():
                missing.append(src)
                continue
            if name.endswith('.jpg') and src.suffix == '.png':
                shrink_to_jpeg(src, out_dir / name)
            else:
                copyfile(src, out_dir / name)
            print(f'{src.relative_to(PROJECT)} -> {(out_dir / name).relative_to(PROJECT)}')
    if missing:
        raise FileNotFoundError('Missing figures (run the plotting scripts first):\n'
                                + '\n'.join(str(m) for m in missing))


if __name__ == '__main__':
    main()
