#/Applications/anaconda3/envs/nibabel/bin/python
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
import nibabel as nib
from tqdm import tqdm
from src.mri import gen_mask
from glob import glob
from nilearn.image import smooth_img


class ReorganizefMRI:
    def __init__(self, args):
        self.process = 'ReorganizefMRI'
        self.data_dir = args.data_dir
        Path(f'{self.data_dir}/interim/{self.process}').mkdir(parents=True, exist_ok=True)
        print(vars(self))
        self.fwhm = args.fwhm
        self.rois = ['EVC', 'MT', 'EBA', 'LOC', 'FFA',
                     'PPA', 'pSTS', 'face-pSTS', 'aSTS']
        # ROIs whose overlap is removed: the ROIs above plus TPJ, as in the original
        # localizer pipeline (data/raw/localizers/*_overlap.csv)
        self.overlap_rois = self.rois + ['TPJ']
        self.streams = ['evc']
        self.streams += [f'{level}_{stream}' for level in ['mid', 'high'] for stream in ['ventral', 'lateral', 'parietal']]

    def generate_benchmark(self, sort_idx):
        all_rois = []
        all_betas = []
        for sub in tqdm(range(4)):
            sub = str(sub+1).zfill(2)
            reliability_mask = np.load(f'{self.data_dir}/raw/reliability_mask/sub-{sub}_space-T1w_desc-test-fracridge_reliability-mask.npy').astype('bool')
            reliability = nib.load(f'{self.data_dir}/raw/reliability_mask/sub-{sub}_space-T1w_desc-test-fracridge_stat-r_statmap.nii.gz').get_fdata()
            reliability_mask = reliability_mask.reshape(reliability.shape)
            print(f'{reliability_mask.shape=}')

            # Beta files
            betas_arr = []
            for dataset in ['train', 'test']:
                betas_file = f'{self.data_dir}/raw/fmri_betas/sub-{sub}_space-T1w_desc-{dataset}-fracridge_data.nii.gz'
                betas_img = nib.load(betas_file)
                if self.fwhm is not None: 
                    betas_img = smooth_img(betas_img, fwhm=self.fwhm)

                betas_arr.append(betas_img.get_fdata())
            betas_arr = np.concatenate(betas_arr, axis=-1)
            betas_arr = betas_arr[..., sort_idx] #resort by the stimulus_data frame
            all_betas.append(betas_arr[reliability_mask].reshape((-1, betas_arr.shape[-1]))) # Only save the reliable voxels

            # voxel metadata arrays in the same shape as the brain
            roi_labels = np.zeros_like(reliability_mask, dtype='object')
            stream_labels = np.zeros_like(reliability_mask, dtype='object')

            # Load the localizer masks (before the reliability mask)
            def load_roi_mask(roi, hemi):
                f = glob(f'{self.data_dir}/raw/localizers/sub-{sub}/sub-{sub}*roi-{roi}_hemi-{hemi}*mask.nii.gz')
                assert len(f) == 1, f'expected one mask for sub-{sub} {roi} {hemi}, found {f}'
                return nib.load(f[0]).get_fdata().astype('bool')
            roi_masks = {hemi: {roi: load_roi_mask(roi, hemi) for roi in self.overlap_rois}
                         for hemi in ['lh', 'rh']}

            # Drop overlapping voxels as in McMahon et al. (2023): a voxel in two or more
            # localizer ROIs (within a hemisphere) is removed from all of them.
            for hemi in ['lh', 'rh']:
                n_rois = np.sum([m.astype(int) for m in roi_masks[hemi].values()], axis=0)
                shared = n_rois >= 2
                for roi in self.overlap_rois:
                    n_before = roi_masks[hemi][roi].sum()
                    roi_masks[hemi][roi] = roi_masks[hemi][roi] & ~shared
                    n_drop = n_before - roi_masks[hemi][roi].sum()
                    if n_drop:
                        print(f'sub-{sub} {hemi} {roi}: dropped {n_drop} of {n_before} overlapping voxels')

            # Add the roi labels (each voxel now belongs to at most one ROI)
            for roi in self.rois:
                roi_mask = []
                for hemi in ['lh', 'rh']:
                    hemi_reliability_mask = np.logical_and(reliability_mask, roi_masks[hemi][roi])
                    # (lh and rh masks of the same ROI can share midline voxels, e.g. EVC)
                    prev = roi_labels[hemi_reliability_mask]
                    assert np.all((prev == 0) | (prev == roi)), f'{roi} overlaps another ROI'
                    roi_labels[hemi_reliability_mask] = roi
                    roi_mask.append(hemi_reliability_mask[..., np.newaxis])
                print(f'{roi}: ', np.mean(reliability[np.any(np.concatenate(roi_mask, axis=-1), axis=-1)]**2))

            # Add the stream labels (not used by the current analyses)
            stream_dir = f'{self.data_dir}/raw/streams/sub-{sub}'
            if not Path(stream_dir).exists():
                print(f'WARNING: {stream_dir} not found; stream_name is "none" for sub-{sub}')
            for stream in (self.streams if Path(stream_dir).exists() else []):
                stream_mask_file = glob(f'{stream_dir}/sub-{sub}*roi-{stream}*mask.nii.gz')[0]
                stream_mask = nib.load(stream_mask_file).get_fdata().astype('bool')
                stream_reliability_mask = np.logical_and(reliability_mask, stream_mask)
                stream_labels[stream_reliability_mask] = stream

            # Add the subject's voxel metadata to list
            voxel_indices = np.array(np.where(reliability_mask)).T
            for (roi, stream), (r, index) in zip(zip(roi_labels[reliability_mask], stream_labels[reliability_mask]),
                                                 zip(reliability[reliability_mask], voxel_indices)):
                all_rois.append({'roi_name': roi, 'stream_name': stream, 'subj_id': sub, 'reliability': r,
                                 'i_index': index[0], 'j_index': index[1], 'k_index': index[-1]})

        # metadata
        metadata = pd.DataFrame(all_rois)
        metadata.loc[metadata.stream_name == 0, 'stream_name'] = 'none'
        metadata.loc[metadata.roi_name == 0, 'roi_name'] = 'none'
        # this makes a unique voxel_id for every voxel across all subjects
        metadata = metadata.reset_index().rename(columns={'index': 'voxel_id'})
        print(metadata.roi_name.unique())
        print(metadata.stream_name.unique())

        # response data
        response_data = []
        for i in range(4):
            response_data.append(pd.DataFrame(all_betas[i]))
        response_data = pd.concat(response_data, ignore_index=True)

        # Make the voxel ids unique so that there are no repeats across subjects
        return metadata, response_data
    
    def load_stimulus_data(self):
        stim_data = pd.read_csv(f'{self.data_dir}/raw/CaptionData/stimulus_data.csv')

        # get the sorting indices to combine the train and test fMRI data
        temp = stim_data[['video_name', 'stimulus_set']]
        temp['sort_stimulus_set'] = temp['stimulus_set'] == 'test'
        temp = temp.sort_values(by=['sort_stimulus_set', 'video_name']).reset_index(drop=True)
        return stim_data, temp.sort_values(by='video_name').reset_index()['index'].to_numpy()

    def run(self):
        stimulus_data, sort_idx = self.load_stimulus_data()
        metadata, response_data = self.generate_benchmark(sort_idx)
        stimulus_data.to_csv(f'{self.data_dir}/interim/{self.process}/stimulus_data.csv', index=False)
        metadata.to_csv(f'{self.data_dir}/interim/{self.process}/metadata.csv', index=False)
        if self.fwhm is None: 
            response_data.to_csv(f'{self.data_dir}/interim/{self.process}/response_data.csv.gz', index=False, compression='gzip')
        else:
            response_data.to_csv(f'{self.data_dir}/interim/{self.process}/response_data_smoothed.csv.gz', index=False, compression='gzip')

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', '-data', type=str,
                         default='/home/emcmaho7/scratch4-lisik3/emcmaho7/SIEEG_analysis/data')
    parser.add_argument('--fwhm', type=int, default=None,
                        help='smoothing fwhm')        
    args = parser.parse_args()
    ReorganizefMRI(args).run()


if __name__ == '__main__':
    main()
