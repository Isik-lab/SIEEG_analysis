"""Data loading and preprocessing shared by the EEG decoding analyses
(feature_regression.py, fmri_regression.py, back_to_back.py).

Everything is matched by video name, never by position.
"""
import numpy as np
import pandas as pd


def load_eeg_array(eeg_file):
    """EEG averaged over repetitions as a (time, video, channel) array.

    Returns:
        X (np.ndarray): (n_time, n_video, n_channel)
        times (np.ndarray), videos (pd.Index, sorted), channels (np.ndarray, sorted)
        split (pd.Series): 'train'/'test' per video (index: video_name)
    """
    eeg = pd.read_parquet(eeg_file, columns=['time', 'channel', 'video_name', 'signal', 'stimulus_set'])
    split = eeg[['video_name', 'stimulus_set']].drop_duplicates().set_index('video_name')['stimulus_set']
    eeg = eeg.groupby(['time', 'video_name', 'channel'])['signal'].mean()
    times = eeg.index.get_level_values('time').unique().sort_values()
    videos = eeg.index.get_level_values('video_name').unique().sort_values()
    channels = eeg.index.get_level_values('channel').unique().sort_values()
    eeg = eeg.reindex(pd.MultiIndex.from_product([times, videos, channels]))
    if eeg.isna().any():
        raise ValueError('EEG is missing some time/video/channel combinations')
    X = eeg.to_numpy().reshape(len(times), len(videos), len(channels))
    return X, times.to_numpy(), videos, channels.to_numpy(), split


def load_eeg_trials(eeg_file, dtype=np.float32):
    """Single-trial EEG of all videos as a (time, trial, channel) array.

    Returns:
        X (np.ndarray): (n_time, n_trial, n_channel), trials sorted by trial id
        video (np.ndarray): video_name of each trial
        times (np.ndarray), channels (np.ndarray, sorted)
        split (pd.Series): 'train'/'test' per video (index: video_name)
    """
    eeg = pd.read_parquet(eeg_file, columns=['trial', 'time', 'channel', 'video_name',
                                             'stimulus_set', 'signal'])
    split = eeg[['video_name', 'stimulus_set']].drop_duplicates().set_index('video_name')['stimulus_set']
    if split.index.duplicated().any():
        raise ValueError('a video has more than one stimulus_set label')
    trials = eeg.groupby('trial')['video_name'].first().sort_index()
    times = np.sort(eeg.time.unique())
    channels = np.sort(eeg.channel.unique())
    if len(eeg) != len(trials) * len(times) * len(channels) or \
            eeg.duplicated(['trial', 'time', 'channel']).any():
        raise ValueError('the single-trial EEG is not one value per trial, time and channel')
    eeg = eeg.sort_values(['time', 'trial', 'channel'])
    X = eeg['signal'].to_numpy(dtype=dtype).reshape(len(times), len(trials), len(channels))
    return X, trials.to_numpy(), times, channels, split


def standardize(train, test, axis):
    """z-score train and test with the train mean/std (std with ddof=1)."""
    mean = train.mean(axis=axis, keepdims=True)
    std = train.std(axis=axis, ddof=1, keepdims=True)
    return (train - mean) / std, (test - mean) / std


def align_stimuli(stimulus_data, videos, eeg_split):
    """Rows of stimulus_data (indexed by video_name) in the EEG video order, after
    checking that every EEG video is present and the train/test labels agree."""
    missing = set(videos) - set(stimulus_data.index)
    if missing:
        raise ValueError(f'{len(missing)} EEG videos are missing, e.g. {sorted(missing)[:3]}')
    out = stimulus_data.loc[videos]
    if not (out['stimulus_set'] == eeg_split.loc[videos]).all():
        raise ValueError('train/test labels differ between the EEG and the stimulus data')
    return out


def load_fmri_rois(fmri_dir, videos, label='roi_name'):
    """Mean response of each fMRI participant's ROIs, matched to the EEG videos.

    label: the metadata column that defines the regions, 'roi_name' (localizer
    ROIs) or 'stream_name' (visual streams). Voxels labeled 'none' are skipped.

    response_data.csv.gz has one row per voxel (row = metadata.voxel_id) and one
    column per video, in the order of stimulus_data.csv (reorganize_fmri.py).

    Returns:
        Y (np.ndarray): (n_video, n_target), rows in the order of `videos`
        targets (pd.DataFrame): fmri_subj_id and roi_name (the region, whichever
            label was used) of each column
    """
    metadata = pd.read_csv(f'{fmri_dir}/metadata.csv')
    response = pd.read_csv(f'{fmri_dir}/response_data.csv.gz').to_numpy()
    stim_videos = pd.read_csv(f'{fmri_dir}/stimulus_data.csv')['video_name'].to_numpy()
    if response.shape != (len(metadata), len(stim_videos)):
        raise ValueError(f'response_data shape {response.shape} does not match metadata '
                         f'({len(metadata)}) x stimulus_data ({len(stim_videos)})')
    if not np.array_equal(metadata['voxel_id'].to_numpy(), np.arange(len(metadata))):
        raise ValueError('metadata.voxel_id is not the row number of response_data')
    rows, cols = [], []
    for (subj, roi), meta in metadata[metadata[label] != 'none'].groupby(['subj_id', label]):
        cols.append(response[meta.voxel_id.to_numpy()].mean(axis=0))
        rows.append({'fmri_subj_id': subj, 'roi_name': roi, 'n_voxels': len(meta)})
    Y = pd.DataFrame(np.stack(cols, axis=1), index=stim_videos)
    missing = set(videos) - set(Y.index)
    if missing:
        raise ValueError(f'{len(missing)} EEG videos have no fMRI response, e.g. {sorted(missing)[:3]}')
    return Y.loc[videos].to_numpy(), pd.DataFrame(rows)
