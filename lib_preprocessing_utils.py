# -*- coding: utf-8 -*-
"""
Created on Sat Nov  8 22:39:16 2025

@author: NAMAZ
"""

# preprocessing_utils.py
# Contains all preprocessing details

import os
import pyxdf
import numpy as np
import h5py
import json
import mne
from mne.preprocessing import ICA
from scipy.signal import butter, lfilter, filtfilt
from datetime import datetime
import matplotlib.pyplot as plt

from config_final import (
    DATA_DIR, PREPROCESSED_DIR, PLOTS_DIR,
    PROCESSING_CONFIG, EEG_CONFIG, ECG_CONFIG, EMG_CONFIG, GSR_CONFIG,
    FILE_HANDLING_CONFIG
)

# ============================================================================
# 1. Reading all 4 modalities from XDF
# ============================================================================

def find_largest_xdf(folder_path, min_size_mb):
    """Finding largest .xdf files in case if there are several (for instance halted sessions)"""
    xdf_files = [f for f in os.listdir(folder_path) if f.endswith('.xdf')]
    if not xdf_files:
        return None
    
    largest_file = max(
        (os.path.join(folder_path, f) for f in xdf_files),
        key=os.path.getsize
    )
    
    largest_size_mb = os.path.getsize(largest_file) / (1024 * 1024)
    if largest_size_mb < min_size_mb:
        print(f"  > Warning largest XDF ({largest_size_mb:.1f}MB) "
              f"is less than threshold ({min_size_mb}MB)")
    return largest_file

def read_and_process_xdf(subject_id, session_id):
    """
    Extracts EEG, ECG, EMG, GSR from raw .XDF
    """
    folder_path = DATA_DIR / f"sub-{subject_id}" / f"ses-{session_id}" / "eeg"
    
    if not folder_path.exists():
        print(f"  > Error - could not find folder: {folder_path}")
        return None

    min_size = FILE_HANDLING_CONFIG['min_file_size_mb']
    xdf_path = find_largest_xdf(folder_path, min_size)
    if xdf_path is None:
        print(f"  > Error: .xdf file not found {folder_path}")
        return None

    if PROCESSING_CONFIG['verbose']:
        print(f"  > Reading XDF: {os.path.basename(xdf_path)}")

    try:
        data, info = pyxdf.load_xdf(xdf_path)
    except Exception as e:
        print(f"  > Critical error: Failed to load XDF: {e}")
        return None

    # Raw data dictionary
    raw_data = {
        'subject': subject_id,
        'session': session_id,
        'file_path': xdf_path,
        'eeg': None, 'ecg': None, 'emg': None, 'gsr': None
    }
    
    # DSI-FLEX-7 mapping
    eeg_channel_map = {
        'F3': 'FP1', 'S2': 'FP2', 'S3': 'C3', 'S4': 'C4',
        'S5': 'LE', 'S6': 'EOG1', 'S7': 'EOG2'
    }

    # Shimmer mapping
    shimmer_map = {
        'Shimmer_894F': 'gsr', # GSR
        'Shimmer_BBBD': 'emg', # EMG
        'Shimmer_BE1D': 'ecg'  # ECG
    }

    for stream in data:
        stream_name = stream['info']['name'][0] if 'name' in stream['info'] else 'Unknown'
        
        # --- 1. Preprocessing EEG (DSI) ---
        if 'DSI' in stream_name:
            channels = stream['info']['desc'][0]['channels'][0]['channel']
            channel_labels = [ch['label'][0] for ch in channels]
            
            exclude = EEG_CONFIG['exclude_channels']
            keep_indices = [i for i, label in enumerate(channel_labels) if label not in exclude]
            keep_labels = [channel_labels[i] for i in keep_indices]
            
            mapped_labels = [eeg_channel_map.get(label, label) for label in keep_labels]
            
            raw_data['eeg'] = {
                'data': stream['time_series'][:, keep_indices],
                'channels': mapped_labels,
                'sampling_rate': float(stream['info']['nominal_srate'][0]),
                'timestamps': stream['time_stamps']
            }
            if PROCESSING_CONFIG['verbose']:
                print(f"    > Found EEG: {raw_data['eeg']['data'].shape}")

        # --- 2. Preprocessing SHIMMER (ECG, EMG, GSR) ---
        elif stream_name in shimmer_map:
            modality = shimmer_map[stream_name]
            
            # Extracting channels
            if modality == 'ecg':
                # Shimmer_BE1D (ECG): 4 channels
                data_slice = stream['time_series'][:, :4] 
                channels = ['ECG_Lead_I', 'ECG_Lead_II', 'ECG_Lead_III', 'ECG_Chest']
            elif modality == 'emg':
                # Shimmer_BBBD (EMG): 2 channels
                data_slice = stream['time_series'][:, :2]
                channels = ['EMG_Zygomaticus', 'EMG_Trapezius']
            elif modality == 'gsr':
                # Shimmer_894F (GSR): 1 channel (Conductance)
                data_slice = stream['time_series'][:, 0].reshape(-1, 1) # checking it is 2D
                channels = ['GSR_Conductance']
            
            raw_data[modality] = {
                'data': data_slice,
                'channels': channels,
                'sampling_rate': float(stream['info']['nominal_srate'][0]),
                'timestamps': stream['time_stamps']
            }
            if PROCESSING_CONFIG['verbose']:
                print(f"    > Found {modality.upper()}: {raw_data[modality]['data'].shape}")

    return raw_data

# ============================================================================
# 2. Core preprocessing
# ============================================================================

def preprocess_eeg(eeg_data):
    """Filtering and ICA for raw EEG."""
    if eeg_data is None:
        return None, {}
        
    cfg = EEG_CONFIG
    lowcut, highcut = cfg['bandpass']
    notch = cfg['notch']
    
    report = {
        'timestamp': datetime.now().isoformat(),
        'steps_completed': [], 'warnings': [], 'errors': []
    }
    
    # Creating MNE Raw object
    data_t = eeg_data['data'].T  # MNE expects (channels x time)
    ch_names = eeg_data['channels']
    sfreq = eeg_data['sampling_rate']
    
    ch_types = ['eeg'] * len(ch_names)
    for i, ch in enumerate(ch_names):
        if ch in cfg['eog_channels']:
            ch_types[i] = 'eog'
            
    info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types=ch_types)
    raw = mne.io.RawArray(data_t, info, verbose=False)

    # 1. Filtration
    try:
        raw.filter(lowcut, highcut, fir_design='firwin', skip_by_annotation='edge', verbose=False)
        report['steps_completed'].append(f'bandpass_filter ({lowcut}-{highcut} Hz)')
        raw.notch_filter(freqs=notch, picks=['eeg', 'eog'], verbose=False)
        report['steps_completed'].append(f'notch_filter ({notch} Hz)')
    except Exception as e:
        report['errors'].append(f"Filtering failed: {e}")
        return eeg_data, report 

    # 2. ICA
    if cfg['ica']['enabled']:
        try:
            n_eeg_channels = sum(1 for ch in ch_types if ch == 'eeg')
            n_components = int(cfg['ica']['n_components_pct'] * n_eeg_channels)
            n_components = max(1, min(n_components, n_eeg_channels - 1))
            
            ica = ICA(
                n_components=n_components,
                max_iter=cfg['ica']['max_iter'],
                random_state=cfg['ica']['random_state']
            )
            ica.fit(raw, verbose=False)
            
            # Auto-search EOG
            eog_indices, eog_scores = ica.find_bads_eog(raw, verbose=False)
            if eog_indices:
                ica.exclude = eog_indices
                report['ica_excluded'] = eog_indices
            else:
                report['warnings'].append("ICA did not find EOG components")
            
            ica.apply(raw, verbose=False)
            report['steps_completed'].append('ica_apply')
        except Exception as e:
            report['errors'].append(f"ICA failed: {e}")
            # Continuing without ICA

    # 3. returning data to original shape
    eeg_data['data'] = raw.get_data().T # back to (time x channels)
    return eeg_data, report

def preprocess_ecg(ecg_data):
    """Filtering raw ECG"""
    if ecg_data is None:
        return None, {}
        
    cfg = ECG_CONFIG
    sfreq = ecg_data['sampling_rate']
    lowcut, highcut = cfg['bandpass']
    notch = cfg['notch']
    order = cfg['filter_order']
    
    report = {'steps_completed': [], 'errors': []}
    data = ecg_data['data'].copy()

    try:
        # Bandpass filter
        nyq = 0.5 * sfreq
        b, a = butter(order, [lowcut / nyq, highcut / nyq], btype='band')
        data = filtfilt(b, a, data, axis=0)
        report['steps_completed'].append(f'bandpass_filter ({lowcut}-{highcut} Hz)')
        
        ecg_data['data'] = data
    except Exception as e:
        report['errors'].append(f"ECG filtering failed: {e}")

    return ecg_data, report

def preprocess_emg(emg_data):
    """Filtering raw EMG"""
    if emg_data is None:
        return None, {}
        
    cfg = EMG_CONFIG
    sfreq = emg_data['sampling_rate']
    highcut = cfg['highpass']
    order = cfg['filter_order']
    
    report = {'steps_completed': [], 'errors': []}
    data = emg_data['data'].copy()
    
    try:
        # 1. High pass filter
        nyq = 0.5 * sfreq
        b, a = butter(order, highcut / nyq, btype='high')
        data = filtfilt(b, a, data, axis=0)
        report['steps_completed'].append(f'highpass_filter ({highcut} Hz)')
        
        # 2. Rectify
        if cfg['rectification']:
            data = np.abs(data)
            report['steps_completed'].append('rectification')
            
        # 3. Envelope
        if cfg['smoothing_enabled']:
            window_size = int(cfg['smoothing_window'] * sfreq)
            for i in range(data.shape[1]):
                data[:, i] = np.convolve(data[:, i], np.ones(window_size)/window_size, mode='same')
            report['steps_completed'].append(f'smoothing ({cfg["smoothing_window"]}s)')
            
        emg_data['data'] = data
    except Exception as e:
        report['errors'].append(f"EMG filtering failed: {e}")
        
    return emg_data, report

def preprocess_gsr(gsr_data):
    """Filtering raw GSR"""
    if gsr_data is None:
        return None, {}
        
    cfg = GSR_CONFIG
    sfreq = gsr_data['sampling_rate']
    order = cfg['filter_order']
    
    report = {'steps_completed': [], 'errors': []}
    data = gsr_data['data'].copy()

    try:
        # Just filtering
        # The SCL/SCR split in other scripts)
        
        # 1. Removing noise
        nyq = 0.5 * sfreq
        lowcut = cfg['tonic_lowpass']
        b, a = butter(order, lowcut / nyq, btype='low')
        data = filtfilt(b, a, data, axis=0)
        report['steps_completed'].append(f'lowpass_filter ({lowcut} Hz)')
        
        gsr_data['data'] = data
    except Exception as e:
        report['errors'].append(f"GSR filtering failed: {e}")
        
    return gsr_data, report

# ============================================================================
# 3. Saving HDF5 and plots
# ============================================================================

def save_preprocessed_hdf5(processed_data, report_data):
    """
    All 4 modalities merged into single HDF 
    """
    subject_id = processed_data['subject']
    session_id = processed_data['session']
    
    # Make folder if does not exist
    PREPROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    
    filename = f"{FILE_HANDLING_CONFIG['preprocessed_prefix']}{subject_id}_{session_id}.h5"
    output_path = PREPROCESSED_DIR / filename
    
    try:
        with h5py.File(output_path, 'w') as f:
            # Saving metadata
            f.attrs['subject_id'] = subject_id
            f.attrs['session_id'] = session_id
            f.attrs['original_xdf'] = str(processed_data['file_path'])
            f.attrs['processing_date'] = datetime.now().isoformat()
            f.attrs['report'] = json.dumps(report_data)

            # Save modalities
            for modality in ['eeg', 'ecg', 'emg', 'gsr']:
                if processed_data[modality]:
                    grp = f.create_group(modality)
                    grp.create_dataset('data', data=processed_data[modality]['data'])
                    grp.create_dataset('timestamps', data=processed_data[modality]['timestamps'])
                    grp.attrs['sampling_rate'] = processed_data[modality]['sampling_rate']
                    grp.attrs['channels'] = json.dumps(processed_data[modality]['channels'])
        
        if PROCESSING_CONFIG['verbose']:
            print(f"  > Clean HDF5 saved: {filename}")
        return output_path
        
    except Exception as e:
        print(f"  > Error when saving HDF5: {e}")
        return None

def create_eeg_comparison_plot(raw_eeg, preprocessed_eeg, subject_id, session_id):
    """Creates and saves before and after plot for EEG"""
    if not PROCESSING_CONFIG['generate_plots']:
        return

    try:
        sfreq = raw_eeg['sampling_rate']
        duration_s = PROCESSING_CONFIG['plot_duration']
        n_samples = int(duration_s * sfreq)
        
        # Sampling from the middle
        total_samples = raw_eeg['data'].shape[0]
        start_sample = max(0, (total_samples // 2) - (n_samples // 2))
        end_sample = min(total_samples, start_sample + n_samples)
        
        time_axis = np.arange(start_sample, end_sample) / sfreq
        
        # Separating EEG from EOG
        channels = raw_eeg['channels']
        eog_chans = EEG_CONFIG['eog_channels']
        eeg_indices = [i for i, ch in enumerate(channels) if ch not in eog_chans]
        
        if not eeg_indices:
            print("  > Warning: EEG channels not found, plot could not be made")
            return

        fig, axes = plt.subplots(2, 1, figsize=(15, 10), sharex=True)
        fig.suptitle(f'EEG Preprocessing: {subject_id} {session_id} ({duration_s}s sample)', fontsize=16)
        
        # 1. Plot Before
        offset = np.std(raw_eeg['data'][start_sample:end_sample, eeg_indices]) * 5
        for i, idx in enumerate(eeg_indices):
            axes[0].plot(time_axis, raw_eeg['data'][start_sample:end_sample, idx] + i * offset, lw=1)
        axes[0].set_title("Raw EEG Data")
        axes[0].set_ylabel("Amplitude (µV) + Offset")
        axes[0].set_yticks([])
        
        # 2. Plot After
        offset = np.std(preprocessed_eeg['data'][start_sample:end_sample, eeg_indices]) * 5
        for i, idx in enumerate(eeg_indices):
            axes[1].plot(time_axis, preprocessed_eeg['data'][start_sample:end_sample, idx] + i * offset, lw=1)
        axes[1].set_title("Cleaned EEG Data (Filtered + ICA)")
        axes[1].set_xlabel("Time (seconds)")
        axes[1].set_ylabel("Amplitude (µV) + Offset")
        axes[1].set_yticks([])

        PLOTS_DIR.mkdir(parents=True, exist_ok=True)
        plot_filename = f"EEG_cleanup_{subject_id}_{session_id}.png"
        plot_path = PLOTS_DIR / plot_filename
        
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        if PROCESSING_CONFIG['verbose']:
            print(f"  > Plot saved: {plot_filename}")
            
    except Exception as e:
        print(f"  > Error when plotting: {e}")