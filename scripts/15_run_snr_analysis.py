# -*- coding: utf-8 -*-
"""
Created on Sun Nov  9 00:08:20 2025

@author: NAMAZ
"""

# 06_run_clean_snr.py
# Performans Signal-to-Noise analysis on clean HDF5 files
# Final table goes to 'outputs/results_validation/'

import os
import h5py
import numpy as np
import pandas as pd
from scipy import signal
from scipy.stats import describe
import warnings
import sys
from datetime import datetime
import json

warnings.filterwarnings('ignore', category=UserWarning)

# 让脚本从任意位置运行都能找到 src/ 下的 config_final 与 lib_*
import pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

try:
    from config_final import PREPROCESSED_DIR, RESULTS_DIR, EEG_CONFIG, ECG_CONFIG, EMG_CONFIG, GSR_CONFIG
except ImportError:
    print("Error - could not find config_final.py.")
    sys.exit(1)

# ============================================================================
# SNR analysis logic
# ============================================================================

def get_nperseg(modality, sampling_rate, signal_length):
    """Choosing Welch window for each modality"""
    defaults = {
        "gsr": 512,
        "eeg": 2048,
        "ecg": 2048,
        "emg": 2048
    }
    nperseg_val = defaults.get(modality, min(signal_length // 4, 2048))
    return min(nperseg_val, signal_length)

def apply_preprocessing_for_snr(data, sampling_rate, modality):
    """
    Basic filtering 
    """
    if data is None or len(data) == 0:
        return data
    
    nyquist = sampling_rate / 2
    processed_data = data.copy()
    
    try:
        if modality == 'eeg':
            cfg = EEG_CONFIG
            low = cfg['bandpass'][0] / nyquist
            high = min(cfg['bandpass'][1], nyquist - 1) / nyquist
            b, a = signal.butter(4, [low, high], btype='band')
            for i in range(processed_data.shape[1]):
                processed_data[:, i] = signal.filtfilt(b, a, processed_data[:, i])
            
            notch_freq = cfg['notch'] / nyquist
            if notch_freq < 1.0:
                b, a = signal.iirnotch(notch_freq, 30.0)
                for i in range(processed_data.shape[1]):
                    processed_data[:, i] = signal.filtfilt(b, a, processed_data[:, i])

        elif modality == 'ecg':
            cfg = ECG_CONFIG
            low = cfg['bandpass'][0] / nyquist
            high = min(cfg['bandpass'][1], nyquist - 1) / nyquist
            b, a = signal.butter(cfg['filter_order'], [low, high], btype='band')
            for i in range(processed_data.shape[1]):
                processed_data[:, i] = signal.filtfilt(b, a, processed_data[:, i])

        elif modality == 'emg':
            cfg = EMG_CONFIG
            high = cfg['highpass'] / nyquist
            b, a = signal.butter(cfg['filter_order'], high, btype='high')
            for i in range(processed_data.shape[1]):
                processed_data[:, i] = signal.filtfilt(b, a, processed_data[:, i])
            
            if cfg['rectification']:
                processed_data = np.abs(processed_data)

        elif modality == 'gsr':
            cfg = GSR_CONFIG
            low = cfg['tonic_lowpass'] / nyquist
            b, a = signal.butter(cfg['filter_order'], low, btype='low')
            for i in range(processed_data.shape[1]):
                processed_data[:, i] = signal.filtfilt(b, a, processed_data[:, i])
                
    except Exception as e:
        print(f"  > Error: SNR filter failed for {modality}: {e}")
    
    return processed_data

def calculate_snr_frequency_domain(signal_data, sampling_rate, signal_band, noise_band, modality=None):
    """Calculating SNR in DB"""
    nperseg = get_nperseg(modality, sampling_rate, len(signal_data))
    
    if nperseg < 2: # Check if signal is too short
        return np.nan
        
    freqs, psd = signal.welch(signal_data, fs=sampling_rate, nperseg=nperseg)
    
    signal_mask = (freqs >= signal_band[0]) & (freqs <= signal_band[1])
    noise_mask = (freqs >= noise_band[0]) & (freqs <= noise_band[1])
    
    signal_power = np.sum(psd[signal_mask])
    noise_power = np.sum(psd[noise_mask])
    
    if noise_power == 0 or signal_power == 0:
        return np.nan
        
    snr_db = 10 * np.log10(signal_power / noise_power)
    return snr_db

def calculate_modality_snr(streams):
    """Calculating SNR for each modality from HDF5 file"""
    snr_results = {}
    
    # --- EEG ---
    if 'eeg' in streams:
        print("  > Calculating SNR for EEG...")
        s = streams['eeg']
        processed_data = apply_preprocessing_for_snr(s['data'], s['sampling_rate'], 'eeg')
        signal_band = (1.0, 60.0)
        noise_band = (60.0, s['sampling_rate'] / 2 - 1) # subtrack 1 to be conservative
        
        results = {}
        for i, channel in enumerate(s['channels']):
            results[channel] = calculate_snr_frequency_domain(
                processed_data[:, i], s['sampling_rate'], signal_band, noise_band, 'eeg'
            )
        snr_results['eeg'] = results
        print(f"    ... ready ({len(results)} channels).")

    # --- ECG ---
    if 'ecg' in streams:
        print("  > Calculating SNR for ECG...")
        s = streams['ecg']
        processed_data = apply_preprocessing_for_snr(s['data'], s['sampling_rate'], 'ecg')
        signal_band = (0.5, 15.0)
        noise_band = (15.0, s['sampling_rate'] / 2 - 1)
        
        results = {}
        for i, channel in enumerate(s['channels']):
            results[channel] = calculate_snr_frequency_domain(
                processed_data[:, i], s['sampling_rate'], signal_band, noise_band, 'ecg'
            )
        snr_results['ecg'] = results
        print(f"    ... ready ({len(results)} channels).")

    # --- EMG ---
    if 'emg' in streams:
        print("  > Calculating SNR for EMG...")
        s = streams['emg']
        processed_data = apply_preprocessing_for_snr(s['data'], s['sampling_rate'], 'emg')
        signal_band = (20.0, s['sampling_rate'] / 2 - 1)
        noise_band = (0.5, 20.0)
        
        results = {}
        for i, channel in enumerate(s['channels']):
            results[channel] = calculate_snr_frequency_domain(
                processed_data[:, i], s['sampling_rate'], signal_band, noise_band, 'emg'
            )
        snr_results['emg'] = results
        print(f"    ... ready ({len(results)} channels).")

    # --- GSR ---
    if 'gsr' in streams:
        print("  > Calculating SNR for GSR...")
        s = streams['gsr']
        processed_data = apply_preprocessing_for_snr(s['data'], s['sampling_rate'], 'gsr')
        signal_band = (0.01, 1.0)
        noise_band = (1.0, s['sampling_rate'] / 2 - 1)
        
        results = {}
        for i, channel in enumerate(s['channels']):
            results[channel] = calculate_snr_frequency_domain(
                processed_data[:, i], s['sampling_rate'], signal_band, noise_band, 'gsr'
            )
        snr_results['gsr'] = results
        print(f"    ... ready ({len(results)} channels).")

    return snr_results

# ============================================================================
# Orchestrator functions
# ============================================================================

def discover_clean_hdf5_files(preprocessed_dir):
    """
    Finds all 'clean_*.h5' files in preprocessing directory
    """
    h5_files = []
    if not preprocessed_dir.exists():
        print(f"Error - folder not found: {preprocessed_dir}")
        return h5_files
        
    for f in preprocessed_dir.glob("clean_P*_S*.h5"):
        parts = f.name.replace('clean_', '').replace('.h5', '').split('_')
        if len(parts) == 2:
            h5_files.append({
                'subject_id': parts[0],
                'session_id': parts[1],
                'file_path': f
            })
    print(f"Found {len(h5_files)} 'clean' HDF5-files for analysis.")
    return h5_files

def load_hdf5_streams(file_path):
    """
    Loads all modalities from clean HDF5 files
    """
    streams = {}
    try:
        with h5py.File(file_path, 'r') as f:
            for modality in ['eeg', 'ecg', 'emg', 'gsr']:
                if modality in f:
                    grp = f[modality]
                    streams[modality] = {
                        'data': grp['data'][:],
                        'channels': json.loads(grp.attrs['channels']),
                        'sampling_rate': grp.attrs['sampling_rate'],
                        'timestamps': grp['timestamps'][:]
                    }
        return streams
    except Exception as e:
        print(f"  > Error when loading HDF5: {e}")
        return None

def process_single_file(file_info):
    """
    Processes single HDF5 file and calculates SNR
    """
    print(f"\n--- Processing: {file_info['subject_id']} / {file_info['session_id']} ---")
    
    # 1. Stream loading
    streams = load_hdf5_streams(file_info['file_path'])
    if streams is None:
        return {'status': 'failed', 'error': 'Failed to load HDF5'}
        
    # 2. Calculating SNR
    snr_results = calculate_modality_snr(streams)
    
    return {
        'subject_id': file_info['subject_id'],
        'session_id': file_info['session_id'],
        'status': 'success',
        'snr_results': snr_results
    }

def generate_snr_summary(results):
    """
    Generates final SNR dataframe
    """
    print("\nGenerating final SNR table...")
    
    successful_results = [r for r in results if r['status'] == 'success']
    if not successful_results:
        print("No successfull results found.")
        return pd.DataFrame()

    # Flattening all results
    flat_data = []
    for result in successful_results:
        for modality, channels in result['snr_results'].items():
            if channels:
                for channel, snr in channels.items():
                    if not np.isnan(snr):
                        flat_data.append({
                            'subject': result['subject_id'],
                            'session': result['session_id'],
                            'modality': modality,
                            'channel': channel,
                            'snr_db': snr
                        })
    
    df = pd.DataFrame(flat_data)
    
    # Aggregated stats
    summary = df.groupby(['modality', 'channel'])['snr_db'].agg(
        count='count',
        mean='mean',
        std='std',
        min='min',
        max='max'
    ).reset_index()

    # Thresholds setting
    lab_thresholds = {'eeg': 15.0, 'ecg': 20.0, 'emg': 10.0, 'gsr': 25.0}
    field_thresholds = {'eeg': 10.0, 'ecg': 10.0, 'emg': 5.0, 'gsr': 25.0}

    # Counting thresholds
    lab_passes = df.copy()
    lab_passes['lab_thr'] = lab_passes['modality'].map(lab_thresholds)
    lab_passes['pass_lab'] = lab_passes['snr_db'] > lab_passes['lab_thr']
    lab_summary = lab_passes.groupby(['modality', 'channel'])['pass_lab'].agg(
        pass_lab_count='sum'
    ).reset_index()

    field_passes = df.copy()
    field_passes['field_thr'] = field_passes['modality'].map(field_thresholds)
    field_passes['pass_field'] = field_passes['snr_db'] > field_passes['field_thr']
    field_summary = field_passes.groupby(['modality', 'channel'])['pass_field'].agg(
        pass_field_count='sum'
    ).reset_index()

    # Merging results
    final_summary = summary.merge(lab_summary, on=['modality', 'channel'])
    final_summary = final_summary.merge(field_summary, on=['modality', 'channel'])

    # Formatting
    final_summary['pass_lab_pct'] = (final_summary['pass_lab_count'] / final_summary['count']) * 100
    final_summary['pass_field_pct'] = (final_summary['pass_field_count'] / final_summary['count']) * 100
    
    print("SNR results (based on clean data) ready!")
    return final_summary

def main():
    print("=" * 70)
    print("--- SNR-analysis on clean HDF files begins ---")
    print(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Reading clean HDF from: {PREPROCESSED_DIR}")
    print(f"Outputting to: {RESULTS_DIR}")
    print("=" * 70)

    # 1. Find clean HDF5 files
    hdf5_files = discover_clean_hdf5_files(PREPROCESSED_DIR)
    if not hdf5_files:
        print("Error: 'Clean' HDF5-files not found. "
              "Make sure 05_run_preprocessing.py completed successfully!")
        return

    # 2. Process each file
    all_results = []
    for file_info in hdf5_files:
        result = process_single_file(file_info)
        all_results.append(result)

    # 3. Generate and save results
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary_df = generate_snr_summary(all_results)
    
    if not summary_df.empty:
        filename_table = "snr_summary_table (clean_data).csv"
        filepath_table = RESULTS_DIR / filename_table
        summary_df.to_csv(filepath_table, index=False, float_format='%.2f')
        
        print("\n" + "=" * 70)
        print("Final SNR results")
        print(f"Table saved to: {filename_table}")
        print("=" * 70)
        print(summary_df.to_string(
            index=False, 
            float_format='%.2f',
            columns=[
                'modality', 'channel', 'count', 'mean', 'std', 
                'pass_lab_pct', 'pass_field_pct'
            ]
        ))
    
    print("\n--- SNR analysis completed successfully ---")

if __name__ == "__main__":
    main()