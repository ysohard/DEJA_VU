"""
Utility functions for DEJA-VU Feature Extraction
Helper functions used across multiple feature extraction modules
"""

import numpy as np
import h5py
import os
import logging
from datetime import datetime
from scipy import signal, stats
from scipy.integrate import simpson


# ============================================================================
# LOGGING SETUP
# ============================================================================

def setup_logging(log_dir, log_filename="extraction_log.txt"):
    """
    Setup logging configuration
    
    Parameters:
    -----------
    log_dir : str
        Directory to save log file
    log_filename : str
        Name of log file
        
    Returns:
    --------
    logger : logging.Logger
        Configured logger object
    """
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, log_filename)
    
    # Create logger
    logger = logging.getLogger('feature_extraction')
    logger.setLevel(logging.INFO)
    
    # Remove existing handlers
    logger.handlers = []
    
    # File handler
    fh = logging.FileHandler(log_path, mode='w')
    fh.setLevel(logging.INFO)
    
    # Console handler
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    
    # Formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    fh.setFormatter(formatter)
    ch.setFormatter(formatter)
    
    logger.addHandler(fh)
    logger.addHandler(ch)
    
    return logger


# ============================================================================
# FILE I/O FUNCTIONS
# ============================================================================

def load_window_data(h5_file_path, window_idx, modality):
    """
    Load data for a specific window and modality from HDF5 file
    
    Parameters:
    -----------
    h5_file_path : str
        Path to HDF5 file
    window_idx : int
        Window index (0-32)
    modality : str
        Modality name ('eeg', 'ecg', 'emg', 'gsr')
        
    Returns:
    --------
    data : np.ndarray
        Signal data (samples × channels)
    timestamps : np.ndarray
        Timestamps for each sample
    sampling_rate : float
        Sampling rate in Hz
    """
    with h5py.File(h5_file_path, 'r') as f:
        window_key = f'window_{window_idx:03d}'
        
        # Load data
        data = f[f'{window_key}/{modality}/data'][:]
        timestamps = f[f'{window_key}/{modality}/timestamps'][:]
        sampling_rate = f[f'{window_key}/{modality}'].attrs['sampling_rate']
        
    return data, timestamps, sampling_rate


def get_window_metadata(h5_file_path, window_idx):
    """
    Get metadata for a specific window
    
    Parameters:
    -----------
    h5_file_path : str
        Path to HDF5 file
    window_idx : int
        Window index
        
    Returns:
    --------
    metadata : dict
        Dictionary with phase, phase_index, start_time, end_time
    """
    with h5py.File(h5_file_path, 'r') as f:
        window_key = f'window_{window_idx:03d}'
        window_info = f[f'{window_key}/window_info'].attrs
        
        metadata = {
            'phase': window_info['phase'],
            'phase_idx': window_info['phase_index'],
            'start_time': window_info['start_time'],
            'end_time': window_info['end_time']
        }
        
    return metadata


def get_segment_metadata(h5_file_path):
    """
    Get segment-level metadata
    
    Parameters:
    -----------
    h5_file_path : str
        Path to HDF5 file
        
    Returns:
    --------
    metadata : dict
        Dictionary with subject, session, transition_type, etc.
    """
    with h5py.File(h5_file_path, 'r') as f:
        segment_info = f['segment_info'].attrs
        
        metadata = {
            'subject': segment_info['subject'],
            'session': segment_info['session'],
            'transition_type': segment_info['transition_type'],
            'num_windows': segment_info['num_windows']
        }
        
    return metadata


# ============================================================================
# SIGNAL PROCESSING FUNCTIONS
# ============================================================================

def apply_bandpass_filter(signal_data, lowcut, highcut, fs, order=4):
    """
    Apply Butterworth bandpass filter
    
    Parameters:
    -----------
    signal_data : np.ndarray
        Input signal (1D or 2D)
    lowcut : float
        Low cutoff frequency (Hz)
    highcut : float
        High cutoff frequency (Hz)
    fs : float
        Sampling rate (Hz)
    order : int
        Filter order
        
    Returns:
    --------
    filtered : np.ndarray
        Filtered signal
    """
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    
    b, a = signal.butter(order, [low, high], btype='band')
    
    if signal_data.ndim == 1:
        filtered = signal.filtfilt(b, a, signal_data)
    else:
        filtered = np.zeros_like(signal_data)
        for ch in range(signal_data.shape[1]):
            filtered[:, ch] = signal.filtfilt(b, a, signal_data[:, ch])
    
    return filtered


def apply_highpass_filter(signal_data, cutoff, fs, order=4):
    """
    Apply Butterworth highpass filter
    
    Parameters:
    -----------
    signal_data : np.ndarray
        Input signal
    cutoff : float
        Cutoff frequency (Hz)
    fs : float
        Sampling rate (Hz)
    order : int
        Filter order
        
    Returns:
    --------
    filtered : np.ndarray
        Filtered signal
    """
    nyq = 0.5 * fs
    normalized_cutoff = cutoff / nyq
    
    b, a = signal.butter(order, normalized_cutoff, btype='high')
    
    if signal_data.ndim == 1:
        filtered = signal.filtfilt(b, a, signal_data)
    else:
        filtered = np.zeros_like(signal_data)
        for ch in range(signal_data.shape[1]):
            filtered[:, ch] = signal.filtfilt(b, a, signal_data[:, ch])
    
    return filtered


def apply_lowpass_filter(signal_data, cutoff, fs, order=4):
    """
    Apply Butterworth lowpass filter
    
    Parameters:
    -----------
    signal_data : np.ndarray
        Input signal
    cutoff : float
        Cutoff frequency (Hz)
    fs : float
        Sampling rate (Hz)
    order : int
        Filter order
        
    Returns:
    --------
    filtered : np.ndarray
        Filtered signal
    """
    nyq = 0.5 * fs
    normalized_cutoff = cutoff / nyq
    
    b, a = signal.butter(order, normalized_cutoff, btype='low')
    
    if signal_data.ndim == 1:
        filtered = signal.filtfilt(b, a, signal_data)
    else:
        filtered = np.zeros_like(signal_data)
        for ch in range(signal_data.shape[1]):
            filtered[:, ch] = signal.filtfilt(b, a, signal_data[:, ch])
    
    return filtered


def compute_psd(signal_data, fs, nperseg=None):
    """
    Compute Power Spectral Density using Welch's method
    
    Parameters:
    -----------
    signal_data : np.ndarray
        Input signal (1D)
    fs : float
        Sampling rate (Hz)
    nperseg : int or None
        Length of each segment for Welch's method
        
    Returns:
    --------
    freqs : np.ndarray
        Frequency bins
    psd : np.ndarray
        Power spectral density
    """
    if nperseg is None:
        nperseg = min(256, len(signal_data))
    
    freqs, psd = signal.welch(signal_data, fs=fs, nperseg=nperseg)
    
    return freqs, psd


def compute_band_power(signal_data, fs, freq_band):
    """
    Compute power in a specific frequency band
    
    Parameters:
    -----------
    signal_data : np.ndarray
        Input signal (1D)
    fs : float
        Sampling rate (Hz)
    freq_band : tuple
        (low_freq, high_freq) in Hz
        
    Returns:
    --------
    band_power : float
        Power in the frequency band
    """
    freqs, psd = compute_psd(signal_data, fs)
    
    # Find indices of frequencies in band
    idx_band = np.logical_and(freqs >= freq_band[0], freqs <= freq_band[1])
    
    # Integrate PSD in band using Simpson's rule
    band_power = simpson(psd[idx_band], x=freqs[idx_band])
    
    return band_power


def check_signal_quality(signal_data, max_amplitude_threshold):
    """
    Check signal quality (detect extreme artifacts)
    
    Parameters:
    -----------
    signal_data : np.ndarray
        Input signal
    max_amplitude_threshold : float
        Maximum allowed amplitude
        
    Returns:
    --------
    is_good : bool
        True if signal quality is acceptable
    """
    max_amplitude = np.max(np.abs(signal_data))
    
    if max_amplitude > max_amplitude_threshold:
        return False
    
    # Check for flat signal (stuck sensor)
    if np.std(signal_data) < 1e-6:
        return False
    
    return True


def detect_missing_data(signal_data, max_missing_ratio=0.1):
    """
    Detect missing or invalid data
    
    Parameters:
    -----------
    signal_data : np.ndarray
        Input signal
    max_missing_ratio : float
        Maximum allowed ratio of missing data
        
    Returns:
    --------
    is_valid : bool
        True if data is valid
    """
    n_total = signal_data.size
    n_nan = np.sum(np.isnan(signal_data))
    n_inf = np.sum(np.isinf(signal_data))
    
    missing_ratio = (n_nan + n_inf) / n_total
    
    return missing_ratio <= max_missing_ratio


# ============================================================================
# STATISTICAL FUNCTIONS
# ============================================================================

def compute_time_domain_stats(signal_data):
    """
    Compute basic time-domain statistics
    
    Parameters:
    -----------
    signal_data : np.ndarray
        Input signal (1D)
        
    Returns:
    --------
    stats_dict : dict
        Dictionary with mean, std, skewness, kurtosis
    """
    stats_dict = {
        'mean': np.mean(signal_data),
        'std': np.std(signal_data),
        'skewness': stats.skew(signal_data),
        'kurtosis': stats.kurtosis(signal_data)
    }
    
    return stats_dict


def safe_log(x, epsilon=1e-10):
    """
    Safe logarithm (avoids log(0))
    
    Parameters:
    -----------
    x : float or np.ndarray
        Input value(s)
    epsilon : float
        Small value to add
        
    Returns:
    --------
    log_x : float or np.ndarray
        Logarithm of x
    """
    return np.log(x + epsilon)


def normalize_features(features_array):
    """
    Z-score normalization
    
    Parameters:
    -----------
    features_array : np.ndarray
        Features to normalize
        
    Returns:
    --------
    normalized : np.ndarray
        Normalized features
    """
    mean = np.mean(features_array)
    std = np.std(features_array)
    
    if std < 1e-10:
        return features_array
    
    normalized = (features_array - mean) / std
    
    return normalized


# ============================================================================
# PROGRESS TRACKING
# ============================================================================

def print_progress(current, total, prefix='Progress:', suffix='Complete', length=50):
    """
    Print progress bar
    
    Parameters:
    -----------
    current : int
        Current iteration
    total : int
        Total iterations
    prefix : str
        Prefix string
    suffix : str
        Suffix string
    length : int
        Length of progress bar
    """
    percent = 100 * (current / float(total))
    filled_length = int(length * current // total)
    bar = '█' * filled_length + '-' * (length - filled_length)
    
    print(f'\r{prefix} |{bar}| {percent:.1f}% {suffix}', end='')
    
    if current == total:
        print()


# ============================================================================
# VALIDATION FUNCTIONS
# ============================================================================

def validate_features(features_dict):
    """
    Validate extracted features (check for NaN, Inf, etc.)
    
    Parameters:
    -----------
    features_dict : dict
        Dictionary of features
        
    Returns:
    --------
    is_valid : bool
        True if all features are valid
    issues : list
        List of issues found
    """
    is_valid = True
    issues = []
    
    for feature_name, feature_value in features_dict.items():
        # Check for NaN
        if np.isnan(feature_value):
            is_valid = False
            issues.append(f"{feature_name}: NaN detected")
        
        # Check for Inf
        if np.isinf(feature_value):
            is_valid = False
            issues.append(f"{feature_name}: Inf detected")
        
        # Check for extreme values (beyond reasonable range)
        if np.abs(feature_value) > 1e10:
            is_valid = False
            issues.append(f"{feature_name}: Extreme value ({feature_value})")
    
    return is_valid, issues



# ============================================================================
# WINDOWING FUNCTIONS 
# ============================================================================

def create_sliding_windows(timestamps, data, sampling_rate, window_size_sec, stride_sec):
    """
    Create sliding windows from signals
    """
    window_samples = int(window_size_sec * sampling_rate)
    stride_samples = int(stride_sec * sampling_rate)
    
    # Checking if stride is 0
    if stride_samples == 0:
        print("Error: Stride is 0!")
        return [], []
        
    windows = []
    window_times = []
    
    i = 0
    while i + window_samples <= len(timestamps):
        window_data = data[i:i+window_samples, :]
        window_ts = timestamps[i:i+window_samples]
        
        # Saving (start_time, end_time)
        window_times.append((window_ts[0], window_ts[-1]))
        windows.append(window_data)
        
        i += stride_samples
        
    return windows, window_times


# ============================================================================
# SIGNAL SLICING 
# ============================================================================

def slice_signal(timestamps, data, start_time, end_time):
    """
    Extracting time slice from data
    """
    # Finding indices in current slice
    idx = np.where((timestamps >= start_time) & (timestamps < end_time))[0]
    
    if len(idx) == 0:
        # No modality data found in this slice
        return None, None
    
    return timestamps[idx], data[idx, :]