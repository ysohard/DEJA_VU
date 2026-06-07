# -*- coding: utf-8 -*-
"""
Created on Mon Nov 10 22:42:38 2025

@author: NAMAZ
"""

# config_final.py
# Make sure you have folder called 'replication' and this 
# folder must contain all .xdf files and .xlsx file in 'data' folder
# and the scripts must be in the 'code' folder
# You only have to update the 'ROOT_DIR'!

import os
from pathlib import Path

# =============================================================================
# 1. PATHS
# =============================================================================

# ROOT_DIR(数据根目录,下含 data/ 和 outputs/)不再写死。
# 通过环境变量 DEJA_VU_ROOT 指定,本地和服务器各设各的:
#   本地:  export DEJA_VU_ROOT=/path/to/replication
#   服务器:由 scripts/run.sh 自动注入(取自 server.env 的 REMOTE_ROOT)
# 没设环境变量时,默认用本文件所在目录(代码与数据放一起的情况)。
_env_root = os.environ.get("DEJA_VU_ROOT")
ROOT_DIR = Path(_env_root) if _env_root else Path(__file__).resolve().parent

# --- Raw data ---
DATA_DIR = ROOT_DIR / "data"
METADATA_FILE = DATA_DIR / "data.xlsx" # Excel file with ratings

# --- Outputs ---
OUTPUT_DIR = ROOT_DIR / "outputs"
CODE_DIR = ROOT_DIR / "code" 

# --- Database directories ---
DB_OUTPUT_DIR = OUTPUT_DIR / "database"
DATABASE_PATH = DB_OUTPUT_DIR / "deja_vu_database.db"

# --- Pre-processing directories  ---
PREPROCESSED_DIR = OUTPUT_DIR / "preprocessed_data" # for clean XDF/HDF files
PLOTS_DIR = OUTPUT_DIR / "plots_preprocessing"

# --- Segmentation directories ---
L1_SEGMENTS_DIR = OUTPUT_DIR / "segments" / "level1_continuous"


# --- Statistical analysis directories ---
RESULTS_DIR = OUTPUT_DIR / "results_validation"

# =============================================================================
# 2. Pre-processing parameters (from .yml) 
# =============================================================================

PROCESSING_CONFIG = {
    "generate_plots": True,
    "plot_duration": 15,  # secs
    "verbose": True,
    "save_preprocessing_reports": True
}

EEG_CONFIG = {
    "bandpass": [1.0, 100.0],  # Hz
    "notch": 50.0,            # Hz
    "ica": {
        "enabled": True,
        "n_components_pct": 0.95,
        "eog_threshold": 0.25,
        "max_iter": 1000,
        "random_state": 97
    },
    "exclude_channels": ["TRG"],
    "eog_channels": ["EOG1", "EOG2"]
}

ECG_CONFIG = {
    "bandpass": [0.5, 45.0],    # Hz
    "notch": 50.0,
    "quality_checks": True,
    "filter_order": 4
}

EMG_CONFIG = {
    "highpass": 20.0,        # Hz
    "notch": 50.0,
    "rectification": True,
    "smoothing_enabled": True,
    "smoothing_window": 0.2,  # secs
    "filter_order": 4
}

GSR_CONFIG = {
    "tonic_lowpass": 1.0,    # Hz
    "phasic_highpass": 0.05,  # Hz
    "detrending": True,
    "filter_order": 2
    # PPG is skipped - we will use ECG only
}

FILE_HANDLING_CONFIG = {
    "min_file_size_mb": 10,
    "preprocessed_prefix": "clean_",
    "continue_on_error": True,
    "log_errors": True
}

PARTICIPANT_CONFIG = {
    "include": [],  # empty list -> all subjects included
    "exclude": [],
    "sessions": ["S001", "S002"],
    "max_participants": None  # None -> no limit for number of subjects
}


# =============================================================================
# 3. Parameters for features (from config.py) 
# =============================================================================

# --- Windows ---
WINDOW_SIZE = 10.0  # secs
STRIDE = 8.0        # secs
N_WINDOWS_TRANSITION = 16 # 

# --- Artifact thresholds ---

ARTIFACT_THRESHOLDS = {
    'eeg': 5000.0,  
    'ecg': 100.0,  
    'emg': 2000.0,  
    'gsr': 100.0    
}


FEATURE_FILTERS = {
    'emg_lowpass_cutoff': 200 
}