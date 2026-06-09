# -*- coding: utf-8 -*-
"""
Created on Sun Nov  9 00:06:08 2025

@author: NAMAZ
"""

# 05_run_preprocessing.py
#
# Here we start preprocessing
# The script will find all raw .xdf files and will apply
# full pipeline from preprocessing_utils.py
# and will save clean HDF5 files in 'outputs/preprocessed_data/'

import os
import sys
from pathlib import Path
from datetime import datetime

# 让脚本从任意位置运行都能找到 src/ 下的 config_final 与 lib_*
import pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))


try:
    from lib_preprocessing_utils import (
        read_and_process_xdf,
        preprocess_eeg,
        preprocess_ecg,
        preprocess_emg,
        preprocess_gsr,
        save_preprocessed_hdf5,
        create_eeg_comparison_plot
    )
except ImportError as e:
    print(f"Error: 'preprocessing_utils.py' not found. {e}")
    print("Make sure all files are in 'replication/code/'")
    sys.exit(1)


try:
    from config_final import (
        DATA_DIR, PREPROCESSED_DIR, PARTICIPANT_CONFIG, 
        FILE_HANDLING_CONFIG, PROCESSING_CONFIG
    )
except ImportError as e:
    print(f"Error 'config_final.py' not found! {e}")
    sys.exit(1)

def find_sessions_to_process():
    """
    Finds all (participant, session) combinations 
    based on PARTICIPANT_CONFIG.
    """
    sessions_to_process = []
    
    include_list = PARTICIPANT_CONFIG.get('include', [])
    exclude_list = PARTICIPANT_CONFIG.get('exclude', [])
    allowed_sessions = PARTICIPANT_CONFIG.get('sessions', ['S001', 'S002'])
    max_participants = PARTICIPANT_CONFIG.get('max_participants')


    if include_list:
        participant_ids = sorted(include_list)
    else:
        participant_ids = sorted([
            p.name.replace('sub-', '') for p in DATA_DIR.iterdir() 
            if p.is_dir() and p.name.startswith('sub-P')
        ])

    processed_count = 0
    for pid in participant_ids:
        if max_participants is not None and processed_count >= max_participants:
            print(f"Limit for {max_participants} participants achieved")
            break
            
        if pid in exclude_list:
            continue
            
        participant_dir = DATA_DIR / f"sub-{pid}"
        

        for session_name in allowed_sessions:
            session_dir = participant_dir / f"ses-{session_name}"
            if session_dir.exists():
                sessions_to_process.append((pid, session_name))
        
        processed_count += 1
        
    return sessions_to_process

def main_orchestrator():

    print("=" * 70)
    print("--- Full preprocessing (Stage 1) ---")
    print(f"Starting time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Searching for raw data XDF in: {DATA_DIR}")
    print(f"Clean HDF5 files go to {PREPROCESSED_DIR}")
    print("=" * 70)
    
    # 1. Find all sessions
    sessions = find_sessions_to_process()
    if not sessions:
        print("Error: No sessions found. Please check DATA_DIR.")
        return
        
    print(f"Found {len(sessions)} sessions\n")
    
    success_count = 0
    fail_count = 0
    
    # 2. Looping through sessions
    for i, (subject_id, session_id) in enumerate(sessions):
        print("-" * 70)
        print(f"Processing ({i+1}/{len(sessions)}): {subject_id} / {session_id}")
        print("-" * 70)
        
        overall_report = {
            'subject': subject_id,
            'session': session_id,
            'reports': {}
        }
        
        try:
            # 3. Reading raw XDF to extract all 4 modalities
            raw_data = read_and_process_xdf(subject_id, session_id)
            if raw_data is None:
                raise Exception("Could not read XDF or find modalities!")
                
            # Copy of plot before
            raw_eeg_for_plot = raw_data['eeg'].copy() if raw_data['eeg'] else None

            # 4. Preprocessing each modality
            print("  > Starting preprocessing...")
            
            eeg_clean, eeg_report = preprocess_eeg(raw_data['eeg'])
            overall_report['reports']['eeg'] = eeg_report
            
            ecg_clean, ecg_report = preprocess_ecg(raw_data['ecg'])
            overall_report['reports']['ecg'] = ecg_report
            
            emg_clean, emg_report = preprocess_emg(raw_data['emg'])
            overall_report['reports']['emg'] = emg_report
            
            gsr_clean, gsr_report = preprocess_gsr(raw_data['gsr'])
            overall_report['reports']['gsr'] = gsr_report
            
            print("  > Preprocessing completed")
            
            # 5. Saving clean HDF5
            processed_data_to_save = {
                'subject': subject_id,
                'session': session_id,
                'file_path': raw_data['file_path'],
                'eeg': eeg_clean,
                'ecg': ecg_clean,
                'emg': emg_clean,
                'gsr': gsr_clean
            }
            save_path = save_preprocessed_hdf5(processed_data_to_save, overall_report)
            if save_path is None:
                raise Exception("Could not save clean HDF file")
            
            # 6. Plotting raw vs clean EEG
            if raw_eeg_for_plot and eeg_clean:
                create_eeg_comparison_plot(raw_eeg_for_plot, eeg_clean, subject_id, session_id)
            
            print(f"  > Success: {subject_id} / {session_id} processed.")
            success_count += 1

        except Exception as e:
            print(f"  > Critical error for {subject_id} / {session_id}: {e}")
            if PROCESSING_CONFIG['verbose']:
                import traceback
                traceback.print_exc()
            fail_count += 1
            if not FILE_HANDLING_CONFIG['continue_on_error']:
                print("Stop based on error (continue_on_error = False).")
                break
                
    # 7. Final report
    print("\n" + "=" * 70)
    print("--- Preprocessing has been successfully completed ---")
    print(f"Successfully completed: {success_count} sessions")
    print(f"Failed: {fail_count} sessions")
    print(f"Clean files are saved in: {PREPROCESSED_DIR}")
    print("=" * 70)

if __name__ == "__main__":
    main_orchestrator()