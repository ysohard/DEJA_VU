# -*- coding: utf-8 -*-
"""
Created on Fri Oct 31 15:11:01 2025

@author: NAMAZ
"""
#!/usr/bin/env python3
"""
lib_segment_builder.py 
Extracts Level 1 segments from clean HDF5 files.

"""

import os
import numpy as np
import h5py
import pandas as pd
from datetime import datetime
import sys


script_dir = os.path.dirname(os.path.abspath(__file__))
if script_dir not in sys.path:
    sys.path.append(script_dir)

try:
    from config_final import PREPROCESSED_DIR, DATABASE_PATH, L1_SEGMENTS_DIR
except ImportError:
    print(f"Error: Could not find config_final.py or L1_SEGMENTS_DIR in {script_dir}.")
    print("Make sure config_final.py is in same folder")
    sys.exit(1)

try:
    from lib_segment_metadata import (
        get_video_timeline,
        get_journey_sequence,
        identify_transitions,
        connect_to_database,
        close_database
    )
except ImportError:
    print(f"Error: Did not find lib_segment_metadata.py in {script_dir}.")
    sys.exit(1)


# =============================================================================
# DIRECTORY MANAGEMENT
# =============================================================================

def create_output_directories(segments_base_dir):
    """Create folders"""
    level1_dir = os.path.join(segments_base_dir, "level1_continuous")
    
    os.makedirs(level1_dir, exist_ok=True)
    
    print(f"✓ Created or already exist:")
    print(f"  - {level1_dir}")
    
    return level1_dir


def create_subject_directory(base_dir, subject):
    """Making folders for subjects such as '.../level1_continuous/sub-P001'."""
    subj_dir = os.path.join(base_dir, f"sub-{subject}")
    os.makedirs(subj_dir, exist_ok=True)
    return subj_dir


# =============================================================================
# DATA LOADING 
# =============================================================================

def load_clean_session_from_hdf5(subject, session):
    """
    Loads clean files from 'outputs/preprocessed_data/'.
    
    Returns dict: {'eeg': {...}, 'ecg': {...}, 'emg': {...}, 'gsr': {...}}
    """
    print(f"\n[{subject}/{session}] Loading clean HDF5...")
    
    filepath = PREPROCESSED_DIR / f"clean_{subject}_{session}.h5"
    
    if not filepath.exists():
        raise FileNotFoundError(f"Clean HDF5 not found: {filepath}")
        
    session_data = {}
    
    try:
        with h5py.File(filepath, 'r') as f:
            for modality in ['eeg', 'ecg', 'emg', 'gsr']:
                if modality in f:
                    grp = f[modality]
                    session_data[modality] = {
                        'timestamps': grp['timestamps'][:],
                        'data': grp['data'][:],
                        'sampling_rate': grp.attrs['sampling_rate'],
                        'channels': grp.attrs['channels'],  
                        'unit': grp.attrs.get('unit', 'unknown')
                    }
            print(f"  Loaded modalities: {list(session_data.keys())}")
            
            # Normalize timestamps to start from 0
            for mod_data in session_data.values():
                if len(mod_data['timestamps']) > 0:
                    mod_data['timestamps'] -= mod_data['timestamps'][0]
                    
            return session_data
            
    except Exception as e:
        print(f"  Error - could not read clean HDF5: {e}")
        raise

# =============================================================================
# SIGNAL SLICING
# =============================================================================

def slice_signal(timestamps, data, start_time, end_time):
    """
    Extracting time range from signal based on video timestamps
    """
    idx = np.where((timestamps >= start_time) & (timestamps < end_time))[0]
    
    if len(idx) == 0:
        return None, None
    
    return timestamps[idx], data[idx, :]


# =============================================================================
# HDF5 WRITING
# =============================================================================

def save_segment_to_hdf5(filepath, segment_data, segment_info):
    """
    Saving segments into HDF5 files
    
    Parameters:
        filepath: path to .h5
        segment_data: modalities dict {'eeg': {...}, ...}
        segment_info: metadata dict {'type': '...', ...}
    """
    try:
        with h5py.File(filepath, 'w') as f:
            for modality, mod_data in segment_data.items():
                if mod_data is None or mod_data.get('data') is None:
                    continue
                
                grp = f.create_group(modality)
                
                grp.create_dataset('data', data=mod_data['data'], compression='gzip')
                grp.create_dataset('timestamps', data=mod_data['timestamps'], compression='gzip')
                
                grp.attrs['sampling_rate'] = mod_data.get('sampling_rate', 0.0)
                grp.attrs['channels'] = mod_data.get('channels', 'unknown')
                if 'unit' in mod_data:
                    grp.attrs['unit'] = mod_data['unit']
                if modality == 'eeg':
                    grp.attrs['preprocessing'] = 'ICA-cleaned'
            
            meta_grp = f.create_group('segment_info')
            for key, value in segment_info.items():
                if value is not None and not pd.isna(value):
                    if isinstance(value, np.integer):
                        value = int(value)
                    meta_grp.attrs[key] = value
                    
    except Exception as e:
        print(f"    Error - could not save HDF5: {filepath}. Reason: {e}")
        if os.path.exists(filepath):
            os.remove(filepath)

# =============================================================================
# LEVEL 1: CONTINUOUS SEGMENTS
# =============================================================================

def _extract_and_save_segment(session_data, timeline_row, segment_type, output_dir, subject, session, extra_info={}):
    """
    Helper to extract and cut SINGLE segment
    """
    import pandas as pd
    
    start_time = timeline_row['start_time']
    end_time = timeline_row['end_time']
    video_name = timeline_row.get('video_name', 'N/A')
    
    if pd.isna(end_time):
        valid_ends = [mod['timestamps'][-1] for mod in session_data.values() if mod and len(mod['timestamps']) > 0]
        if not valid_ends:
            print(f"    Error - no modality data found for {video_name}. Skipping.")
            return False
        end_time = min(valid_ends)
        print(f"    ! 'end_time' was NaN, set at {end_time:.1f}s (end of recording)")

    print(f"  > Extracted '{video_name}' ({segment_type}): {start_time:.1f}s - {end_time:.1f}s")
    
    segment_data = {}
    has_data = False
    
    for mod_name, mod in session_data.items():
        if mod is None:
            segment_data[mod_name] = None
            continue
        
        mod_times, mod_data = slice_signal(
            mod['timestamps'],
            mod['data'],
            start_time,
            end_time
        )
        
        if mod_times is not None:
            segment_data[mod_name] = {
                'timestamps': mod_times,
                'data': mod_data,
                'channels': mod['channels'],
                'sampling_rate': mod['sampling_rate'],
                'unit': mod.get('unit', '')
            }
            has_data = True
        else:
            segment_data[mod_name] = None
    
    if not has_data:
        print(f"    Error - no data for segment '{video_name}'. Skipping.")
        return False
        
    segment_info = {
        'type': segment_type,
        'subject': subject,
        'session': session,
        'quadrant': timeline_row.get('quadrant', 'N/A'),
        'video_name': video_name,
        'start_time': float(start_time),
        'end_time': float(end_time),
        'duration': float(end_time - start_time),
        'created_date': datetime.now().isoformat()
    }
    segment_info.update(extra_info)
    
    if segment_type == 'neutral_baseline':
        filename = f"{session}_neutral_baseline.h5"
    elif segment_type == 'quadrant':
        filename = f"{session}_quadrant_{segment_info['quadrant']}_pos{segment_info['position']}.h5"
    elif segment_type == 'transition_period':
        filename = f"{session}_transition_{segment_info['transition_type']}_period.h5"
    elif segment_type == 'transition_complete':
        filename = f"{session}_transition_{segment_info['transition_type']}_complete.h5"
    else:
        filename = f"{session}_{video_name.replace(' ', '_')}.h5"

    filepath = os.path.join(output_dir, filename)
    save_segment_to_hdf5(filepath, segment_data, segment_info)
    print(f"    Saved: {filename}")
    return True


# =============================================================================
# MAIN PROCESSING
# =============================================================================

def process_single_session(conn, subject, session, level1_dir):
    """
    Extracts all segments from single sessions
    """
    print(f"\n{'='*80}")
    print(f"Segmenting: {subject}/{session}")
    print(f"{'='*80}")
    
    subj_dir = create_subject_directory(level1_dir, subject)
    
    timeline = get_video_timeline(conn, subject, session)
    journey = get_journey_sequence(conn, subject, session)
    
    if journey.empty or timeline.empty:
        print(f" Error - incomplete data (journey/timeline) for {subject}/{session}. Skip.")
        return False
        
    transitions = identify_transitions(conn, subject, session)
    if not transitions:
        print(f"Error: could not identify transitions for {subject}/{session}. Skip.")
        return False
        
    try:
        session_data = load_clean_session_from_hdf5(subject, session)
    except FileNotFoundError as e:
        print(f"Error: {e}. Skipping session")
        return False
    except Exception as e:
        print(f"Critical error when loading HDF: {e}. Skip.")
        return False

    
    print(f"\n[Extraction of 7 Level 1 segments ...]")
    
    baseline_journey = journey.iloc[0]
    baseline_timeline = timeline[timeline['video_order'] == baseline_journey['video_order']].iloc[0]
    _extract_and_save_segment(
        session_data, baseline_timeline, 'neutral_baseline',
        subj_dir, subject, session, 
        {'position': 1, 'quadrant': 'D'}
    )
    
    for i in range(1, 4):
        quad_journey = journey.iloc[i]
        quad_timeline = timeline[timeline['video_order'] == quad_journey['video_order']].iloc[0]
        _extract_and_save_segment(
            session_data, quad_timeline, 'quadrant',
            subj_dir, subject, session,
            {'position': int(quad_journey['position']), 'quadrant': quad_journey['quadrant']}
        )

    for trans in transitions:
        trans_period_row = {
            'start_time': trans['transition_start'],
            'end_time': trans['transition_end'],
            'video_name': f"Transition_{trans['transition_type']}",
            'quadrant': 'Transition'
        }
        _extract_and_save_segment(
            session_data, trans_period_row, 'transition_period',
            subj_dir, subject, session,
            {'transition_type': trans['transition_type']}
        )
        

    print(f"\nCompleted: {subject}/{session}")
    return True


# =============================================================================
# TESTING
# =============================================================================

def test_on_p001(db_path, segments_base_dir):
    """Testing segmentation on P001 S001."""
    print("="*80)
    print("Testing lib_segment_builder.py (on P001 S001)")
    print("="*80)
    
    conn = connect_to_database(db_path)
    
    level1_dir, _ = create_output_directories(segments_base_dir)
    
    try:
        process_single_session(conn, 'P001', 'S001', level1_dir)
        print("\n" + "="*80)
        print("Test completed!")
        print("="*80)
    except Exception as e:
        print(f"\nTest failed: {e}")
        import traceback
        traceback.print_exc()
    finally:
        close_database(conn)



if __name__ == "__main__":
    
    L1_SEGMENTS_DIR.mkdir(parents=True, exist_ok=True)


    print(f"Starting test from database: {DATABASE_PATH}")
    print(f"Outputting to: {L1_SEGMENTS_DIR}")
    test_on_p001(DATABASE_PATH, L1_SEGMENTS_DIR)