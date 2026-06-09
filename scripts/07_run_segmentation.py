# -*- coding: utf-8 -*-
"""
Created on Fri Oct 31 15:11:20 2025

@author: NAMAZ
"""

#!/usr/bin/env python3
"""
07_run_segmentation.py 
====================================
Orchestrates Level 1 segmentation for all 34 sessions
"""

import os
import time
from datetime import datetime
import sys
import traceback

# 让脚本从任意位置运行都能找到 src/ 下的 config_final 与 lib_*
import pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

try:
    from config_final import DATABASE_PATH, L1_SEGMENTS_DIR
except ImportError:
    print("Error: could not find 'config_final.py'.")
    print("Make sure all scripts are in folder 'code'")
    sys.exit(1)


try:
    from lib_segment_metadata import connect_to_database, close_database, get_all_sessions
    from lib_segment_builder import (
        create_subject_directory,
        process_single_session
    )
except ImportError:
    print("Error not found 'lib_segment_metadata.py' or 'lib_segment_builder.py'.")
    print("Make sure all scripts are in 'code' folder! ")
    sys.exit(1)
# ------------------------------------


def run_all_sessions():
    """
    Starts Level 1 segmentation for all sessions
    All paths come from 'config_final.py'.
    """
    print("=" * 80)
    print("DEJA-VU DATASET: HIERARCHICAL SEGMENTATION")
    print("Level 1: Continuous Segments")
    print("=" * 80)
    print(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Using database: {DATABASE_PATH}")
    print(f"Folder for storing (Level 1): {L1_SEGMENTS_DIR}")
    print("=" * 80)
    
    start_time = time.time()
    
    # Setup
    conn = connect_to_database(DATABASE_PATH)
    

    L1_SEGMENTS_DIR.mkdir(parents=True, exist_ok=True)
    level1_dir = L1_SEGMENTS_DIR 
    
    # Get all sessions
    all_sessions = get_all_sessions(conn)
    total_sessions = len(all_sessions)
    
    print(f"\n Total {total_sessions} sessions for segmentation")
    print("=" * 80)
    
    # Track progress
    successful = []
    failed = []
    
    # Process each session
    for idx, (subject, session) in enumerate(all_sessions, 1):
        print(f"\n[{idx}/{total_sessions}] Segmenting {subject}/{session}...")
        
        try:
            # Calling function from lib_segment_builder
            success = process_single_session(conn, subject, session, level1_dir)
            
            if success:
                successful.append((subject, session))
                print(f"{subject}/{session} completed!")
            else:
                raise Exception("process_single_session returned False (metadata error or HDF5 missing).")
                
        except Exception as e:
            failed.append((subject, session, str(e)))
            print(f"{subject}/{session} error: {e}")
            
            # Full traceback
            print("--- TRACEBACK ---")
            traceback.print_exc()
            print("-----------------")
            
            # Continue with next session
            continue
    
    # Close database
    close_database(conn)
    
    # Summary
    elapsed_time = time.time() - start_time
    
    print("\n" + "=" * 80)
    print("Segmentation complete!")
    print("=" * 80)
    print(f"End time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Time elapsed: {elapsed_time/60:.1f} min. ({elapsed_time:.0f} sec.)")
    print()
    print(f"Successfull: {len(successful)}/{total_sessions}")
    print(f"Failed: {len(failed)}/{total_sessions}")
    
    if failed:
        print(f"\nFailed sessions:")
        for subj, sess, error in failed:
            print(f"  - {subj}/{sess}: {error}")
    
    # Expected file count
    expected_files = len(successful) * 7 
    print(f"\nExpected number of Level 1 files: {expected_files}")
    print(f"   (in {level1_dir})")

    
    # Count actual files 
    actual_files = 0
    # Search for 'sub-' folders in 'level1_dir'
    for subj_dir_name in os.listdir(level1_dir):
        if subj_dir_name.startswith('sub-'):
            subj_dir_path = os.path.join(level1_dir, subj_dir_name)
            if os.path.isdir(subj_dir_path):
                 # Counting .h5 files inside of each sub- folders
                 actual_files += len([f for f in os.listdir(subj_dir_path) if f.endswith('.h5')])

    print(f" Actually created: {actual_files}")
    
    if actual_files == expected_files:
        print(f"\nFiles match our expected count!")
    else:
        print(f"\n Attention: file count mismatch! (Expected: {expected_files}, found: {actual_files})")
    
    print("\n" + "=" * 80)


if __name__ == "__main__":
    run_all_sessions()