# -*- coding: utf-8 -*-
"""
Created on Mon Nov 10 20:18:52 2025

@author: NAMAZ
"""

#!/usr/bin/env python3
"""
06_segment_metadata.py 

Extracts video timings and metadata for segmentation

Used by '07_segment_builder.py' and '08_run_segmentation.py'.

"""

import sqlite3
import pandas as pd
import numpy as np
import sys

# =============================================================================
# DATABASE CONNECTION
# =============================================================================

def connect_to_database(db_path):
    """Open connection to SQLite database."""
    conn = sqlite3.connect(db_path)
    print(f"Connected to: {db_path}")
    return conn


def close_database(conn):
    """Close database connection."""
    conn.close()
    print("Connection closed")


# =============================================================================
# VIDEO TIMELINE EXTRACTION
# =============================================================================

def get_video_timeline(conn, subject, session):
    """
    Get complete timeline for a session.
    
    Parameters:
        conn: SQLite connection
        subject: Subject ID (e.g., 'P001')
        session: Session ID (e.g., 'S001')
    
    Returns:
        DataFrame with columns:
        - video_order, video_name, start_time, end_time, duration
        - quadrant, emotion
    """
    query = """
    SELECT 
        v.video_order,
        v.video_name,
        v.time_rel as start_time,
        LEAD(v.time_rel) OVER (ORDER BY v.video_order) as end_time,
        vm.quadrant,
        vm.emotion,
        vm.length_sec as expected_duration
    FROM videos v
    LEFT JOIN video_mappings vm ON v.video_name = vm.video_name
    WHERE v.subject = ? AND v.session = ?
    ORDER BY v.video_order
    """
    
    df = pd.read_sql_query(query, conn, params=(subject, session))
    
    # Calculate actual duration
    df['duration'] = df['end_time'] - df['start_time']
    
    print(f"{subject}/{session}: Loaded {len(df)} timeline segments")
    
    return df


# =============================================================================
# JOURNEY SEQUENCE EXTRACTION
# =============================================================================

def get_journey_sequence(conn, subject, session):
    """
    Get emotional journey sequence (4 emotional videos).
    
    Parameters:
        conn: SQLite connection
        subject: Subject ID
        session: Session ID
    
    Returns:
        DataFrame with columns:
        - position (1,2,3,4), video_name, quadrant, video_order, start_time
    """
    query = """
    SELECT 
        j.position,
        j.video_name,
        j.quadrant,
        j.video_order,
        v.time_rel as start_time
    FROM journey j
    JOIN videos v ON 
        j.subject = v.subject AND 
        j.session = v.session AND 
        j.video_order = v.video_order
    WHERE j.subject = ? AND j.session = ?
    ORDER BY j.position
    """
    
    df = pd.read_sql_query(query, conn, params=(subject, session))
    
    if len(df) != 4:
        print(f"Warning: {subject}/{session} Expected 4 positions, found {len(df)}")
    
    journey_path = ' → '.join(df['quadrant'].tolist())
    print(f"{subject}/{session}: Journey = {journey_path}")
    
    return df


# =============================================================================
# TRANSITION IDENTIFICATION
# =============================================================================

def identify_transitions(conn, subject, session):
    """
    Identify all transition periods in a session.
    
    Returns list of dicts with transition information:
    - transition_type (e.g., 'D_to_C')
    - video_before, video_after
    - quadrant_before, quadrant_after
    - timing information for complete transition
    """
    # Get timeline and journey
    timeline = get_video_timeline(conn, subject, session)
    journey = get_journey_sequence(conn, subject, session)
    
    transitions = []
    
    if len(journey) != 4:
        print(f"Error - failed to identify transitions since 'journey' != 4.")
        return transitions
        
    # Loop through journey positions to find transitions
    for i in range(len(journey) - 1):
        pos_from = journey.iloc[i]
        pos_to = journey.iloc[i + 1]
        
        # Get video order numbers
        video_before_order = pos_from['video_order']
        video_after_order = pos_to['video_order']
        
        # Find these videos in timeline
        before_row = timeline[timeline['video_order'] == video_before_order].iloc[0]
        after_row = timeline[timeline['video_order'] == video_after_order].iloc[0]
        
        # Calculate transition timing
        transition_start = before_row['end_time']
        transition_end = after_row['start_time']
        transition_duration = transition_end - transition_start
        
        # Complete sequence timing
        complete_start = before_row['start_time']
        complete_end = after_row['end_time'] if pd.notna(after_row['end_time']) else None
        
        # Handle last segment (end_time is NaN)
        if pd.isna(complete_end):
            # Approximate end = start + duration
            complete_end = after_row['start_time'] + after_row['expected_duration']
            print(f"  ! 'end_time' for {after_row['video_name']} Not found, using calculated duration")

        complete_duration = complete_end - complete_start if complete_end else None
        
        # Build transition info dict
        transition = {
            'transition_type': f"{pos_from['quadrant']}_to_{pos_to['quadrant']}",
            'position_from': int(pos_from['position']),
            'position_to': int(pos_to['position']),
            'video_before': pos_from['video_name'],
            'video_after': pos_to['video_name'],
            'quadrant_before': pos_from['quadrant'],
            'quadrant_after': pos_to['quadrant'],
            'video_before_start': before_row['start_time'],
            'video_before_end': before_row['end_time'],
            'transition_start': transition_start,
            'transition_end': transition_end,
            'video_after_start': after_row['start_time'],
            'video_after_end': after_row['end_time'] if pd.notna(after_row['end_time']) else None,
            'complete_start': complete_start,
            'complete_end': complete_end,
            'transition_duration': transition_duration,
            'complete_duration': complete_duration
        }
        
        transitions.append(transition)
        
        print(f"{transition['transition_type']}: "
              f"Period={transition_duration:.1f}s, "
              f"Full={complete_duration:.1f}s" if complete_duration else "")
    
    return transitions


# =============================================================================
# SESSION LISTING
# =============================================================================

def get_all_sessions(conn):
    """
    Get list of all (subject, session) pairs in database.
    
    Returns:
        List of tuples: [('P001', 'S001'), ('P001', 'S002'), ...]
    """
    query = """
    SELECT DISTINCT subject, session
    FROM videos
    ORDER BY subject, session
    """
    
    cursor = conn.cursor()
    cursor.execute(query)
    sessions = cursor.fetchall()
    
    print(f"Found {len(sessions)} sessions in database")
    
    return sessions


# =============================================================================
# VALIDATION
# =============================================================================

def validate_session(conn, subject, session):
    """
    Validate that session contains all expected components.
    
    Returns dict with validation results.
    """
    timeline = get_video_timeline(conn, subject, session)
    journey = get_journey_sequence(conn, subject, session)
    transitions = identify_transitions(conn, subject, session)
    
    result = {
        'valid': True,
        'warnings': [],
        'errors': []
    }
    
    # Check SAM count
    sam_count = len(timeline[timeline['video_name'] == 'SAM'])
    if sam_count == 0:
        result['errors'].append("No SAM segments found")
        result['valid'] = False
    elif sam_count != 8:
        result['warnings'].append(f"Expected 8 SAM, found {sam_count}")
    
    # Check Baraka count
    baraka_count = len(timeline[timeline['video_name'] == 'Baraka'])
    if baraka_count == 0:
        result['errors'].append("No Baraka segments found")
        result['valid'] = False
    elif baraka_count != 3:
        result['warnings'].append(f"Expected 3 Baraka, found {baraka_count}")
    
    # Check journey length
    if len(journey) != 4:
        result['errors'].append(f"Expected 4 videos in 'journey', found {len(journey)}")
        result['valid'] = False
    
    # Check transition count
    if len(transitions) != 3:
        result['errors'].append(f"Expected 3 transitions, found {len(transitions)}")
        result['valid'] = False
    
    # Check transition durations (should be ~133s)
    for trans in transitions:
        dur = trans['transition_duration']
        if not (123 <= dur <= 143):
            result['warnings'].append(
                f"{trans['transition_type']} duration {dur:.1f}s (outside of 123-143s)"
            )
    
    # Print results
    if result['valid']:
        print(f"{subject}/{session}: Valid session")
    else:
        print(f"{subject}/{session}: Invalid session")
        for error in result['errors']:
            print(f"  Error: {error}")
    
    for warning in result['warnings']:
        print(f"  Warning: {warning}")
    
    return result


# =============================================================================
# TESTING
# =============================================================================

def test_all_functions(db_path):
    """Test all functions on P001 S001."""
    print("=" * 80)
    print(f"Testing 06_segment_metadata.py (on P001 S001)")
    print(f"Using database: {db_path}")
    print("=" * 80)
    
    # Connect
    conn = connect_to_database(db_path)
    
    # Test 1: Timeline
    print("\n[Test 1] get_video_timeline")
    print("-" * 80)
    timeline = get_video_timeline(conn, 'P001', 'S001')
    print(timeline.head(10).to_string())
    
    # Test 2: Journey
    print("\n[Test 2] get_journey_sequence")
    print("-" * 80)
    journey = get_journey_sequence(conn, 'P001', 'S001')
    print(journey.to_string())
    
    # Test 3: Transitions
    print("\n[Test 3] identify_transitions")
    print("-" * 80)
    transitions = identify_transitions(conn, 'P001', 'S001')
    for i, trans in enumerate(transitions, 1):
        print(f"\nTransition {i}: {trans['transition_type']}")
        print(f"  Video: {trans['video_before']} → {trans['video_after']}")
        print(f"  Period: {trans['transition_start']:.1f}s → {trans['transition_end']:.1f}s "
              f"({trans['transition_duration']:.1f}s)")
        print(f"  Full: {trans['complete_start']:.1f}s → {trans['complete_end']:.1f}s "
              f"({trans['complete_duration']:.1f}s)")
    
    # Test 4: All sessions
    print("\n[Test 4] get_all_sessions")
    print("-" * 80)
    all_sessions = get_all_sessions(conn)
    print(f"Total: {len(all_sessions)}")
    print(f"First 5: {all_sessions[:5]}")
    
    # Test 5: Validation
    print("\n[Test 5] validate_session")
    print("-" * 80)
    validation = validate_session(conn, 'P001', 'S001')
    print(f"Result: {validation}")
    
    # Close
    close_database(conn)
    
    print("\n" + "=" * 80)
    print("All tests in 06_segment_metadata.py completed!")
    print("=" * 80)


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":

    try:
        from config_final import DATABASE_PATH
    except ImportError:
        print("Error: Did not find config_final.py!")
        sys.exit(1)
    
    print(f"Starting tests using database: {DATABASE_PATH}")
    test_all_functions(DATABASE_PATH)
