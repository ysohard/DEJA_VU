# -*- coding: utf-8 -*-
"""
18_journey_analysis.py
=========================================
Calculates metrics for 2D and 3D journeys plus extremes (longest and shortest journeys)
and generates .csv files

Features:
- Calculates 2D (Valence-Arousal) and 3D (PAD) trajectory distances.
- Generates 'table7_journey_summary.csv'.
- Generates 'table8_sequence_summary.csv' (Sequence effects).
- Generates 'journey_full_dataset.csv' (All 34 sessions).
- Generates 'journey_extremes_comparison.csv' (Top/Bottom 3).
"""

import sqlite3
import pandas as pd
import numpy as np
import sys
import os

# 让脚本从任意位置运行都能找到 src/ 下的 config_final 与 lib_*
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

try:
    from config_final import DATABASE_PATH, RESULTS_DIR
except ImportError:
    # Fallback
    from pathlib import Path
    BASE_DIR = Path(r"D:\Dissertation\Final_papers\deja_vu_resubmission\replication")
    DATABASE_PATH = BASE_DIR / "outputs" / "database" / "deja_vu_database.db"
    RESULTS_DIR = BASE_DIR / "outputs" / "results_validation"

def load_data(conn):
    """Loading all data including DOMINANCE"""
    print("Loading ('ratings', 'journey', 'session_metadata')...")
    try:
        # 1. Ratings 'after' 
        ratings_df = pd.read_sql_query("""
            SELECT subject, session, video_name, rating_valence, rating_arousal, rating_dominance
            FROM ratings
            WHERE rating_time = 'after'
        """, conn)
        print(f"  > Loaded {len(ratings_df)} 'after'-ratings (with Dominance)")

        # 2. The "journey" table
        journey_df = pd.read_sql_query(
            "SELECT subject, session, video_name, position, quadrant FROM journey",
            conn
        )
        print(f"  > Loaded {len(journey_df)} segments of 'journey'.")

        # 3. Metadata (for ABC/BAC... sequences)
        meta_df = pd.read_sql_query(
            "SELECT subject, session, permutation FROM session_metadata",
            conn
        )
        print(f"  > Loaded {len(meta_df)} 'session_metadata' records")
        
        return ratings_df, journey_df, meta_df

    except Exception as e:
        print(f"Error: database loading failed {e}")
        return None, None, None

def calculate_trajectories(ratings_df, journey_df):
    print("Computing 2D and 3D trajectories for each participant...")

    # 1. Merging ratings with video order
    journey_ratings = ratings_df.merge(
        journey_df,
        on=['subject', 'session', 'video_name'],
        how='inner'
    )

    trajectories = []
    # 2. Grouping by (subject, session)
    for (subject, session), group in journey_ratings.groupby(['subject', 'session']):
        if len(group) != 4:
            continue
            
        group_sorted = group.sort_values('position')
        
        val_traj = group_sorted['rating_valence'].values
        ar_traj = group_sorted['rating_arousal'].values
        # Handle missing dominance (replace NaN with neutral 5)
        dom_traj = group_sorted['rating_dominance'].fillna(5).values 
        
        trajectory = {
            'subject': subject,
            'session': session,
            'quadrant_sequence': "".join(group_sorted['quadrant'])
        }
        
        # --- Metrics ---
        
        # Ranges
        trajectory['valence_range'] = np.max(val_traj) - np.min(val_traj)
        trajectory['arousal_range'] = np.max(ar_traj) - np.min(ar_traj)
        trajectory['dominance_range'] = np.max(dom_traj) - np.min(dom_traj)
        
        # Variances
        trajectory['valence_variance'] = np.var(val_traj)
        trajectory['arousal_variance'] = np.var(ar_traj)
        trajectory['dominance_variance'] = np.var(dom_traj)

        # --- Distance Calculation ---
        dist_2d_sum = 0
        dist_3d_sum = 0
        
        for i in range(1, len(val_traj)):
            d_val = val_traj[i] - val_traj[i-1]
            d_ar = ar_traj[i] - ar_traj[i-1]
            d_dom = dom_traj[i] - dom_traj[i-1]
            
            # 2D Euclidean (Valence-Arousal)
            dist_2d_sum += np.sqrt(d_val**2 + d_ar**2)
            
            # 3D Euclidean (Valence-Arousal-Dominance)
            dist_3d_sum += np.sqrt(d_val**2 + d_ar**2 + d_dom**2)
            
        trajectory['journey_distance_2d'] = dist_2d_sum
        trajectory['journey_distance_3d'] = dist_3d_sum
        
        # --- Normalization ---
        # Max step 2D (1,1)->(9,9): sqrt(8^2 + 8^2) = 11.3137
        # Max total 2D (3 steps): 33.9411
        max_dist_2d = 3 * np.sqrt(8**2 + 8**2)
        
        # Max step 3D (1,1,1)->(9,9,9): sqrt(8^2 + 8^2 + 8^2) = 13.8564
        # Max total 3D (3 steps): 41.5692
        max_dist_3d = 3 * np.sqrt(8**2 + 8**2 + 8**2)
        
        trajectory['norm_dist_2d'] = (dist_2d_sum / max_dist_2d) * 100
        trajectory['norm_dist_3d'] = (dist_3d_sum / max_dist_3d) * 100
        
        # Alias for backward compatibility
        trajectory['journey_distance'] = dist_2d_sum 
        trajectory['journey_distance_norm'] = trajectory['norm_dist_2d']
        
        trajectories.append(trajectory)

    traj_df = pd.DataFrame(trajectories)
    print(f"  > Trajectories calculated for {len(traj_df)} sessions")
    return traj_df

def analyze_table7(traj_df):
    """Summary stats for Table 7 (Extended with 3D)"""
    print(f"\n Generating table 7 (n={len(traj_df)})...")
    
    metrics = [
        'valence_range', 'arousal_range', 'dominance_range',
        'valence_variance', 'arousal_variance', 'dominance_variance',
        'journey_distance_2d', 'norm_dist_2d',
        'journey_distance_3d', 'norm_dist_3d'
    ]
    
    summary_stats = []
    for metric in metrics:
        if metric not in traj_df.columns: continue
        vals = traj_df[metric]
        summary_stats.append({
            'Metric': metric,
            'Mean': vals.mean(),
            'SD': vals.std(),
            'Min': vals.min(),
            'Max': vals.max()
        })
        print(f"  > {metric}: Mean={vals.mean():.2f}")

    summary_df = pd.DataFrame(summary_stats)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(RESULTS_DIR / "table7_journey_summary.csv", index=False, float_format='%.3f')
    print(f"  > Table 7 saved.")

def analyze_table8(traj_df, meta_df):
    """Sequence effects (Fixed for aggregation columns)"""
    print(f"\n Generating table 8...")
    
    # 1. Merge metadata
    traj_with_perm = traj_df.merge(meta_df, on=['subject', 'session'], how='left')
    
    # 2. Groupby Aggregation
    seq_stats = traj_with_perm.groupby('permutation')[['journey_distance_2d', 'journey_distance_3d']].agg(
        ['count', 'mean']
    ).reset_index()
    
    # 3. Fix Columns (Assign 5 names to 5 columns)
    seq_stats.columns = ['permutation', 'N', 'Mean_2D', 'N_dummy', 'Mean_3D']
    
    # 4. Drop redundant column
    seq_stats = seq_stats.drop(columns=['N_dummy'])
    
    print("  > Results:")
    print(seq_stats.to_string(index=False, float_format="%.2f"))
    
    # 5. Save
    save_path = RESULTS_DIR / "table8_sequence_summary.csv"
    seq_stats.to_csv(save_path, index=False, float_format='%.3f')
    print(f"  > Table 8 saved to: {save_path}")



def save_top_bottom_journeys(traj_df):
    """
    Saves extremes based on both 2D and 3D metrics.
    FILTERS OUT S002 (repeated sessions) to show unique participants only.
    """
    print(f"\n Finding Extremes (2D vs 3D) - First Sessions Only...")
    
    # --- FILTER S001 ONLY ---
    df_s1 = traj_df[traj_df['session'] == 'S001'].copy()
    print(f"   > Filtering: {len(traj_df)} total -> {len(df_s1)} unique subjects (S001)")
    
    # --- 2D Extremes ---
    df_2d = df_s1.sort_values('norm_dist_2d', ascending=False)
    top_2d = df_2d.head(3).copy()
    top_2d['type'] = 'Longest_2D'
    bot_2d = df_2d.tail(3).copy()
    bot_2d['type'] = 'Shortest_2D'
    
    # --- 3D Extremes ---
    df_3d = df_s1.sort_values('norm_dist_3d', ascending=False)
    top_3d = df_3d.head(3).copy()
    top_3d['type'] = 'Longest_3D'
    bot_3d = df_3d.tail(3).copy()
    bot_3d['type'] = 'Shortest_3D'
    
    # Combine all
    all_extremes = pd.concat([top_2d, bot_2d, top_3d, bot_3d])
    
    # Print comparison for P012 vs P017 (DEBUG)
    check_ids = ['P012', 'P017']
    print("\nDebug Check for P012/P017 (S001 only):")
    print(df_s1[df_s1['subject'].isin(check_ids)][['subject', 'session', 'norm_dist_2d', 'norm_dist_3d']].to_string())

    save_path = RESULTS_DIR / "journey_extremes_comparison.csv"
    all_extremes.to_csv(save_path, index=False, float_format='%.3f')
    print(f"  > Extremes comparison saved to: {save_path}")


def main():
    print("="*80)
    print("RUNNING JOURNEY ANALYSIS (2D + 3D) - CALCULATOR")
    print("="*80)
    
    conn = sqlite3.connect(DATABASE_PATH)
    try:
        ratings, journey, meta = load_data(conn)
        if ratings is None: return

        traj_df = calculate_trajectories(ratings, journey)
        
        # Save full dataset
        traj_df.to_csv(RESULTS_DIR / "journey_full_dataset.csv", index=False, float_format='%.4f')
        print(f"  > Full dataset saved.")
        
        analyze_table7(traj_df)
        analyze_table8(traj_df, meta)
        save_top_bottom_journeys(traj_df)
        
    except Exception as e:
        print(f"CRITICAL ERROR: {e}")
        import traceback
        traceback.print_exc()
    finally:
        conn.close()
        print("\nDone.")

if __name__ == "__main__":
    main()