# -*- coding: utf-8 -*-
"""
Created on Sat Nov 29 00:53:57 2025

@author: NAMAZ
"""

"""
26_holistic_ekman.py
=============================
FINAL LOGIC: HOLISTIC DOMINANCE WITH STATISTICAL VALIDATION.

Problem with previous logic:
High "Surprise" scores were masking successful induction.
(e.g., Happy=5, Surprise=8 -> previously counted as Failure, but is actually Success).

New Holistic Logic ignores 'Surprise' dimension when determining dominance since we
we treat it as a neutral amplifier. Then it compares target emotion vs. opposing valence emotions.
   - Video A (Pos): Target (Happy) vs. Max(Sad, Fear, Anger, Disgust)
   - Video B/C (Neg): Target (Neg) vs. Happy

Statistical Tests performed:
1. Binomial Test (vs Chance 0.5)
2. Chi-Square Test
"""

import sqlite3
import pandas as pd
import numpy as np
import sys
from pathlib import Path
from scipy.stats import binomtest, chi2_contingency

# 让脚本从任意位置运行都能找到 src/ 下的 config_final 与 lib_*
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

# --- CONFIGURATION ---
try:
    import config_final
    DATABASE_PATH = config_final.DATABASE_PATH
    RESULTS_DIR = config_final.RESULTS_DIR
except ImportError:
    # Fallback path
    try:
        BASE_DIR = Path(__file__).parent.parent 
    except NameError:
        BASE_DIR = Path(r"D:\Dissertation\Final_papers\deja_vu_resubmission\final_submission_pack\replication")
    
    DATABASE_PATH = BASE_DIR / "outputs" / "database" / "deja_vu_database.db"
    RESULTS_DIR = BASE_DIR / "outputs" / "results_validation"

def analyze_holistic_success():
    print("="*90)
    print("EKMAN VALIDATION: HOLISTIC APPROACH + STATS")
    print("Logic: Target must be >= Opposing Emotions (ignoring Surprise).")
    print("="*90)

    # 1. LOAD DATA
    if not DATABASE_PATH.exists():
        print(f" DB not found at {DATABASE_PATH}")
        return

    conn = sqlite3.connect(DATABASE_PATH)
    df = pd.read_sql("SELECT * FROM survey_ekman", conn)
    conn.close()

    # 2. Pivot Ekman survey
    df_melt = df.melt(id_vars=['subject', 'session', 'emotion'], 
                      value_vars=['video_a', 'video_b', 'video_c'],
                      var_name='video', value_name='rating')
    
    df_melt['video'] = df_melt['video'].str.replace('video_', '').str.upper()
    
    df_wide = df_melt.pivot_table(index=['subject', 'session', 'video'], 
                                  columns='emotion', 
                                  values='rating').reset_index()
    
    results = []
    
    # 3. Row wise logic application
    for idx, row in df_wide.iterrows():
        video = row['video']
        
        # Get Ratings (default to 0 if missing)
        s = {
            'hap': float(row.get('happiness', 0)),
            'sad': float(row.get('sadness', 0)),
            'fear': float(row.get('fear', 0)),
            'ang': float(row.get('anger', 0)),
            'dis': float(row.get('disgust', 0)),
            'sur': float(row.get('surprise', 0))
        }
        
        # --- HOLISTIC LOGIC ---
        target_score = 0
        opposing_score = 0
        target_name = ""
        
        if video == 'A':
            # Target: Happiness (Positive)
            target_name = "Happiness"
            target_score = s['hap']
            # Opposing: Max of all negatives
            opposing_score = max(s['sad'], s['fear'], s['ang'], s['dis'])
            
        elif video == 'B':
            # Target: High Arousal Negative
            target_name = "Fear/Ang/Dis"
            target_score = max(s['fear'], s['ang'], s['dis'])
            # Opposing: Happiness
            opposing_score = s['hap']
            
        elif video == 'C':
            # Target: Low Arousal Negative (Sadness)
            target_name = "Sadness"
            target_score = s['sad']
            # Opposing: Happiness
            opposing_score = s['hap']
            
        # --- METRICS ---
        
        # 1. Intensity Check (Is rating >= 5?)
        is_intense = target_score >= 5
        
        # 2. Holistic Dominance (Target >= Opposing)
        # This confirms Valence Polarity (Pos vs Neg)
        is_dominant = target_score >= opposing_score
        
        # 3. Strict Dominance (Target > All others except Surprise)
        # Old strict metric
        all_non_surprise = [s['hap'], s['sad'], s['fear'], s['ang'], s['dis']]
        is_strict_dominant = target_score == max(all_non_surprise)

        results.append({
            'video': video,
            'target': target_name,
            'score': target_score,
            'opposing': opposing_score,
            'success_intensity': int(is_intense),
            'success_holistic': int(is_dominant),
            'success_strict': int(is_strict_dominant)
        })

    df_res = pd.DataFrame(results)
    
    # 4. SUMMARY TABLE
    print(f"\n{'Video':<6} | {'Target':<12} | {'Intensity (>=5)':<16} | {'Holistic (Target>=Opp)':<22} | {'Strict (Max)':<18}")
    print("-" * 90)
    
    total_hol = df_res['success_holistic'].sum()
    total_n = len(df_res)
    
    contingency_table = [] # For Chi-Square

    for vid in ['A', 'B', 'C']:
        subset = df_res[df_res['video'] == vid]
        n = len(subset)
        
        s_int = subset['success_intensity'].sum()
        s_hol = subset['success_holistic'].sum()
        s_str = subset['success_strict'].sum()
        
        t_name = subset['target'].iloc[0]
        
        print(f"{vid:<6} | {t_name:<12} | {s_int}/{n} ({s_int/n:.1%})    | {s_hol}/{n} ({s_hol/n:.1%})        | {s_str}/{n} ({s_str/n:.1%})")
        
        contingency_table.append([s_hol, n - s_hol]) # [Success, Fail]

    print("-" * 90)
    print(f"ALL    | Combined     | {df_res['success_intensity'].sum()}/{total_n} ({df_res['success_intensity'].mean():.1%})    | {total_hol}/{total_n} ({total_hol/total_n:.1%})        | {df_res['success_strict'].sum()}/{total_n} ({df_res['success_strict'].mean():.1%})")
    print("="*90)
    
    # 5. STATISTICAL TESTS
    print("\nSTATISTICAL VALIDATION OF HOLISTIC METRIC")
    print("-" * 60)
    
    # Test A: Binomial Test vs Chance
    # Null Hypothesis: Success rate is 50% (Random Valence Guessing)
    # We use 0.5 because the task is essentially binary (Positive vs Negative dominance)
    res_binom = binomtest(total_hol, n=total_n, p=0.5, alternative='greater')
    
    print(f"1. Global Binomial Test (vs Chance p=0.5):")
    print(f"   Successes: {total_hol}/{total_n} ({total_hol/total_n:.1%})")
    print(f"   p-value:   {res_binom.pvalue:.6e} {'***' if res_binom.pvalue < 0.001 else 'ns'}")
    print(f"   Result:    {'Significant induction above chance.' if res_binom.pvalue < 0.05 else 'Not significant.'}")
    
    # Test B: Chi-Square (Consistency across Stimuli)
    # Null Hypothesis: Success rates are independent of Video type (A, B, C)
    chi2, p_chi2, dof, expected = chi2_contingency(contingency_table)
    
    print(f"\n2. Chi-Square Test (Consistency across Stimuli A/B/C):")
    print(f"   Chi2 Stat: {chi2:.3f}")
    print(f"   p-value:   {p_chi2:.4f} {'(Significant difference)' if p_chi2 < 0.05 else '(No significant difference)'}")
    print(f"   Result:    {'Success rates vary by quadrant.' if p_chi2 < 0.05 else 'Success rates are consistent across quadrants.'}")
    
    # Save
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "ekman_holistic_stats.csv"
    df_res.to_csv(out_path, index=False)
    print(f"\n✓ Saved detailed results to: {out_path}")

if __name__ == "__main__":
    analyze_holistic_success()