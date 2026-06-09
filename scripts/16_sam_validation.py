# -*- coding: utf-8 -*-
"""
Analysis: SAM Validation
Standard Validation: Calculates Table 4 Metrics (Valence-Based Success) & Table 5 Stats.
"""

import sqlite3
import pandas as pd
import numpy as np
import sys
from pathlib import Path
from scipy.stats import kruskal, mannwhitneyu
from statsmodels.stats.multitest import multipletests
import warnings

warnings.simplefilter(action='ignore', category=FutureWarning)

# =============================================================================
# 1. PATH CONFIGURATION
# =============================================================================
# 让脚本从任意位置运行都能找到 src/ 下的 config_final 与 lib_*
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

try:
    import config_final
    DATABASE_PATH = config_final.DATABASE_PATH
    RESULTS_DIR = config_final.RESULTS_DIR
    print(f"Configuration loaded from config_final.py")
except ImportError:
    print("config_final.py not found. Using fallback paths.")
    try:
        ROOT_DIR = Path(__file__).parent.parent 
    except NameError:
        ROOT_DIR = Path(r"D:\Dissertation\Final_papers\deja_vu_resubmission\final_submission_pack\replication")
    
    OUTPUT_DIR = ROOT_DIR / "outputs"
    DATABASE_PATH = OUTPUT_DIR / "database" / "deja_vu_database.db"
    RESULTS_DIR = OUTPUT_DIR / "results_validation"

def main():
    print("="*90)
    print("SAM VALIDATION ANALYSIS (STANDARD)")
    print("Metric: Success defined by Valence Polarity only (Positive > 5, Negative < 5)")
    print("="*90)

    # -------------------------------------------------------------------------
    # 2. LOAD DATA
    # -------------------------------------------------------------------------
    if not DATABASE_PATH.exists():
        print(f"Error: Database not found at {DATABASE_PATH}")
        return

    conn = sqlite3.connect(DATABASE_PATH)
    
    query = """
        SELECT r.subject, r.session, r.video_name, r.rating_time,
               r.rating_valence, r.rating_arousal, r.rating_dominance,
               vm.quadrant
        FROM ratings r
        JOIN video_mappings vm ON r.video_name = vm.video_name
        WHERE vm.quadrant IN ('A', 'B', 'C', 'D')
          AND r.rating_time = 'after'
    """
    
    try:
        df = pd.read_sql_query(query, conn)
        print(f"Loaded {len(df)} 'after' ratings.")
    except Exception as e:
        print(f"SQL Error: {e}")
        conn.close()
        return
    finally:
        conn.close()

    # -------------------------------------------------------------------------
    # 3. CALCULATE TABLE 4 METRICS
    # -------------------------------------------------------------------------
    results_list = []
    
    # Store arrays for statistical testing
    val_data = {}
    aro_data = {}

    print("\n" + "-"*95)
    print(f"{'Q':<3} | {'Target State':<18} | {'Valence (M±SD)':<16} | {'Arousal (M±SD)':<16} | {'Success Rate':<12}")
    print("-" * 95)

    for quad in ['A', 'B', 'C', 'D']:
        # Filter
        q_data = df[df['quadrant'] == quad]
        n = len(q_data)
        
        if n == 0:
            continue

        # Save for stats
        val_data[quad] = q_data['rating_valence'].values
        aro_data[quad] = q_data['rating_arousal'].values

        # Descriptive Stats
        val_mean = q_data['rating_valence'].mean()
        val_std = q_data['rating_valence'].std()
        aro_mean = q_data['rating_arousal'].mean()
        aro_std = q_data['rating_arousal'].std()

        # --- SUCCESS METRIC (VALENCE ONLY) ---
        # A/D = Positive (>5)
        # B/C = Negative (<5)
        
        if quad in ['A', 'D']:
            success_count = (q_data['rating_valence'] > 5).sum()
            target_desc = "Positive (>5)"
            if quad == 'A': desc_full = "High Pos (A)"
            else: desc_full = "Low Pos (D)"
        else:
            success_count = (q_data['rating_valence'] < 5).sum()
            target_desc = "Negative (<5)"
            if quad == 'B': desc_full = "High Neg (B)"
            else: desc_full = "Low Neg (C)"
            
        success_rate = (success_count / n * 100)

        # Print Row
        print(f"{quad:<3} | {desc_full:<18} | {val_mean:.2f} ± {val_std:.2f}    | {aro_mean:.2f} ± {aro_std:.2f}    | {success_rate:.1f}%")

        results_list.append({
            'Quadrant': quad,
            'Description': desc_full,
            'N': n,
            'Valence_Mean': val_mean,
            'Valence_SD': val_std,
            'Arousal_Mean': aro_mean,
            'Arousal_SD': aro_std,
            'Success_Rate': success_rate
        })

    print("-" * 95)

    # -------------------------------------------------------------------------
    # 4. STATISTICAL TESTS (TABLE 5)
    # -------------------------------------------------------------------------
    print("\n--- STATISTICAL VALIDATION (KRUSKAL-WALLIS) ---")
    
    # Kruskal-Wallis for Valence and Arousal across all 4 quadrants
    try:
        h_val, p_val = kruskal(val_data['A'], val_data['B'], val_data['C'], val_data['D'])
        h_aro, p_aro = kruskal(aro_data['A'], aro_data['B'], aro_data['C'], aro_data['D'])
        
        print(f"Valence Differentiation: H={h_val:.2f}, p={p_val:.4e} {'***' if p_val<0.001 else ''}")
        print(f"Arousal Differentiation: H={h_aro:.2f}, p={p_aro:.4e} {'***' if p_aro<0.001 else ''}")
    except ValueError:
        print("Not enough data for Kruskal-Wallis test.")

    # Post-Hoc Mann-Whitney U with Bonferroni Correction focusing on Valence for Table 5
    print("\n--- POST-HOC MANN-WHITNEY (VALENCE) ---")
    comparisons = [('A', 'B'), ('A', 'C'), ('A', 'D'), ('B', 'C'), ('B', 'D'), ('C', 'D')]
    p_values = []
    stats = []
    
    # Calculate raw p-values
    for q1, q2 in comparisons:
        try:
            u, p = mannwhitneyu(val_data[q1], val_data[q2], alternative='two-sided')
            p_values.append(p)
            stats.append(u)
        except:
            p_values.append(1.0)
            stats.append(0)
    
    # Bonferroni Correction
    rejected, p_corrected, _, _ = multipletests(p_values, method='bonferroni')
    
    for (q1, q2), p_raw, p_corr in zip(comparisons, p_values, p_corrected):
        m1 = np.mean(val_data[q1])
        m2 = np.mean(val_data[q2])
        direction = ">" if m1 > m2 else "<" if m1 < m2 else "="
        sig_marker = "***" if p_corr < 0.001 else "**" if p_corr < 0.01 else "*" if p_corr < 0.05 else "ns"
        
        print(f"  {q1} vs {q2}: {q1} {direction} {q2} | p_raw={p_raw:.4f} | p_corr={p_corr:.4f} ({sig_marker})")

    # -------------------------------------------------------------------------
    # 5. SAVE RESULTS
    # -------------------------------------------------------------------------
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    
    df_res = pd.DataFrame(results_list)
    out_path = RESULTS_DIR / "table4_sam_summary.csv"
    df_res.to_csv(out_path, index=False)
    print(f"\nSaved Table 4 summary to: {out_path}")

if __name__ == "__main__":
    main()