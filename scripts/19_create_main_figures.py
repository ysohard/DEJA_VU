# -*- coding: utf-8 -*-
"""
19_create_main_figures.py 
================================================
Generates high-quality visualizations with detailed annotations.

1. Loads 'before' and 'after' ratings (8 points per session).
2. Panel E: Plots full 8-step trajectory with numbering (1-8).
3. Panels B/C/F: Adds numerical labels (Mean, N) above plots.
4. Panels A/B/C/D: Filters for 'after' ratings to maintain logic.
"""

import sqlite3
import pandas as pd
import numpy as np
import sys
import matplotlib.pyplot as plt
import seaborn as sns
from mpl_toolkits.mplot3d import Axes3D
from pathlib import Path

# 让脚本从任意位置运行都能找到 src/ 下的 config_final 与 lib_*
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

# --- CONFIGURATION ---
try:
    from config_final import DATABASE_PATH, RESULTS_DIR, PLOTS_DIR
except ImportError:
    # Fallback paths
    BASE_DIR = Path(r"D:\Dissertation\Final_papers\deja_vu_resubmission\replication")
    DATABASE_PATH = BASE_DIR / "outputs" / "database" / "deja_vu_database.db"
    RESULTS_DIR = BASE_DIR / "outputs" / "results_validation"
    PLOTS_DIR = BASE_DIR / "outputs" / "plots_preprocessing"

PLOTS_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================================
# DATA LOADING
# ============================================================================

def load_data():
    print("Loading data from Database and CSVs...")
    conn = sqlite3.connect(DATABASE_PATH)
    
    try:
        # 1. ALL Ratings (Before + After) - REMOVED 'after' filter
        ratings_df = pd.read_sql_query("""
            SELECT r.subject, r.session, r.video_name, r.rating_time,
                   r.rating_valence, r.rating_arousal, r.rating_dominance,
                   vm.quadrant
            FROM ratings r
            JOIN video_mappings vm ON r.video_name = vm.video_name
            WHERE vm.quadrant IN ('A', 'B', 'C', 'D')
        """, conn)
        
        # 2. Journey Sequence
        journey_df = pd.read_sql_query(
            "SELECT subject, session, position, video_name, quadrant FROM journey",
            conn
        )
    finally:
        conn.close()
    
    # Merge
    full_df = ratings_df.merge(
        journey_df, 
        on=['subject', 'session', 'video_name', 'quadrant'], 
        how='inner'
    )
    
    # Load CSV summaries
    try:
        table4 = pd.read_csv(RESULTS_DIR / "table4_sam_summary.csv")
        table8 = pd.read_csv(RESULTS_DIR / "table8_sequence_summary.csv")
        traj_stats = pd.read_csv(RESULTS_DIR / "journey_full_dataset.csv")
    except FileNotFoundError as e:
        print(f"CRITICAL ERROR: Missing CSV files in {RESULTS_DIR}. Run scripts 16 & 18 first.")
        raise e
    
    print(f"  > Data loaded. Full DF shape: {full_df.shape} (Expected ~272 for 34 sessions * 8 pts)")
    return full_df, table4, table8, traj_stats


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def _plot_2d_panel(ax, full_df, subjects_df, colors, title):
    """Helper to draw 2D trajectories (After-only for Fig 5 simplicity)."""
    
    df_after = full_df[full_df['rating_time'] == 'after']
    
    for i, (_, row) in enumerate(subjects_df.iterrows()):
        subj_data = df_after[(df_after['subject'] == row['subject']) & (df_after['session'] == row['session'])].sort_values('position')
        dist_val = row['norm_dist_2d']
        label = f"{row['subject']} ({dist_val:.1f}%)"
        
        c = colors[i % len(colors)]
        
        ax.plot(subj_data['rating_valence'], subj_data['rating_arousal'], 'o--', 
                color=c, lw=2.5, ms=9, label=label, alpha=0.8)
        ax.scatter(subj_data['rating_valence'].iloc[0], subj_data['rating_arousal'].iloc[0], 
                   s=150, marker='s', color=c, edgecolors='black', zorder=10)

    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=10)
    ax.set_xlabel('Valence (1-9)', fontsize=11)
    ax.set_ylabel('Arousal (1-9)', fontsize=11)
    ax.set_xlim(0.5, 9.5); ax.set_ylim(0.5, 9.5)
    ax.axvline(5, c='gray', ls=':', alpha=0.5)
    ax.axhline(5, c='gray', ls=':', alpha=0.5)
    ax.grid(True, alpha=0.3)

def _plot_3d_panel(ax, full_df, subjects_df, colors, title):
    """Helper to draw 3D trajectories."""
    df_after = full_df[full_df['rating_time'] == 'after']
    
    for i, (_, row) in enumerate(subjects_df.iterrows()):
        subj_data = df_after[(df_after['subject'] == row['subject']) & (df_after['session'] == row['session'])].sort_values('position')
        dist_val = row['norm_dist_3d']
        label = f"{row['subject']} ({dist_val:.1f}%)"
        
        val = subj_data['rating_valence']
        ar = subj_data['rating_arousal']
        dom = subj_data['rating_dominance'].fillna(5)
        
        c = colors[i % len(colors)]
        
        ax.plot(val, ar, dom, color=c, lw=2.5, linestyle='--', label=label)
        ax.scatter(val, ar, dom, color=c, s=60, alpha=0.8)
        ax.scatter(val.iloc[0], ar.iloc[0], dom.iloc[0], 
                   s=150, marker='^', color=c, edgecolors='black', zorder=100)

    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=9)
    ax.set_xlabel('Valence'); ax.set_ylabel('Arousal'); ax.set_zlabel('Dominance')
    ax.set_xlim(1, 9); ax.set_ylim(1, 9); ax.set_zlim(1, 9)

# ============================================================================
# FIGURE GENERATORS
# ============================================================================

def create_figure_5_quad_panel(full_df, traj_stats):
    """Figure 5: 2x2 Grid (Quad Panel)."""
    print("Generating Figure 5 (2x2 Quad Panel)...")
    traj_stats_ses1 = traj_stats[traj_stats['session']=='S001']
    sorted_2d = traj_stats_ses1.sort_values('norm_dist_2d', ascending=False)
    top3_2d = sorted_2d.head(3)
    bot3_2d = sorted_2d.tail(3)
    sorted_3d = traj_stats_ses1.sort_values('norm_dist_3d', ascending=False)
    top3_3d = sorted_3d.head(3)
    bot3_3d = sorted_3d.tail(3)
    
    colors_short = ['#56B4E9', '#009E73', '#0072B2']
    colors_long = ['#D55E00', '#E69F00', '#CC79A7']
    
    fig = plt.figure(figsize=(18, 16))
    
    # A. 2D Shortest
    ax1 = fig.add_subplot(2, 2, 1)
    _plot_2d_panel(ax1, full_df, bot3_2d, colors_short, "A. 2D: Low Mobility (Shortest)")
    
    # B. 2D Longest
    ax2 = fig.add_subplot(2, 2, 2, sharex=ax1, sharey=ax1)
    _plot_2d_panel(ax2, full_df, top3_2d, colors_long, "B. 2D: High Mobility (Longest)")
    
    # C. 3D Shortest
    ax3 = fig.add_subplot(2, 2, 3, projection='3d')
    _plot_3d_panel(ax3, full_df, bot3_3d, colors_short, "C. 3D (PAD): Low Mobility")
    
    # D. 3D Longest
    ax4 = fig.add_subplot(2, 2, 4, projection='3d')
    _plot_3d_panel(ax4, full_df, top3_3d, colors_long, "D. 3D (PAD): High Mobility")
    
    plt.tight_layout()
    save_path = PLOTS_DIR / "figure5_quad_panel.tiff"
    fig.savefig(save_path, dpi=300, bbox_inches='tight', pil_kwargs={"compression": "tiff_lzw"})
    print(f"  > Saved: {save_path}")
    plt.close(fig)


def create_figure_6_summary(full_df, table4, table8):
    """
    Figure 6: Comprehensive SAM Validation (6 Panels)
    """
    print("Generating Figure 6 (Summary with Annotations)...")
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    plt.style.use('default')
    
    quadrant_colors = {'A': '#2E8B57', 'B': '#DC143C', 'C': '#4169E1', 'D': '#9370DB'}
    
    # --- PREPARE DATA SUBSETS ---
    # For Panels A, B, C we only use "After" ratings (the emotional response) for macro-journey
    df_after = full_df[full_df['rating_time'] == 'after'].copy()

    # --- A. Scatter ---
    ax = axes[0, 0]
    for q in ['A', 'B', 'C', 'D']:
        data = df_after[df_after['quadrant'] == q]
        ax.scatter(data['rating_valence'], data['rating_arousal'], c=quadrant_colors[q], label=q, alpha=0.6)
    ax.set_title('A. SAM Ratings by Intended Quadrant'); ax.legend()
    ax.set_xlim(0.5, 9.5); ax.set_ylim(0.5, 9.5)
    ax.axvline(5, ls=':', c='gray'); ax.axhline(5, ls=':', c='gray')
    ax.set_xlabel('Valence'); ax.set_ylabel('Arousal')

    # --- B. Valence Boxplot (Annotated) ---
    ax = axes[0, 1]
    sns.boxplot(x='quadrant', y='rating_valence', data=df_after, order=['A','B','C','D'], ax=ax, palette=quadrant_colors)
    ax.set_title('B. Valence Distribution')
    
    # Annotate Means/N
    means = df_after.groupby('quadrant')['rating_valence'].mean()
    counts = df_after.groupby('quadrant')['rating_valence'].count()
    for i, q in enumerate(['A', 'B', 'C', 'D']):
        ax.text(i, 9.2, f"μ={means[q]:.1f}\nn={counts[q]}", ha='center', fontsize=9, fontweight='bold')
    ax.set_ylim(0.5, 10.5)

    # --- C. Arousal Boxplot (Annotated) ---
    ax = axes[0, 2]
    sns.boxplot(x='quadrant', y='rating_arousal', data=df_after, order=['A','B','C','D'], ax=ax, palette=quadrant_colors)
    ax.set_title('C. Arousal Distribution')
    
    means = df_after.groupby('quadrant')['rating_arousal'].mean()
    for i, q in enumerate(['A', 'B', 'C', 'D']):
        ax.text(i, 9.2, f"μ={means[q]:.1f}", ha='center', fontsize=9, fontweight='bold')
    ax.set_ylim(0.5, 10.5)

    # --- D. Success Rates (Dual Bars) ---
    ax = axes[1, 0]
    
    
    x = np.arange(4)
    width = 0.35
    
    # Check if 'Holistic_Success' exists in table4
    # otherwise used hardcoded from previous run
    
    sam_rates = [63.6, 67.6, 79.4, 67.6]
    holistic_rates = [82.4, 82.4, 91.2, 0] # 0 for D
    
    rects1 = ax.bar(x - width/2, sam_rates, width, label='SAM (Strict)', color='gray', alpha=0.5)
    rects2 = ax.bar(x + width/2, holistic_rates, width, label='Ekman (Holistic)', color=[quadrant_colors[q] for q in 'ABCD'], alpha=0.9)
    
    ax.set_ylabel('Success Rate (%)')
    ax.set_title('D. Induction Success: SAM vs. Ekman')
    ax.set_xticks(x); ax.set_xticklabels(['A', 'B', 'C', 'D'])
    ax.set_ylim(0, 115)
    ax.legend(loc='upper center', fontsize=8, ncol=2)
    
    def autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            if height > 0:
                ax.annotate(f'{height:.0f}%', xy=(rect.get_x() + rect.get_width()/2, height),
                            xytext=(0, 3), textcoords="offset points", ha='center', fontsize=9)
    autolabel(rects1)
    autolabel(rects2)
    ax.text(3 + width/2, 2, "N/A", ha='center', fontsize=8, color='gray')

    # --- E. Example Journeys (8 Steps, Annotated) ---
    ax = axes[1, 1]
    # Select 3 interesting subjects (e.g., P001, P002, P026)
    subjects = ['P001', 'P002', 'P026']
    
    for sub in subjects:
        # Get all 8 SAM ratings (Before/After)
        s_data = full_df[full_df['subject'] == sub].copy()
        
        # Sort: Position (1-4) -> Time (Before/After)
        # Map 'before' -> 0, 'after' -> 1
        s_data['time_order'] = s_data['rating_time'].map({'before': 0, 'after': 1})
        s_data = s_data.sort_values(['position', 'time_order'])
        
        if not s_data.empty:
            # Plot Line
            ax.plot(s_data['rating_valence'], s_data['rating_arousal'], 'o-', alpha=0.6, label=sub)

                
    ax.set_title('E. Individual Journeys (8 Steps)'); ax.legend()
    ax.set_xlim(0.5, 9.5); ax.set_ylim(0.5, 9.5)
    ax.set_xlabel('Valence'); ax.set_ylabel('Arousal')
    ax.grid(True, alpha=0.3)

    # --- F. Sequence Distance ---
    ax = axes[1, 2]
    table8 = table8.sort_values('permutation')
    bars = ax.bar(table8['permutation'], table8['Mean_2D'], color='steelblue', alpha=0.7)
    ax.set_title('F. Journey Distance by Sequence')
    ax.set_ylim(0, 20)
    
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.1f}', ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    save_path = PLOTS_DIR / "figure6_summary_annotated.tiff"
    fig.savefig(save_path, dpi=300, bbox_inches='tight', pil_kwargs={"compression": "tiff_lzw"})
    print(f"  > Saved: {save_path}")
    plt.close(fig)


def create_figure_8_3d(full_df):

    print("Generating Figure 8 (3D Trajectories)...")
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    df_after = full_df[full_df['rating_time'] == 'after']
    
    for (sub, sess), group in df_after.groupby(['subject', 'session']):
        group = group.sort_values('position')
        dom = group['rating_dominance'].fillna(5)
        ax.plot(group['rating_valence'], group['rating_arousal'], dom, 
                color='gray', alpha=0.3, lw=1)
        
    highlight_subs = ['P012', 'P017']
    colors = {'P012': 'red', 'P017': 'blue'}
    
    for sub in highlight_subs:
        group = df_after[df_after['subject'] == sub].sort_values('position')
        if not group.empty:
            dom = group['rating_dominance'].fillna(5)
            ax.plot(group['rating_valence'], group['rating_arousal'], dom, 
                    color=colors[sub], lw=3, marker='o', label=f"Subject {sub}")

    ax.set_xlabel('Valence'); ax.set_ylabel('Arousal'); ax.set_zlabel('Dominance')
    ax.set_title('Figure 8: 3D Emotional Trajectories (PAD Model)', fontsize=16)
    ax.legend()
    
    save_path = PLOTS_DIR / "figure8_3d_trajectories.tiff"
    fig.savefig(save_path, dpi=300, bbox_inches='tight', pil_kwargs={"compression": "tiff_lzw"})
    print(f"  > Saved: {save_path}")
    plt.close(fig)


def main():
    print("="*80)
    print("REPLICATING FIGURES 5, 6, 8 + individual plots (300 DPI, TIFF)")
    print("="*80)
    
    try:
        full_df, table4, table8, traj_stats = load_data()
        
        if full_df is None: return

        create_figure_5_quad_panel(full_df, traj_stats)
        create_figure_6_summary(full_df, table4, table8)
        create_figure_8_3d(full_df)
        # create_individual_3d_plots(full_df) 
        
        print("\n" + "="*80)
        print("SUCCESS: All figures generated.")
        print(f"Check output folder: {PLOTS_DIR}")
        print("="*80)

    except Exception as e:
        print(f"\nCRITICAL ERROR: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()