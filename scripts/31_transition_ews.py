# dynamics/31_transition_ews.py
# 情绪转移的临界慢化(CSD)分析。
# 对每个过渡段(及象限静态段作对照)计算 EWS 早预警信号(AR1、方差的上升趋势),
# 用 AR(1) 代理序列做显著性。假设:过渡段 CSD 应强于静态象限段。
# 运行: 服务器上 python -u dynamics/31_transition_ews.py(经 run/ tmux)
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon, mannwhitneyu

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config_final import OUTPUT_DIR
import dynamics.lib_dyn_io as io
import dynamics.lib_dyn_features as ft
import dynamics.lib_dyn_ews as ews

OUT = OUTPUT_DIR / "dynamics" / "ews"
OUT.mkdir(parents=True, exist_ok=True)

SUBSTRATES = {"scl": ft.eda_tonic, "hr": ft.hr_tachogram}   # 名称 -> 取基底信号的函数


def substrate_values(seg, name):
    t, v = SUBSTRATES[name](seg)
    return v if len(v) else None


def run():
    man = io.index_segments(kinds=["transition", "quadrant"]).reset_index(drop=True)
    print(f"segments to process: {len(man)} "
          f"({(man.kind=='transition').sum()} transition, {(man.kind=='quadrant').sum()} quadrant)")

    rows = []
    for i, r in man.iterrows():
        try:
            seg = io.load_segment(r["path"])
        except Exception as e:
            print(f"  load fail {r['path']}: {e}"); continue
        for sname in SUBSTRATES:
            try:
                v = substrate_values(seg, sname)
                if v is None:
                    continue
                res = ews.ews_with_significance(v)
                if res is None:
                    continue
                rows.append({"subject": r["subject"], "session": r["session"],
                             "kind": r["kind"], "from_q": r["from_q"], "to_q": r["to_q"],
                             "quad": r["quad"], "substrate": sname, **res})
            except Exception as e:
                print(f"  ews fail {r['subject']} {sname}: {e}")
        if (i + 1) % 30 == 0:
            print(f"  ...{i+1}/{len(man)}")

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "ews_per_segment.csv", index=False, float_format="%.4f")
    print(f"\nper-segment rows: {len(df)} -> ews_per_segment.csv")

    # ---------- 汇总:每 (substrate, kind) 的 tau 分布 + 显著比例 ----------
    summ = []
    for sname in SUBSTRATES:
        for kind in ["transition", "quadrant"]:
            sub = df[(df.substrate == sname) & (df.kind == kind)]
            for ind in ["ac1", "var"]:
                tau = sub[f"tau_{ind}"].dropna()
                pv = sub[f"p_{ind}"].dropna()
                if len(tau) < 3:
                    continue
                # 单样本 Wilcoxon:tau 是否 > 0(CSD 信号)
                try:
                    w_p = wilcoxon(tau, alternative="greater").pvalue
                except Exception:
                    w_p = np.nan
                summ.append({"substrate": sname, "kind": kind, "indicator": ind,
                             "n": len(tau), "tau_mean": tau.mean(), "tau_median": tau.median(),
                             "frac_sig_p05": float((pv < 0.05).mean()),
                             "wilcoxon_tau>0_p": w_p})
    sdf = pd.DataFrame(summ)

    # 过渡 vs 象限 的 tau 对比(Mann-Whitney,单尾:过渡 > 象限)
    contrasts = []
    for sname in SUBSTRATES:
        for ind in ["ac1", "var"]:
            a = df[(df.substrate == sname) & (df.kind == "transition")][f"tau_{ind}"].dropna()
            b = df[(df.substrate == sname) & (df.kind == "quadrant")][f"tau_{ind}"].dropna()
            if len(a) > 3 and len(b) > 3:
                u_p = mannwhitneyu(a, b, alternative="greater").pvalue
                contrasts.append({"substrate": sname, "indicator": ind,
                                  "tau_transition": a.mean(), "tau_quadrant": b.mean(),
                                  "mannwhitney_trans>quad_p": u_p})
    cdf = pd.DataFrame(contrasts)

    sdf.to_csv(OUT / "ews_summary.csv", index=False, float_format="%.4f")
    cdf.to_csv(OUT / "ews_transition_vs_quadrant.csv", index=False, float_format="%.4f")
    print("\n=== SUMMARY (tau by substrate/kind/indicator) ===")
    print(sdf.to_string(index=False))
    print("\n=== TRANSITION vs QUADRANT (Mann-Whitney, one-sided) ===")
    print(cdf.to_string(index=False))

    # ---------- 图:tau 分布 过渡 vs 象限 ----------
    fig, axes = plt.subplots(len(SUBSTRATES), 2, figsize=(10, 4 * len(SUBSTRATES)), squeeze=False)
    for si, sname in enumerate(SUBSTRATES):
        for ii, ind in enumerate(["ac1", "var"]):
            ax = axes[si][ii]
            data = [df[(df.substrate == sname) & (df.kind == k)][f"tau_{ind}"].dropna()
                    for k in ["transition", "quadrant"]]
            ax.boxplot(data, labels=["transition", "quadrant"], showmeans=True)
            ax.axhline(0, color="grey", ls="--", lw=0.8)
            ax.set_title(f"{sname.upper()}  Kendall tau ({ind})")
            ax.set_ylabel("tau (rising=CSD)")
    fig.tight_layout()
    fig.savefig(OUT / "ews_tau_boxplots.png", dpi=130)
    print(f"\nsaved figure -> {OUT/'ews_tau_boxplots.png'}")
    print("EWS_ANALYSIS_DONE")


if __name__ == "__main__":
    run()
