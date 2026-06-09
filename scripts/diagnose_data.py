# dynamics/diagnose_data.py
# 动力学方向可行性诊断:盘点分段(尤其过渡段时长)、DB 时间分辨性、慢模态可用长度。
# 只读数据,结果写到 outputs/dynamics/diagnosis.txt(经 fetch.sh 拉回本地)。
import sys, os, glob, json, collections
from pathlib import Path
import numpy as np
import h5py
import sqlite3

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config_final import L1_SEGMENTS_DIR, DATABASE_PATH, PREPROCESSED_DIR, OUTPUT_DIR

OUT_DIR = OUTPUT_DIR / "dynamics"
OUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT = OUT_DIR / "diagnosis.txt"
lines = []
def w(s=""):
    print(s)
    lines.append(str(s))

w("=" * 78)
w("DYNAMICS FEASIBILITY DIAGNOSIS")
w("=" * 78)

# ---------- 1. 分段清单 ----------
w("\n[1] SEGMENT INVENTORY (type / count / duration)")
seg_files = sorted(glob.glob(str(L1_SEGMENTS_DIR / "sub-*" / "*.h5")))
types = collections.Counter()
durs = collections.defaultdict(list)
trans_pairs = collections.Counter()
subj_sessions = collections.defaultdict(set)
sample_seg_detail = None
for f in seg_files:
    try:
        with h5py.File(f, "r") as h:
            si = dict(h["segment_info"].attrs)
            t = str(si.get("type", "?"))
            d = float(si.get("duration", np.nan))
            types[t] += 1
            durs[t].append(d)
            subj = str(si.get("subject", "?")); sess = str(si.get("session", "?"))
            subj_sessions[subj].add(sess)
            if t.startswith("transition"):
                trans_pairs[t] += 1
            if sample_seg_detail is None and t.startswith("transition"):
                sample_seg_detail = (f, si, {k: (h[k]["data"].shape, float(h[k].attrs.get("sampling_rate", np.nan)))
                                             for k in ("eeg", "ecg", "emg", "gsr") if k in h})
    except Exception as e:
        w(f"  ERR reading {os.path.basename(f)}: {e}")
w(f"  total segment files: {len(seg_files)}")
for t, c in types.most_common():
    dd = np.array(durs[t], dtype=float)
    w(f"  {t:26s} n={c:3d}  dur={np.nanmean(dd):6.1f}+-{np.nanstd(dd):5.1f}s "
      f"[min {np.nanmin(dd):.0f}, max {np.nanmax(dd):.0f}]")

# ---------- 2. 过渡段方向覆盖 ----------
w("\n[2] TRANSITION COVERAGE (X_to_Y)")
for t, c in sorted(trans_pairs.items()):
    dd = np.array(durs[t], dtype=float)
    w(f"  {t:30s} n={c:3d}  dur={np.nanmean(dd):6.1f}s")

# ---------- 3. 被试/会话(重测) ----------
w("\n[3] SUBJECTS / SESSIONS (test-retest)")
two = [s for s, ss in subj_sessions.items() if len(ss) >= 2]
w(f"  subjects with segments: {len(subj_sessions)}")
w(f"  subjects with >=2 sessions: {len(two)}  -> {sorted(two)}")

# ---------- 4. 慢模态在过渡段够不够长 ----------
w("\n[4] SLOW-MODALITY ADEQUACY in a sample TRANSITION segment")
if sample_seg_detail:
    f, si, mods = sample_seg_detail
    w(f"  sample: {os.path.basename(f)}  type={si.get('type')}  duration={float(si.get('duration', np.nan)):.0f}s")
    for k, (shape, sr) in mods.items():
        n = shape[0]; secs = n / sr if sr == sr and sr > 0 else float("nan")
        w(f"    {k.upper():4s} samples={n:7d}  sr={sr:7.2f}Hz  ~{secs:5.1f}s")
    dur = float(si.get("duration", np.nan))
    w(f"  --> GSR cycles available (~tonic, >5s/cycle): ~{dur/5:.0f}")
    w(f"  --> HRV beats (~1/s): ~{dur:.0f}  (RQA/coupling want >=100-300)")
else:
    w("  (no transition segment found)")

# ---------- 5. DB 是否含时间分辨特征 ----------
w("\n[5] DATABASE SCHEMA (look for time-resolved / window-level tables)")
con = sqlite3.connect(str(DATABASE_PATH)); cur = con.cursor()
tabs = [r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]
for t in tabs:
    n = cur.execute(f"SELECT COUNT(*) FROM '{t}'").fetchone()[0]
    cols = [c[1] for c in cur.execute(f"PRAGMA table_info('{t}')")]
    has_time = [c for c in cols if any(k in c.lower() for k in ("time", "window", "win", "onset", "stride", "epoch"))]
    w(f"  [{t}] rows={n}")
    w(f"      cols({len(cols)}): {cols}")
    if has_time:
        w(f"      *** time-like cols: {has_time}")
con.close()

w("\n" + "=" * 78)
w("END")
REPORT.write_text("\n".join(lines), encoding="utf-8")
print(f"\nReport written to: {REPORT}")
