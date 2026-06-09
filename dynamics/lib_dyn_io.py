# dynamics/lib_dyn_io.py
# 动力学分析的数据读取层:发现分段、从文件名解析方向、按质量选通道、统一加载。
# 被 31_* 等脚本 import,不单独运行。
import sys, re, json, glob
from pathlib import Path
import numpy as np
import pandas as pd
import h5py

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config_final import L1_SEGMENTS_DIR

# 基于 SNR 诊断的通道选择:弃噪声通道,只留可信信号。
KEEP_CHANNELS = {
    "eeg": ["FP1", "FP2", "C3", "C4"],   # 弃 LE(参考)、EOG(仅识别伪迹)
    "ecg": ["ECG_Lead_II"],              # Lead_II 临床 HRV 标准导;ECG_Chest 是死通道(std~3e-8)
    "emg": ["EMG_Zygomaticus"],          # 弃 Trapezius(SNR<0)
    "gsr": ["GSR_Conductance"],
}

_TRANS_RE = re.compile(r"transition_([A-D])_to_([A-D])")
_QUAD_RE = re.compile(r"quadrant_([A-D])_pos(\d+)")


def parse_segment_name(path):
    """从文件名解析 (subject, session, kind, from_q, to_q, quad, pos)。"""
    p = Path(path)
    subject = p.parent.name.replace("sub-", "")        # sub-P001 -> P001
    stem = p.stem                                       # e.g. S001_transition_B_to_A_period
    session = stem.split("_", 1)[0]                     # S001
    info = {"path": str(p), "subject": subject, "session": session,
            "kind": None, "from_q": None, "to_q": None, "quad": None, "pos": None}
    if "transition" in stem:
        m = _TRANS_RE.search(stem)
        info.update(kind="transition", from_q=m.group(1), to_q=m.group(2))
    elif "quadrant" in stem:
        m = _QUAD_RE.search(stem)
        info.update(kind="quadrant", quad=m.group(1), pos=int(m.group(2)))
    elif "neutral_baseline" in stem:
        info["kind"] = "baseline"
    return info


def index_segments(kinds=None):
    """扫描所有分段,返回 manifest DataFrame。kinds 可选过滤,如 ['transition']。"""
    rows = [parse_segment_name(f) for f in sorted(glob.glob(str(L1_SEGMENTS_DIR / "sub-*" / "*.h5")))]
    df = pd.DataFrame(rows)
    if kinds is not None:
        df = df[df["kind"].isin(kinds)].reset_index(drop=True)
    return df


def _channels_attr(grp):
    raw = grp.attrs.get("channels", "[]")
    return json.loads(raw) if isinstance(raw, str) else list(raw)


def load_segment(path, select=True):
    """加载一个分段。返回 {modality: {data(n×ch), sfreq, ch_names, t}} + 'meta'。
    select=True 时按 KEEP_CHANNELS 只保留可信通道。"""
    out = {}
    with h5py.File(path, "r") as h:
        for mod in ("eeg", "ecg", "emg", "gsr"):
            if mod not in h:
                continue
            g = h[mod]
            data = g["data"][:]                         # (n, ch)
            ch = _channels_attr(g)
            sfreq = float(g.attrs.get("sampling_rate", np.nan))
            t = g["timestamps"][:] if "timestamps" in g else np.arange(len(data)) / sfreq
            if select and mod in KEEP_CHANNELS:
                idx = [ch.index(c) for c in KEEP_CHANNELS[mod] if c in ch]
                data = data[:, idx]
                ch = [ch[i] for i in idx]
            out[mod] = {"data": data, "sfreq": sfreq, "ch_names": ch, "t": t}
        out["meta"] = dict(h["segment_info"].attrs) if "segment_info" in h else {}
    out["meta"].update({k: v for k, v in parse_segment_name(path).items() if k != "path"})
    return out


if __name__ == "__main__":
    df = index_segments()
    print(df["kind"].value_counts())
    print(df[df.kind == "transition"][["subject", "session", "from_q", "to_q"]].head())
    s = load_segment(df[df.kind == "transition"].iloc[0]["path"])
    for m in ("eeg", "ecg", "emg", "gsr"):
        d = s[m]
        print(f"{m}: data{d['data'].shape} sfreq={d['sfreq']} ch={d['ch_names']}")
    print("meta:", {k: s["meta"][k] for k in ("subject", "session", "kind", "from_q", "to_q") if k in s["meta"]})
