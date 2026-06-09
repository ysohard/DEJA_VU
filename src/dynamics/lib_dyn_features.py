# dynamics/lib_dyn_features.py
# 特征层:把一段多模态原始信号 -> (1) EWS 基底信号(高分辨率单变量),
# (2) 粗滑窗特征栅格(每窗多特征)。被 31_* 等脚本 import,不单独运行。
import numpy as np
import pandas as pd
from scipy import signal as sps
import neurokit2 as nk


# ----------------------------------------------------------------------
# (1) EWS 基底信号:供临界慢化分析,按模态原生/适配采样率
# ----------------------------------------------------------------------
def eda_tonic(seg):
    """EDA tonic 成分(SCL),原生 ~10Hz。返回 (t, scl)。"""
    g = seg["gsr"]
    eda = g["data"][:, 0].astype(float)
    sr = g["sfreq"]
    ph = nk.eda_phasic(nk.signal_sanitize(eda), sampling_rate=sr, method="highpass")
    scl = ph["EDA_Tonic"].values
    t = np.arange(len(scl)) / sr
    return t, scl


def hr_tachogram(seg, fs_out=4.0):
    """从胸导 ECG 提 R 峰 -> RR -> 均匀重采样的瞬时心率 tachogram。返回 (t, hr)。"""
    g = seg["ecg"]
    ecg = g["data"][:, 0].astype(float)
    sr = g["sfreq"]
    cleaned = nk.ecg_clean(ecg, sampling_rate=sr)
    _, info = nk.ecg_peaks(cleaned, sampling_rate=sr)
    rpk = info["ECG_R_Peaks"]
    if len(rpk) < 4:
        return np.array([]), np.array([])
    tpk = rpk / sr
    hr = 60.0 / np.diff(tpk)                 # 瞬时心率,定义在相邻 R 峰中点
    tmid = (tpk[1:] + tpk[:-1]) / 2
    t = np.arange(tmid[0], tmid[-1], 1.0 / fs_out)
    hr_i = np.interp(t, tmid, hr)
    return t, hr_i


def eeg_alpha_envelope(seg, band=(8.0, 13.0), fs_out=4.0, chans=("FP1", "FP2")):
    """额叶 alpha 带功率包络(Hilbert),指定通道平均后降采样到 fs_out。返回 (t, env)。
    默认只用 FP1/FP2(情绪相关额叶 alpha;避开 C3/C4 的量级异常)。"""
    g = seg["eeg"]
    sr = g["sfreq"]
    cidx = [g["ch_names"].index(c) for c in chans if c in g["ch_names"]]
    sos = sps.butter(4, band, btype="bandpass", fs=sr, output="sos")
    env = []
    for ci in cidx:
        x = g["data"][:, ci].astype(float)
        bp = sps.sosfiltfilt(sos, x)
        env.append(np.abs(sps.hilbert(bp)))
    env = np.mean(env, axis=0)               # 通道平均
    n_out = int(len(env) / sr * fs_out)
    env_ds = sps.resample(env, n_out)
    t = np.arange(n_out) / fs_out
    return t, env_ds


EWS_SUBSTRATES = {"scl": eda_tonic, "hr": hr_tachogram, "alpha": eeg_alpha_envelope}


# ----------------------------------------------------------------------
# (2) 粗滑窗特征栅格:窗 win 秒,步 step 秒,每窗多模态特征
# ----------------------------------------------------------------------
def _alpha_power(x, sr, band=(8.0, 13.0)):
    f, p = sps.welch(x, fs=sr, nperseg=min(len(x), int(sr * 2)))
    return np.trapz(p[(f >= band[0]) & (f <= band[1])], f[(f >= band[0]) & (f <= band[1])])


def window_features(seg, win=10.0, step=2.0):
    """返回 DataFrame:每行一个窗(t_center),列为多模态特征。"""
    dur = float(seg["meta"].get("duration", len(seg["gsr"]["data"]) / seg["gsr"]["sfreq"]))
    centers = np.arange(win / 2, dur - win / 2 + 1e-9, step)
    eeg, ecg, emg, gsr = seg["eeg"], seg["ecg"], seg["emg"], seg["gsr"]
    eeg_ch = eeg["ch_names"]
    rows = []
    for tc in centers:
        a, b = tc - win / 2, tc + win / 2
        row = {"t_center": tc}
        # EEG: 各通道 alpha 功率 + 额叶不对称(FP2-FP1)
        seg_a = {}
        for ci, name in enumerate(eeg_ch):
            x = eeg["data"][int(a * eeg["sfreq"]):int(b * eeg["sfreq"]), ci]
            ap = _alpha_power(x.astype(float), eeg["sfreq"]) if len(x) > 8 else np.nan
            row[f"eeg_alpha_{name}"] = ap
            seg_a[name] = ap
        if "FP1" in seg_a and "FP2" in seg_a and seg_a["FP1"] > 0 and seg_a["FP2"] > 0:
            row["eeg_FAA"] = np.log(seg_a["FP2"]) - np.log(seg_a["FP1"])
        # EMG zygomaticus RMS
        xe = emg["data"][int(a * emg["sfreq"]):int(b * emg["sfreq"]), 0].astype(float)
        row["emg_zygo_rms"] = float(np.sqrt(np.mean(xe ** 2))) if len(xe) else np.nan
        # GSR: 窗内 SCL 均值
        xg = gsr["data"][int(a * gsr["sfreq"]):int(b * gsr["sfreq"]), 0].astype(float)
        row["gsr_scl"] = float(np.mean(xg)) if len(xg) else np.nan
        rows.append(row)
    df = pd.DataFrame(rows)
    # HR 均值(整段一次性算 tachogram 再按窗取均值,避免逐窗重检 R 峰)
    t_hr, hr = hr_tachogram(seg)
    if len(hr):
        df["hr"] = [np.mean(hr[(t_hr >= tc - win / 2) & (t_hr < tc + win / 2)]) if
                    np.any((t_hr >= tc - win / 2) & (t_hr < tc + win / 2)) else np.nan
                    for tc in centers]
    return df
