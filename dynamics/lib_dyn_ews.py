# dynamics/lib_dyn_ews.py
# 临界慢化(CSD)早预警信号(EWS)的核心数学:去趋势 -> 滚动 AR1/方差 ->
# Kendall tau 趋势 -> AR(1) 代理序列显著性。被 31_* import。
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.stats import kendalltau

RNG = np.random.RandomState(20260609)  # 固定种子,代理可复现


def resample_fixed(x, n=300):
    """把序列线性重采样到固定长度 n(标准化段长,便于跨段比较)。"""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 10:
        return None
    t_old = np.linspace(0, 1, len(x))
    t_new = np.linspace(0, 1, n)
    return np.interp(t_new, t_old, x)


def detrend_gaussian(x, bw_frac=0.2):
    """高斯核平滑去趋势,返回残差(EWS 作用于残差,避免慢趋势造成虚假 AR1)。"""
    sigma = max(1.0, bw_frac * len(x))
    return x - gaussian_filter1d(x, sigma, mode="nearest")


def rolling_ews(resid, win_frac=0.5):
    """残差上滚动窗(步长1)计算 lag-1 自相关 ac1 与方差 var。返回 (ac1[], var[])。"""
    n = len(resid)
    win = max(10, int(win_frac * n))
    starts = np.arange(0, n - win + 1)
    ac1 = np.empty(len(starts)); var = np.empty(len(starts))
    for k, i in enumerate(starts):
        w = resid[i:i + win]
        var[k] = np.var(w)
        a, b = w[:-1] - w[:-1].mean(), w[1:] - w[1:].mean()
        denom = np.sqrt((a * a).sum() * (b * b).sum())
        ac1[k] = (a * b).sum() / denom if denom > 0 else np.nan
    return ac1, var


def _ktau(series):
    s = np.asarray(series, float)
    m = np.isfinite(s)
    if m.sum() < 5:
        return np.nan
    tau, _ = kendalltau(np.arange(m.sum()), s[m])
    return tau


def ar1_surrogate(resid, n_surr=200):
    """对残差拟合 AR(1),生成 n_surr 条平稳代理序列(同长度)。"""
    n = len(resid)
    a, b = resid[:-1] - resid[:-1].mean(), resid[1:] - resid[1:].mean()
    denom = (a * a).sum()
    phi = float((a * b).sum() / denom) if denom > 0 else 0.0
    phi = np.clip(phi, -0.999, 0.999)
    sig = np.std(resid) * np.sqrt(max(1e-12, 1 - phi ** 2))
    out = np.empty((n_surr, n))
    eps = RNG.normal(0, sig, size=(n_surr, n))
    out[:, 0] = eps[:, 0]
    for t in range(1, n):
        out[:, t] = phi * out[:, t - 1] + eps[:, t]
    return out


def ews_with_significance(substrate, n_fixed=300, bw_frac=0.2, win_frac=0.5, n_surr=200):
    """完整 EWS:重采样->去趋势->滚动 ac1/var->Kendall tau-> AR(1) 代理 p 值。
    返回 dict: tau_ac1, tau_var, p_ac1, p_var(p = 代理 tau >= 观测 tau 的比例)。"""
    x = resample_fixed(substrate, n_fixed)
    if x is None:
        return None
    resid = detrend_gaussian(x, bw_frac)
    ac1, var = rolling_ews(resid, win_frac)
    tau_ac1, tau_var = _ktau(ac1), _ktau(var)
    surr = ar1_surrogate(resid, n_surr)
    s_ac1 = np.empty(n_surr); s_var = np.empty(n_surr)
    for j in range(n_surr):
        sa, sv = rolling_ews(surr[j], win_frac)
        s_ac1[j], s_var[j] = _ktau(sa), _ktau(sv)
    p_ac1 = (1 + np.sum(s_ac1 >= tau_ac1)) / (1 + n_surr)
    p_var = (1 + np.sum(s_var >= tau_var)) / (1 + n_surr)
    return {"tau_ac1": tau_ac1, "tau_var": tau_var, "p_ac1": p_ac1, "p_var": p_var}
