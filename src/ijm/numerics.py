"""数值稳定工具：区间概率、计数比值、约束投影和单位球二次问题。"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

LOG_2PI = float(np.log(2.0 * np.pi))


class NumericalBoundaryError(FloatingPointError):
    """参数或积分落到模型边界/数值范围之外。按推导稿要求报告，不截断。"""


def safe_exp(x):
    """exp(x)；溢出时抛出 NumericalBoundaryError 而不是静默变成 inf。"""
    with np.errstate(over="raise", under="ignore"):
        try:
            return np.exp(x)
        except FloatingPointError as exc:
            raise NumericalBoundaryError("风险倍数超出浮点范围") from exc


def log1mexp_from_log(log_d):
    """log{1-exp(-D)}，输入 log D。D 很小时用 log D - D/2，避免 expm1 消去误差。"""
    log_d = np.asarray(log_d, dtype=float)
    out = np.empty_like(log_d)
    tiny = log_d < -30.0
    with np.errstate(over="ignore", under="ignore"):
        d = np.exp(log_d)
    out[tiny] = log_d[tiny] - 0.5 * d[tiny]
    mid = (~tiny) & (d <= np.log(2.0))
    out[mid] = np.log(-np.expm1(-d[mid]))
    big = (~tiny) & (~mid)
    out[big] = np.log1p(-np.exp(-d[big]))
    return out


def phi_ratio(d):
    """phi(D) = D/(e^D - 1)，D>=0；phi(0)=1。用于 ds/deta。"""
    d = np.asarray(d, dtype=float)
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        out = d * np.exp(-d) / (-np.expm1(-d))
    return np.where(d > 0, out, 1.0)


def truncation_ratio(d):
    """D/(1-e^{-D})，D>=0；在 0 处为 1。截断泊松计数均值的稳定形式。"""
    d = np.asarray(d, dtype=float)
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        out = d / (-np.expm1(-d))
    return np.where(d > 0, out, 1.0)


def logsumexp_rows(a):
    """对最后一维做 log-sum-exp，允许 -inf。"""
    a = np.asarray(a, dtype=float)
    peak = np.max(a, axis=-1, keepdims=True)
    peak = np.where(np.isfinite(peak), peak, 0.0)
    with np.errstate(divide="ignore", under="ignore"):
        return np.log(np.sum(np.exp(a - peak), axis=-1)) + peak[..., 0]


def project_ordered_nonnegative(x):
    """欧氏投影到 {x_1 >= x_2 >= ... >= x_K >= 0}：递减保序回归后截到 0。"""
    x = np.asarray(x, dtype=float)
    blocks = []                      # [mean, weight]
    for value in x:
        blocks.append([value, 1.0])
        while len(blocks) > 1 and blocks[-2][0] < blocks[-1][0]:
            v2, w2 = blocks.pop()
            v1, w1 = blocks.pop()
            blocks.append([(v1 * w1 + v2 * w2) / (w1 + w2), w1 + w2])
    out = np.concatenate([np.full(int(w), v) for v, w in blocks])
    return np.maximum(out, 0.0)


def sphere_quadratic_min(matrix, linear):
    """全局最小化 0.5 x^T M x - g^T x，约束 ||x|| = 1（M 对称）。

    即推导稿中单位范数块的拉格朗日方程 (M + mu I) x = g 的全局解：
    要求 M + mu I 半正定，mu 由长期方程 ||x(mu)|| = 1 唯一确定；
    退化（hard case）时沿最小特征向量补足范数。
    """
    matrix = 0.5 * (np.asarray(matrix, float) + np.asarray(matrix, float).T)
    linear = np.asarray(linear, dtype=float)
    eigval, eigvec = np.linalg.eigh(matrix)
    g = eigvec.T @ linear
    gnorm = float(np.linalg.norm(linear))
    lmin = eigval[0]
    scale = max(1.0, float(np.max(np.abs(eigval))))
    on_min = np.abs(eigval - lmin) <= 1e-10 * scale
    g_min = float(np.sqrt(np.sum(g[on_min] ** 2)))
    if g_min <= 1e-12 * max(1.0, gnorm):
        other = ~on_min
        denom = eigval[other] - lmin
        norm2 = float(np.sum(g[other] ** 2 / denom ** 2)) if other.any() else 0.0
        if norm2 <= 1.0:
            y = np.zeros_like(g)
            y[other] = g[other] / denom
            y[np.flatnonzero(on_min)[0]] = np.sqrt(max(0.0, 1.0 - norm2))
            return eigvec @ y
        g_min = max(g_min, 1e-300)
    def excess(mu):
        return float(np.sum(g ** 2 / (eigval + mu) ** 2)) - 1.0
    low = -lmin + 0.5 * min(g_min, gnorm) if g_min > 1e-12 * max(1.0, gnorm) else -lmin + 1e-14 * scale
    high = -lmin + gnorm
    while excess(low) < 0:           # 理论上不会发生，保守处理
        low = -lmin + 0.5 * (low + lmin)
    if excess(high) > 0:
        high = -lmin + 2.0 * gnorm + 1e-12
    mu = brentq(excess, low, high, xtol=1e-14 * scale, rtol=1e-14, maxiter=500)
    x = eigvec @ (g / (eigval + mu))
    return x / np.linalg.norm(x)
