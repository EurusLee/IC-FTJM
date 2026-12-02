"""参数扩展 EM（PX-EM，Liu, Rubin & Wu 1998）的约化步。

为什么需要：冻结目标里缺失数据是偏差 u_i ~ N(0, I)，lambda 与 B 只出现在
数据模型中。每位患者有大量测量时 u 的后验几乎由数据决定，M 步会近乎原样
复现旧的 lambda、B，每轮收缩率约 1 - 1/(1+S_i)，S_i ~ lambda^2 sum (a phi)^2 / sigma2，
缺失信息比例趋近 1。

扩展模型：U_i = B^T x_i + u_i，u_i ~ N(Gamma^T x_i, diag psi)（原模型为 Gamma=0, psi=1）。
y 与区间结局对 u 的条件分布不含 (Gamma, psi)，所以扩展 M 步对 Theta 的部分就是
原 M 步；工作参数只出现在 u 的先验里，在同一冻结后验下有闭式解：

    Gamma = (X^T X)^{-1} X^T ubar
    psi_k = n^{-1} sum_i { (ubar_ik - x_i^T Gamma_k)^2 + Cov_s(U_i)_kk }

约化 u_k = x^T Gamma_k + sqrt(psi_k) u'_k，u' ~ N(0, I)，得到观测分布完全相同的原参数：

    lambda_k <- lambda_k sqrt(psi_k)
    B_k      <- (B_k + Gamma_k) / sqrt(psi_k)
    nu_k     <- nu_k sqrt(psi_k)
    d        <- d * exp(x_star^T Gamma nu)        （nu 为约化前的值；x_star=0 时不变）

扩展似然在 (Theta, 0, I) 处等于原似然，扩展 EM 使其不降，约化不改变观测分布，
所以 PX-EM 与原 EM 一样单调。只用对角 psi：满协方差的旋转会破坏每个成分的
秩一结构 lambda_k a_k (x) phi_k，约化后不再属于原模型。
"""
from __future__ import annotations

import numpy as np

from .estep import EStepCache
from .model import Params, Problem
from .numerics import NumericalBoundaryError, safe_exp


def px_reduce(problem: Problem, p: Params, cache: EStepCache, mean: bool = True):
    """对 M 步输出 p 做 PX 约化。cache 必须是产生这次 M 步的同一个 E 步。

    mean=False 时只扩展尺度（Gamma=0）。返回 (约化后参数, 工作参数记录)。
    """
    X, n, K = problem.X, problem.n, problem.K
    ubar, cov = cache.ubar, cache.Gamma
    if mean and X.shape[1] > 0:
        gam, *_ = np.linalg.lstsq(X, ubar, rcond=None)                   # (q,K)
    else:
        gam = np.zeros((X.shape[1], K))
    resid = ubar - X @ gam
    psi = (np.sum(resid ** 2, axis=0) + np.einsum("ikk->k", cov)) / n
    if np.any(~np.isfinite(psi)) or np.any(psi <= 0):
        raise NumericalBoundaryError("PX 工作方差非正或非有限")
    s = np.sqrt(psi)
    shift = float(problem.design.x_star @ gam @ p.nu) if X.shape[1] else 0.0
    d = p.d * float(safe_exp(shift)) if shift != 0.0 else p.d
    reduced = p.replace(lam=p.lam * s, B=(p.B + gam) / s, nu=p.nu * s, d=d)
    return reduced, dict(psi=psi.tolist(), Gamma=gam.tolist(), baseline_shift=shift)
