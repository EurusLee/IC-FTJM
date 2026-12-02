"""观测目标 J_obs 的梯度与约束驻点残差（推导稿第 7.1 节步骤8）。

由 Fisher 恒等式，J_obs 在 Theta 处的梯度 = 联合后验 p(U|D;Theta) 下
完整数据负对数似然梯度的期望；因此只需在 Theta 本身处做一次 E 步。
生存块直接使用第 2.4 节的区间损失导数（而非增广计数），
因此在 d_m = 0 的边界上给出的是原观测目标的单侧导数。
"""
from __future__ import annotations

import numpy as np

from .estep import EStepCache, baseline_masses, linear_predictor, survival_derivatives, survival_pieces
from .model import Params, Problem, longitudinal_terms


def observed_gradient(problem: Problem, p: Params, cache: EStepCache):
    """返回各参数块的 dJ_obs/dTheta（cache 必须由同一个 p 计算）。"""
    pr, design = problem, problem.design
    terms = longitudinal_terms(pr, p)
    z = pr.X @ p.B + cache.ubar
    s2 = p.sigma2
    fitted = np.sum(terms.h * z[pr.subj], axis=1)
    hGamma = np.zeros_like(terms.h)
    for k in range(pr.K):
        hGamma[:, k] = np.sum(terms.h * cache.Gamma[:, :, k][pr.subj], axis=1)
    Gh = ((fitted - pr.y)[:, None] * z[pr.subj] + hGamma) / s2           # dF/dh_ok

    grad = {}
    contrib = p.lam * terms.f * Gh
    grad["A"] = np.column_stack([np.bincount(pr.feat, weights=contrib[:, k], minlength=pr.P)
                                 for k in range(pr.K)])
    grad["C"] = pr.Bobs.T @ (p.lam * p.A[pr.feat] * Gh) + design.Omega @ p.C * design.rho
    grad["lam"] = np.sum(terms.t * Gh, axis=0)
    S = (np.einsum("ikl,il->ik", terms.HtH, z) - terms.Hty) / s2          # 按患者汇总
    grad["B"] = pr.X.T @ S
    Wm = z[:, :, None] * z[:, None, :] + cache.Gamma
    rss = pr.y2 - 2 * np.sum(z * terms.Hty) + np.einsum("ikl,ikl->", Wm, terms.HtH)
    grad["sigma2"] = (pr.N_Y * s2 - rss) / (2 * s2 ** 2)

    grad["alpha"] = np.zeros(pr.r)
    grad["nu"] = np.zeros(pr.K)
    grad["d"] = np.zeros(pr.M)
    if cache.use_survival:
        h_left, delta = baseline_masses(pr, p.d)
        eta = linear_predictor(pr, p, cache.U)
        _, A, log_d = survival_pieces(pr, eta, h_left, delta)
        s1, _, _, phi = survival_derivatives(pr, A, log_d)
        w = cache.weights
        es1 = np.sum(w * s1, axis=1)                                     # E[ds_i/deta]
        shared = pr.Xt @ p.B
        grad["alpha"] = pr.W.T @ es1
        grad["nu"] = shared.T @ es1 + np.einsum("ig,ig,igk->k", w, s1, cache.U)
        grad["B"] = grad["B"] + np.outer(pr.Xt.T @ es1, p.nu)
        # 式 (gradD)：r_i{v(L_i) - Delta v_i/(e^{D_i}-1)}，且 r/(e^D-1) = phi(D)/Delta_i
        r_mean = np.sum(w * np.exp(eta), axis=1)
        phi_mean = np.sum(w * phi, axis=1)
        safe_delta = np.where(pr.finite, delta, 1.0)
        grad["d"] = (pr.before.T @ r_mean
                     - pr.window.T @ np.where(pr.finite, phi_mean / safe_delta, 0.0))
    return grad


def stationarity_residual(problem: Problem, p: Params, grad):
    """各块的约束驻点残差（按每位患者归一化）。

    A、C：切空间投影后的梯度；lambda：非负象限上的投影梯度映射（不含有序约束，
    顺序由重新标号保证，否则会把 lambda_j=lambda_k 的假驻点判为收敛）；
    d：d_m>0 用对 log d_m 的梯度，d_m=0 只看负的单侧导数；其余为普通梯度。
    """
    design = problem.design
    out = {}
    gA = grad["A"] - p.A * np.sum(p.A * grad["A"], axis=0)
    out["A"] = np.abs(gA).max()
    normal = design.G @ p.C
    gC = grad["C"] - normal * (np.sum(normal * grad["C"], axis=0) / np.sum(normal ** 2, axis=0))
    out["C"] = np.abs(gC).max()
    out["lam"] = np.abs(p.lam - np.maximum(p.lam - grad["lam"], 0.0)).max()
    out["B"] = np.abs(grad["B"]).max()
    out["sigma2"] = abs(grad["sigma2"]) * p.sigma2          # 对 log sigma2 的梯度
    out["alpha"] = np.abs(grad["alpha"]).max() if grad["alpha"].size else 0.0
    out["nu"] = np.abs(grad["nu"]).max()
    if grad["d"].size:
        positive = p.d > 0
        scale = p.d[positive].mean() if positive.any() else 1.0
        kkt = np.where(positive, np.abs(grad["d"] * p.d),             # 对 log d 的梯度
                       np.maximum(0.0, -grad["d"]) * scale)           # 零边界：只罚负的单侧导数
        out["d"] = kkt.max()
    else:
        out["d"] = 0.0
    out = {k: float(v) / problem.n for k, v in out.items()}
    out["max"] = max(out.values())
    return out
