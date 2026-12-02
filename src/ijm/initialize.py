"""初值（推导稿第 7.1 节步骤1）：谱初值 -> 仅纵向 PX-EM 预热 -> 生存块起点。

初值只需满足约束：单位范数 A、C，正尺度，正方差，覆盖所有有限
事件区间的严格正基线跳跃。不对回归参数施加任何数值盒。
谱初值往往低估 lambda、并可能排错成分顺序；预热中的 PX 约化与重新标号
会在几轮内把尺度拉回，不再依赖初值本身的尺度。
"""
from __future__ import annotations

import numpy as np

from .estep import e_step
from .model import Params, Problem, relabel_by_scale
from .mstep import m_step
from .px import px_reduce


def _time_bins(times, max_bins=12):
    unique = np.unique(times)
    if unique.size <= max_bins:
        return np.searchsorted(unique, times), unique
    edges = np.unique(np.quantile(times, np.linspace(0, 1, max_bins + 1)))
    index = np.clip(np.searchsorted(edges, times, side="right") - 1, 0, edges.size - 2)
    centers = np.array([times[index == b].mean() for b in range(edges.size - 1)])
    return index, centers


def spectral_start(problem: Problem, ridge=1e-6) -> Params:
    pr, design = problem, problem.design
    K, P, n = pr.K, pr.P, pr.n
    tb, centers = _time_bins(pr.data.obs_time)
    T = centers.size
    total = np.zeros((n, P * T))
    count = np.zeros((n, P * T))
    col = pr.feat * T + tb
    np.add.at(total, (pr.subj, col), pr.y)
    np.add.at(count, (pr.subj, col), 1.0)
    with np.errstate(invalid="ignore"):
        Y = total / count
        col_mean = np.nanmean(np.where(count > 0, Y, np.nan), axis=0)
    col_mean = np.where(np.isfinite(col_mean), col_mean, 0.0)
    Y = np.where(count > 0, Y, col_mean[None, :])
    U, S, Vt = np.linalg.svd(Y, full_matrices=False)
    if S.size < K:
        raise ValueError("数据不足以给出秩 K 的谱初值")
    basis_c = design.basis.evaluate(centers)
    A = np.zeros((P, K))
    C = np.zeros((design.n_basis, K))
    raw = np.zeros((n, K))
    for k in range(K):
        u1, s1, v1 = np.linalg.svd(Vt[k].reshape(P, T), full_matrices=False)
        a, profile = u1[:, 0], s1[0] * v1[0]
        lhs = basis_c.T @ basis_c + ridge * design.G + 1e-3 * design.Omega
        c = np.linalg.solve(lhs, basis_c.T @ profile)
        norm_c = np.sqrt(c @ design.G @ c)
        if norm_c <= 0:
            raise ValueError("谱初值得到零时间函数")
        A[:, k], C[:, k] = a, c / norm_c
        raw[:, k] = U[:, k] * S[k] * norm_c
    beta, *_ = np.linalg.lstsq(pr.X, raw, rcond=None)
    resid = raw - pr.X @ beta
    sd = np.sqrt(np.sum(resid ** 2, axis=0) / max(1, n - pr.q))
    sd = np.where(sd > 0, sd, 1.0)
    order = np.argsort(-sd)
    lam, A, C, B = sd[order], A[:, order], C[:, order], (beta / sd)[:, order]
    fitted = np.sum(A[pr.feat] * (pr.Bobs @ C) * (raw[:, order])[pr.subj], axis=1)
    sigma2 = max(float(np.mean((pr.y - fitted) ** 2)), 1e-6 * max(float(np.var(pr.y)), 1e-12))
    return Params(lam, A, C, B, sigma2, np.zeros(pr.r), np.zeros(K), positive_baseline(problem))


def positive_baseline(problem: Problem):
    """常数风险的粗略起点：事件数 / 近似暴露时间，再乘节点间宽度。"""
    pr = problem
    events = float(pr.finite.sum())
    exposure = float(np.sum(np.where(pr.finite, 0.5 * (pr.L + np.where(pr.finite, pr.R, 0.0)), pr.L)))
    nodes = pr.design.nodes
    rate = events / exposure if events > 0 and exposure > 0 else 1.0 / nodes[-1]
    return rate * np.diff(np.r_[0.0, nodes])


def initialize(problem: Problem, longitudinal_iterations=30, verbose=False,
               px=True, px_mean=True, relabel=True) -> Params:
    p = spectral_start(problem)
    if relabel:
        p, _ = relabel_by_scale(p, problem.design)
    previous = np.inf
    for it in range(longitudinal_iterations):
        cache = e_step(problem, p, use_survival=False)
        if verbose:
            print(f"[init] 纵向 EM {it:3d}  J_Y = {cache.objective:.6f}  lambda = {np.round(p.lam, 4)}")
        if previous - cache.objective < 1e-8 * max(1.0, abs(cache.objective)):
            break
        previous = cache.objective
        p, _ = m_step(problem, p, cache)
        if px:
            p, _ = px_reduce(problem, p, cache, mean=px_mean)
        if relabel:
            p, _ = relabel_by_scale(p, problem.design)
    return p.replace(alpha=np.zeros(problem.r), nu=np.zeros(problem.K), d=positive_baseline(problem))
