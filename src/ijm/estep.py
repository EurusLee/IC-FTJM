"""E 步：随机效应联合后验 + 全节点泊松计数期望（推导稿第 4.3--4.4 节）。

同一套积分也给出观测目标 J_obs（式 3.x 的方框式），用于独立评价。
积分方式：
  quadrature + center='auxiliary'  在纵向辅助高斯后验 p_Y 上布 Gauss--Hermite 点（推导稿默认）；
  quadrature + center='adaptive'   在联合后验众数与 Laplace 协方差上布点（自适应 GHQ，更准）；
  importance                       从 p_Y（或自适应高斯）抽样的重要抽样，适合较大的 K。
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import product

import numpy as np
from scipy.special import roots_hermitenorm

from .model import Params, Problem, longitudinal_terms, roughness_penalty
from .numerics import (LOG_2PI, NumericalBoundaryError, log1mexp_from_log, logsumexp_rows,
                       phi_ratio, safe_exp, truncation_ratio)

DEFAULT_ORDER = {1: 21, 2: 11, 3: 7, 4: 5}


@lru_cache(maxsize=32)
def standard_rule(rank: int, order: int):
    """N_K(0,I) 的张量 Gauss--Hermite 规则：节点 (G,K) 与对数权重（和为 1）。"""
    nodes, weights = roots_hermitenorm(order)
    weights = weights / np.sqrt(2.0 * np.pi)
    index = np.array(list(product(range(order), repeat=rank)))
    z = nodes[index]
    logw = np.log(weights[index]).sum(axis=1)
    z.setflags(write=False)
    logw.setflags(write=False)
    return z, logw


@dataclass
class AuxiliaryPosterior:
    mean: np.ndarray        # (n,K)   m_Yi
    cov: np.ndarray         # (n,K,K) Sigma_Yi
    chol: np.ndarray        # (n,K,K) Sigma_Yi 的下三角 Cholesky
    precision: np.ndarray   # (n,K,K) I + H^T H / sigma2
    log_fy: np.ndarray      # (n,)    log f_Y(y_i)，闭式边际密度


def auxiliary_posterior(problem: Problem, p: Params, terms=None) -> AuxiliaryPosterior:
    """式 (Yposterior)：Sigma_Y=(I+H^T H/s2)^{-1}，m_Y=Sigma_Y H^T(y-H B^T x)/s2。"""
    terms = terms or longitudinal_terms(problem, p)
    n, K, s2 = problem.n, problem.K, p.sigma2
    precision = np.eye(K)[None] + terms.HtH / s2
    mean0 = problem.X @ p.B                                   # B^T x_i
    # 按患者精确汇总：H^T(y - H m0) 与 ||y - H m0||^2 只需 H^T H、H^T y、y^T y
    HtH_m0 = np.einsum("ikl,il->ik", terms.HtH, mean0)
    rhs = (terms.Hty - HtH_m0) / s2
    rss = problem.y2_i - 2.0 * np.sum(mean0 * terms.Hty, axis=1) + np.sum(mean0 * HtH_m0, axis=1)
    pchol = np.linalg.cholesky(precision)
    mean = np.linalg.solve(precision, rhs[:, :, None])[:, :, 0]
    cov = np.linalg.inv(precision)
    cov = 0.5 * (cov + np.transpose(cov, (0, 2, 1)))
    chol = np.linalg.cholesky(cov)
    logdet_p = 2.0 * np.sum(np.log(np.diagonal(pchol, axis1=1, axis2=2)), axis=1)
    quad = rss / s2 - np.einsum("ik,ik->i", mean, rhs)       # (y-mu)^T V^{-1} (y-mu)
    log_fy = -0.5 * (problem.N_i * (LOG_2PI + np.log(s2)) + logdet_p + quad)
    return AuxiliaryPosterior(mean, cov, chol, precision, log_fy)


# ----------------------------------------------------------------------
# 条件生存部分
def baseline_masses(problem: Problem, d):
    """H_0(L_i) 与有限区间增量 Delta_i = H_0(R_i)-H_0(L_i)。"""
    h_left = problem.before.astype(float) @ d
    delta = problem.window.astype(float) @ d
    if np.any(problem.finite & (delta <= 0)):
        raise NumericalBoundaryError("有限事件区间的基线增量为 0，区间概率为 0")
    return h_left, delta


def linear_predictor(problem: Problem, p: Params, U):
    """eta_i(u) = w_i^T alpha + nu^T {B^T(x_i - x_star) + u}，U 形状 (n,G,K)。"""
    fixed = problem.W @ p.alpha + problem.Xt @ p.B @ p.nu
    return fixed[:, None] + U @ p.nu


def survival_pieces(problem: Problem, eta, h_left, delta):
    """返回 log q_i(u)、A_i(u)、log D_i(u)（右删失为 nan）。式 (qpiece)。

    精确事件（问题中 exact 为真）：q_i = d_{m*} e^eta exp(-H0(T_i) e^eta)，
    即用 log D_i 代替 log{1-exp(-D_i)}，此时 Delta_i = d_{m*}、A_i 含 T_i 处的跳跃。
    """
    with np.errstate(divide="ignore"):
        log_hl = np.log(h_left)
        log_delta = np.log(np.where(problem.finite, delta, 1.0))
    A = np.where(h_left[:, None] > 0, safe_exp(eta + np.where(h_left > 0, log_hl, 0.0)[:, None]), 0.0)
    log_d = eta + log_delta[:, None]
    exact = getattr(problem, "exact", np.zeros_like(problem.finite))[:, None]
    event_term = np.where(exact, log_d, log1mexp_from_log(log_d))
    logq = -A + np.where(problem.finite[:, None], event_term, 0.0)
    return logq, A, np.where(problem.finite[:, None], log_d, np.nan)


def survival_derivatives(problem, A, log_d):
    """s_i 对 eta 的一、二阶导数（第 2.4 节），用于自适应求积与观测梯度。"""
    finite = problem.finite[:, None]
    exact = getattr(problem, "exact", np.zeros_like(problem.finite))[:, None]
    D = np.where(finite, safe_exp(np.where(finite, log_d, 0.0)), 0.0)
    # 精确事件：s = A - eta - log d_{m*}，故 ds/deta = A - 1、d2s/deta2 = A（phi 取 1，无截断项）
    phi = np.where(finite, np.where(exact, 1.0, phi_ratio(D)), 0.0)
    first = A - phi
    second = A + np.where(finite & ~exact, phi * (truncation_ratio(D) - 1.0), 0.0)
    return first, second, D, phi


def _adaptive_center(problem, p, aux, h_left, delta, iterations=50):
    """联合后验众数 u* 与 Laplace 协方差（-log p_Y + s_i 关于 u 凸）。"""
    u = aux.mean.copy()
    nu = p.nu
    fixed = problem.W @ p.alpha + problem.Xt @ p.B @ nu

    def objective(u):
        eta = fixed + u @ nu
        logq, _, _ = survival_pieces(problem, eta[:, None], h_left, delta)
        diff = u - aux.mean
        return 0.5 * np.einsum("ik,ikl,il->i", diff, aux.precision, diff) - logq[:, 0]

    current = objective(u)
    for _ in range(iterations):
        eta = fixed + u @ nu
        _, A, log_d = survival_pieces(problem, eta[:, None], h_left, delta)
        s1, s2, _, _ = survival_derivatives(problem, A, log_d)
        grad = np.einsum("ikl,il->ik", aux.precision, u - aux.mean) + s1[:, 0:1] * nu
        hess = aux.precision + s2[:, 0, None, None] * np.outer(nu, nu)[None]
        step = -np.linalg.solve(hess, grad[:, :, None])[:, :, 0]
        t = np.ones(problem.n)
        for _ in range(30):
            trial = u + t[:, None] * step
            value = objective(trial)
            bad = ~(value <= current + 1e-4 * t * np.einsum("ik,ik->i", grad, step))
            if not bad.any():
                break
            t = np.where(bad, 0.5 * t, t)
        u, current = trial, value
        if np.max(np.abs(t[:, None] * step)) < 1e-10:
            break
    eta = fixed + u @ nu
    _, A, log_d = survival_pieces(problem, eta[:, None], h_left, delta)
    _, s2, _, _ = survival_derivatives(problem, A, log_d)
    hess = aux.precision + s2[:, 0, None, None] * np.outer(nu, nu)[None]
    cov = np.linalg.inv(hess)
    cov = 0.5 * (cov + np.transpose(cov, (0, 2, 1)))
    return u, cov, np.linalg.cholesky(cov)


def _log_normal(U, mean, chol):
    """log N(U; mean, chol chol^T)，U (n,G,K)。"""
    K = U.shape[-1]
    diff = U - mean[:, None, :]
    sol = np.linalg.solve(chol[:, None, :, :], diff[..., None])[..., 0]
    logdet = 2.0 * np.sum(np.log(np.diagonal(chol, axis1=1, axis2=2)), axis=1)
    return -0.5 * (K * LOG_2PI + logdet[:, None] + np.sum(sol ** 2, axis=-1))


# ----------------------------------------------------------------------
@dataclass
class EStepCache:
    """冻结的旧后验：M 步期间不得重算。"""
    U: np.ndarray            # (n,G,K) 节点/样本 u_ih
    weights: np.ndarray      # (n,G)   联合后验权重 omega_ih（每行和为 1）
    ubar: np.ndarray         # (n,K)   E_s U_i
    Gamma: np.ndarray        # (n,K,K) Cov_s U_i
    EN: np.ndarray           # (n,M)   E_s N_im（全部节点）
    ENU: np.ndarray          # (n,K)   sum_m E_s(N_im U_i)
    log_lik: np.ndarray      # (n,)    log L_i(Theta^(s))
    objective: float         # J_obs(Theta^(s)) = -sum log L_i + P(C)
    ess_fraction: np.ndarray # (n,)    有效样本量 / 节点数
    use_survival: bool = True

    @property
    def EN_total(self):
        return self.EN.sum(axis=1)


def e_step(problem: Problem, p: Params, *, method="quadrature", center="auxiliary",
           order=None, mc_samples=2000, rng=None, use_survival=True) -> EStepCache:
    terms = longitudinal_terms(problem, p)
    aux = auxiliary_posterior(problem, p, terms)
    penalty = roughness_penalty(p, problem.design)
    n, K, M = problem.n, problem.K, problem.M
    if not use_survival:
        # 仅纵向（初始化用）：后验精确为 p_Y，无需数值积分
        return EStepCache(aux.mean[:, None, :], np.ones((n, 1)), aux.mean, aux.cov,
                          np.zeros((n, M)), np.zeros((n, K)), aux.log_fy,
                          float(-aux.log_fy.sum() + penalty), np.ones(n), False)

    h_left, delta = baseline_masses(problem, p.d)
    if center == "auxiliary":
        mean, chol = aux.mean, aux.chol
    elif center == "adaptive":
        mean, _, chol = _adaptive_center(problem, p, aux, h_left, delta)
    else:
        raise ValueError("center 只能为 auxiliary 或 adaptive")

    if method == "quadrature":
        order = order or DEFAULT_ORDER.get(K)
        if order is None:
            raise ValueError("K>4 时张量求积过大，请用 method='importance'")
        z, logw0 = standard_rule(K, int(order))
        z = np.broadcast_to(z, (n,) + z.shape)
        logw = np.broadcast_to(logw0, (n, logw0.size)).copy()
    elif method == "importance":
        rng = np.random.default_rng(rng)
        z = rng.standard_normal((n, int(mc_samples), K))
        logw = np.full((n, int(mc_samples)), -np.log(mc_samples))
    else:
        raise ValueError("method 只能为 quadrature 或 importance")
    U = mean[:, None, :] + np.einsum("igk,ilk->igl", z, chol)
    if center == "adaptive":                       # 提议分布 -> p_Y 的密度比
        logw = logw + _log_normal(U, aux.mean, aux.chol) - _log_normal(U, mean, chol)

    eta = linear_predictor(problem, p, U)
    logq, _, log_d = survival_pieces(problem, eta, h_left, delta)
    log_joint = logw + logq
    log_norm = logsumexp_rows(log_joint)
    if not np.all(np.isfinite(log_norm)):
        raise NumericalBoundaryError("联合后验归一化常数为 0 或非有限")
    weights = np.exp(log_joint - log_norm[:, None])
    log_lik = aux.log_fy + log_norm

    ubar = np.einsum("ig,igk->ik", weights, U)
    centered = U - ubar[:, None, :]
    Gamma = np.einsum("ig,igk,igl->ikl", weights, centered, centered)

    # ---- 全节点计数期望，式 (countmean)--(countmoments) ----
    with np.errstate(divide="ignore"):
        log_r_mean = logsumexp_rows(np.log(weights) + eta)          # log E_s r_i
    r_mean = safe_exp(log_r_mean)
    D = np.where(problem.finite[:, None], safe_exp(np.where(problem.finite[:, None], log_d, 0.0)), 0.0)
    trunc = np.where(problem.finite[:, None], truncation_ratio(D), 0.0)   # D/(1-e^{-D})
    trunc = np.where(problem.exact[:, None], 1.0, trunc)                  # 精确事件：该节点计数恰为 1
    trunc_mean = np.sum(weights * trunc, axis=1)
    safe_delta = np.where(problem.finite, delta, 1.0)
    EN = (problem.window * (p.d[None, :] / safe_delta[:, None]) * trunc_mean[:, None]
          + problem.tail * p.d[None, :] * r_mean[:, None])                 # c_m<=L_i 处为 0
    tail_mass = problem.tail.astype(float) @ p.d
    r = safe_exp(eta)
    n_sum = trunc + r * tail_mass[:, None]                                  # sum_m Nbar_im(u)
    ENU = np.einsum("ig,ig,igk->ik", weights, n_sum, U)
    ess = 1.0 / np.sum(weights ** 2, axis=1) / weights.shape[1]
    return EStepCache(U, weights, ubar, Gamma, EN, ENU, log_lik,
                      float(-log_lik.sum() + penalty), ess, True)


def observed_objective(problem: Problem, p: Params, **integration) -> float:
    """J_obs(Theta) = -sum_i log L_i(Theta) + 0.5 sum_k rho_k c_k^T Omega c_k。"""
    integration.setdefault("method", "quadrature")
    return e_step(problem, p, **integration).objective
