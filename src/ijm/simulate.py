"""按工作模型生成模拟数据（与原 R 版 simulate_interval_joint 的设定一致）。"""
from __future__ import annotations

from dataclasses import dataclass
import itertools

import numpy as np

from .data import build_joint_data
from .model import Design, Params
from .spline import BSplineBasis


@dataclass
class Simulation:
    data: object
    truth: dict
    tau: float
    interior_knots: np.ndarray


def simulate(n=200, P=8, rank=2, tau=5.0, n_visits=7, interior_knots=None, sigma2=0.15,
             missing_fraction=0.1, baseline_rate=0.25, alpha=0.3, seed=1):
    rng = np.random.default_rng(seed)
    visits = np.linspace(0.0, tau, n_visits)
    if interior_knots is None:
        interior_knots = np.array([tau / 3, 2 * tau / 3])
    basis = BSplineBasis(tau, interior_knots)
    Q = basis.n_basis
    A = rng.standard_normal((P, rank))
    A /= np.linalg.norm(A, axis=0)
    C = np.column_stack([np.ones(Q) if k == 0 else np.cos(np.linspace(0, np.pi * k, Q)) + 0.2
                         for k in range(rank)])
    C /= np.sqrt(np.einsum("qk,qr,rk->k", C, basis.G, C))
    lam = np.linspace(2.0, 1.0, rank)
    B = np.vstack([np.linspace(0.8, 0.2, rank), np.linspace(0.4, -0.3, rank)])
    nu = np.resize([0.5, -0.4], rank).astype(float)
    x = rng.standard_normal(n)
    X = np.column_stack([np.ones(n), x])
    U = rng.standard_normal((n, rank))
    score = X @ B + U
    eta = alpha * x + score @ nu                       # 未中心化的预测子，基线为 baseline_rate
    event = rng.exponential(1.0 / (baseline_rate * np.exp(eta)))
    L = np.array([visits[visits < t].max() for t in event])
    R = np.array([visits[visits >= t].min() if np.any(visits >= t) else np.inf for t in event])

    ids, feats, times, values = [], [], [], []
    for i in range(n):
        tt = visits[visits <= L[i]]
        for t, p in itertools.product(tt, range(P)):
            if rng.uniform() < missing_fraction:
                continue
            phi = basis.evaluate([t])[0] @ C
            mu = float(np.sum(lam * A[p] * phi * score[i]))
            ids.append(i)
            feats.append(f"Y{p + 1}")
            times.append(t)
            values.append(mu + rng.normal(0.0, np.sqrt(sigma2)))
    data = build_joint_data(range(n), X, x[:, None], L, R, ids, feats, times, values,
                            feature_names=[f"Y{p + 1}" for p in range(P)])
    truth = dict(lam=lam, A=A, C=C, B=B, sigma2=sigma2, alpha=np.array([alpha]), nu=nu,
                 baseline_rate=baseline_rate, U=U, event_time=event)
    return Simulation(data, truth, tau, np.asarray(interior_knots, float))


def truth_params(sim: Simulation, design: Design) -> Params:
    """把真值换到本文参数化：H_0 以 (x_star, w_center) 为参考，节点跳跃为真实 H_0 的增量。"""
    t = sim.truth
    alpha = np.atleast_1d(np.asarray(t["alpha"], dtype=float))
    shift = float(np.exp(t["nu"] @ t["B"].T @ design.x_star + alpha @ design.w_center))
    H0 = t["baseline_rate"] * shift * design.nodes
    d = np.diff(np.r_[0.0, H0])
    return Params(t["lam"].copy(), t["A"].copy(), t["C"].copy(), t["B"].copy(), float(t["sigma2"]),
                  t["alpha"].copy(), t["nu"].copy(), d)


def align_to_truth(p: Params, truth: dict, G):
    """按 |相似度| 选排列、按符号对齐（同步 B、nu），仅用于模拟评价。"""
    K = p.lam.size
    sim = np.abs(truth["A"].T @ p.A) * np.abs(truth["C"].T @ G @ p.C)
    perm = np.array(max(itertools.permutations(range(K)),
                        key=lambda q: sum(sim[j, q[j]] for j in range(K))))
    A, C = p.A[:, perm], p.C[:, perm]
    sa = np.sign(np.sum(A * truth["A"], axis=0)); sa[sa == 0] = 1
    sc = np.sign(np.sum(C * (G @ truth["C"]), axis=0)); sc[sc == 0] = 1
    s = sa * sc
    return Params(p.lam[perm], A * sa, C * sc, p.B[:, perm] * s, p.sigma2, p.alpha,
                  p.nu[perm] * s, p.d)
