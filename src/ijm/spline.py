"""三次 B 样条时间基（推导稿第 1.3 节）。

开放节点向量 (0,0,0,0,kappa_1..kappa_J,tau,tau,tau,tau)，Q=J+4 个基函数。
基函数用 Cox--de Boor 递推计算，零分母项按零处理；右端点 tau 取左极限。
二阶导数按推导稿的导数递推计算。G 与 Omega 用逐节点区间 4 点
Gauss--Legendre 精确积分（被积函数分别至多 6 次与 2 次多项式）。
"""
from __future__ import annotations

import numpy as np


class BSplineBasis:
    degree = 3

    def __init__(self, tau: float, interior_knots=()):
        tau = float(tau)
        interior = np.asarray(interior_knots, dtype=float).ravel()
        if not np.isfinite(tau) or tau <= 0:
            raise ValueError("tau 必须是正的有限数")
        if interior.size and (np.any(np.diff(interior) <= 0) or interior[0] <= 0
                              or interior[-1] >= tau):
            raise ValueError("内部节点必须严格递增且位于 (0, tau) 内")
        self.tau = tau
        self.interior_knots = interior
        self.knots = np.r_[np.zeros(4), interior, np.full(4, tau)]
        self.n_basis = interior.size + 4
        spans = np.flatnonzero(self.knots[:-1] < self.knots[1:])
        self._last_span = int(spans.max())
        self._G = None
        self._Omega = None

    # ------------------------------------------------------------------
    def _degree_tables(self, t):
        """返回 [N_{.,0}, N_{.,1}, N_{.,2}, N_{.,3}] 在 t 处的取值。"""
        xi = self.knots
        t = np.atleast_1d(np.asarray(t, dtype=float))
        if np.any(~np.isfinite(t)) or np.any(t < 0) or np.any(t > self.tau):
            raise ValueError("样条只在 [0, tau] 上定义")
        span = np.searchsorted(xi, t, side="right") - 1
        span = np.minimum(span, self._last_span)       # t=tau 取左极限
        tables = []
        current = np.zeros((t.size, xi.size - 1))
        current[np.arange(t.size), span] = 1.0
        tables.append(current)
        for r in range(1, 4):
            previous = current
            nb = xi.size - 1 - r
            current = np.zeros((t.size, nb))
            for b in range(nb):
                left = xi[b + r] - xi[b]
                right = xi[b + r + 1] - xi[b + 1]
                if left > 0:
                    current[:, b] += (t - xi[b]) / left * previous[:, b]
                if right > 0:
                    current[:, b] += (xi[b + r + 1] - t) / right * previous[:, b + 1]
            tables.append(current)
        return tables

    def _differentiate(self, values, r):
        """N'_{b,r} = r/(xi_{b+r}-xi_b) N_{b,r-1} - r/(xi_{b+r+1}-xi_{b+1}) N_{b+1,r-1}。

        values 为 r-1 次基（或其导数）的取值；返回 r 次基对应的导数组合。
        """
        xi = self.knots
        nb = values.shape[1] - 1
        out = np.zeros((values.shape[0], nb))
        for b in range(nb):
            left = xi[b + r] - xi[b]
            right = xi[b + r + 1] - xi[b + 1]
            if left > 0:
                out[:, b] += r / left * values[:, b]
            if right > 0:
                out[:, b] -= r / right * values[:, b + 1]
        return out

    def evaluate(self, t, deriv: int = 0):
        """b(t)、b'(t) 或 b''(t)，形状 (len(t), Q)。"""
        tables = self._degree_tables(t)
        if deriv == 0:
            return tables[3]
        if deriv == 1:
            return self._differentiate(tables[2], 3)
        if deriv == 2:
            return self._differentiate(self._differentiate(tables[1], 2), 3)
        raise ValueError("deriv 只能为 0、1、2")

    def function_values(self, t, coef):
        """phi_k(t) = b(t)^T c_k，coef 形状 (Q, K)。"""
        return self.evaluate(t) @ np.asarray(coef, dtype=float)

    # ------------------------------------------------------------------
    def _integrate_outer(self, deriv):
        nodes, weights = np.polynomial.legendre.leggauss(4)
        xi = np.unique(self.knots)
        total = np.zeros((self.n_basis, self.n_basis))
        for a, b in zip(xi[:-1], xi[1:]):
            t = 0.5 * (b - a) * nodes + 0.5 * (a + b)
            values = self.evaluate(t, deriv)
            total += (values * (0.5 * (b - a) * weights)[:, None]).T @ values
        return 0.5 * (total + total.T)

    @property
    def G(self):
        """Gram 矩阵  G = int_0^tau b b^T dt。"""
        if self._G is None:
            self._G = self._integrate_outer(0)
        return self._G

    @property
    def Omega(self):
        """粗糙度矩阵  Omega = int_0^tau b'' b''^T dt。"""
        if self._Omega is None:
            self._Omega = self._integrate_outer(2)
        return self._Omega

    def greville(self):
        """Greville 横坐标；系数取该值时样条恰为线性函数 t。"""
        xi = self.knots
        return np.array([xi[b + 1:b + 4].mean() for b in range(self.n_basis)])
