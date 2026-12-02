"""模型设计、参数 Theta=(lambda,A,C,B,sigma2,alpha,nu,d) 与预计算量。"""
from __future__ import annotations

from dataclasses import dataclass, replace
import numpy as np

from .data import JointData, baseline_nodes
from .spline import BSplineBasis


@dataclass(frozen=True)
class Design:
    """一次拟合中固定的量：秩 K、样条空间、平滑参数、参考向量、基线网格。"""
    rank: int
    n_features: int
    basis: BSplineBasis
    rho: np.ndarray          # (K,) rho_k
    x_star: np.ndarray       # (q,) 纵向得分协变量的固定参考点
    nodes: np.ndarray        # (M,) c_1<...<c_M
    w_center: np.ndarray     # (r,) 生存协变量的参考点；基线 d 对应 w = w_center

    @property
    def G(self):
        return self.basis.G

    @property
    def Omega(self):
        return self.basis.Omega

    @property
    def n_basis(self):
        return self.basis.n_basis

    @property
    def exchangeable(self):
        """rho_k 全相等时成分可自由置换，lambda 的顺序只是标号约定。"""
        return bool(self.rho.size == 0 or np.all(self.rho == self.rho[0]))


def make_design(data: JointData, rank: int, tau: float, interior_knots=(),
                rho=0.0, x_star=None, w_center="mean") -> Design:
    """x_star 默认取训练集 X 的均值；w_center 默认取训练集 W 的均值。

    w_center 只是基线的参考点：eta 中用 w_i - w_center，非参数基线吸收
    exp(w_center^T alpha)，似然与 alpha 都不变，但 alpha 与基线水平去相关。
    传 w_center=0 可恢复旧版（不中心化）的参数化。
    """
    basis = BSplineBasis(tau, interior_knots)
    if data.obs_time.size and data.obs_time.max() > tau:
        raise ValueError("存在观测时间大于 tau")
    rho = np.broadcast_to(np.asarray(rho, dtype=float), (rank,)).copy()
    if np.any(rho < 0):
        raise ValueError("平滑参数 rho_k 必须非负")
    if x_star is None:
        x_star = data.X.mean(axis=0)
    x_star = np.asarray(x_star, dtype=float).ravel()
    if x_star.shape != (data.X.shape[1],):
        raise ValueError("x_star 维数与 X 不符")
    if isinstance(w_center, str):
        if w_center != "mean":
            raise ValueError("w_center 只能为 'mean' 或数值向量")
        w_center = data.W.mean(axis=0) if data.W.shape[1] else np.zeros(0)
    w_center = np.broadcast_to(np.asarray(w_center, dtype=float), (data.W.shape[1],)).copy()
    return Design(int(rank), data.n_features, basis, rho, x_star,
                  baseline_nodes(data.L, data.R), w_center)


@dataclass(frozen=True)
class Params:
    lam: np.ndarray      # (K,)   lambda_k>0（展示时按降序标号）
    A: np.ndarray        # (P,K)  a_k^T a_k = 1
    C: np.ndarray        # (Q,K)  c_k^T G c_k = 1
    B: np.ndarray        # (q,K)  得分回归系数
    sigma2: float        # 测量误差方差
    alpha: np.ndarray    # (r,)   生存回归系数
    nu: np.ndarray       # (K,)   关联向量
    d: np.ndarray        # (M,)   基线跳跃 d_m>=0（参考点 x_star、w_center）

    def replace(self, **kwargs):
        return replace(self, **kwargs)

    def copy(self):
        return Params(*(np.array(getattr(self, f), dtype=float, copy=True)
                        if f != "sigma2" else float(self.sigma2)
                        for f in ("lam", "A", "C", "B", "sigma2", "alpha", "nu", "d")))

    def constraint_residual(self, design: Design):
        a = np.abs(np.sum(self.A ** 2, axis=0) - 1.0)
        c = np.abs(np.einsum("qk,qr,rk->k", self.C, design.G, self.C) - 1.0)
        return float(max(a.max(), c.max()))

    def validate(self, design: Design, problem=None, tol=1e-7):
        K, P, Q = design.rank, design.n_features, design.n_basis
        shapes = dict(lam=(K,), A=(P, K), C=(Q, K), nu=(K,), d=(design.nodes.size,))
        for name, shape in shapes.items():
            if np.shape(getattr(self, name)) != shape:
                raise ValueError(f"{name} 形状应为 {shape}")
        if self.B.shape != (design.x_star.size, K):
            raise ValueError("B 形状与协变量不符")
        if not np.isfinite(self.sigma2) or self.sigma2 <= 0:
            raise ValueError("sigma2 必须为正")
        if np.any(~np.isfinite(self.lam)) or np.any(self.lam <= 0):
            raise ValueError("需要 lambda_k > 0")
        if np.any(self.d < 0):
            raise ValueError("基线跳跃必须非负")
        if self.constraint_residual(design) > tol:
            raise ValueError("A 或 C 不满足单位范数约束")
        if problem is not None:
            if problem.r != self.alpha.size:
                raise ValueError("alpha 维数与 W 不符")
            mass = problem.window.astype(float) @ self.d
            if np.any(problem.finite & (mass <= 0)):
                raise ValueError("存在有限事件区间的基线总增量为 0（区间概率为 0）")


def relabel_by_scale(p: Params, design: Design):
    """按 lambda 降序重新标号，同步置换 lambda、A、C、B 的列与 nu。

    U 的先验为 N(0, I) 且 rho_k 全相等时，似然与惩罚在成分置换下不变，
    lambda_1>=...>=lambda_K 只是标号约定。用重新标号实现它，而不是把 lambda
    投影到有序锥：投影会在 lambda_j=lambda_k 处制造不是 MLE 的约束驻点。
    rho_k 不全相等时成分与各自的 rho_k 绑定，不置换。返回 (参数, 置换)。
    """
    identity = np.arange(p.lam.size)
    if not design.exchangeable:
        return p, identity
    order = np.argsort(-p.lam, kind="stable")
    if np.array_equal(order, identity):
        return p, identity
    return p.replace(lam=p.lam[order], A=p.A[:, order], C=p.C[:, order],
                     B=p.B[:, order], nu=p.nu[order]), order


def canonicalize_signs(p: Params) -> Params:
    """展示用符号代表：令每列 a_k 中绝对值最大分量为正。

    翻转第 k 个成分时同步翻转 B 的第 k 列与 nu_k（等价于 U_k -> -U_k，
    标准高斯先验对称），重构值与似然不变。只在拟合结束后调用。
    """
    sign = np.sign(p.A[np.argmax(np.abs(p.A), axis=0), np.arange(p.A.shape[1])])
    sign[sign == 0] = 1.0
    return p.replace(A=p.A * sign, B=p.B * sign, nu=p.nu * sign)


class Problem:
    """数据与设计的预计算：观测处基函数、删失节点掩码、按患者汇总的量等。"""

    def __init__(self, data: JointData, design: Design):
        if data.n_features != design.n_features:
            raise ValueError("特征数与设计不符")
        if data.W.shape[1] != design.w_center.size:
            raise ValueError("W 维数与 w_center 不符")
        self.data, self.design = data, design
        self.n, self.K = data.n, design.rank
        self.P, self.Q = design.n_features, design.n_basis
        self.q, self.r = data.X.shape[1], data.W.shape[1]
        self.M = design.nodes.size
        self.X = data.X
        self.W = data.W - design.w_center                   # w_i - w_center
        self.Xt = data.X - design.x_star                     # x_i - x_star
        self.subj, self.feat = data.obs_subject, data.obs_feature
        self.y = data.obs_value
        self.Bobs = design.basis.evaluate(data.obs_time)    # (N_Y, Q)
        self.N_i = np.bincount(self.subj, minlength=self.n)
        self.N_Y = int(self.y.size)
        self.y2 = float(self.y @ self.y)
        self.y2_i = np.bincount(self.subj, weights=self.y ** 2, minlength=self.n)
        self.set_intervals(data.L, data.R)

    def set_intervals(self, L, R):
        nodes = self.design.nodes
        self.L, self.R = np.asarray(L, float), np.asarray(R, float)
        self.finite = np.isfinite(self.R)
        # 精确事件：有限 R_i 与 L_i 相等（事件时间 T_i = L_i = R_i）。纯区间数据恒为 False。
        self.exact = self.finite & (self.R == self.L)
        self.before = nodes[None, :] <= self.L[:, None]                    # c_m <= L_i（精确事件含 T_i 所在节点）
        upper = np.where(self.finite, self.R, np.inf)
        interval_window = (nodes[None, :] > self.L[:, None]) & (nodes[None, :] <= upper[:, None])
        exact_window = nodes[None, :] == self.R[:, None]                   # 精确事件：恰为 T_i 所在节点
        self.window = np.where(self.exact[:, None], exact_window, interval_window) \
            & self.finite[:, None]                                         # L_i < c_m <= R_i
        end = np.where(self.finite, self.R, self.L)
        self.tail = nodes[None, :] > end[:, None]                          # 观察终点之后的网格节点
        if np.any(self.finite & ~self.window.any(axis=1)):
            raise ValueError("有限事件区间内没有基线节点")

    def per_subject(self, values):
        """按患者对 (N_Y, ...) 的观测量求和，返回 (n, ...)。"""
        values = np.asarray(values, dtype=float)
        # ``-1`` is ambiguous when N_Y == 0 (for example, a landmark
        # prediction subject with no measurements yet).  Preserve the
        # trailing width explicitly so an empty history contributes zeros.
        trailing_width = int(np.prod(values.shape[1:], dtype=int))
        flat = values.reshape(values.shape[0], trailing_width)
        out = np.empty((self.n, flat.shape[1]))
        for j in range(flat.shape[1]):
            out[:, j] = np.bincount(self.subj, weights=flat[:, j], minlength=self.n)
        return out.reshape((self.n,) + values.shape[1:])


@dataclass
class LongitudinalTerms:
    f: np.ndarray        # (N_Y,K) f_ok = b_o^T c_k
    t: np.ndarray        # (N_Y,K) t_ok = a_pk f_ok
    h: np.ndarray        # (N_Y,K) h_ok = lambda_k t_ok
    HtH: np.ndarray      # (n,K,K) H_i^T H_i
    Hty: np.ndarray      # (n,K)   H_i^T y_i


def longitudinal_terms(problem: Problem, p: Params) -> LongitudinalTerms:
    f = problem.Bobs @ p.C
    t = p.A[problem.feat] * f
    h = t * p.lam
    n, K = problem.n, problem.K
    HtH = np.empty((n, K, K))
    for k in range(K):
        for l in range(k, K):
            v = np.bincount(problem.subj, weights=h[:, k] * h[:, l], minlength=n)
            HtH[:, k, l] = v
            HtH[:, l, k] = v
    Hty = problem.per_subject(h * problem.y[:, None])
    return LongitudinalTerms(f, t, h, HtH, Hty)


def roughness_penalty(p: Params, design: Design):
    """P(C) = 0.5 sum_k rho_k c_k^T Omega c_k。"""
    return 0.5 * float(np.sum(design.rho * np.einsum("qk,qr,rk->k", p.C, design.Omega, p.C)))
