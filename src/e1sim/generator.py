"""数据生成器（计划 2.2 节；覆盖全部 24 个场景）。

种子
- 训练 SeedSequence([20261017, n, r])，测试 [20261017, 500, r]，标定核对 [20261017, 100000, 0]。
- 每类随机量用固定子流（config.STREAMS），同一 r 下各场景的 X、U、单位指数 E、出席均匀数、
  保留均匀数、噪声正态数完全相同；P、K 较小的场景取同一数组的前若干列，访视网格按 G10 槽映射。
  因此场景间的差异只来自设定本身，可做配对比较。

生成
1. x1~U(0,1)，x2~Beta(2.5,1.25)，X=(1,x1,x2)，W=(x1,x2)；V1 另加 s~N(0,1)（只进 X）、b~Bern(0.5)（只进 W）。
2. U~N(0,I_K)，Z=B^T x+U。
3. 事件时间：静态 PH 为 T=E/{h0 exp(eta)}，eta=alpha^T(w-w_ref)+nu^T(B^T(x-x_ref)+u)；
   M1 在 [0,1] 的 4001 点网格上数值反演 H(T)=E，t>1 时 c(t)=c(1)。
4. 访视：计划时间（IRR 加 U(-0.03,0.03) 抖动），每次独立以出席率出席（M2 为 expit{logit .85+0.7u1}）。
   L=T 之前最后一次出席的访视（无则 0），R=T 之后（含）首次出席的访视（无则 inf）。
5. 纵向：出席且 t<=L 的访视，每个特征独立以 0.90 保留；y=sum_k lam_k a_pk phi_k(t) Z_ik + 噪声。
   full=True 时另给出不截断的完整测量（出席访视全部保留，供 T-full 与测试集诊断），拟合不得使用。
"""
from __future__ import annotations

from dataclasses import dataclass, field
import warnings

import numpy as np
from scipy.special import expit, logit

from ijm.data import build_joint_data, JointData
from ijm.spline import BSplineBasis
from .config import (DATA_SEED, STREAMS, U_MAX_K, SLOTS, P_BASE_MAX, P_MAX,
                     M2_SLOPE, T5_DF, slot_index)
from .truth import prefix_A

M1_GRID = 4001


def stream(entropy, name):
    return np.random.default_rng(np.random.SeedSequence(entropy, spawn_key=(STREAMS[name],)))


# ----------------------------------------------------------------------
@dataclass
class ScenarioTruth:
    """解析后的场景真值（生成与评价共用）。"""
    s: dict
    lam: np.ndarray
    A: np.ndarray
    C: np.ndarray
    B: np.ndarray
    nu: np.ndarray
    alpha: np.ndarray
    sigma2: float
    basis: BSplineBasis
    x_ref: np.ndarray
    w_ref: np.ndarray
    h0: float
    sigma_p2: np.ndarray | None = None
    c_fun: object = None            # M1 的 c(t)
    extra: dict = field(default_factory=dict)

    @property
    def K(self):
        return self.lam.size


def scenario_truth(s: dict, truth: dict, h0: float | None) -> ScenarioTruth:
    fam = truth[s["family"]]
    K, P = s["K"], s["P"]
    if s["family"] == "main":
        A = prefix_A(np.asarray(fam["A"]), P)
    else:
        A = np.asarray(fam["A"])
        assert A.shape == (P, K), (A.shape, P, K)
    if s["name"] == "IRR":
        C = np.asarray(truth["IRR"]["C"])
        basis = BSplineBasis(truth["IRR"]["tau"], truth["IRR"]["interior_knots"])
    else:
        C = np.asarray(fam["C"])
        basis = BSplineBasis(fam["tau"], fam["interior_knots"])
    if s["covariates"] == "V1":
        B = np.asarray(truth["V1"]["B"])
        x_ref, w_ref = np.asarray(truth["V1"]["x_ref"]), np.asarray(truth["V1"]["w_ref"])
    else:
        B = np.asarray(fam["B"])
        x_ref, w_ref = np.asarray(truth["meta"]["x_ref"]), np.asarray(truth["meta"]["w_ref"])
    nu = s["gamma"] * np.asarray(fam["nu0"], float)
    sigma_p2 = np.asarray(truth["M3a"]["sigma_p2"])[:P] if s["noise"] == "hetero" else None
    c_fun = None
    if s["association"] == "timevarying":
        mean_phi1 = truth["M1"]["mean_phi1"]
        c1 = C[:, 0].copy()

        def c_fun(t, _b=basis, _c=c1, _m=mean_phi1):
            t = np.asarray(t, float)
            v = (_b.evaluate(np.clip(np.atleast_1d(t), 0, 1.0)) @ _c) / _m
            return v.reshape(t.shape)
    return ScenarioTruth(s, np.asarray(s["lam"], float), A, C, B, nu, np.asarray(s["alpha"], float),
                         float(s["sigma2"]), basis, x_ref, w_ref, h0 if h0 is None else float(h0),
                         sigma_p2, c_fun)


# ----------------------------------------------------------------------
def draw_subjects(st: ScenarioTruth, n: int, entropy):
    """协变量、随机效应与单位指数（与 h0 无关，可在标定前抽取）。"""
    s = st.s
    rx = stream(entropy, "x")
    x1 = rx.uniform(0.0, 1.0, n)
    x2 = rx.beta(2.5, 1.25, n)
    X = np.column_stack([np.ones(n), x1, x2])
    W = np.column_stack([x1, x2])
    if s["covariates"] == "V1":
        rv = stream(entropy, "v1")
        sv = rv.standard_normal(n)
        bv = (rv.uniform(size=n) < 0.5).astype(float)
        X = np.column_stack([X, sv])
        W = np.column_stack([W, bv])
    U = stream(entropy, "u").standard_normal((n, U_MAX_K))[:, :st.K]
    E = stream(entropy, "event").exponential(1.0, n)
    return dict(X=X, W=W, U=U, Z=X @ st.B + U, E=E)


def linear_parts(st: ScenarioTruth, X, W, U):
    """a=alpha^T(w-w_ref)（固定部分）、b=nu^T(B^T(x-x_ref)+u)（得分部分）。"""
    a = (W - st.w_ref) @ st.alpha
    b = ((X - st.x_ref) @ st.B + U) @ st.nu
    return a, b


def m1_integral(st: ScenarioTruth, b, t_grid):
    """I(t;b)=int_0^t exp(b c(s)) ds 在 t_grid 上（梯形，网格足够细），返回 (len(b), len(t_grid))。"""
    c = st.c_fun(t_grid)
    vals = np.exp(np.outer(b, c))
    dt = np.diff(t_grid)
    return np.concatenate([np.zeros((b.size, 1)), np.cumsum(0.5 * (vals[:, 1:] + vals[:, :-1]) * dt, axis=1)], axis=1)


def event_times(st: ScenarioTruth, X, W, U, E, chunk=5000):
    a, b = linear_parts(st, X, W, U)
    if st.s["association"] == "static":
        return E / (st.h0 * np.exp(a + b))
    grid = np.linspace(0.0, 1.0, M1_GRID)
    c1 = float(st.c_fun(1.0))
    T = np.empty_like(E)
    for lo in range(0, E.size, chunk):
        sl = slice(lo, lo + chunk)
        target = E[sl] / (st.h0 * np.exp(a[sl]))                 # 需 I(T;b)=target
        I = m1_integral(st, b[sl], grid)
        idx = np.minimum((I < target[:, None]).sum(axis=1), grid.size - 1)
        beyond = target > I[:, -1]
        j = np.maximum(idx, 1)
        rows = np.arange(j.size)
        i0, i1 = I[rows, j - 1], I[rows, j]
        frac = np.where(i1 > i0, (target - i0) / (i1 - i0), 0.0)
        t_in = grid[j - 1] + frac * (grid[j] - grid[j - 1])
        t_out = 1.0 + (target - I[:, -1]) / np.exp(b[sl] * c1)
        T[sl] = np.where(beyond, t_out, t_in)
    return T


def visits(st: ScenarioTruth, n, entropy, U):
    s = st.s
    planned = np.asarray(s["grid_times"], float)
    slots = slot_index(planned)
    times = np.broadcast_to(planned, (n, planned.size)).copy()
    if s["jitter"] > 0:
        jit = stream(entropy, "jitter").uniform(-s["jitter"], s["jitter"], (n, SLOTS))
        times = times + jit[:, slots]
    u_att = stream(entropy, "attend").uniform(size=(n, SLOTS))[:, slots]
    if s["attendance_model"] == "u1":
        p = expit(logit(s["attendance"]) + M2_SLOPE * U[:, 0])
        attend = u_att < p[:, None]
    else:
        attend = u_att < s["attendance"]
    return times, attend, slots


def intervals(T, times, attend):
    before = attend & (times < T[:, None])
    after = attend & (times >= T[:, None])
    L = np.where(before, times, 0.0).max(axis=1)
    R = np.where(after, times, np.inf).min(axis=1)
    return L, R


def survival_and_visits(st, n, entropy):
    sub = draw_subjects(st, n, entropy)
    T = event_times(st, sub["X"], sub["W"], sub["U"], sub["E"])
    times, attend, slots = visits(st, n, entropy, sub["U"])
    L, R = intervals(T, times, attend)
    sub.update(T=T, times=times, attend=attend, slots=slots, L=L, R=R)
    return sub


def longitudinal(st, sub, entropy, *, truncate=True):
    s = st.s
    n, P = sub["X"].shape[0], s["P"]
    times, attend, slots = sub["times"], sub["attend"], sub["slots"]
    m = times.shape[1]
    phi = st.basis.evaluate(np.clip(times.ravel(), 0, st.basis.tau)).reshape(n, m, -1) @ st.C   # (n,m,K)
    M = phi * st.lam * sub["Z"][:, None, :]
    signal = M @ st.A.T                                                       # (n,m,P)
    if P > P_MAX:
        raise ValueError(f"P={P} exceeds the frozen generator maximum P_MAX={P_MAX}")
    # Preserve the historical first-300 streams exactly. Added features use
    # independent extension streams, so registering P500 cannot alter C0.
    keep = min(P, P_BASE_MAX)
    retain_base = stream(entropy, "retain").uniform(size=(n, SLOTS, P_BASE_MAX))[:, slots, :keep]
    zeta_base = stream(entropy, "noise").standard_normal((n, SLOTS, P_BASE_MAX))[:, slots, :keep]
    if P > P_BASE_MAX:
        extra = P - P_BASE_MAX
        retain_extra = stream(entropy, "retain_extra").uniform(size=(n, SLOTS, extra))[:, slots, :]
        zeta_extra = stream(entropy, "noise_extra").standard_normal((n, SLOTS, extra))[:, slots, :]
        retain_draw = np.concatenate([retain_base, retain_extra], axis=2)
        zeta = np.concatenate([zeta_base, zeta_extra], axis=2)
    else:
        retain_draw, zeta = retain_base, zeta_base
    retain = retain_draw < s["retention"]
    if s["noise"] == "gauss":
        eps = np.sqrt(st.sigma2) * zeta
    elif s["noise"] == "hetero":
        eps = np.sqrt(st.sigma_p2)[None, None, :] * zeta
    elif s["noise"] == "t5":
        chi_base = stream(entropy, "t5").chisquare(T5_DF, (n, SLOTS, P_BASE_MAX))[:, slots, :keep]
        if P > P_BASE_MAX:
            chi_extra = stream(entropy, "t5_extra").chisquare(
                T5_DF, (n, SLOTS, P-P_BASE_MAX))[:, slots, :]
            chi = np.concatenate([chi_base, chi_extra], axis=2)
        else:
            chi = chi_base
        eps = np.sqrt(st.sigma2) * zeta / np.sqrt(chi / T5_DF) / np.sqrt(T5_DF / (T5_DF - 2))
    else:
        raise ValueError(s["noise"])
    keep_visit = attend & (times <= sub["L"][:, None]) if truncate else attend
    mask = keep_visit[:, :, None] & retain
    i, j, p = np.nonzero(mask)
    return dict(subject=i, feature=p, time=times[i, j], value=(signal + eps)[i, j, p],
                signal=signal[i, j, p], slot=j)


@dataclass
class Dataset:
    data: JointData
    st: ScenarioTruth
    sub: dict
    full: dict | None
    entropy: tuple


def generate(st: ScenarioTruth, n: int, r: int, *, test=False, full=False) -> Dataset:
    if st.h0 is None:
        raise ValueError("先标定 h0")
    entropy = (DATA_SEED, n, r)
    sub = survival_and_visits(st, n, entropy)
    obs = longitudinal(st, sub, entropy, truncate=True)
    names = [f"Y{p + 1}" for p in range(st.s["P"])]
    data = build_joint_data(range(n), sub["X"], sub["W"], sub["L"], sub["R"], obs["subject"],
                            [names[p] for p in obs["feature"]], obs["time"], obs["value"],
                            feature_names=names, measurement_rule="error")
    sub["obs"] = obs
    fullobs = longitudinal(st, sub, entropy, truncate=False) if (full or test) else None
    return Dataset(data, st, sub, fullobs, entropy)
