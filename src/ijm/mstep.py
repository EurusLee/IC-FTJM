"""M 步：在冻结的旧后验下最小化 F_s（推导稿式 Ffixed）。

生存部分有两种增广，由 survival 选择：
  'poisson'  推导稿的全节点泊松增广：U 与计数 N_im 都是缺失数据，d 有共同分母闭式解；
  'direct'   只把 U 当缺失数据，生存部分直接用区间概率 -sum_g w_ig log q_i(u_ig)。
两者都是有效的（G）EM，Fisher 恒等式都成立；'direct' 不额外插补计数（尤其是观察
终点之后的尾部计数），缺失信息更少，alpha、nu、d 收敛更快。

块顺序：
  步骤4 生存块：poisson 为剖面 Newton (alpha,nu) 并闭式消去 d；direct 为 (alpha,nu,log d) 的 L-BFGS；
  步骤5 得分回归 B（整块阻尼 Newton，精确 Hessian）；poisson 再闭式更新 d；
  步骤6 A 各列、C 各列（单位范数约束下的全局块极小）、正尺度 lambda、sigma2。
每块都对同一个 F_s 检查下降（GEM）。lambda 只约束为正；顺序由 fit 中的重新标号保证。
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import xlogy

from .estep import EStepCache, baseline_masses, survival_derivatives, survival_pieces
from .model import Params, Problem, longitudinal_terms, roughness_penalty
from .numerics import NumericalBoundaryError, logsumexp_rows, safe_exp, sphere_quadratic_min

SURVIVAL_MODES = ("poisson", "direct")


class FrozenObjective:
    """F_s(Theta)：旧后验节点、权重、ubar、Gamma（poisson 时还有计数期望）全部冻结。"""

    def __init__(self, problem: Problem, cache: EStepCache, survival: str = "poisson"):
        if survival not in SURVIVAL_MODES:
            raise ValueError(f"survival 只能为 {SURVIVAL_MODES}")
        self.problem, self.cache = problem, cache
        self.use_survival = cache.use_survival
        self.survival = survival
        with np.errstate(divide="ignore"):
            self.log_w = np.log(cache.weights)
        self.EN_total = cache.EN_total                       # (n,)
        self.EN_node = cache.EN.sum(axis=0)                  # (M,) sum_i E_s N_im
        self.N_total = float(self.EN_total.sum())

    # ---------------- 纵向部分 ----------------
    def scores(self, p: Params):
        z = self.problem.X @ p.B + self.cache.ubar                       # z_i
        Wm = z[:, :, None] * z[:, None, :] + self.cache.Gamma            # W_i
        return z, Wm

    def residual_ss(self, p: Params, terms=None, z=None, Wm=None):
        """R_Y = sum_{i,o} {y^2 - 2 y h^T z_i + h^T W_i h}（式 RYexpand），按患者精确汇总：
        R_Y = y^T y - 2 sum_i z_i^T H_i^T y_i + sum_i <W_i, H_i^T H_i>。"""
        pr = self.problem
        terms = terms or longitudinal_terms(pr, p)
        if z is None:
            z, Wm = self.scores(p)
        cross = float(np.sum(z * terms.Hty))
        quad = float(np.einsum("ikl,ikl->", Wm, terms.HtH))
        return pr.y2 - 2.0 * cross + quad

    # ---------------- 生存部分 ----------------
    def eta(self, p: Params):
        pr = self.problem
        fixed = pr.W @ p.alpha + pr.Xt @ p.B @ p.nu
        return fixed[:, None] + self.cache.U @ p.nu                      # (n,G)

    def log_risk_mean(self, p: Params):
        """log E_s r_i(U_i; Theta)，候选参数下重算，旧权重固定。"""
        return logsumexp_rows(self.log_w + self.eta(p))

    def count_linear(self, p: Params):
        """sum_{i,m} E_s{N_im eta_i}，式 (countlinear)。"""
        pr = self.problem
        fixed = pr.W @ p.alpha + pr.Xt @ p.B @ p.nu
        return float(fixed @ self.EN_total + np.sum(self.cache.ENU @ p.nu))

    def baseline_closed_form(self, p: Params):
        """式 (dratio)：d_m^+ = sum_i E_s N_im / sum_i E_s r_i（仅 poisson 增广）。"""
        log_den = logsumexp_rows(self.log_risk_mean(p)[None, :])[0]
        if not np.isfinite(log_den):
            raise NumericalBoundaryError("基线更新分母非有限")
        d = np.zeros(self.problem.M)
        positive = self.EN_node > 0
        d[positive] = safe_exp(np.log(self.EN_node[positive]) - log_den)
        return p.replace(d=d)

    def direct_pieces(self, p: Params):
        """direct 增广在各节点上的 log q、ds/deta、d^2s/deta^2 与 phi(D)。"""
        pr = self.problem
        h_left, delta = baseline_masses(pr, p.d)
        eta = self.eta(p)
        logq, A, log_d = survival_pieces(pr, eta, h_left, delta)
        s1, s2, _, phi = survival_derivatives(pr, A, log_d)
        return eta, logq, s1, s2, phi, delta

    def survival_value(self, p: Params):
        if not self.use_survival:
            return 0.0
        if self.survival == "direct":
            try:
                _, logq, *_ = self.direct_pieces(p)
            except NumericalBoundaryError:
                return np.inf
            w = self.cache.weights
            with np.errstate(invalid="ignore"):
                value = -float(np.sum(np.where(w > 0, w * logq, 0.0)))
            return value if np.isfinite(value) else np.inf
        log_r = self.log_risk_mean(p)
        if not np.all(np.isfinite(log_r)):
            return np.inf
        value = p.d.sum() * float(np.sum(np.exp(log_r))) - self.count_linear(p)
        log_d_terms = xlogy(self.EN_node, p.d)
        if np.any(np.isneginf(log_d_terms)):                     # 计数为正而跳跃为 0
            return np.inf
        return float(value - log_d_terms.sum())

    # ---------------- 总目标 ----------------
    def value(self, p: Params, terms=None):
        pr = self.problem
        rss = self.residual_ss(p, terms)
        value = 0.5 * pr.N_Y * np.log(p.sigma2) + 0.5 * rss / p.sigma2 + roughness_penalty(p, pr.design)
        if self.use_survival:
            try:
                value += self.survival_value(p)
            except NumericalBoundaryError:
                return np.inf
        return float(value)


# ======================================================================
def _accept(obj, log, label, before_p, candidate, extra=None, tol=1e-10):
    before = obj.value(before_p)
    try:
        after = obj.value(candidate)
    except NumericalBoundaryError as exc:
        log.append(dict(block=label, accepted=False, boundary=str(exc), F_before=before))
        return before_p
    accepted = bool(np.isfinite(after) and after <= before + tol * max(1.0, abs(before)))
    record = dict(block=label, F_before=before, F_after=after if accepted else before,
                  F_candidate=after, accepted=accepted)
    if extra:
        record.update(extra)
    log.append(record)
    return candidate if accepted else before_p


def survival_profile_block(obj: FrozenObjective, p: Params, log, maxiter=30, gtol=1e-8):
    """poisson：固定 B，在剖面目标 F_s|_{d=d+} 上对 (alpha,nu) 做阻尼 Newton（式 profileF--profilenu）。"""
    pr = obj.problem
    if obj.N_total <= 0:
        log.append(dict(block="survival_profile", accepted=False, message="无计数信息"))
        return p
    r_dim = pr.r
    shared = pr.Xt @ p.B                                                   # B^T x~_i
    feats = np.concatenate([np.broadcast_to(pr.W[:, None, :], obj.cache.U.shape[:2] + (r_dim,)),
                            shared[:, None, :] + obj.cache.U], axis=2)     # (n,G,r+K)
    count_vec = np.r_[pr.W.T @ obj.EN_total, shared.T @ obj.EN_total + obj.cache.ENU.sum(axis=0)]

    def evaluate(theta):
        cand = p.replace(alpha=theta[:r_dim], nu=theta[r_dim:])
        cand = obj.baseline_closed_form(cand)
        value = obj.value(cand)
        logits = (obj.log_w + feats @ theta).ravel()
        weights = np.exp(logits - logsumexp_rows(logits[None, :])[0])
        flat = feats.reshape(-1, feats.shape[-1])
        mean = weights @ flat
        grad = obj.N_total * mean - count_vec
        centered = flat - mean
        hess = obj.N_total * (centered * weights[:, None]).T @ centered
        return value, grad, hess, cand

    theta = np.r_[p.alpha, p.nu]
    start = obj.value(p)
    value, grad, hess, cand = evaluate(theta)
    iterations, message = 0, "达到迭代上限"
    for _ in range(maxiter):
        if np.max(np.abs(grad)) <= gtol * max(1.0, obj.N_total):
            message = "剖面梯度满足容差"
            break
        eig_min = np.linalg.eigvalsh(hess).min()
        ridge = max(0.0, 1e-10 * max(1.0, np.abs(hess).max()) - eig_min)  # 只修正方向
        direction = np.linalg.solve(hess + ridge * np.eye(theta.size), -grad)
        slope = float(grad @ direction)
        step, moved = 1.0, False
        for _ in range(40):
            try:
                t_val, t_grad, t_hess, t_cand = evaluate(theta + step * direction)
            except NumericalBoundaryError:
                t_val = np.inf
            if np.isfinite(t_val) and t_val <= value + 1e-4 * step * slope:
                theta, value, grad, hess, cand = theta + step * direction, t_val, t_grad, t_hess, t_cand
                moved = True
                break
            step *= 0.5
        if not moved:
            message = "线搜索失败，保留最后的下降点"
            break
        iterations += 1
    accepted = value <= start + 1e-10 * max(1.0, abs(start))
    log.append(dict(block="survival_profile", F_before=start, F_after=value if accepted else start,
                    accepted=bool(accepted), iterations=iterations, message=message,
                    profile_gradient=float(np.max(np.abs(grad)))))
    return cand if accepted else p


def survival_direct_block(obj: FrozenObjective, p: Params, log, maxiter=200):
    """direct：固定 B 与旧权重，对 (alpha, nu, log d) 联合最小化 -sum_ig w_ig log q_i(u_ig)。

    d_m=0 的坐标留在边界上（不参与优化，只在块日志中报告），其余用 log d 参数化。
    梯度：ds/deta = A - phi(D)；ds/dd_m = 1{c_m<=L} e^eta - 1{L<c_m<=R} phi(D)/Delta。
    """
    pr = obj.problem
    r, K = pr.r, pr.K
    w, U = obj.cache.weights, obj.cache.U
    shared = pr.Xt @ p.B
    free = p.d > 0
    finite = pr.finite

    def unpack(theta):
        d = p.d.copy()
        d[free] = np.exp(theta[r + K:])
        return p.replace(alpha=theta[:r], nu=theta[r:r + K], d=d)

    def fun(theta):
        cand = unpack(theta)
        zero = np.zeros_like(theta)
        try:
            h_left, delta = baseline_masses(pr, cand.d)
            eta = (pr.W @ cand.alpha + shared @ cand.nu)[:, None] + U @ cand.nu
            logq, A, log_d = survival_pieces(pr, eta, h_left, delta)
            s1, _, _, phi = survival_derivatives(pr, A, log_d)
            risk = safe_exp(eta)
        except NumericalBoundaryError:
            return np.inf, zero
        with np.errstate(invalid="ignore"):
            value = -float(np.sum(np.where(w > 0, w * logq, 0.0)))
        if not np.isfinite(value):
            return np.inf, zero
        ws1 = w * s1
        es1 = ws1.sum(axis=1)
        g_alpha = pr.W.T @ es1
        g_nu = shared.T @ es1 + np.einsum("ig,igk->k", ws1, U)
        r_mean = np.sum(w * risk, axis=1)
        phi_mean = np.sum(w * phi, axis=1)
        safe_delta = np.where(finite, delta, 1.0)
        g_d = pr.before.T @ r_mean - pr.window.T @ np.where(finite, phi_mean / safe_delta, 0.0)
        return value, np.r_[g_alpha, g_nu, (g_d * cand.d)[free]]

    theta0 = np.r_[p.alpha, p.nu, np.log(p.d[free])]
    res = minimize(fun, theta0, jac=True, method="L-BFGS-B",
                   options=dict(maxiter=maxiter, maxcor=20, ftol=1e-15, gtol=1e-9))
    extra = dict(iterations=int(res.nit), message=str(res.message),
                 zero_jumps=np.flatnonzero(~free).tolist())
    return _accept(obj, log, "survival_direct", p, unpack(res.x), extra)


def score_coef_block(obj: FrozenObjective, p: Params, log, maxiter=20, gtol=1e-9):
    """B 的整块阻尼 Newton：梯度式 (gradB)，Hessian 式 (hessB)。"""
    pr = obj.problem
    terms = longitudinal_terms(pr, p)                       # H_i 与 B 无关，块内固定
    q, K = pr.q, pr.K
    hess_long = np.einsum("ikl,ia,ib->kalb", terms.HtH, pr.X, pr.X).reshape(K * q, K * q) / p.sigma2

    def grad_hess(cur):
        z, _ = obj.scores(cur)
        S = np.einsum("ikl,il->ik", terms.HtH, z) - terms.Hty                # sum_o h_o (h_o^T z - y_o)
        grad = pr.X.T @ S / cur.sigma2
        hess = hess_long.copy()
        if obj.use_survival:
            if obj.survival == "poisson":
                jbar = cur.d.sum() * np.exp(obj.log_risk_mean(cur))       # H_0(c_M) E_s r_i
                g1, g2 = jbar - obj.EN_total, jbar
            else:
                _, _, s1, s2, _, _ = obj.direct_pieces(cur)
                w = obj.cache.weights
                g1, g2 = np.sum(w * s1, axis=1), np.sum(w * s2, axis=1)
            grad = grad + np.outer(pr.Xt.T @ g1, cur.nu)
            hess += np.kron(np.outer(cur.nu, cur.nu), (pr.Xt * g2[:, None]).T @ pr.Xt)
        return grad, hess

    start_p, cur = p, p
    value = obj.value(cur, terms)
    iterations = 0
    for _ in range(maxiter):
        grad, hess = grad_hess(cur)
        gvec = grad.T.ravel()                                              # vec 按列堆叠
        if np.max(np.abs(gvec)) <= gtol * max(1.0, abs(value)):
            break
        eig_min = np.linalg.eigvalsh(hess).min()
        ridge = max(0.0, 1e-12 * max(1.0, np.abs(hess).max()) - eig_min)
        step_vec = np.linalg.solve(hess + ridge * np.eye(gvec.size), -gvec)
        step_mat = step_vec.reshape(K, q).T
        slope = float(gvec @ step_vec)
        t, moved = 1.0, False
        for _ in range(40):
            trial = cur.replace(B=cur.B + t * step_mat)
            t_val = obj.value(trial, terms)
            if np.isfinite(t_val) and t_val <= value + 1e-4 * t * slope:
                cur, value, moved = trial, t_val, True
                break
            t *= 0.5
        if not moved:
            break
        iterations += 1
    return _accept(obj, log, "score_coef_B", start_p, cur, dict(iterations=iterations))


def _transfer(obj, p, k):
    """块 k 的 T_iok（式 crossres）与相关量；不展开 (N_Y,K,K) 的 W_i。"""
    pr = obj.problem
    terms = longitudinal_terms(pr, p)
    z, Wm = obj.scores(p)
    Wk = Wm[:, :, k][pr.subj]                                             # (N,K) W_i[:,k]
    wkk = Wk[:, k]
    hW = np.sum(terms.h * Wk, axis=1)
    T = pr.y * z[pr.subj, k] - hW + terms.h[:, k] * wkk
    return terms, wkk, T


def loading_block(obj, p, k, log):
    """a_k：在 a_k^T a_k=1 上全局极小化条件二次目标（梯度式 gradAnew）。"""
    pr = obj.problem
    terms, wkk, T = _transfer(obj, p, k)
    lam = p.lam[k]
    diag = np.bincount(pr.feat, weights=lam ** 2 * terms.f[:, k] ** 2 * wkk, minlength=pr.P) / p.sigma2
    lin = np.bincount(pr.feat, weights=lam * terms.f[:, k] * T, minlength=pr.P) / p.sigma2
    a = sphere_quadratic_min(np.diag(diag), lin)
    A = p.A.copy()
    A[:, k] = a
    return _accept(obj, log, f"A[{k}]", p, p.replace(A=A))


def spline_block(obj, p, k, log):
    """c_k：在 c_k^T G c_k=1 上全局极小化 0.5 c^T(M_kk+rho Omega)c - h_k^T c（附录 A）。"""
    pr, design = obj.problem, obj.problem.design
    terms, wkk, T = _transfer(obj, p, k)
    g = p.lam[k] * p.A[pr.feat, k]                                        # g_ipk
    M = (pr.Bobs * (g ** 2 * wkk)[:, None]).T @ pr.Bobs / p.sigma2 + design.rho[k] * design.Omega
    h = pr.Bobs.T @ (g * T) / p.sigma2
    R = np.linalg.cholesky(design.G).T                                    # G = R^T R（Gram 白化）
    Rinv = np.linalg.inv(R)
    x = sphere_quadratic_min(Rinv.T @ M @ Rinv, Rinv.T @ h)
    C = p.C.copy()
    C[:, k] = Rinv @ x
    return _accept(obj, log, f"C[{k}]", p, p.replace(C=C))


def scale_block(obj, p, log, iterations=5000):
    """正尺度二次问题（式 gradlambda）：min 0.5 l^T M l - h^T l，l >= 0。

    不再加有序约束（见 model.relabel_by_scale）。M = sum_i (T_i^T T_i) o W_i / sigma2
    为两个半正定阵的 Hadamard 积之和；无约束解全为正时直接取闭式解，否则用
    FISTA 加非负投影。
    """
    pr = obj.problem
    terms = longitudinal_terms(pr, p)
    z, Wm = obj.scores(p)
    outer = np.outer(p.lam, p.lam)
    M = np.einsum("ikl,ikl->kl", terms.HtH, Wm) / outer / p.sigma2       # sum_o t t^T o W
    h = np.sum(z * terms.Hty, axis=0) / p.lam / p.sigma2                 # sum_o y t z
    M = 0.5 * (M + M.T)
    x = None
    try:
        np.linalg.cholesky(M)
        x = np.linalg.solve(M, h)
        if np.any(x <= 0):
            x = None
    except np.linalg.LinAlgError:
        x = None
    if x is None:
        step = 1.0 / max(np.linalg.eigvalsh(M).max(), 1e-300)
        x = y_ = np.maximum(p.lam.copy(), 0.0)
        t = 1.0
        for _ in range(iterations):
            x_new = np.maximum(y_ - step * (M @ y_ - h), 0.0)
            t_new = 0.5 * (1 + np.sqrt(1 + 4 * t * t))
            y_ = x_new + (t - 1) / t_new * (x_new - x)
            if np.max(np.abs(x_new - x)) <= 1e-13 * max(1.0, np.abs(x).max()):
                x = x_new
                break
            x, t = x_new, t_new
    if np.any(x <= 0):
        log.append(dict(block="lambda", accepted=False,
                        boundary="尺度 QP 落在某个 lambda_k=0 的边界上：成分塌缩，保留原值"))
        return p
    return _accept(obj, log, "lambda", p, p.replace(lam=x))


def variance_block(obj, p, log):
    """式 (sigmaupdate)：sigma2 = R_Y / N_Y。"""
    rss = obj.residual_ss(p)
    if obj.problem.N_Y == 0:
        log.append(dict(block="sigma2", accepted=False, message="N_Y=0，方差无数据可估"))
        return p
    if rss <= 0:
        log.append(dict(block="sigma2", accepted=False, boundary="R_Y=0：方差趋零边界"))
        return p
    return _accept(obj, log, "sigma2", p, p.replace(sigma2=rss / obj.problem.N_Y))


def baseline_block(obj, p, log):
    return _accept(obj, log, "baseline_d", p, obj.baseline_closed_form(p))


def m_step(problem: Problem, p: Params, cache: EStepCache, *, sweeps=1, newton_maxiter=30,
           survival="poisson", survival_maxiter=200):
    """一次（或若干次）分块下降扫描；返回新参数与块日志。"""
    obj = FrozenObjective(problem, cache, survival)
    log = []
    start = obj.value(p)
    for sweep in range(sweeps):
        if cache.use_survival:
            if survival == "poisson":
                p = survival_profile_block(obj, p, log, maxiter=newton_maxiter)
            else:
                p = survival_direct_block(obj, p, log, maxiter=survival_maxiter)
        p = score_coef_block(obj, p, log, maxiter=newton_maxiter)
        if cache.use_survival and survival == "poisson":
            p = baseline_block(obj, p, log)
        for k in range(problem.K):
            p = loading_block(obj, p, k, log)
        for k in range(problem.K):
            p = spline_block(obj, p, k, log)
        p = scale_block(obj, p, log)
        p = variance_block(obj, p, log)
    end = obj.value(p)
    if end > start + 1e-8 * max(1.0, abs(start)):
        raise RuntimeError("M 步未能使冻结目标 F_s 下降")
    return p, dict(F_before=start, F_after=end, blocks=log,
                   constraint_residual=p.constraint_residual(problem.design))
