"""外层迭代（推导稿第 7.1 节步骤2--8）。

每轮：在 Theta^(s) 做 E 步（同时得到 J_obs 与观测梯度）-> 冻结后验 -> 分块 M 步
-> PX 约化（可选）-> 按 lambda 重新标号。收敛判据使用约束驻点残差，而不是目标
是否变平：EM 在缺失信息比例高时线性收敛很慢，目标曲线会先于参数变平。
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
import json
from pathlib import Path
import time
import warnings

import numpy as np

from .data import JointData
from .estep import e_step
from .gradient import observed_gradient, stationarity_residual
from .initialize import initialize
from .model import Params, Problem, canonicalize_signs, make_design, relabel_by_scale
from .mstep import SURVIVAL_MODES, m_step
from .px import px_reduce


@dataclass
class FitConfig:
    max_iter: int = 500
    method: str = "quadrature"          # 或 'importance'
    center: str = "auxiliary"           # 或 'adaptive'
    order: int | None = None            # 每维 Gauss--Hermite 阶数
    mc_samples: int = 2000
    seed: int = 2024
    sweeps: int = 1                     # 每轮 M 步扫描次数（1 = GEM）
    newton_maxiter: int = 30
    survival_block: str = "direct"      # 'direct'（仅 U 缺失）或 'poisson'（推导稿全节点泊松增广）
    survival_maxiter: int = 200         # direct 生存块 L-BFGS 的迭代上限
    px: bool = True                     # 每轮 M 步后做 PX 约化（尺度）
    px_mean: bool = True                # PX 同时扩展均值（加速 B）
    relabel: bool = True                # 按 lambda 降序重新标号（代替有序投影）
    init_iterations: int = 30           # 仅纵向预热轮数
    tol_stationarity: float = 1e-4      # 每位患者的约束驻点残差
    tol_objective: float = 1e-9         # 相对目标变化（仅与驻点判据联合使用）
    objective_increase_tol: float = 1e-7
    on_increase: str = "warn"           # 'warn' 或 'stop'
    verbose: bool = False
    trace_path: str | None = None
    record_parameters: bool = True

    def __post_init__(self):
        if self.survival_block not in SURVIVAL_MODES:
            raise ValueError(f"survival_block 只能为 {SURVIVAL_MODES}")

    def integration(self, iteration):
        out = dict(method=self.method, center=self.center, order=self.order,
                   mc_samples=self.mc_samples)
        if self.method == "importance":
            out["rng"] = self.seed + 104729 * iteration
        return out


@dataclass
class FitResult:
    params: Params
    status: str
    history: list = field(default_factory=list)
    problem: Problem | None = None

    def summary(self):
        last = self.history[-1]
        return (f"状态 {self.status}；迭代 {last['iteration']}；J_obs {last['objective']:.6f}；"
                f"驻点残差/人 {last['stationarity']['max']:.3e}")


def fit(problem: Problem, initial: Params | None = None, config: FitConfig | None = None) -> FitResult:
    config = config or FitConfig()
    if initial is None:
        p = initialize(problem, longitudinal_iterations=config.init_iterations, verbose=config.verbose,
                       px=config.px, px_mean=config.px_mean, relabel=config.relabel)
    else:
        p = initial
    if config.relabel:
        p, _ = relabel_by_scale(p, problem.design)
    p.validate(problem.design, problem)
    if not problem.design.exchangeable and config.relabel:
        warnings.warn("rho_k 不全相等：成分与各自的 rho_k 绑定，不做重新标号，lambda 不保证降序")
    if np.any(p.d == 0):
        warnings.warn("初值含零基线跳跃：零坐标在 EM 中留在边界上（推导稿 6.1 节）")
    history, status = [], "max_iterations"
    previous = None
    started = time.perf_counter()
    def emit(event):
        if config.trace_path:
            path = Path(config.trace_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('a', encoding='utf-8') as handle:
                handle.write(json.dumps(event, ensure_ascii=False, default=lambda v: v.tolist() if isinstance(v, np.ndarray) else v.item()) + '\n')
    for it in range(config.max_iter + 1):
        tic = time.perf_counter()
        cache = e_step(problem, p, **config.integration(it))
        grad = observed_gradient(problem, p, cache)
        stat = stationarity_residual(problem, p, grad)
        record = dict(iteration=it, objective=cache.objective, stationarity=stat,
                      min_ess_fraction=float(cache.ess_fraction.min()),
                      zero_jumps=np.flatnonzero(p.d == 0).tolist(),
                      alpha=p.alpha.tolist(), nu=p.nu.tolist(), lam=p.lam.tolist(),
                      sigma2=p.sigma2)
        record['elapsed'] = time.perf_counter() - started
        if config.record_parameters:
            record['parameters'] = {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in asdict(p).items()}
        emit(dict(event='iteration', **record))
        if previous is not None:
            change = previous["objective"] - cache.objective
            record["objective_drop"] = change
            if change < -config.objective_increase_tol * max(1.0, abs(cache.objective)):
                msg = (f"第 {it} 轮观测目标上升 {-change:.3e}：检查积分精度"
                       "（提高 order 或 mc_samples，或改用 center='adaptive'）")
                record["warning"] = msg
                if config.on_increase == "stop":
                    history.append(record)
                    status = "objective_increase"
                    break
                warnings.warn(msg)
        history.append(record)
        if config.verbose:
            print(f"iter {it:4d}  J_obs {cache.objective:.8f}  "
                  f"stat/n {stat['max']:.3e}  ESS_min {record['min_ess_fraction']:.2f}  "
                  f"lambda {np.round(p.lam, 4)}")
        small_change = previous is not None and abs(previous["objective"] - cache.objective) \
            <= config.tol_objective * max(1.0, abs(cache.objective))
        if stat["max"] <= config.tol_stationarity and (small_change or previous is None):
            status = "converged"
            break
        if it == config.max_iter:
            break
        p_new, report = m_step(problem, p, cache, sweeps=config.sweeps,
                               newton_maxiter=config.newton_maxiter,
                               survival=config.survival_block,
                               survival_maxiter=config.survival_maxiter)
        px_info, perm = None, None
        if config.px:
            p_new, px_info = px_reduce(problem, p_new, cache, mean=config.px_mean)
        if config.relabel:
            p_new, order = relabel_by_scale(p_new, problem.design)
            if not np.array_equal(order, np.arange(order.size)):
                perm = order.tolist()          # 新第 j 成分 = 旧第 perm[j] 成分
        record["m_step"] = dict(F_before=report["F_before"], F_after=report["F_after"],
                                boundaries=[b for b in report["blocks"] if "boundary" in b],
                                px=px_info, relabel=perm,
                                seconds=time.perf_counter() - tic)
        previous, p = record, p_new
        record['m_step']['blocks'] = report['blocks']
        emit(dict(event='m_step', iteration=it, **record['m_step']))
    emit(dict(event='finished', status=status, elapsed=time.perf_counter()-started))
    return FitResult(p, status, history, problem)


def fit_joint_model(data: JointData, rank: int, tau: float, interior_knots=(), rho=0.0,
                    x_star=None, w_center="mean", initial: Params | None = None,
                    config: FitConfig | None = None, canonical_signs=True) -> FitResult:
    """便捷入口：构造设计与预计算，拟合，最后统一符号代表。"""
    design = make_design(data, rank, tau, interior_knots, rho, x_star, w_center)
    problem = Problem(data, design)
    result = fit(problem, initial, config)
    if canonical_signs:
        result.params = canonicalize_signs(result.params)
    return result
