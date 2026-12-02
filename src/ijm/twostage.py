"""Longitudinal-only PX-EM followed by fixed-score interval PH."""
from dataclasses import asdict
import json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from .model import Problem, make_design, relabel_by_scale
from .initialize import initialize
from .estep import e_step, survival_pieces, survival_derivatives
from .gradient import observed_gradient, stationarity_residual
from .mstep import m_step
from .px import px_reduce
from .fit import FitResult


def interval_objective(pr, V, theta):
    """Average negative log likelihood; nonnegative baseline in native scale."""
    beta, d = theta[:V.shape[1]], theta[V.shape[1]:]
    hl = pr.before @ d
    delta = pr.window @ d
    if np.any(delta[pr.finite] <= 0):
        return np.inf, np.zeros_like(theta)
    eta = V @ beta
    logq, A, logD = survival_pieces(pr, eta[:, None], hl, delta)
    s1, _, _, phi = survival_derivatives(pr, A, logD)
    risk = np.exp(eta)
    gd = pr.before.T @ risk - pr.window.T @ (phi[:, 0] / np.where(pr.finite, delta, 1.))
    return -float(logq.sum())/pr.n, np.r_[V.T @ s1[:, 0], gd]/pr.n


def fit_two_stage(data, rank, tau, interior_knots, rho, config, stage2_maxiter=2000):
    pr = Problem(data, make_design(data, rank, tau, interior_knots, rho))
    p = initialize(pr, longitudinal_iterations=config.init_iterations)
    history = []
    status1 = 'max_iterations'
    trace = Path(config.trace_path) if config.trace_path else None
    for it in range(config.max_iter + 1):
        cache = e_step(pr, p, use_survival=False)
        stat = stationarity_residual(pr, p, observed_gradient(pr, p, cache))
        rec = dict(iteration=it, objective=cache.objective, stationarity=stat)
        small = bool(history) and abs(history[-1]['objective']-cache.objective) <= config.tol_objective*max(1., abs(cache.objective))
        if history and cache.objective > history[-1]['objective'] + config.objective_increase_tol*max(1., abs(cache.objective)):
            rec['warning'] = 'longitudinal_objective_increase'
        history.append(rec)
        if trace:
            with trace.open('a', encoding='utf-8') as f:
                f.write(json.dumps(dict(stage=1, **rec))+'\n')
        if config.verbose:
            print('stage1', it, 'objective', cache.objective, 'stationarity', stat['max'], flush=True)
        if small and stat['max'] <= config.tol_stationarity:
            status1 = 'converged'
            break
        if it == config.max_iter:
            break
        p, _ = m_step(pr, p, cache)
        p, _ = px_reduce(pr, p, cache, mean=True)
        p, _ = relabel_by_scale(p, pr.design)
    # Frozen first-stage posterior: no event outcomes enter this calculation.
    cache = e_step(pr, p, use_survival=False)
    zhat = pr.X @ p.B + cache.ubar
    V = np.column_stack((pr.W, zhat-pr.design.x_star@p.B))
    q = V.shape[1]
    theta0 = np.r_[np.zeros(q), np.log(p.d)]
    def unpack(t):
        return np.r_[t[:q], np.exp(t[q:])]
    def transformed(t):
        native = unpack(t)
        value, gradient = interval_objective(pr, V, native)
        return value, np.r_[gradient[:q], gradient[q:]*native[q:]]
    stage2_history = []
    def callback(t):
        theta = unpack(t)
        obj, grad = interval_objective(pr, V, theta)
        projected = theta-np.r_[theta[:q]-grad[:q], np.maximum(theta[q:]-grad[q:], 0)]
        record = dict(iteration=len(stage2_history), objective=obj, projected_gradient=float(np.max(np.abs(projected))))
        stage2_history.append(record)
        if trace:
            with trace.open('a', encoding='utf-8') as f:
                f.write(json.dumps(dict(stage=2, **record))+'\n')
    opt = minimize(transformed, theta0, jac=True,
                   method='L-BFGS-B',
                   callback=callback, options=dict(maxiter=stage2_maxiter, ftol=1e-13, gtol=1e-7, maxls=50))
    theta = unpack(opt.x)
    obj, grad = interval_objective(pr, V, theta)
    pg = theta-np.r_[theta[:q]-grad[:q], np.maximum(theta[q:]-grad[q:], 0)]
    residual = float(np.max(np.abs(pg)))
    status2 = 'converged' if np.isfinite(obj) and residual <= config.tol_stationarity else 'not_converged'
    if not np.isfinite(obj) or not np.all(np.isfinite(opt.x)):
        raise RuntimeError('Nonfinite stage-two fit')
    p = p.replace(alpha=theta[:pr.r], nu=theta[pr.r:q], d=theta[q:])
    result = FitResult(p, 'converged' if status1 == status2 == 'converged' else 'not_converged', history, pr)
    result.stage_details = dict(stage1_status=status1, stage2_status=status2,
        stage1_iterations=it, stage2_iterations=int(opt.nit), stage2_objective_per_subject=obj,
        stage2_projected_gradient=residual, optimizer_success=bool(opt.success), optimizer_message=str(opt.message),
        stage2_history=stage2_history, x_star=pr.design.x_star.tolist(), w_center=pr.design.w_center.tolist(),
        note='Stage two uses fixed longitudinal posterior means. No joint GH evaluation or standard errors.')
    result.zhat = zhat
    return result
