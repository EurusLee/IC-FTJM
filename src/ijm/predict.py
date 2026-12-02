"""动态预测（推导稿第 3.6 节）。

在已确认 T_new > s 的检查时点 s，以截至 s 的纵向历史为条件：
  p(u | Y(s), T>s) ∝ f_Y(Y(s)|u) S(s|u) phi_K(u)，
  pi(v|s) = E[ exp{-(H0(v)-H0(s)) e^{eta(u)}} | Y(s), T>s ]，v ∈ [s, c_M]。
不使用该患者未来的检查结果；c_M 之后的尾部不可由训练数据识别，拒绝外推。
"""
from __future__ import annotations

import numpy as np

from .data import build_joint_data
from .estep import e_step, linear_predictor
from .model import Params, Problem


def predict_longitudinal(params, design, x, w, landmark, times, features,
                         history_features=(), history_times=(), history_values=(),
                         feature_names=None, order=None):
    """Predict measurements using Y(u<=landmark), T>landmark only.

    Returns mean, component means, variance of a future noisy measurement,
    and the posterior residual-effect mean/covariance. The target is the
    latent trajectory conditional on survival to the landmark; it does not
    additionally condition on survival to each requested future time.
    ``features`` contains names, one per time. Future history is filtered out.
    """
    times=np.atleast_1d(np.asarray(times,float))
    features=np.atleast_1d(features)
    if times.shape!=features.shape:raise ValueError('One feature is required per prediction time')
    if np.any(times<landmark) or np.any(times>design.basis.tau):
        raise ValueError('Prediction times outside [landmark,tau]')
    names=list(feature_names) if feature_names is not None else [f'Y{j+1}' for j in range(design.n_features)]
    lookup={name:j for j,name in enumerate(names)}
    if len(names)!=design.n_features or len(lookup)!=len(names):raise ValueError('Invalid feature names')
    try:indices=np.array([lookup[f] for f in features],dtype=int)
    except KeyError as exc:raise ValueError('Unknown prediction feature') from exc
    _,u,cov=predict_survival(params,design,x,w,landmark,[landmark],
        history_features=history_features,history_times=history_times,history_values=history_values,
        feature_names=names,order=order)
    H=(design.basis.evaluate(times)@params.C)*params.A[indices]*params.lam
    components=H*(np.asarray(x)@params.B+u)
    return dict(mean=components.sum(axis=1),components=components,
        variance=np.einsum('ik,kl,il->i',H,cov,H)+params.sigma2,
        random_effect_mean=u,random_effect_cov=cov)


def predict_survival(params: Params, design, x, w, landmark, times,
                     history_features=(), history_times=(), history_values=(),
                     feature_names=None, method="quadrature", center="auxiliary", order=None,
                     mc_samples=4000, rng=None):
    """返回 (pi(v|s) 数组, 后验均值 E[U|Y(s),T>s], 后验协方差)。"""
    landmark = float(landmark)
    times = np.atleast_1d(np.asarray(times, dtype=float))
    c_max = design.nodes[-1]
    if landmark < 0 or landmark > c_max:
        raise ValueError("landmark 超出可估计的基线范围 [0, c_M]")
    if np.any(times < landmark) or np.any(times > c_max):
        raise ValueError("预测时间须在 [landmark, c_M] 内；尾部不可外推")
    hist_t = np.asarray(history_times, dtype=float)
    keep = hist_t <= landmark                         # 只用截至 s 的历史
    names = feature_names or [f"Y{p + 1}" for p in range(design.n_features)]
    data = build_joint_data(["new"], np.atleast_2d(x), np.atleast_2d(w) if np.size(w) else np.zeros((1, 0)),
                            [landmark], [np.inf],
                            ["new"] * int(keep.sum()), np.asarray(history_features)[keep],
                            hist_t[keep], np.asarray(history_values, float)[keep],
                            feature_names=names, measurement_rule="keep")
    problem = Problem(data, design)          # 复用训练设计：基线网格、样条、x_star 不变
    cache = e_step(problem, params, method=method, center=center, order=order,
                   mc_samples=mc_samples, rng=rng)
    eta = linear_predictor(problem, params, cache.U)[0]
    H = lambda t: float(params.d[design.nodes <= t].sum())
    increments = np.array([H(v) - H(landmark) for v in times])
    with np.errstate(over="ignore"):
        surv = np.exp(-np.outer(increments, np.exp(eta)))
    return surv @ cache.weights[0], cache.ubar[0], cache.Gamma[0]

