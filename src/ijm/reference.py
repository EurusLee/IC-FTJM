"""Baseline references. U is residual; Z=X@B+U is the total latent score."""
from dataclasses import replace
import numpy as np


def baseline_at(params, design, w=None, score=None):
    """Hazard jumps at fixed raw W=w and total score Z=score (default both zero).

    The stored d refers to W=w_center and Z=x_star@B. In particular
    d_zero=d*exp(-w_center@alpha-x_star@B@nu). Z=0 is not residual U=0.
    """
    w = np.zeros_like(design.w_center) if w is None else np.asarray(w, float)
    score = np.zeros_like(params.nu) if score is None else np.asarray(score, float)
    if w.shape != design.w_center.shape or score.shape != params.nu.shape:
        raise ValueError('Reference dimensions do not match design')
    return params.d * np.exp((w-design.w_center)@params.alpha + (score-design.x_star@params.B)@params.nu)


def change_reference(params, design, *, x_star=None, w_center=None):
    """Return (params, design) with a new reference and unchanged predictions."""
    x = design.x_star if x_star is None else np.asarray(x_star, float)
    w = design.w_center if w_center is None else np.asarray(w_center, float)
    if x.shape != design.x_star.shape or w.shape != design.w_center.shape:
        raise ValueError('Reference dimensions do not match design')
    d = baseline_at(params, design, w=w, score=x@params.B)
    return params.replace(d=d), replace(design, x_star=x.copy(), w_center=w.copy())


def cumulative_hazard(params, design, w, scores, times):
    """H(t | raw W, total score Z); rows are patients, columns are times.

    For residual random effects U, pass scores=X@B+U explicitly. For simulation
    comparisons use the same physical true Z across all fitted models.
    """
    w, scores = np.atleast_2d(w), np.atleast_2d(scores)
    t = np.atleast_1d(np.asarray(times, float))
    if w.shape[0] != scores.shape[0] or w.shape[1] != params.alpha.size or scores.shape[1] != params.nu.size:
        raise ValueError('Covariate/score dimensions do not match')
    if np.any(~np.isfinite(t)) or np.any(t < 0) or np.any(t > design.nodes[-1]):
        raise ValueError('Times outside the estimable baseline range')
    h = (design.nodes[None, :] <= t[:, None]) @ params.d
    eta = (w-design.w_center)@params.alpha + (scores-design.x_star@params.B)@params.nu
    return np.exp(eta[:, None])*h[None, :]
