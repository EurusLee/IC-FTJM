"""Observed information conditional on fixed A,C; deterministic quadrature only."""
from dataclasses import dataclass
import numpy as np
from .estep import e_step
from .gradient import observed_gradient

BLOCKS = ('alpha', 'nu', 'd', 'B', 'lam', 'sigma2')
LOG_BLOCKS = ('d', 'lam', 'sigma2')


def low_dimensional_vector(p):
    values=[]; labels=[]
    for name in BLOCKS:
        a=np.atleast_1d(getattr(p,name))
        if name in LOG_BLOCKS:
            if np.any(a<=0): raise ValueError('Information requires strictly positive d, lambda, sigma2')
            a=np.log(a)
        values.extend(a.ravel())
        labels.extend(('log_' if name in LOG_BLOCKS else '')+name+str(tuple(i+1 for i in ix)) for ix in np.ndindex(a.shape))
    return np.asarray(values), labels


def from_low_dimensional_vector(p, theta):
    fields={}; start=0
    for name in BLOCKS:
        original=np.asarray(getattr(p,name)); size=original.size
        value=np.asarray(theta[start:start+size]).reshape(original.shape)
        if name in LOG_BLOCKS:value=np.exp(value)
        fields[name]=float(value) if name=='sigma2' else value.copy()
        start+=size
    if start!=len(theta):raise ValueError('Incorrect vector length')
    return p.replace(**fields)


def low_dimensional_gradient(problem, p, order=11):
    # Recompute the posterior at each perturbed parameter: this is observed,
    # not frozen-posterior/complete-data information.
    grad=observed_gradient(problem,p,e_step(problem,p,order=order))
    return np.concatenate([np.atleast_1d(grad[k]*getattr(p,k) if k in LOG_BLOCKS else grad[k]).ravel() for k in BLOCKS])


@dataclass
class InformationResult:
    labels: list
    theta: np.ndarray
    information: np.ndarray
    covariance: np.ndarray
    se_transformed: np.ndarray
    se_original: np.ndarray
    eigenvalues: np.ndarray
    relative_asymmetry: float
    gradient: np.ndarray


def observed_information(problem, p, *, order=11, relative_step=1e-4):
    """Central differences of the observed gradient; 2*d+1 E steps.

    Inverts the full low-dimensional block including nuisance parameters.
    A,C are treated as known: these are conditional SEs, not full-model SEs;
    ignored loading/function uncertainty can make them too optimistic.
    """
    if relative_step<=0:raise ValueError('relative_step must be positive')
    theta,labels=low_dimensional_vector(p);dim=len(theta);raw=np.empty((dim,dim))
    for j in range(dim):
        delta=relative_step*max(1.,abs(theta[j]));plus=theta.copy();minus=theta.copy()
        plus[j]+=delta;minus[j]-=delta
        raw[:,j]=(low_dimensional_gradient(problem,from_low_dimensional_vector(p,plus),order)-low_dimensional_gradient(problem,from_low_dimensional_vector(p,minus),order))/(2*delta)
    h=(raw+raw.T)/2; eig=np.linalg.eigvalsh(h)
    if eig[0]<=0:raise ValueError(f'Observed information not positive definite: minimum eigenvalue={eig[0]}')
    cov=np.linalg.inv(h);se=np.sqrt(np.diag(cov))
    scale=np.concatenate([np.atleast_1d(getattr(p,k)).ravel() if k in LOG_BLOCKS else np.ones(np.size(getattr(p,k))) for k in BLOCKS])
    return InformationResult(labels,theta,h,cov,se,se*scale,eig,float(np.linalg.norm(raw-raw.T)/max(np.linalg.norm(h),1e-30)),low_dimensional_gradient(problem,p,order))
