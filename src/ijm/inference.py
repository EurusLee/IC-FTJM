"""Observed information conditional on fixed A,C; deterministic quadrature only."""
from dataclasses import dataclass, field
import numpy as np
from .estep import e_step
from .gradient import observed_gradient

BLOCKS = ('alpha', 'nu', 'd', 'B', 'lam', 'sigma2')
LOG_BLOCKS = ('d', 'lam', 'sigma2')


def low_dimensional_vector(p, fixed_d=()):
    """Full coordinate vector.  Jumps listed in fixed_d (0-based) may be zero:
    their log coordinate is never perturbed and exp() restores the value."""
    fixed_d=np.asarray(fixed_d,int)
    values=[]; labels=[]
    for name in BLOCKS:
        a=np.atleast_1d(getattr(p,name))
        if name in LOG_BLOCKS:
            check=np.delete(a.ravel(),fixed_d) if (name=='d' and fixed_d.size) else a.ravel()
            if np.any(check<=0): raise ValueError('Information requires strictly positive d, lambda, sigma2')
            with np.errstate(divide='ignore'): a=np.log(a)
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


def _raw_gradient(problem, p, order):
    # Recompute the posterior at each perturbed parameter: this is observed,
    # not frozen-posterior/complete-data information.
    return observed_gradient(problem,p,e_step(problem,p,order=order))


def _to_low_dimensional(grad, p):
    return np.concatenate([np.atleast_1d(grad[k]*getattr(p,k) if k in LOG_BLOCKS else grad[k]).ravel() for k in BLOCKS])


def low_dimensional_gradient(problem, p, order=11):
    return _to_low_dimensional(_raw_gradient(problem,p,order),p)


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
    # Baseline jumps held fixed (empty unless d_floor is given)
    d_floor: object = None  # float or None
    fixed_d_index: np.ndarray = field(default_factory=lambda: np.array([], int))
    fixed_d_value: np.ndarray = field(default_factory=lambda: np.array([]))
    fixed_d_raw_gradient: np.ndarray = field(default_factory=lambda: np.array([]))
    fixed_labels: list = field(default_factory=list)


def observed_information(problem, p, *, order=11, relative_step=1e-4, d_floor=None):
    """Central differences of the observed gradient; 2*dim+1 E steps.

    Inverts the full low-dimensional block including nuisance parameters.
    A,C are treated as known: these are conditional SEs, not full-model SEs;
    ignored loading/function uncertainty can make them too optimistic.

    d_floor: None (default) keeps every baseline jump, exactly as in the E2
    coverage study.  Otherwise jumps with d_m < d_floor are treated as lying on
    the boundary d_m = 0 and held fixed at their estimates: their log-coordinates
    carry no curvature (row and column scale with d_m), so they are dropped from
    theta, labels, information, covariance and gradient.  Their raw-scale
    objective gradient is returned for a KKT check (should be >= 0 at a
    boundary minimum).
    """
    if relative_step<=0:raise ValueError('relative_step must be positive')
    d=np.atleast_1d(np.asarray(p.d,float))
    fixed_d=np.flatnonzero(d<d_floor) if d_floor is not None else np.array([],int)
    theta_full,labels_full=low_dimensional_vector(p,fixed_d)
    d_start=sum(np.size(getattr(p,k)) for k in BLOCKS[:BLOCKS.index('d')])
    free=np.setdiff1d(np.arange(len(theta_full)),d_start+fixed_d)
    theta=theta_full[free];labels=[labels_full[i] for i in free];dim=len(free);raw=np.empty((dim,dim))
    for col,j in enumerate(free):
        delta=relative_step*max(1.,abs(theta_full[j]));plus=theta_full.copy();minus=theta_full.copy()
        plus[j]+=delta;minus[j]-=delta
        raw[:,col]=(low_dimensional_gradient(problem,from_low_dimensional_vector(p,plus),order)[free]
                    -low_dimensional_gradient(problem,from_low_dimensional_vector(p,minus),order)[free])/(2*delta)
    h=(raw+raw.T)/2; eig=np.linalg.eigvalsh(h)
    if eig[0]<=0:raise ValueError(f'Observed information not positive definite: minimum eigenvalue={eig[0]}'
                                  +('' if d_floor is not None else f'; jumps below 1e-8: {int(np.sum(d<1e-8))} (consider d_floor)'))
    cov=np.linalg.inv(h);se=np.sqrt(np.diag(cov))
    scale=np.concatenate([np.atleast_1d(getattr(p,k)).ravel() if k in LOG_BLOCKS else np.ones(np.size(getattr(p,k))) for k in BLOCKS])[free]
    grad=_raw_gradient(problem,p,order)
    return InformationResult(labels,theta,h,cov,se,se*scale,eig,
        float(np.linalg.norm(raw-raw.T)/max(np.linalg.norm(h),1e-30)),
        _to_low_dimensional(grad,p)[free],
        d_floor=d_floor,fixed_d_index=fixed_d,fixed_d_value=d[fixed_d],
        fixed_d_raw_gradient=np.atleast_1d(np.asarray(grad['d'],float)).ravel()[fixed_d],
        fixed_labels=[labels_full[d_start+m] for m in fixed_d])
