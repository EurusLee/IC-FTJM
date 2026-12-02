"""区间删失结局与高维纵向数据的低秩联合模型（全节点泊松增广或仅 U 缺失的 EM，带 PX 约化）。"""
from .spline import BSplineBasis
from .data import JointData, build_joint_data, baseline_nodes
from .model import Design, Params, Problem, make_design, canonicalize_signs, relabel_by_scale
from .estep import e_step, observed_objective
from .mstep import m_step, FrozenObjective
from .gradient import observed_gradient, stationarity_residual
from .initialize import initialize, spectral_start
from .px import px_reduce
from .fit import FitConfig, FitResult, fit, fit_joint_model
from .predict import predict_survival, predict_longitudinal
from .reference import baseline_at, change_reference, cumulative_hazard
from .inference_or import observed_information
from .simulate import simulate, truth_params, align_to_truth
from .numerics import NumericalBoundaryError
from .exact import exact_event_mask, with_exact_times, exact_at_R, exact_at_midpoint

__all__ = [name for name in dir() if not name.startswith("_")]
