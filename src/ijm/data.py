"""联合分析数据：长格式纵向观测 + 区间删失端点 (L_i, R_i]。"""
from __future__ import annotations

from dataclasses import dataclass
import warnings

import numpy as np


@dataclass(frozen=True)
class JointData:
    ids: tuple
    X: np.ndarray            # (n, q) 纵向得分协变量 x_i（可含截距列）
    W: np.ndarray            # (n, r) 生存协变量 w_i（不含自由截距）
    L: np.ndarray            # (n,)  末次已知无事件时点，0 表示左删失
    R: np.ndarray            # (n,)  首次已知有事件时点，inf 表示右删失
    obs_subject: np.ndarray  # (N_Y,) 观测所属患者下标
    obs_feature: np.ndarray  # (N_Y,) 特征下标 p
    obs_time: np.ndarray     # (N_Y,) t_ijp
    obs_value: np.ndarray    # (N_Y,) y_ijp
    feature_names: tuple

    @property
    def n(self):
        return len(self.ids)

    @property
    def n_features(self):
        return len(self.feature_names)


def build_joint_data(ids, X, W, L, R, obs_id, obs_feature, obs_time, obs_value,
                     feature_names=None, measurement_rule="drop"):
    """构造并检查数据。

    measurement_rule 对应推导稿 3.1 节的纳入规则 t_ijp <= L_i：
      'drop'  删去 t > L_i 的测量并给出警告；
      'error' 遇到即报错；
      'keep'  原样保留（须自行论证观察机制可忽略）。
    缺失值（NaN）不作为观测，不填零。
    """
    ids = tuple(ids)
    n = len(ids)
    if n == 0 or len(set(ids)) != n:
        raise ValueError("患者编号必须非空且唯一")
    X = np.asarray(X, dtype=float).reshape(n, -1)
    W = np.asarray(W, dtype=float).reshape(n, -1) if np.size(W) else np.zeros((n, 0))
    L = np.asarray(L, dtype=float).ravel()
    R = np.asarray(R, dtype=float).ravel()
    if L.shape != (n,) or R.shape != (n,):
        raise ValueError("L、R 长度必须等于患者数")
    if not np.all(np.isfinite(X)) or not np.all(np.isfinite(W)):
        raise ValueError("协变量必须有限")
    if np.any(~np.isfinite(L)) or np.any(L < 0) or np.any(np.isnan(R)) or np.any(R <= L):
        raise ValueError("需要 0 <= L < R <= inf；精确事件时间 L=R 不在本模型范围内")

    index = {pid: i for i, pid in enumerate(ids)}
    obs_id = list(obs_id)
    try:
        subject = np.array([index[v] for v in obs_id], dtype=int)
    except KeyError as exc:
        raise ValueError(f"纵向数据中的患者 {exc} 不在患者表中") from None
    if feature_names is None:
        feature_names = tuple(sorted({str(f) for f in obs_feature}))
    feature_names = tuple(str(f) for f in feature_names)
    fmap = {f: j for j, f in enumerate(feature_names)}
    try:
        feature = np.array([fmap[str(f)] for f in obs_feature], dtype=int)
    except KeyError as exc:
        raise ValueError(f"未知特征 {exc}") from None
    time = np.asarray(obs_time, dtype=float)
    value = np.asarray(obs_value, dtype=float)
    if not (len(subject) == len(feature) == len(time) == len(value)):
        raise ValueError("纵向长格式各列长度不一致")
    keep = ~np.isnan(value)
    if np.any(~np.isfinite(time[keep])) or np.any(time[keep] < 0):
        raise ValueError("观测时间必须为非负有限数")
    after = keep & (time > L[subject])
    if after.any():
        if measurement_rule == "error":
            raise ValueError(f"{after.sum()} 条测量晚于 L_i，违反 t<=L_i 纳入规则")
        if measurement_rule == "drop":
            warnings.warn(f"按 t<=L_i 规则删去 {after.sum()} 条测量", stacklevel=2)
            keep &= ~after
        elif measurement_rule != "keep":
            raise ValueError("measurement_rule 只能为 drop、error、keep")
    if np.any(~np.isfinite(value[keep])):
        raise ValueError("观测值必须有限")
    order = np.lexsort((time[keep], feature[keep], subject[keep]))
    return JointData(ids, X, W, L, R,
                     subject[keep][order], feature[keep][order],
                     time[keep][order], value[keep][order], feature_names)


def baseline_nodes(L, R):
    """c_1<...<c_M：所有正的有限端点 L_i、R_i 的并集（推导稿 2.2 节）。

    含精确事件（有限 R_i == L_i）时改为：精确事件时间 ∪ 区间删失者的有限端点。
    右删失者的 L_i 不再进入节点：Breslow/NPMLE 只在事件时间上有跳跃，
    多余节点的跳跃恒为 0，会停在边界上。纯区间数据的节点与旧版完全相同。
    """
    L, R = np.asarray(L, float), np.asarray(R, float)
    exact = np.isfinite(R) & (R == L)
    if exact.any():
        interval = np.isfinite(R) & ~exact
        values = np.r_[R[exact], L[interval], R[interval]]
    else:
        values = np.r_[L, R]
    values = values[np.isfinite(values) & (values > 0)]
    nodes = np.unique(values)
    if nodes.size == 0:
        raise ValueError("没有正的有限端点，无法构造基线网格（M=0）")
    return nodes
