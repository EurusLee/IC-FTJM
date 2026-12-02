"""精确事件时间分支的数据辅助（与区间删失对比用）。

约定：事件时间 T_i 已知时，数据中记 L_i = R_i = T_i（有限）；未发生事件者仍记 (L_i, inf)。
Problem 自动把 L==R 的有限观测识别为精确事件（见 model.Problem.set_intervals），
似然为 d_{m*} e^eta exp{-H0(T) e^eta}（Breslow 型离散基线），基线节点取事件时间。

纵向测量的纳入规则 t <= L_i 在构造区间数据时已经执行；转成精确事件时纵向数据保持不变
（事件时间 T_i >= 原 L_i，不会出现 t > T_i 的测量），因此两种分析的纵向部分完全相同，
差别只在生存似然。

注意：精确事件给出的是概率密度，区间事件给出的是概率，两者的 J_obs 数值不可直接比较。
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from .data import JointData


def exact_event_mask(data: JointData) -> np.ndarray:
    """数据中哪些人是精确事件（有限 R 且 R == L）。"""
    return np.isfinite(data.R) & (data.R == data.L)


def with_exact_times(data: JointData, event_time, is_event, keep_interval: bool = False) -> JointData:
    """用给定的精确时间替换区间端点。

    event_time：(n,) 数组，is_event 为假的人此项被忽略；
    is_event：(n,) 布尔，真表示该人的事件时间已知为 event_time，其 L=R=event_time；
              假表示保持原来的 (L, R)。默认要求这些人原 R 为 inf（右删失），否则报错，避免把区间删失的人
              悄悄留在数据里；keep_interval=True 时允许他们保持区间删失（精确与区间混合的数据）。
    要求 event_time > 0，且不早于该人最后一次纵向测量时间。
    """
    n = data.n
    event_time = np.asarray(event_time, dtype=float).ravel()
    is_event = np.asarray(is_event, dtype=bool).ravel()
    if event_time.shape != (n,) or is_event.shape != (n,):
        raise ValueError("event_time、is_event 长度必须等于患者数")
    t = event_time[is_event]
    if np.any(~np.isfinite(t)) or np.any(t <= 0):
        raise ValueError("精确事件时间必须为正的有限数")
    if not keep_interval and np.any(np.isfinite(data.R[~is_event])):
        raise ValueError("非事件者必须是右删失（R=inf）；区间删失者请先决定如何处理")
    if np.any(t < data.L[is_event] - 1e-12):
        raise ValueError("事件时间早于该人的末次已知无事件时点 L_i")
    last_obs = np.zeros(n)
    if data.obs_time.size:
        np.maximum.at(last_obs, data.obs_subject, data.obs_time)
    if np.any(t < last_obs[is_event] - 1e-12):
        raise ValueError("事件时间早于该人的纵向测量时间，违反 t <= T 的纳入规则")
    L = data.L.copy()
    R = data.R.copy()
    L[is_event] = t
    R[is_event] = t
    return replace(data, L=L, R=R)


def exact_at_R(data: JointData) -> JointData:
    """把区间 (L,R] 的上端点 R 当作精确事件时间；右删失者保持在 L 处删失。"""
    event = np.isfinite(data.R)
    return with_exact_times(data, np.where(event, data.R, 0.0), event)


def exact_at_midpoint(data: JointData) -> JointData:
    """把区间中点 (L+R)/2 当作精确事件时间；右删失者保持在 L 处删失。"""
    event = np.isfinite(data.R)
    mid = np.where(event, 0.5 * (data.L + np.where(event, data.R, 0.0)), 0.0)
    return with_exact_times(data, mid, event)
