"""Frozen constants for the E1, n=300, P=500 simulation setting.

约定
- 所有场景继承 C0，只列出与 C0 的差异；resolve(name) 返回完整设定。
- family 决定使用哪一套总体真值：'main'（K=3,Q=10）、'K5'、'SW'（K=2,Q=7）。
- grid 为计划访视时间；IRR 的抖动在生成器内加入。
- association: 'static'（PH，得分静态）或 'timevarying'（M1）。
- attendance_model: 'iid'（独立出席）或 'u1'（M2，出席率依赖 u_1）。
- noise: 'gauss'、'hetero'（M3a，特征特异方差）、 't5'（M3b）。
"""
from __future__ import annotations

from copy import deepcopy

import numpy as np

POPULATION_SEED = 314159
DATA_SEED = 20261017
TEST_N = 500
CALIB_N = 100_000
TARGET_EVENT_RATE = 0.60
TARGET_TOL = 0.01
HORIZON = 1.0

# 访视网格
G10 = tuple(np.round(np.arange(1, 11) * 0.1, 10))
G5 = tuple(np.round(np.arange(1, 6) * 0.2, 10))
G3 = (1 / 3, 2 / 3, 1.0)
GRIDS = {"G10": G10, "G5": G5, "G3": G3}
# landmark（计划 3.4 节：取最接近 0.3 与 0.5 的访视点，并列取较晚者）与 H0 比较点
LANDMARKS = {"G10": (0.3, 0.5), "G5": (0.4, 0.6), "G3": (1 / 3, 2 / 3)}
H0_COMPARE = {"G10": 0.5, "G5": 0.6, "G3": 2 / 3}

# 随机数子流编号（训练/测试数据），固定后不得改动，否则跨场景配对失效
STREAMS = dict(x=1, u=2, event=3, attend=4, retain=5, noise=6, jitter=7, v1=8, t5=9,
               retain_extra=10, noise_extra=11, t5_extra=12)
U_MAX_K = 5          # U 统一按 5 列抽取，K<5 取前 K 列，保证跨秩配对
SLOTS = 10           # 访视槽：G10 的 10 个时点；G5/G3 映射到最近的 G10 槽
P_BASE_MAX = 300     # 历史场景的冻结特征流；不得改变
P_MAX = 500          # P500 扩展后的总上限

C0 = dict(
    family="main", n=300, P=300, K=3, lam=(6.0, 4.0, 2.5), gamma=0.8, sigma2=0.1,
    alpha=(2.4, 1.8), covariates="std", grid="G10", attendance=0.85, retention=0.90,
    association="static", attendance_model="iid", noise="gauss", tau=1.0,
    jitter=0.0, reps=50, test=True, fit_quadrature="GH7", eval_quadrature="GH11",
)

SCENARIOS = {
    "E1_N300": dict(family="P500", P=500, calibration="C0"),
}

# M2：logit p_i = logit(0.85) + 0.7 u_i1
M2_SLOPE = 0.7
# M3a：sigma_p^2 ~ log-Uniform[0.05, 0.4]
M3A_RANGE = (0.05, 0.4)
# M3b：sigma * t5 / sqrt(5/3)
T5_DF = 5


def resolve(name: str) -> dict:
    if name not in SCENARIOS:
        raise KeyError(f"未知场景 {name}")
    s = deepcopy(C0)
    s.update(SCENARIOS[name])
    s["name"] = name
    s["grid_times"] = GRIDS[s["grid"]]
    s["landmarks"] = LANDMARKS[s["grid"]]
    s["h0_compare"] = H0_COMPARE[s["grid"]]
    s["lam"] = tuple(float(v) for v in s["lam"])
    s["alpha"] = tuple(float(v) for v in s["alpha"])
    return s


def slot_index(times) -> np.ndarray:
    """计划访视时间 -> G10 槽号（0..9），G3 的 1/3、2/3 映射到 0.3、0.7。"""
    return np.clip(np.round(np.asarray(times) * 10).astype(int) - 1, 0, SLOTS - 1)


def hazard_signature(s: dict, truth: dict) -> tuple:
    """决定 h0 的全部因素（计划 3.1：h0 只与关联强度、alpha、协变量分布、关联形式有关）。

    nu=0 时 B 不进入风险，签名中去掉 B，使 N0 与 SW-N0 自动共用同一个 h0。
    """
    fam = truth[s["family"]]
    nu = s["gamma"] * np.asarray(fam["nu0"])
    key = [s["covariates"], s["association"], tuple(np.round(s["alpha"], 12)), round(s["gamma"], 12)]
    if s["gamma"] != 0:
        B = np.asarray(fam["B"]) if s["covariates"] == "std" else np.asarray(truth["V1"]["B"])
        key += [tuple(np.round(B.ravel(), 12)), tuple(np.round(nu, 12))]
    if s["association"] == "timevarying":
        key += [tuple(np.round(np.asarray(fam["C"]).ravel(), 12))]
    return tuple(key)
