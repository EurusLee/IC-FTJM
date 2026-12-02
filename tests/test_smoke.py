from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from e1sim.config import resolve
from e1sim.generator import generate, scenario_truth
from e1sim.truth import load_truth
from ijm import FitConfig, fit_joint_model


ROOT = Path(__file__).resolve().parents[1]


def test_e1_generation_is_reproducible_and_valid():
    scenario = resolve("E1_N300")
    truth = load_truth(ROOT / "data" / "truth.json")
    calibration = json.loads(
        (ROOT / "data" / "calibration.json").read_text(encoding="utf-8")
    )
    st = scenario_truth(scenario, truth, calibration["scenarios"]["C0"]["h0"])
    a = generate(st, 8, 0)
    b = generate(st, 8, 0)
    np.testing.assert_array_equal(a.data.obs_value, b.data.obs_value)
    assert a.data.n_features == 500
    assert np.all((a.data.L < a.sub["T"]) & (a.sub["T"] <= a.data.R))
    assert np.all(a.data.obs_time <= a.data.L[a.data.obs_subject])


def test_one_iteration_fit_is_finite():
    scenario = resolve("E1_N300")
    truth = load_truth(ROOT / "data" / "truth.json")
    calibration = json.loads(
        (ROOT / "data" / "calibration.json").read_text(encoding="utf-8")
    )
    st = scenario_truth(scenario, truth, calibration["scenarios"]["C0"]["h0"])
    dataset = generate(st, 12, 1)
    fit = fit_joint_model(
        dataset.data,
        rank=3,
        tau=1.0,
        interior_knots=st.basis.interior_knots,
        rho=0.001,
        config=FitConfig(max_iter=1, init_iterations=2, order=3, seed=20261018),
        canonical_signs=False,
    )
    assert np.isfinite(fit.history[-1]["objective"])
    assert fit.params.constraint_residual(fit.problem.design) < 1e-7
