"""Load the frozen population truth used by the E1 simulation."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def prefix_A(A, n_features):
    """Take a feature prefix and renormalize each loading column."""
    subset = np.asarray(A, dtype=float)[:n_features]
    return subset / np.linalg.norm(subset, axis=0)


def load_truth(path):
    """Load the frozen P=300 truth and its deterministic P=500 extension."""
    path = Path(path)
    truth = json.loads(path.read_text(encoding="utf-8"))
    extension = json.loads(
        path.with_name("p500_extension.json").read_text(encoding="utf-8")
    )
    truth["P500"] = dict(
        truth["main"],
        A=extension["A"],
        P=500,
        extension_meta=extension["meta"],
    )
    return truth
