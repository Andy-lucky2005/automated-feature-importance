from pathlib import Path

import numpy as np
import pandas as pd

from backend.analysis.bootstrap_analysis import calculate_lead_advantage
from backend.analysis.data_loader import load_dataset
from backend.analysis.ga_analysis import compute_loss, generate_target_matrix


def test_sample_major_loader(tmp_path: Path):
    frame = pd.DataFrame({"id": [f"s{i}" for i in range(10)], "target": np.arange(10), "a": np.arange(10) + 1, "b": np.arange(10) ** 2})
    path = tmp_path / "data.csv"
    frame.to_csv(path, index=False)
    loaded = load_dataset(path)
    assert loaded.X.shape == (10, 2)
    assert loaded.info.orientation == "samples_by_rows"


def test_feature_major_loader(tmp_path: Path):
    frame = pd.DataFrame({"variable": ["target", "a", "b"], "s1": [1, 2, 3], "s2": [2, 3, 5], "s3": [3, 5, 8], "s4": [4, 7, 9], "s5": [5, 11, 10], "s6": [6, 13, 12], "s7": [7, 17, 13], "s8": [8, 19, 15]})
    path = tmp_path / "transposed.csv"
    frame.to_csv(path, index=False)
    loaded = load_dataset(path)
    assert loaded.X.shape == (8, 2)
    assert loaded.info.orientation == "features_by_rows_transposed"


def test_ga_loss_and_bootstrap_are_finite():
    target = generate_target_matrix(3)
    assert compute_loss(np.eye(3), target) >= 0
    ranks = pd.DataFrame({"m1": [1, 2, 3], "m2": [1, 3, 2]}, index=["a", "b", "c"])
    results = calculate_lead_advantage(ranks, iterations=100, confidence=0.95)
    assert len(results) == 3
    assert all(np.isfinite(item["mean_advantage"]) for item in results)
