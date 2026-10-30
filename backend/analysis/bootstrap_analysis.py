from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from .plotting import plot_forest
from .schemas import BootstrapResult, GAResult, MethodImportanceResult


def calculate_lead_advantage(rank_frame: pd.DataFrame, iterations: int, confidence: float, seed: int = 1412) -> list[dict]:
    values = rank_frame.to_numpy(dtype=float)
    n_features, n_methods = values.shape
    rng = np.random.default_rng(seed)
    results = []
    alpha = (1 - confidence) / 2
    for feature_index, feature in enumerate(rank_frame.index):
        target_ranks = values[feature_index, :]
        other = np.delete(values, feature_index, axis=0)
        best_other = np.nanmin(other, axis=0)
        margins = (best_other - target_ranks) / max(1, n_features - 1)
        sample_indices = rng.integers(0, n_methods, size=(iterations, n_methods))
        means = margins[sample_indices].mean(axis=1)
        results.append({
            "feature": str(feature),
            "mean_advantage": float(np.mean(margins)),
            "ci_lower": float(np.percentile(means, alpha * 100)),
            "ci_upper": float(np.percentile(means, (1 - alpha) * 100)),
            "method_margins": [float(x) for x in margins],
        })
    return results


def _one_result(name, method_names, frame, iterations, output_dir, omit_middle=False):
    statistics = calculate_lead_advantage(frame, iterations, 0.95)
    safe_name = name.lower().replace(" ", "_")
    plot_name = f"bootstrap/{safe_name}.png"
    data_name = f"bootstrap/{safe_name}.csv"
    note = "Methods: " + ", ".join(method_names)
    plot_forest(statistics, output_dir / plot_name, title=name, omit_middle=omit_middle, method_note=note)
    pd.DataFrame([{k: v for k, v in row.items() if k != "method_margins"} for row in statistics]).to_csv(output_dir / data_name, index=False)
    return BootstrapResult(name=name, methods=method_names, success=True, statistics=statistics, iterations=iterations, plot=plot_name, data_file=data_name)


def run_bootstrap(methods: list[MethodImportanceResult], ga: GAResult, mode: str, output_dir: Path, log: Callable):
    successful = {m.name: m for m in methods if m.success}
    feature_names = next(iter(successful.values())).feature_names
    frame = pd.DataFrame({name: successful[name].ga_ranks for name in successful}, index=feature_names)
    iterations = 50000 if mode == "full" else 2000
    (output_dir / "bootstrap").mkdir(parents=True, exist_ok=True)
    groups: list[BootstrapResult] = []
    if ga.success:
        for cluster in ga.method_clusters:
            names = [name for name in cluster["methods"] if name in frame.columns]
            if not names:
                continue
            log("info", f"Bootstrap {cluster['name']}：{', '.join(names)}", {"stage": "bootstrap", "cluster": cluster["name"]})
            try:
                groups.append(_one_result(cluster["name"], names, frame[names], iterations, output_dir))
            except Exception as exc:
                groups.append(BootstrapResult(name=cluster["name"], methods=names, success=False, error=str(exc)))
    all_names = list(frame.columns)
    overall = _one_result("All Methods", all_names, frame, iterations, output_dir, omit_middle=True)
    return groups, overall
