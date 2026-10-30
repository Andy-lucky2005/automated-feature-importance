from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .plotting import plot_summary_heatmap
from .schemas import MethodImportanceResult


def build_summary(methods: list[MethodImportanceResult], output_dir: Path) -> dict:
    successful = [method for method in methods if method.success]
    if not successful:
        raise ValueError("没有成功的方法可用于汇总")
    feature_names = successful[0].feature_names
    rank_matrix = np.full((len(successful), len(feature_names)), np.nan)
    for row, method in enumerate(successful):
        for rank, feature_index in enumerate(method.ranking_ascending):
            rank_matrix[row, feature_index] = rank
    mean_relative = np.nanmean(1 - rank_matrix / max(1, len(feature_names) - 1), axis=0)
    # Original script reverses the nominal importance order, placing low-importance features first.
    feature_order = np.argsort(-mean_relative)[::-1]
    ordered_features = [feature_names[i] for i in feature_order]
    ordered_matrix = rank_matrix[:, feature_order]
    plot_name = "summary/feature_importance_heatmap.png"
    (output_dir / "summary").mkdir(parents=True, exist_ok=True)
    plot_summary_heatmap(ordered_matrix, [m.name for m in successful], ordered_features, output_dir / plot_name)
    raw_name = "summary/ranking_ascending.csv"
    ga_name = "summary/all_sort.csv"
    pd.DataFrame(
        {method.name: pd.Series(method.ranking_ascending) for method in successful}
    ).to_csv(output_dir / raw_name, index_label="position")
    pd.DataFrame(
        {method.name: method.ga_ranks for method in successful}, index=feature_names
    ).to_csv(output_dir / ga_name, index_label="feature")
    return {
        "successful_methods": len(successful),
        "failed_methods": len(methods) - len(successful),
        "method_names": [m.name for m in successful],
        "feature_order": ordered_features,
        "mean_relative_importance": [float(mean_relative[i]) for i in feature_order],
        "plot": plot_name,
        "ranking_file": raw_name,
        "ga_input_file": ga_name,
    }
