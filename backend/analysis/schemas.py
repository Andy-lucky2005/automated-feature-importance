from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class DatasetInfo:
    source_name: str
    orientation: str
    orientation_reason: str
    sample_count: int
    feature_count: int
    target_name: str
    feature_names: list[str]
    sample_ids: list[str]
    missing_values_filled: int = 0
    rows_dropped: int = 0
    warnings: list[str] = field(default_factory=list)


@dataclass
class ModelResult:
    name: str
    success: bool
    best_params: dict[str, Any] = field(default_factory=dict)
    mae: float | None = None
    rmse: float | None = None
    r2: float | None = None
    train_samples: int = 0
    test_samples: int = 0
    test_size: float = 0.2
    cv_folds: int = 0
    random_seed: int = 1412
    search_candidates: int = 0
    error: str | None = None


@dataclass
class MethodImportanceResult:
    name: str
    family: str
    model: str | None
    success: bool
    feature_names: list[str]
    importance_values: list[float] = field(default_factory=list)
    ranking_ascending: list[int] = field(default_factory=list)
    ranking_feature_names: list[str] = field(default_factory=list)
    ga_ranks: list[int] = field(default_factory=list)
    fold_importances: list[list[float]] = field(default_factory=list)
    fold_mae: list[float] = field(default_factory=list)
    fold_r2: list[float] = field(default_factory=list)
    plot: str | None = None
    data_file: str | None = None
    duration_seconds: float = 0.0
    error: str | None = None


@dataclass
class GAResult:
    success: bool
    method_order: list[str] = field(default_factory=list)
    method_clusters: list[dict[str, Any]] = field(default_factory=list)
    loss: float | None = None
    generations: int = 0
    correlation_matrix: list[list[float]] = field(default_factory=list)
    adjacent_correlations: list[float] = field(default_factory=list)
    plot: str | None = None
    target_plot: str | None = None
    error: str | None = None


@dataclass
class BootstrapResult:
    name: str
    methods: list[str]
    success: bool
    statistics: list[dict[str, Any]] = field(default_factory=list)
    confidence: float = 0.95
    iterations: int = 0
    plot: str | None = None
    data_file: str | None = None
    error: str | None = None


@dataclass
class AnalysisJobResult:
    job_id: str
    mode: str
    random_seed: int
    dataset: DatasetInfo | None = None
    models: list[ModelResult] = field(default_factory=list)
    methods: list[MethodImportanceResult] = field(default_factory=list)
    summary: dict[str, Any] = field(default_factory=dict)
    ga: GAResult | None = None
    bootstrap: list[BootstrapResult] = field(default_factory=list)
    all_methods_statistics: BootstrapResult | None = None
    files: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
