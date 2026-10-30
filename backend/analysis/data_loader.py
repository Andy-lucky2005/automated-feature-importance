from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .schemas import DatasetInfo


TARGET_HINTS = {"target", "y", "label", "response", "bandgap", "band_gap", "property"}


@dataclass
class LoadedDataset:
    X: pd.DataFrame
    y: pd.Series
    info: DatasetInfo


def _read_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path, header=0)
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix == ".tsv":
        return pd.read_csv(path, sep="\t")
    raise ValueError("仅支持 .xlsx、.xls、.csv 和 .tsv 文件")


def _numeric_ratio(frame: pd.DataFrame) -> float:
    if frame.empty:
        return 0.0
    converted = frame.apply(pd.to_numeric, errors="coerce")
    return float(converted.notna().sum().sum() / converted.size)


def _load_sample_major(raw: pd.DataFrame, source_name: str) -> LoadedDataset:
    if raw.shape[1] < 4:
        raise ValueError("样本行格式至少需要 4 列：样本标识、目标量和至少两个特征")
    sample_ids = raw.iloc[:, 0].astype(str).fillna("").tolist()
    target_name = str(raw.columns[1])
    y = pd.to_numeric(raw.iloc[:, 1], errors="coerce")
    X = raw.iloc[:, 2:].apply(pd.to_numeric, errors="coerce")
    X.columns = [str(c) for c in raw.columns[2:]]
    valid_target = y.notna()
    dropped = int((~valid_target).sum())
    X, y = X.loc[valid_target].copy(), y.loc[valid_target].copy()
    sample_ids = [sample_ids[i] for i, valid in enumerate(valid_target.tolist()) if valid]
    return _finish_dataset(
        X, y, source_name, "samples_by_rows",
        "第二列可数值化且第三列起主要为数值，匹配现有脚本的样本×特征方向",
        target_name, sample_ids, dropped,
    )


def _find_target_row(labels: pd.Series) -> int | None:
    normalized = labels.astype(str).str.strip().str.lower()
    for idx, value in normalized.items():
        if value in TARGET_HINTS or any(hint in value for hint in ("target", "bandgap", "label", "response")):
            return int(idx)
    return None


def _load_variable_major(raw: pd.DataFrame, source_name: str) -> LoadedDataset:
    labels = raw.iloc[:, 0].astype(str)
    target_row = _find_target_row(labels)
    if target_row is None:
        raise ValueError(
            "检测到疑似转置数据，但第一列中找不到目标行；请将目标行命名为 target、y、label 或 bandgap"
        )
    values = raw.iloc[:, 1:].apply(pd.to_numeric, errors="coerce")
    y = values.iloc[target_row]
    feature_mask = np.ones(len(raw), dtype=bool)
    feature_mask[target_row] = False
    X = values.loc[feature_mask].T
    X.columns = labels.loc[feature_mask].tolist()
    X.index = [str(c) for c in raw.columns[1:]]
    valid_target = y.notna().to_numpy()
    dropped = int((~valid_target).sum())
    X = X.iloc[valid_target].copy()
    y = pd.Series(y.to_numpy()[valid_target], index=X.index, name=labels.iloc[target_row])
    return _finish_dataset(
        X, y, source_name, "features_by_rows_transposed",
        "第一列为变量名且识别到目标行，已自动转置为样本×特征",
        str(labels.iloc[target_row]), X.index.astype(str).tolist(), dropped,
    )


def _finish_dataset(
    X: pd.DataFrame,
    y: pd.Series,
    source_name: str,
    orientation: str,
    reason: str,
    target_name: str,
    sample_ids: list[str],
    rows_dropped: int,
) -> LoadedDataset:
    duplicate_names = X.columns[X.columns.duplicated()].tolist()
    if duplicate_names:
        raise ValueError(f"存在重复特征名：{', '.join(map(str, duplicate_names[:5]))}")
    all_missing = X.columns[X.isna().all()].tolist()
    if all_missing:
        raise ValueError(f"以下特征完全无法转换为数值：{', '.join(map(str, all_missing[:8]))}")
    constant = [str(c) for c in X.columns if X[c].nunique(dropna=True) <= 1]
    warnings: list[str] = []
    if constant:
        X = X.drop(columns=constant)
        warnings.append(f"已删除 {len(constant)} 个常量特征")
    missing_count = int(X.isna().sum().sum())
    if missing_count:
        X = X.fillna(X.median(numeric_only=True))
        warnings.append(f"使用各特征中位数填补 {missing_count} 个缺失值")
    finite_mask = np.isfinite(X.to_numpy(dtype=float)).all(axis=1) & np.isfinite(y.to_numpy(dtype=float))
    non_finite = int((~finite_mask).sum())
    if non_finite:
        X = X.iloc[finite_mask].copy()
        y = y.iloc[finite_mask].copy()
        sample_ids = [sample_ids[i] for i, valid in enumerate(finite_mask.tolist()) if valid]
        rows_dropped += non_finite
        warnings.append(f"删除 {non_finite} 个含无穷值的样本")
    X = X.astype(float).reset_index(drop=True)
    y = y.astype(float).reset_index(drop=True)
    if len(X) < 8:
        raise ValueError(f"有效样本仅 {len(X)} 个，至少需要 8 个样本")
    if X.shape[1] < 2:
        raise ValueError(f"有效特征仅 {X.shape[1]} 个，至少需要 2 个特征")
    if y.nunique() < 2:
        raise ValueError("目标量为常量，无法进行回归与特征重要性分析")
    info = DatasetInfo(
        source_name=source_name,
        orientation=orientation,
        orientation_reason=reason,
        sample_count=len(X),
        feature_count=X.shape[1],
        target_name=target_name,
        feature_names=[str(c) for c in X.columns],
        sample_ids=sample_ids,
        missing_values_filled=missing_count,
        rows_dropped=rows_dropped,
        warnings=warnings,
    )
    return LoadedDataset(X=X, y=y, info=info)


def load_dataset(path: str | Path) -> LoadedDataset:
    path = Path(path)
    raw = _read_table(path)
    raw = raw.dropna(axis=0, how="all").dropna(axis=1, how="all")
    if raw.shape[0] < 3 or raw.shape[1] < 3:
        raise ValueError("数据表尺寸过小，无法识别目标量和特征")
    sample_score = _numeric_ratio(raw.iloc[:, 1:])
    target_row = _find_target_row(raw.iloc[:, 0])
    if target_row is not None and _numeric_ratio(raw.iloc[:, 1:]) > 0.8:
        return _load_variable_major(raw.reset_index(drop=True), path.name)
    if sample_score >= 0.65:
        return _load_sample_major(raw, path.name)
    raise ValueError(
        "无法可靠识别数据方向。支持：每行一个样本（第1列ID、第2列目标、后续为特征），"
        "或每行一个变量（第1列变量名，目标行命名为 target/y/label/bandgap）"
    )
