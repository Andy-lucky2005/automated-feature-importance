from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.feature_selection import mutual_info_regression
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from .plotting import plot_correlation_matrix, plot_importance
from .schemas import MethodImportanceResult

try:
    import shap
except Exception:  # pragma: no cover
    shap = None
try:
    from xgboost import XGBRegressor
except Exception:  # pragma: no cover
    XGBRegressor = None


SEED = 1412
METHODS = [
    ("Pearson", "model_free", None, "pearson"),
    ("Spearman", "model_free", None, "spearman"),
    ("MI", "model_free", None, "mi"),
    ("RF-MDI", "mdi", "Random Forest", "mdi"),
    ("RF-PFI", "permutation", "Random Forest", "pfi"),
    ("RF-KernelSHAP", "kernel_shap", "Random Forest", "kernel"),
    ("RF-TreeSHAP", "tree_shap", "Random Forest", "tree"),
    ("GBRT-MDI", "mdi", "GBRT", "mdi"),
    ("GBRT-PFI", "permutation", "GBRT", "pfi"),
    ("GBRT-KernelSHAP", "kernel_shap", "GBRT", "kernel"),
    ("GBRT-TreeSHAP", "tree_shap", "GBRT", "tree"),
    ("XGBoost-MDI", "mdi", "XGBoost", "mdi"),
    ("XGBoost-PFI", "permutation", "XGBoost", "pfi"),
    ("XGBoost-KernelSHAP", "kernel_shap", "XGBoost", "kernel"),
    ("XGBoost-TreeSHAP", "tree_shap", "XGBoost", "tree"),
    ("LR-coef", "coefficient", "Linear Regression", "coef"),
    ("LR-PFI", "permutation", "Linear Regression", "pfi"),
    ("LR-KernelSHAP", "kernel_shap", "Linear Regression", "linear_shap"),
    ("MLP-KernelSHAP", "kernel_shap", "MLP", "kernel"),
    ("MLP-PFI", "permutation", "MLP", "pfi"),
    ("SVR-PFI", "permutation", "SVR", "pfi"),
    ("SVR-KernelSHAP", "kernel_shap", "SVR", "kernel"),
]


def _clean_params(model_name: str, params: dict[str, Any]) -> dict[str, Any]:
    result = dict(params)
    for key in ("n_jobs", "verbose", "warm_start"):
        result.pop(key, None)
    if model_name == "MLP":
        result["max_iter"] = int(result.get("max_iter", 2000))
        result["random_state"] = SEED
    if model_name in {"Random Forest", "XGBoost"}:
        result["random_state"] = SEED
        result["n_jobs"] = -1
    if model_name == "GBRT":
        result["random_state"] = SEED
    return result


def _build_model(model_name: str, params: dict[str, Any]):
    params = _clean_params(model_name, params)
    if model_name == "Random Forest": return RandomForestRegressor(**params)
    if model_name == "GBRT": return GradientBoostingRegressor(**params)
    if model_name == "XGBoost":
        if XGBRegressor is None: raise RuntimeError("xgboost 未安装")
        return XGBRegressor(**params)
    if model_name == "Linear Regression": return LinearRegression()
    if model_name == "MLP": return MLPRegressor(**params)
    if model_name == "SVR": return SVR(**params)
    raise ValueError(f"未知模型：{model_name}")


def _rank(values: np.ndarray) -> tuple[list[int], list[int]]:
    asc = np.argsort(values, kind="stable")
    ga = np.empty(len(values), dtype=int)
    ga[np.argsort(values, kind="stable")[::-1]] = np.arange(1, len(values) + 1)
    return asc.tolist(), ga.tolist()


def _fold_importance(X, y, model_name, params, kind, mode):
    folds = min(10 if mode == "full" else 3, max(2, len(X) // 4))
    cv = KFold(n_splits=folds, shuffle=True, random_state=SEED)
    importances, maes, r2s = [], [], []
    scaled_model = model_name in {"Linear Regression", "MLP", "SVR", "XGBoost"}
    for train_idx, val_idx in cv.split(X):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
        if scaled_model:
            scaler = StandardScaler()
            train_data = scaler.fit_transform(X_train)
            val_data = scaler.transform(X_val)
        else:
            train_data, val_data = X_train, X_val
        model = _build_model(model_name, params)
        model.fit(train_data, y_train)
        prediction = model.predict(val_data)
        maes.append(float(mean_absolute_error(y_val, prediction)))
        r2s.append(float(r2_score(y_val, prediction)))
        if kind == "mdi":
            importance = np.asarray(model.feature_importances_)
        elif kind == "coef":
            importance = np.abs(np.asarray(model.coef_))
        elif kind == "pfi":
            result = permutation_importance(model, val_data, y_val, n_repeats=50 if mode == "full" else 5, random_state=SEED, n_jobs=-1)
            importance = result.importances_mean
        elif kind in {"tree", "linear_shap", "kernel"}:
            if shap is None: raise RuntimeError("shap 未安装")
            if kind == "tree":
                explainer = shap.TreeExplainer(model)
                shap_values = explainer.shap_values(val_data)
            elif kind == "linear_shap":
                explainer = shap.LinearExplainer(model, train_data)
                shap_values = explainer.shap_values(val_data)
            else:
                background_size = min(50 if mode == "full" else 12, len(train_data))
                explain_size = min(len(val_data), 50 if mode == "full" else 8)
                rng = np.random.default_rng(SEED)
                bg_idx = rng.choice(len(train_data), background_size, replace=False)
                background = np.asarray(train_data)[bg_idx]
                explained = np.asarray(val_data)[:explain_size]
                if scaled_model:
                    predict = lambda data: model.predict(np.asarray(data))
                else:
                    predict = lambda data: model.predict(pd.DataFrame(np.asarray(data), columns=X.columns))
                explainer = shap.KernelExplainer(predict, background)
                shap_values = explainer.shap_values(explained, nsamples=100 if mode == "full" else min(40, 2 * X.shape[1] + 1), silent=True)
            if hasattr(shap_values, "values"):
                shap_values = shap_values.values
            importance = np.abs(np.asarray(shap_values)).mean(axis=0)
        else:
            raise ValueError(kind)
        importances.append(np.asarray(importance, dtype=float))
    return np.mean(importances, axis=0), importances, maes, r2s


def run_method(name, family, model_name, kind, X, y, model_params, mode, output_dir):
    started = time.perf_counter()
    feature_names = [str(c) for c in X.columns]
    corr_matrix = None
    if kind == "pearson":
        values = np.array([abs(np.corrcoef(X.iloc[:, i], y)[0, 1]) for i in range(X.shape[1])])
        corr_matrix = pd.concat([y.rename(str(y.name or "target")), X], axis=1).corr(method="pearson").abs().to_numpy()
        folds, maes, r2s = [], [], []
    elif kind == "spearman":
        values = np.array([abs(np.corrcoef(rankdata(X.iloc[:, i]), rankdata(y))[0, 1]) for i in range(X.shape[1])])
        corr_matrix = pd.concat([y.rename(str(y.name or "target")), X], axis=1).corr(method="spearman").abs().to_numpy()
        folds, maes, r2s = [], [], []
    elif kind == "mi":
        values = mutual_info_regression(StandardScaler().fit_transform(X), y, random_state=SEED)
        folds, maes, r2s = [], [], []
    else:
        if model_name not in model_params:
            raise RuntimeError(f"{model_name} 超参数寻优失败，无法运行依赖方法")
        values, folds, maes, r2s = _fold_importance(X, y, model_name, model_params[model_name], kind, mode)
    values = np.nan_to_num(np.asarray(values, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    ranking, ga_ranks = _rank(values)
    plot_name = f"methods/{name}.png"
    plot_path = output_dir / plot_name
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    if corr_matrix is not None:
        target_label = str(y.name or "target")
        ordered = np.argsort(np.r_[1.0, values])[::-1]
        labels = [target_label] + feature_names
        plot_correlation_matrix(corr_matrix[np.ix_(ordered, ordered)], [labels[i] for i in ordered], name, plot_path)
    else:
        plot_importance(feature_names, values, name, family, plot_path)
    data_name = f"methods/{name}.csv"
    pd.DataFrame({"feature": feature_names, "importance": values, "ga_rank": ga_ranks}).to_csv(output_dir / data_name, index=False)
    return MethodImportanceResult(
        name=name, family=family, model=model_name, success=True,
        feature_names=feature_names, importance_values=values.tolist(),
        ranking_ascending=ranking, ranking_feature_names=[feature_names[i] for i in ranking],
        ga_ranks=ga_ranks, fold_importances=[x.tolist() for x in folds], fold_mae=maes, fold_r2=r2s,
        plot=plot_name, data_file=data_name, duration_seconds=round(time.perf_counter() - started, 3),
    )


def run_all_methods(X, y, model_params, mode, output_dir: Path, log: Callable):
    results = []
    for index, spec in enumerate(METHODS, 1):
        name, family, model, kind = spec
        log("info", f"[{index}/22] 开始 {name}", {"stage": "methods", "method": name, "index": index})
        try:
            result = run_method(name, family, model, kind, X, y, model_params, mode, output_dir)
            log("success", f"[{index}/22] {name} 完成（{result.duration_seconds:.1f}s）", {"stage": "methods", "method": name})
        except Exception as exc:
            result = MethodImportanceResult(name=name, family=family, model=model, success=False, feature_names=[str(c) for c in X.columns], error=str(exc))
            log("error", f"[{index}/22] {name} 失败，继续后续方法：{exc}", {"stage": "methods", "method": name})
        results.append(result)
    return results
