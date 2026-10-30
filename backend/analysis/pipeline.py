from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

from .bootstrap_analysis import run_bootstrap
from .data_loader import load_dataset
from .export import export_result_workbook
from .ga_analysis import run_ga
from .hyperparameter_search import model_params_for_analysis, tune_models
from .methods import run_all_methods
from .schemas import AnalysisJobResult
from .summary import build_summary


def _json_default(value):
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def _collect_files(output_dir: Path) -> list[dict]:
    files = []
    for path in sorted(output_dir.rglob("*")):
        if path.is_file() and path.name not in {"status.json", "logs.jsonl"}:
            relative = path.relative_to(output_dir).as_posix()
            files.append({"name": path.name, "path": relative, "size": path.stat().st_size, "type": path.suffix.lower().lstrip(".")})
    return files


def run_pipeline(job_id: str, source_path: Path, output_dir: Path, mode: str, log: Callable) -> AnalysisJobResult:
    result = AnalysisJobResult(job_id=job_id, mode=mode, random_seed=1412)
    log("stage", "阶段 1/6：解析并校验数据集", {"stage": "dataset"})
    dataset = load_dataset(source_path)
    result.dataset = dataset.info
    # The in-memory dataframe is now authoritative; discard the raw upload early.
    source_path.unlink(missing_ok=True)
    log("success", f"数据集解析完成：{dataset.info.sample_count} 个样本，{dataset.info.feature_count} 个特征", {
        "stage": "dataset", "orientation": dataset.info.orientation,
    })
    for warning in dataset.info.warnings:
        log("warning", warning, {"stage": "dataset"})

    log("stage", "阶段 2/6：模型超参数寻优与性能评估", {"stage": "tuning"})
    fitted, result.models = tune_models(dataset.X, dataset.y, mode, log)
    params = model_params_for_analysis(fitted)

    log("stage", "阶段 3/6：执行 22 种特征重要性方法", {"stage": "methods"})
    result.methods = run_all_methods(dataset.X, dataset.y, params, mode, output_dir, log)
    completed = sum(method.success for method in result.methods)
    log("success", f"22 种方法阶段完成：成功 {completed}，失败 {22 - completed}", {"stage": "methods", "success": completed, "failed": 22 - completed})

    log("stage", "阶段 4/6：生成排序汇总热图", {"stage": "summary"})
    result.summary = build_summary(result.methods, output_dir)
    log("success", "排序汇总热图已生成", {"stage": "summary"})

    log("stage", "阶段 5/6：GA 方法排序与动态分簇", {"stage": "ga"})
    result.ga = run_ga(result.methods, mode, output_dir, log)
    if result.ga.success:
        log("success", f"GA 完成：loss={result.ga.loss:.6f}", {"stage": "ga", "loss": result.ga.loss, "order": result.ga.method_order, "clusters": result.ga.method_clusters})
        log("success", "GA 排序结果：" + " -> ".join(result.ga.method_order), {"stage": "ga"})
        for cluster in result.ga.method_clusters:
            log("success", f"{cluster['name']}：{', '.join(cluster['methods'])}", {"stage": "ga", "cluster": cluster["name"]})
    else:
        log("error", f"GA 未完成：{result.ga.error}", {"stage": "ga"})

    log("stage", "阶段 6/6：Bootstrap 置信区间与全部方法统计", {"stage": "bootstrap"})
    result.bootstrap, result.all_methods_statistics = run_bootstrap(result.methods, result.ga, mode, output_dir, log)
    log("success", f"Bootstrap 完成：{len(result.bootstrap)} 个方法簇 + 全部方法", {"stage": "bootstrap"})
    if result.all_methods_statistics and result.all_methods_statistics.success:
        top = sorted(result.all_methods_statistics.statistics, key=lambda item: item["mean_advantage"], reverse=True)[:3]
        log("success", "整体 Bootstrap 摘要：" + "；".join(f"{item['feature']}={item['mean_advantage']:.3f} [{item['ci_lower']:.3f}, {item['ci_upper']:.3f}]" for item in top), {"stage": "bootstrap"})
    export_result_workbook(result, output_dir)
    result.files = _collect_files(output_dir)
    (output_dir / "result.json").write_text(json.dumps(result.to_dict(), ensure_ascii=False, indent=2, default=_json_default), encoding="utf-8")
    return result
