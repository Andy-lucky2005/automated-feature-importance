from __future__ import annotations

from pathlib import Path

import pandas as pd

from .schemas import AnalysisJobResult


def export_result_workbook(result: AnalysisJobResult, output_dir: Path) -> str:
    path = output_dir / "analysis_results.xlsx"
    successful = [method for method in result.methods if method.success]
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        dataset = result.dataset
        pd.DataFrame([
            ["Job ID", result.job_id], ["Mode", result.mode], ["Random seed", result.random_seed],
            ["Source", dataset.source_name], ["Orientation", dataset.orientation],
            ["Samples", dataset.sample_count], ["Features", dataset.feature_count],
            ["Target", dataset.target_name], ["Missing values filled", dataset.missing_values_filled],
            ["Rows dropped", dataset.rows_dropped],
        ], columns=["Field", "Value"]).to_excel(writer, sheet_name="Overview", index=False)
        pd.DataFrame([{
            "model": model.name, "success": model.success, "mae": model.mae, "rmse": model.rmse, "r2": model.r2,
            "best_params": str(model.best_params), "cv_folds": model.cv_folds,
            "train_samples": model.train_samples, "test_samples": model.test_samples, "error": model.error,
        } for model in result.models]).to_excel(writer, sheet_name="Models", index=False)
        pd.DataFrame({method.name: method.ga_ranks for method in successful}, index=dataset.feature_names).to_excel(writer, sheet_name="GA Ranks", index_label="feature")
        pd.DataFrame({method.name: method.importance_values for method in successful}, index=dataset.feature_names).to_excel(writer, sheet_name="Importance", index_label="feature")
        pd.DataFrame({method.name: pd.Series(method.ranking_ascending) for method in successful}).to_excel(writer, sheet_name="Ascending Rankings", index_label="position")
        if result.ga and result.ga.success:
            pd.DataFrame({"position": range(1, len(result.ga.method_order) + 1), "method": result.ga.method_order}).to_excel(writer, sheet_name="GA Method Order", index=False)
            pd.DataFrame([{"cluster": cluster["name"], "methods": ", ".join(cluster["methods"])} for cluster in result.ga.method_clusters]).to_excel(writer, sheet_name="Method Clusters", index=False)
        bootstrap_rows = []
        for group in [*result.bootstrap, result.all_methods_statistics]:
            if group and group.success:
                bootstrap_rows.extend({"group": group.name, "methods": ", ".join(group.methods), **{k: v for k, v in row.items() if k != "method_margins"}} for row in group.statistics)
        pd.DataFrame(bootstrap_rows).to_excel(writer, sheet_name="Bootstrap", index=False)
        for sheet in writer.book.worksheets:
            sheet.freeze_panes = "A2"
            sheet.auto_filter.ref = sheet.dimensions
            sheet.sheet_view.showGridLines = False
            for cell in sheet[1]:
                cell.font = cell.font.copy(bold=True, color="FFFFFF")
                cell.fill = cell.fill.copy(fill_type="solid", fgColor="0F6B56")
            for column in sheet.columns:
                letter = column[0].column_letter
                width = min(42, max(11, max(len(str(cell.value or "")) for cell in column) + 2))
                sheet.column_dimensions[letter].width = width
    return path.name
