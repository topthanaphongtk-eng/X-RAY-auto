import os
import csv
import numpy as np
from datetime import datetime


class ReportGenerator:
    """Export classification results to CSV/Excel."""

    def export_csv(self, results: list, filepath: str):
        """Export per-image results to CSV.
        results: list of dicts with keys: filename, true_label, pred_label,
                 confidence, approach, probabilities
        """
        if not results:
            return
        fieldnames = list(results[0].keys())
        with open(filepath, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in results:
                writer.writerow(row)

    def export_excel(self, per_image_results: list, comparison: dict,
                     filepath: str, class_labels: list = None):
        """Export comprehensive results to Excel.
        Sheet 1: Per-image results
        Sheet 2: Summary metrics
        Sheet 3: Confusion matrices
        """
        try:
            from openpyxl import Workbook
            from openpyxl.styles import Font, PatternFill, Alignment
        except ImportError:
            print("openpyxl not available, falling back to CSV")
            self.export_csv(per_image_results, filepath.replace(".xlsx", ".csv"))
            return

        wb = Workbook()

        # Sheet 1: Per-image results
        ws1 = wb.active
        ws1.title = "Per-Image Results"
        if per_image_results:
            headers = list(per_image_results[0].keys())
            ws1.append(headers)
            for cell in ws1[1]:
                cell.font = Font(bold=True)
                cell.fill = PatternFill(start_color="CCE5FF", fill_type="solid")
            for row in per_image_results:
                ws1.append([str(row.get(h, "")) for h in headers])

        # Sheet 2: Summary metrics
        ws2 = wb.create_sheet("Summary")
        ws2.append(["Approach", "Macro F1", "Weighted F1", "Accuracy"])
        for cell in ws2[1]:
            cell.font = Font(bold=True)
            cell.fill = PatternFill(start_color="CCE5FF", fill_type="solid")
        for name, data in comparison.items():
            ws2.append([name,
                        round(data["macro_f1"], 4),
                        round(data["weighted_f1"], 4),
                        round(data["accuracy"], 4)])

        # Per-class metrics
        ws2.append([])
        ws2.append(["Per-Class Metrics"])
        if class_labels:
            for cl in class_labels:
                ws2.append([])
                ws2.append([cl])
                ws2.append(["Approach", "Precision", "Recall", "F1"])
                for name, data in comparison.items():
                    if cl in data.get("per_class", {}):
                        m = data["per_class"][cl]
                        ws2.append([name,
                                    round(m["precision"], 4),
                                    round(m["recall"], 4),
                                    round(m["f1"], 4)])

        # Sheet 3: Confusion matrices
        ws3 = wb.create_sheet("Confusion Matrices")
        row_num = 1
        for name, data in comparison.items():
            ws3.cell(row=row_num, column=1, value=name).font = Font(bold=True)
            row_num += 1
            if class_labels:
                ws3.cell(row=row_num, column=1, value="Actual \\ Predicted")
                for j, cl in enumerate(class_labels):
                    ws3.cell(row=row_num, column=j + 2, value=cl)
                row_num += 1
                cm = data.get("confusion_matrix")
                if cm is not None:
                    for i, cl in enumerate(class_labels):
                        ws3.cell(row=row_num, column=1, value=cl)
                        for j in range(len(class_labels)):
                            ws3.cell(row=row_num, column=j + 2, value=int(cm[i, j]))
                        row_num += 1
            row_num += 2

        # Add timestamp
        ws2.append([])
        ws2.append([f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"])

        wb.save(filepath)
