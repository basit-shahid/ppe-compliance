"""CSV and Excel exports for PPE inspection reports."""
from __future__ import annotations

import csv
import os
import tempfile
from pathlib import Path
from typing import Any

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter


def _safe(value: Any) -> Any:
    """Prevent user supplied text from being interpreted as a spreadsheet formula."""
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + value
    return value


def _atomic_write(path: Path, writer) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    temporary = Path(name)
    try:
        writer(temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_reports(run: Path, metrics: dict, headers: list[str], rows: list[list]) -> None:
    run = Path(run)

    def csv_writer(path: Path) -> None:
        with path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow([_safe(v) for v in headers])
            writer.writerows([_safe(v) for v in row] for row in rows)

    def xlsx_writer(path: Path) -> None:
        book = Workbook()
        summary = book.active
        summary.title = "Summary"
        summary.append(["Metric", "Value"])
        for key, value in metrics.items():
            summary.append([_safe(key), _safe(value)])
        details = book.create_sheet("Details")
        details.append([_safe(v) for v in headers])
        for row in rows:
            details.append([_safe(v) for v in row])
        for sheet in (summary, details):
            sheet.freeze_panes = "A2"
            sheet.auto_filter.ref = sheet.dimensions
            for cell in sheet[1]:
                cell.font = Font(bold=True, color="FFFFFF")
                cell.fill = PatternFill("solid", fgColor="24476B")
                cell.alignment = Alignment(vertical="center")
            for column in sheet.columns:
                letter = get_column_letter(column[0].column)
                sheet.column_dimensions[letter].width = min(48, max(12, max(len(str(c.value or "")) for c in column) + 2))
        for row in details.iter_rows(min_row=2):
            for cell in row:
                status = str(cell.value or "").casefold()
                if len(str(cell.value or "")) > 46:
                    cell.alignment = Alignment(wrap_text=True, vertical="top")
                if status == "review required":
                    cell.fill = PatternFill("solid", fgColor="FFF0C2")
                elif status == "ppe detected":
                    cell.fill = PatternFill("solid", fgColor="D9EAD3")
                elif status in {"potential violation", "flagged"}:
                    cell.fill = PatternFill("solid", fgColor="F4CCCC")
        book.save(path)

    _atomic_write(run / "inspection.csv", csv_writer)
    _atomic_write(run / "inspection.xlsx", xlsx_writer)
