"""
평가 스크립트(evaluate.py, evaluate_voice.py)의 결과를 엑셀(.xlsx)로 저장하는 공용 헬퍼.

시트 구성:
  - "요약": summary 딕셔너리를 항목/값 2열 표로 저장
  - "결과": results(딕셔너리 리스트)를 문항별 표로 저장 (헤더 = 첫 행 키 기준)
"""

from openpyxl import Workbook
from openpyxl.styles import Font
from openpyxl.utils import get_column_letter


def _autosize(ws, min_width: int = 8, max_width: int = 60):
    for col_cells in ws.columns:
        length = max((len(str(c.value)) if c.value is not None else 0) for c in col_cells)
        letter = get_column_letter(col_cells[0].column)
        ws.column_dimensions[letter].width = max(min_width, min(max_width, length + 2))


def save_results_xlsx(path: str, summary: dict, results: list[dict]) -> None:
    wb = Workbook()

    ws_summary = wb.active
    ws_summary.title = "요약"
    ws_summary.append(["항목", "값"])
    for cell in ws_summary[1]:
        cell.font = Font(bold=True)
    for k, v in summary.items():
        ws_summary.append([k, v])
    _autosize(ws_summary)

    ws_results = wb.create_sheet("결과")
    if results:
        headers = list(results[0].keys())
        ws_results.append(headers)
        for cell in ws_results[1]:
            cell.font = Font(bold=True)
        for row in results:
            ws_results.append([row.get(h) for h in headers])
        ws_results.freeze_panes = "A2"
    _autosize(ws_results)

    wb.save(path)
