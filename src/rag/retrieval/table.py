from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from typing import Any
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from rag.domain.models import AuthContext, Evidence  # noqa: F401
from rag.storage import repositories as repo
from rag.storage.tables import Chunk

NUMBER_RE = re.compile(r"^(?P<prefix>[^0-9\-+.]*)(?P<number>[-+]?\d[\d,]*(?:\.\d+)?)(?P<suffix>.*)$")


class TableQueryError(Exception):
    def __init__(self, message: str, kind: str = "invalid_input") -> None:
        super().__init__(message)
        self.message = message
        self.kind = kind


@dataclass
class ParsedCell:
    raw: str
    value: Decimal | None
    prefix: str
    suffix: str

    @property
    def unit(self) -> str:
        return f"{self.prefix.strip()}|{self.suffix.strip().lower()}"


@dataclass
class TableOperationResult:
    operation: str
    value: str
    rows: list[dict[str, Any]]
    inputs: list[dict[str, Any]]
    unit: str | None = None
    note: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


def parse_cell(raw: str) -> ParsedCell:
    text = (raw or "").strip()
    match = NUMBER_RE.match(text)
    if not match:
        return ParsedCell(raw=text, value=None, prefix="", suffix="")
    number_text = match.group("number").replace(",", "")
    try:
        value = Decimal(number_text)
    except InvalidOperation:
        return ParsedCell(raw=text, value=None, prefix="", suffix="")
    return ParsedCell(raw=text, value=value, prefix=match.group("prefix"), suffix=match.group("suffix"))


def _format_value(value: Decimal, sample: ParsedCell) -> str:
    normalized = value.normalize() if value == value.to_integral_value() else value
    text = format(normalized, "f")
    if sample.prefix:
        text = f"{sample.prefix}{text}"
    if sample.suffix:
        text = f"{text}{sample.suffix}"
    return text


def _header_index(headers: list[str], name: str) -> int:
    lowered = [h.strip().lower() for h in headers]
    target = name.strip().lower()
    if target in lowered:
        return lowered.index(target)
    raise TableQueryError(f"Column '{name}' not found in headers {headers}", kind="invalid_input")


def query_table(
    session: Session,
    auth: AuthContext,
    store,
    *,
    allowed_versions: set[UUID] | None = None,
    table_evidence_id: UUID | None = None,
    table_ref: str | None = None,
    select_columns: list[str] | None = None,
    row_filters: dict[str, str] | None = None,
    operation: str = "extract",
    operand_column: str | None = None,
    second_operand_column: str | None = None,
) -> TableOperationResult:
    chunk: Chunk | None
    if table_evidence_id is not None:
        chunk = repo.get_chunk_by_id_tenant(session, auth.tenant_id, table_evidence_id)
        if chunk is None or (allowed_versions is not None and chunk.version_id not in allowed_versions):
            raise TableQueryError("Table evidence not found in the authorized snapshot", kind="forbidden")
        if not chunk.artifact_key:
            raise TableQueryError("Selected evidence has no structured table artifact", kind="insufficient_evidence")
        payload = json.loads(store.get_bytes(chunk.artifact_key).decode("utf-8"))
    elif table_ref:
        tenant_prefix = f"tenants/{auth.tenant_id}/"
        if not table_ref.startswith(tenant_prefix) or "/tables/" not in table_ref:
            raise TableQueryError("Table reference is not in tenant scope", kind="forbidden")
        chunk = session.scalar(
            select(Chunk)
            .where(Chunk.tenant_id == auth.tenant_id, Chunk.artifact_key == table_ref)
            .limit(1)
        )
        if chunk is None or (allowed_versions is not None and chunk.version_id not in allowed_versions):
            raise TableQueryError("Table reference is not authorized in this snapshot", kind="forbidden")
        payload = json.loads(store.get_bytes(table_ref).decode("utf-8"))
    else:
        raise TableQueryError("Either table_evidence_id or table_ref is required", kind="invalid_input")

    grid: list[list[str]] = payload.get("grid") or []
    if len(grid) < 2:
        raise TableQueryError("Table has no data rows", kind="insufficient_evidence")
    headers = [str(h) for h in grid[0]]
    data_rows = grid[1:]

    selected_indices: list[int] = []
    if select_columns:
        selected_indices = [_header_index(headers, column) for column in select_columns]
    rows_with_values: list[dict[str, Any]] = []
    for raw_row in data_rows:
        row = {headers[i]: str(raw_row[i]) for i in range(min(len(headers), len(raw_row)))}
        if row_filters:
            matched = True
            for column, expected in row_filters.items():
                idx = _header_index(headers, column)
                cell = str(raw_row[idx]) if idx < len(raw_row) else ""
                if expected.strip().lower() not in cell.strip().lower():
                    matched = False
                    break
            if not matched:
                continue
        rows_with_values.append({"raw": raw_row, "row": row})

    if operation == "extract":
        result_rows = []
        for entry in rows_with_values:
            if selected_indices:
                projected = {headers[i]: entry["row"].get(headers[i], "") for i in selected_indices}
            else:
                projected = dict(entry["row"])
            result_rows.append(projected)
        return TableOperationResult(operation="extract", value=json.dumps(result_rows, ensure_ascii=False), rows=result_rows, inputs=[])

    if not rows_with_values:
        raise TableQueryError("No rows matched the row filters", kind="insufficient_evidence")

    value_column = operand_column
    if value_column is None:
        raise TableQueryError("operand_column is required for numeric operations", kind="invalid_input")
    value_index = _header_index(headers, value_column)

    cells: list[ParsedCell] = []
    inputs: list[dict[str, Any]] = []
    for entry in rows_with_values:
        raw_row = entry["raw"]
        cell_text = str(raw_row[value_index]) if value_index < len(raw_row) else ""
        parsed = parse_cell(cell_text)
        cells.append(parsed)
        inputs.append({"row": entry["row"], "column": value_column, "raw": cell_text, "value": str(parsed.value) if parsed.value is not None else None, "unit": parsed.unit})

    numeric_cells = [cell for cell in cells if cell.value is not None]
    if len(numeric_cells) != len(cells):
        missing = [cell.raw for cell in cells if cell.value is None]
        raise TableQueryError(f"Non-numeric or missing values in column '{value_column}': {missing[:5]}", kind="invalid_input")
    units = {cell.unit for cell in numeric_cells}
    if len(units) > 1:
        raise TableQueryError(f"Incompatible units in column '{value_column}': {sorted(units)}", kind="invalid_input")
    unit = numeric_cells[0].unit

    if operation in ("sum", "average", "min", "max", "count"):
        values = [cell.value for cell in numeric_cells if cell.value is not None]
        if operation == "sum":
            computed = sum(values, Decimal("0"))
            sample = numeric_cells[0]
        elif operation == "average":
            computed = sum(values, Decimal("0")) / Decimal(len(values))
            sample = numeric_cells[0]
        elif operation == "min":
            computed = min(values)
            sample = min(numeric_cells, key=lambda c: c.value or Decimal("0"))
        elif operation == "max":
            computed = max(values)
            sample = max(numeric_cells, key=lambda c: c.value or Decimal("0"))
        else:
            return TableOperationResult(operation="count", value=str(len(values)), rows=[], inputs=inputs, unit=None)
        return TableOperationResult(
            operation=operation,
            value=_format_value(computed, sample),
            rows=[],
            inputs=inputs,
            unit=unit,
            extra={"numeric_value": str(computed)},
        )

    if operation in ("difference", "percent_change"):
        if second_operand_column:
            second_index = _header_index(headers, second_operand_column)
            other_cells: list[ParsedCell] = []
            for entry in rows_with_values:
                raw_row = entry["raw"]
                text = str(raw_row[second_index]) if second_index < len(raw_row) else ""
                other_cells.append(parse_cell(text))
            other_numeric = [cell for cell in other_cells if cell.value is not None]
            if len(other_numeric) != len(other_cells) or not other_numeric:
                raise TableQueryError(
                    "Second operand column has missing or insufficient numeric values", kind="invalid_input"
                )
            if len({cell.unit for cell in other_numeric}) > 1:
                raise TableQueryError(f"Incompatible units in column '{second_operand_column}'", kind="invalid_input")
            if other_numeric[0].unit != unit:
                raise TableQueryError(
                    f"Incompatible units between '{value_column}' ({unit}) and '{second_operand_column}' ({other_numeric[0].unit})",
                    kind="invalid_input",
                )
            first, second = numeric_cells[0], other_numeric[0]
            assert first.value is not None and second.value is not None
            if operation == "difference":
                computed = second.value - first.value
                return TableOperationResult(
                    operation="difference",
                    value=_format_value(computed, second),
                    rows=[],
                    inputs=inputs,
                    unit=unit,
                    extra={"numeric_value": str(computed), "second_column": second_operand_column},
                )
            if first.value == 0:
                raise TableQueryError("Cannot compute percent_change from a zero base value", kind="invalid_input")
            pct = (second.value - first.value) / first.value * Decimal("100")
            return TableOperationResult(
                operation="percent_change",
                value=f"{pct.quantize(Decimal('0.01'))}%",
                rows=[],
                inputs=inputs,
                unit="%",
                extra={"numeric_value": str(pct), "second_column": second_operand_column},
            )
        if len(numeric_cells) < 2:
            raise TableQueryError(f"Operation '{operation}' requires at least two rows", kind="invalid_input")
        first, second = numeric_cells[0], numeric_cells[1]
        assert first.value is not None and second.value is not None
        if operation == "difference":
            computed = second.value - first.value
            return TableOperationResult(
                operation=operation,
                value=_format_value(computed, second),
                rows=[],
                inputs=inputs,
                unit=unit,
                extra={"numeric_value": str(computed)},
            )
        if first.value == 0:
            raise TableQueryError("Cannot compute percent_change from a zero base value", kind="invalid_input")
        pct = (second.value - first.value) / first.value * Decimal("100")
        return TableOperationResult(
            operation=operation,
            value=f"{pct.quantize(Decimal('0.01'))}%",
            rows=[],
            inputs=inputs,
            unit="%",
            extra={"numeric_value": str(pct)},
        )


    raise TableQueryError(f"Unsupported operation: {operation}", kind="invalid_input")


def table_evidence_text(result: TableOperationResult) -> str:
    detail = result.value
    return f"Structured table result ({result.operation}): {detail}"
