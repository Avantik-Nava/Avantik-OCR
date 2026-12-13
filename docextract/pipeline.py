"""End-to-end pipeline: OCR -> layout -> normalized Document -> JSON/Excel export."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import pandas as pd
from openpyxl.styles import Font

from .layout import Document, Field, build_document
from .normalize import normalize_value
from .ocr import OcrEngine, find_images

EXCEL_EXTS = {".xlsx", ".xlsm"}
MAX_COL_WIDTH = 80


class Extractor:
    def __init__(self, max_side: int = 2000, normalize: bool = True):
        self.engine = OcrEngine(max_side=max_side)
        self.normalize = normalize

    def extract(self, path: str | Path) -> Document:
        words, size = self.engine.run(path)
        doc = build_document(words, size, Path(path).name)
        if not self.normalize:
            return doc
        fields = [
            Field(f.section, f.label, normalize_value(f.value), f.conf)
            for f in doc.fields
        ]
        return Document(doc.file, doc.page_size, fields, doc.blocks, doc.tables, doc.raw_lines)


def extract_all(images: list[Path], extractor: Extractor) -> list[Document]:
    docs: list[Document] = []
    total = len(images)
    for idx, img in enumerate(images, start=1):
        doc = extractor.extract(img)
        docs.append(doc)
        print(
            f"[{idx}/{total}] {img.name}: {len(doc.fields)} fields, "
            f"{len(doc.tables)} tables, {len(doc.blocks)} blocks, "
            f"{len(doc.raw_lines)} lines"
        )
    return docs


def document_to_dict(doc: Document) -> dict:
    return {
        "file": doc.file,
        "page_size": list(doc.page_size),
        "fields": [asdict(f) for f in doc.fields],
        "blocks": [
            {"section": b.section, "lines": b.lines, "text": b.text}
            for b in doc.blocks
        ],
        "tables": [asdict(t) for t in doc.tables],
        "lines": doc.raw_lines,
    }


def save_json(docs: list[Document], path: str | Path, pretty: bool = True) -> None:
    payload = [document_to_dict(d) for d in docs]
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2 if pretty else None)


def _autosize(ws) -> None:
    for col in ws.columns:
        width = max(len(str(c.value or "")) for c in col)
        ws.column_dimensions[col[0].column_letter].width = min(
            max(width + 2, 10), MAX_COL_WIDTH
        )
    for cell in ws[1]:
        cell.font = Font(bold=True)


def _write_df(writer, df: pd.DataFrame, sheet: str) -> None:
    df.to_excel(writer, sheet_name=sheet, index=False)
    _autosize(writer.sheets[sheet])


def save_excel(docs: list[Document], path: str | Path) -> None:
    summary = [
        {
            "file": d.file,
            "page_w": d.page_size[0],
            "page_h": d.page_size[1],
            "fields": len(d.fields),
            "tables": len(d.tables),
            "blocks": len(d.blocks),
            "lines": len(d.raw_lines),
            "avg_confidence": round(
                sum(ln["confidence"] for ln in d.raw_lines) / len(d.raw_lines), 4
            )
            if d.raw_lines
            else 0.0,
        }
        for d in docs
    ]
    fields = [
        {
            "file": d.file,
            "section": f.section,
            "label": f.label,
            "value": f.value,
            "confidence": f.conf,
        }
        for d in docs
        for f in d.fields
    ]
    blocks = [
        {"file": d.file, "section": b.section, "line_no": i + 1, "text": line}
        for d in docs
        for b in d.blocks
        for i, line in enumerate(b.lines)
    ]
    raw = [
        {"file": d.file, "line_no": ln["line_no"], "text": ln["text"],
         "y": ln["y"], "confidence": ln["confidence"]}
        for d in docs
        for ln in d.raw_lines
    ]

    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        _write_df(
            writer,
            pd.DataFrame(
                summary,
                columns=[
                    "file",
                    "page_w",
                    "page_h",
                    "fields",
                    "tables",
                    "blocks",
                    "lines",
                    "avg_confidence",
                ],
            ),
            "Summary",
        )
        _write_df(
            writer,
            pd.DataFrame(
                fields, columns=["file", "section", "label", "value", "confidence"]
            ),
            "Fields",
        )
        _write_df(
            writer,
            pd.DataFrame(blocks, columns=["file", "section", "line_no", "text"]),
            "Blocks",
        )
        _write_df(
            writer,
            pd.DataFrame(
                raw, columns=["file", "line_no", "text", "y", "confidence"]
            ),
            "Raw",
        )

        table_no = 0
        for doc in docs:
            for table in doc.tables:
                table_no += 1
                name = f"Table{table_no}"[:31]
                header = ["file", "section", "row_no"] + list(table.headers)
                rows = [
                    [doc.file, table.section, i + 1] + list(row)
                    for i, row in enumerate(table.rows)
                ]
                _write_df(writer, pd.DataFrame(rows, columns=header), name)


def save(docs: list[Document], path: str | Path, pretty: bool = True) -> None:
    out = Path(path)
    if out.suffix.lower() in EXCEL_EXTS:
        save_excel(docs, out)
    else:
        save_json(docs, out, pretty=pretty)


__all__ = [
    "Extractor",
    "extract_all",
    "find_images",
    "document_to_dict",
    "save",
    "save_json",
    "save_excel",
]
