"""Simple OCR: RapidOCR / PaddleOCR directly on raw images + PDFs -> 2-sheet Excel.
Every detected text box = one row. No grouping/preprocessing that drops lines."""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import fitz
import numpy as np
import pandas as pd
from PIL import Image
from openpyxl.styles import Font

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
PDF_EXTS = {".pdf"}


def run_rapid(arr: np.ndarray) -> list[tuple[str, float]]:
    from rapidocr_onnxruntime import RapidOCR
    engine = RapidOCR()
    result, _ = engine(arr)
    rows: list[tuple[str, float]] = []
    if result:
        for _box, text, score in result:
            rows.append((str(text), round(float(score), 4)))
    return rows


def run_paddle(arr: np.ndarray) -> list[tuple[str, float]]:
    from paddleocr import PaddleOCR
    engine = PaddleOCR(use_angle_cls=True, lang="en", show_log=False)
    result = engine.ocr(arr, cls=True)
    rows: list[tuple[str, float]] = []
    if result and result[0]:
        for _box, (text, score) in result[0]:
            rows.append((str(text), round(float(score), 4)))
    return rows


ENGINES = {"rapid": run_rapid, "paddle": run_paddle}


def ocr_source(path: str | Path, engine_name: str, dpi: int) -> list[dict]:
    func = ENGINES[engine_name]
    suffix = Path(path).suffix.lower()
    out: list[dict] = []
    if suffix in PDF_EXTS:
        doc = fitz.open(path)
        for i, page in enumerate(doc, start=1):
            pix = page.get_pixmap(dpi=dpi)
            tmp = Path(tempfile.mkdtemp(prefix="ocr_pdf_")) / f"p{i}.png"
            pix.save(tmp)
            arr = np.asarray(Image.open(tmp).convert("RGB"))
            for j, (text, conf) in enumerate(func(arr), start=1):
                out.append({"file": Path(path).name, "page": i, "line_no": j, "text": text, "confidence": conf})
    else:
        arr = np.asarray(Image.open(path).convert("RGB"))
        for j, (text, conf) in enumerate(func(arr), start=1):
            out.append({"file": Path(path).name, "page": 1, "line_no": j, "text": text, "confidence": conf})
    return out


def find_files(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS | PDF_EXTS)


def main() -> int:
    parser = argparse.ArgumentParser(description="Simple OCR: every detected box -> 2-sheet Excel")
    parser.add_argument("input", nargs="?", default=".", help="image, pdf, or folder")
    parser.add_argument("-o", "--output", default="ocr_alltext.xlsx", help="output .xlsx path")
    parser.add_argument("--engine", choices=["rapid", "paddle"], default="rapid")
    parser.add_argument("--dpi", type=int, default=200, help="PDF render DPI")
    args = parser.parse_args()

    src = Path(args.input)
    if not src.exists():
        print(f"Not found: {src}", file=sys.stderr)
        return 1

    targets = [src] if src.is_file() else find_files(src)
    if not targets:
        print("No images or PDFs found.", file=sys.stderr)
        return 1

    line_rows, summary_rows = [], []
    for idx, tgt in enumerate(targets, start=1):
        rows = ocr_source(tgt, args.engine, args.dpi)
        line_rows.extend(rows)
        pages = sorted({r["page"] for r in rows})
        summary_rows.append({
            "file": tgt.name, "pages": len(pages), "lines": len(rows),
            "characters": sum(len(r["text"]) for r in rows),
            "avg_confidence": round(sum(r["confidence"] for r in rows) / len(rows), 4) if rows else 0.0,
        })
        print(f"[{idx}/{len(targets)}] {tgt.name}: {len(rows)} lines")

    with pd.ExcelWriter(args.output, engine="openpyxl") as writer:
        def write(df: pd.DataFrame, sheet: str, cols=None):
            if cols:
                df = df[cols]
            df.to_excel(writer, sheet_name=sheet, index=False)
            ws = writer.sheets[sheet]
            for col in ws.columns:
                width = max(len(str(c.value or "")) for c in col)
                ws.column_dimensions[col[0].column_letter].width = min(max(width + 2, 10), 80)
            for cell in ws[1]:
                cell.font = Font(bold=True)

        write(pd.DataFrame(summary_rows, columns=["file", "pages", "lines", "characters", "avg_confidence"]), "Summary")
        write(pd.DataFrame(line_rows, columns=["file", "page", "line_no", "text", "confidence"]), "Extracted")

    print(f"\nSaved {len(targets)} file(s) -> {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
