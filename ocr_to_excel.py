"""Extract text from images with RapidOCR and save it structured in Excel."""

import argparse
import sys
from pathlib import Path

import pandas as pd
from openpyxl.styles import Font
from rapidocr_onnxruntime import RapidOCR

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def find_images(folder: Path) -> list[Path]:
    return sorted(
        p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )


def ocr_image(engine: RapidOCR, path: Path) -> list[dict]:
    result, _ = engine(str(path))
    if not result:
        return []
    rows = []
    for i, (box, text, score) in enumerate(result, start=1):
        rows.append(
            {
                "file": path.name,
                "line_no": i,
                "text": text,
                "confidence": round(float(score), 4),
                "box": ";".join(f"{int(x)},{int(y)}" for x, y in box),
            }
        )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="OCR images to Excel with RapidOCR")
    parser.add_argument("input", nargs="?", default=".", help="image file or folder")
    parser.add_argument("-o", "--output", default="ocr_results.xlsx", help="output .xlsx path")
    args = parser.parse_args()

    src = Path(args.input)
    if not src.exists():
        print(f"Not found: {src}", file=sys.stderr)
        return 1

    images = [src] if src.is_file() else find_images(src)
    if not images:
        print("No images found.", file=sys.stderr)
        return 1

    engine = RapidOCR()
    line_rows: list[dict] = []
    summary_rows: list[dict] = []

    for idx, img in enumerate(images, start=1):
        rows = ocr_image(engine, img)
        line_rows.extend(rows)
        summary_rows.append(
            {
                "file": img.name,
                "path": str(img),
                "lines": len(rows),
                "characters": sum(len(r["text"]) for r in rows),
                "avg_confidence": round(
                    sum(r["confidence"] for r in rows) / len(rows), 4
                )
                if rows
                else 0.0,
                "full_text": "\n".join(r["text"] for r in rows),
            }
        )
        print(f"[{idx}/{len(images)}] {img.name}: {len(rows)} lines")

    with pd.ExcelWriter(args.output, engine="openpyxl") as writer:
        pd.DataFrame(summary_rows).to_excel(writer, sheet_name="Summary", index=False)
        pd.DataFrame(
            line_rows, columns=["file", "line_no", "text", "confidence", "box"]
        ).to_excel(writer, sheet_name="Lines", index=False)

        for sheet in ("Summary", "Lines"):
            ws = writer.sheets[sheet]
            for col in ws.columns:
                width = max(len(str(c.value or "")) for c in col)
                ws.column_dimensions[col[0].column_letter].width = min(max(width + 2, 10), 80)
            for cell in ws[1]:
                cell.font = Font(bold=True)

    print(f"\nSaved {len(images)} images -> {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
