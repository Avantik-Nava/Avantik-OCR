# OCR Pipeline — Document Text Extraction

Extract all text from document images (invoices, pick lists, receipts, forms) and PDFs into a structured Excel file. CPU-only, open-source, local processing — no API keys, no network calls, no data leaves your machine.

## Requirements

```text
rapidocr_onnxruntime
numpy
pillow
pandas
openpyxl
pymupdf
psutil
```

Install:
```bash
pip install -r requirements.txt
pip install paddleocr   # only needed for --engine paddle
```

## Usage

```bash
# Extract all text from a folder of images (default: RapidOCR)
python ocr_pipeline.py Data -o ocr_results.xlsx

# Single image
python ocr_pipeline.py test_image.png -o out.xlsx

# PDF document (300 DPI for better text clarity)
python ocr_pipeline.py doc.pdf -o out.xlsx --dpi 300

# Use PaddleOCR engine instead
python ocr_pipeline.py Data -o out.xlsx --engine paddle

# Keep raw values (skip date/number normalization)
python ocr_pipeline.py Data -o out.xlsx --no-normalize

# Print performance benchmarks (time, memory per image)
python ocr_pipeline.py Data -o out.xlsx --benchmark

# Adjust low-confidence review threshold (default 0.6)
python ocr_pipeline.py Data -o out.xlsx --low-conf 0.5
```

## Output Excel Structure

| Sheet | Contents |
|-------|----------|
| **Summary** | One row per file: pages, lines, characters, avg confidence, field/table/block counts |
| **Extracted** | Every detected text line: file, page, line_no, text, confidence, y-position |
| **Fields** | Key-value pairs (Invoice no, Date, Tax Id, IBAN, etc.) with section and confidence |
| **Blocks** | Free-text blocks that don't fit fields or tables |
| **Review** | Lines with confidence below threshold (default 0.6) — for manual checking |
| **Table1…TableN** | Each detected table as a proper row/column grid with detected headers |

## How It Works

1. **OCR Detection:** RapidOCR (or PaddleOCR) detects every text region in the image/PDF page and returns bounding box + recognized text + confidence.
2. **Word Reconstruction:** RapidOCR returns one box per text line; internal word positions are estimated from character glyph widths so that columns can be detected.
3. **Line Grouping:** Words are merged into reading-order lines by vertical overlap.
4. **Cell Splitting:** Gaps between words are analyzed to find column boundaries (bimodal gap threshold).
5. **Table Detection:** Lines with 3+ cells are treated as table headers; subsequent lines within the horizontal span become table rows.
6. **Field Extraction:** `Label: Value` patterns and two-cell wide-gap pairs become key-value fields; empty-value labels become section headings.
7. **Export:** Everything is written to a formatted Excel file with auto-sized columns and bold headers.

## Assignment Requirement Coverage

| Requirement | How It's Met |
|-------------|--------------|
| Open-source OCR (CPU/GPU) | RapidOCR (CPU, ONNX) default; PaddleOCR available |
| Accurate data extraction | All detected lines preserved; confidence scores per line |
| Correct row/column mapping | Tables exported as proper grids with headers |
| Handle different layouts | No hardcoded templates; structure detected from word positions |
| High throughput | Single-pass OCR; ~8–15s per image on CPU |
| Minimal resources | < 3 MB memory delta per image; no GPU needed |
| Model selection justification | See `MODEL_SELECTION.md` |
| Performance benchmarks | `--benchmark` flag prints time/memory per image |

## Sample Results

Processed 4 invoice/pick-list images (Data/):

| File | Lines | Fields | Tables | Avg Confidence |
|------|-------|--------|--------|----------------|
| image (1).jpg | 65 | 8 | 2 | 0.82 |
| image (2).jpg | 106 | 8 | 2 | 0.84 |
| image.jpg | 86 | 8 | 2 | 0.84 |
| image.png | 165 | 4 | 5 | 0.79 |
| **Total** | **422** | **28** | **11** | — |

## Repository

Source code, extracted results, model selection justification, and this README are committed to:
https://github.com/Avantik-Nava/Avantik-OCR

## Notes

- PDFs are rendered as images via PyMuPDF before OCR (no native text-layer extraction).
- RapidOCR is optimized for Latin script; non-Latin documents may need a different engine.
- No document data is sent to any external service — processing is fully local.
