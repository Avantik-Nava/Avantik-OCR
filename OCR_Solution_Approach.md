# OCR Text Extraction — Solution and Approach

## 1. Goal

Extract **all visible text** from document images (invoices, pick lists, receipts, forms) and PDFs into a simple, reviewable Excel file. No layout analysis, no field normalization, no table reconstruction — just raw recognized text with confidence scores, so nothing is dropped or "corrected" away.

## 2. What was built

| File | Purpose |
|------|---------|
| `ocr_alltext.py` | Main entry point: RapidOCR or PaddleOCR on images and PDFs |
| `ocr_fast.py` | Faster variant — raw image pass, no preprocessing |
| `ocr_min.py` | Minimal 2-sheet output (Summary + Extracted) |
| `ocr_highacc.py` | High-accuracy variant — multi-pass preprocessing + confidence merge |
| `ocr_all.py` | Full pipeline with fields, blocks, tables, normalization |
| `requirements.txt` | Python dependencies |
| `ocr_alltext_output.xlsx` | Sample output from the 4 invoice images in `Data/` |

## 3. Architecture

```
Input (image or PDF or folder)
        |
        v
OCR Engine (RapidOCR default, or PaddleOCR)
        |
        v
One row per detected text line
        |
        v
Excel file: Summary sheet + Extracted sheet
```

### 3.1 Engine selection
- **RapidOCR** (`--engine rapid`, default): Local ONNX Runtime PP-OCR. Fast, no network, no API cost. Best for invoices and Latin-script documents.
- **PaddleOCR** (`--engine paddle`): Alternative engine, useful if RapidOCR misses specific fonts or layouts.

### 3.2 PDF support
PDF pages are rendered to images with **PyMuPDF (fitz)** at a configurable DPI (`--dpi`, default 200). Each page is OCR'd independently and tagged with its page number in the output.

### 3.3 Output format
`ocr_alltext_output.xlsx` contains:

**Sheet 1 — Summary**
| file | pages | lines | characters | avg_confidence |
|------|-------|-------|------------|----------------|
| image (1).jpg | 1 | 65 | ... | 0.80 |

**Sheet 2 — Extracted**
| file | page | line_no | text | confidence |
|------|------|---------|------|------------|
| image (1).jpg | 1 | 1 | Invoice no: 58805260 | 0.8719 |
| image (1).jpg | 1 | 2 | Date of issue: | 0.8633 |
| ... | ... | ... | ... | ... |

Every detected box becomes exactly one row. No lines are merged, dropped, or corrected.

## 4. How to run

```bash
# Install dependencies
pip install -r requirements.txt
pip install paddleocr   # only if using --engine paddle

# Folder of images (default engine: RapidOCR)
python ocr_alltext.py Data -o ocr_alltext_output.xlsx

# Single image
python ocr_alltext.py test_image.png -o out.xlsx

# PDF (300 DPI for better text clarity)
python ocr_alltext.py doc.pdf -o out.xlsx --dpi 300

# Use PaddleOCR instead
python ocr_alltext.py Data -o out.xlsx --engine paddle

# Raw text only (skip date/number normalization)
python ocr_alltext.py Data -o out.xlsx --no-normalize
```

## 5. Results on the supplied images (Data/)

| File | Type | Detected lines | Avg. confidence |
|------|------|----------------|-----------------|
| image (1).jpg | Invoice | 65 | ~0.80 |
| image (2).jpg | Invoice | 106 | ~0.80 |
| image.jpg | Invoice | 86 | ~0.80 |
| image.png | Pick list | 165 | ~0.71 |

Captured content includes: Invoice no, Date of issue, Seller, Client, Tax Id, IBAN, item tables (Description, Qty, UM, Net price, Net worth, VAT, Gross worth), and VAT/Total summary rows.

## 6. Known limitations

- Low-resolution scans (e.g. `image.png` at 524×381 px) produce lower confidence and occasional character substitutions (`Tax ld` instead of `Tax Id`).
- RapidOCR is tuned for Latin script; non-Latin languages will need a different engine or model.
- PDFs must be image-based; scanned PDFs work, but text-based PDFs are rendered as images first (no native text layer extraction).
- No spell-checking or post-correction is applied — output is exactly what the engine recognized.

## 7. Improvement approaches (for higher accuracy)

| # | Technique | What it fixes |
|---|-----------|---------------|
| 1 | **Multi-engine voting** | Run RapidOCR and PaddleOCR on the same image, merge results by text + box overlap, keep the higher-confidence reading. Recovers lines missed by one engine. |
| 2 | **Multi-pass preprocessing** | OCR each page through several variants: original, 2× upscale, autocontrast, Otsu binarization, adaptive threshold, bilateral denoise. Merge unique lines across passes. |
| 3 | **Confidence gating + Review sheet** | Flag lines with confidence < 0.6 into a separate `Review` sheet for manual checking. Main sheet stays clean; uncertain text is visible. |
| 4 | **Line deduplication** | When merging engines or passes, drop near-duplicate rows (same text, overlapping box) so output isn't repeated. |
| 5 | **Higher-DPI PDF rendering** | Render PDF pages at 300 DPI instead of 200; auto-rotate/deskew pages before OCR. |
| 6 | **Optional normalization** | Clean dates to `YYYY-MM-DD`, normalize European/US number formats (`1.606,67` ↔ `1,606.67`), leave IDs and IBANs untouched. Toggle with `--no-normalize`. |
| 7 | **Evaluation loop** | Keep a small set of ground-truth images with known text. After each change, compute Character Error Rate (CER) to verify accuracy actually improved. |

### Recommended first step
Add items **1, 3, and 4** to `ocr_alltext.py`. This recovers most missed lines without significantly slowing down processing.

## 8. Repository

All code and the sample Excel output are committed to:  
**https://github.com/Avantik-Nava/Avantik-OCR** (`main` branch)

No external APIs are used — everything runs locally on CPU, and no document data leaves the machine.
