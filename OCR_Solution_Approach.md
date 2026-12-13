# OCR Text Extraction — Solution and Approach

**Project:** OCR Pipeline for Document Images & PDFs  
**Engine:** RapidOCR (default) / PaddleOCR  
**Output:** Structured Excel (Summary, Extracted, Fields, Blocks, Review, Table1…TableN)  
**Environment:** CPU-only, local, no API calls, no data leaves the machine

---

## 1. Objective

Extract **all visible text** from shared document images and PDFs into a properly structured, tabular Excel format. The solution must handle different document layouts (invoices, pick lists, receipts, forms) without hardcoding templates, run on CPU with minimal resources, and produce output suitable for review and downstream automation.

## 2. Solution Overview

The pipeline consists of four stages:

```
Image / PDF
    │
    ▼
OCR Detection (RapidOCR / PaddleOCR)
    │
    ▼
Layout Reconstruction (lines → cells → tables / fields / blocks)
    │
    ▼
Structured Excel Export
```

### Stage 1 — OCR Detection
- **RapidOCR** (ONNX Runtime, PP-OCR based) is the default engine. It runs entirely on CPU, requires no GPU, no API key, and no internet.
- **PaddleOCR** is available as an alternative (`--engine paddle`).
- Each detected text region returns a bounding box, the recognized string, and a confidence score.

### Stage 2 — Layout Reconstruction
RapidOCR returns **one box per text line**, not per word. To recover column structure, word positions are reconstructed inside each line box:
- Every character is assigned an approximate advance width (narrow glyphs like `i`, `l` ≈ 0.45; wide glyphs like `m`, `w`, `@` ≈ 1.6; digits/capitals ≈ 1.1; space ≈ 0.55).
- Character widths are accumulated and mapped onto the line's x-range, producing word-level x-spans.
- Words are grouped into reading-order lines by vertical overlap (≥40% of smaller box height).
- Gaps between words within a line are analyzed across the page; a bimodal gap threshold separates normal word spacing from column boundaries.
- Words closer than the threshold merge into one cell; wider gaps mark column boundaries.

### Stage 3 — Document Structure
- **Tables:** A line with 3+ cells is treated as a table header candidate. Following lines within the header's horizontal span, with small vertical gaps (<2× median line height), become table rows. New rows start when a line begins at the first column or when the vertical gap is unusually large. Tables are exported as proper row/column grids with detected headers.
- **Fields (Key-Value):** Lines matching `Label: Value`, two cells separated by a wide gap, or a label cell ending in `:` become key-value fields. A key with an empty value becomes a section heading (e.g., `ITEMS`, `SUMMARY`).
- **Blocks:** Any remaining free text is collected into sectioned blocks, preserving appearance order.

### Stage 4 — Export
Excel file with the following sheets:

| Sheet | Contents |
|-------|----------|
| **Summary** | One row per input file: pages, lines, characters, avg confidence, field/table/block counts |
| **Extracted** | Every detected text line: file, page, line_no, text, confidence, y-position |
| **Fields** | Key-value pairs (Invoice no, Date, Tax Id, IBAN, etc.) with section and confidence |
| **Blocks** | Free-text blocks grouped by section |
| **Review** | Lines with confidence below threshold (default 0.6) — for manual verification |
| **Table1 … TableN** | Each detected table as a proper row/column grid with detected headers |

## 3. Techniques Used

| Technique | Purpose |
|-----------|---------|
| Word-width reconstruction | Convert line-level OCR boxes into word positions so column boundaries can be detected |
| Bimodal gap threshold | Automatically find the gap size that separates word spacing from column spacing |
| Vertical overlap line grouping | Merge text boxes into reading-order lines regardless of engine emission order |
| Section heading detection | Identify all-caps short lines as section headers (e.g., `ITEMS`, `SUMMARY`) |
| KV-pair detection | Extract `Label: Value` fields from invoice headers |
| Confidence gating | Flag low-confidence lines (<0.6) in a separate Review sheet |
| Optional normalization | Convert dates to `YYYY-MM-DD` and normalize European/US number formats |

## 4. Results on Supplied Images

| File | Type | Lines | Fields | Tables | Avg Confidence |
|------|------|-------|--------|--------|----------------|
| image (1).jpg | Invoice | 65 | 8 | 2 | ~0.82 |
| image (2).jpg | Invoice | 106 | 8 | 2 | ~0.84 |
| image.jpg | Invoice | 86 | 8 | 2 | ~0.84 |
| image.png | Pick list | 165 | 4 | 5 | ~0.79 |
| **Total** | | **422** | **28** | **11** | |

Captured content includes: Invoice no, Date of issue, Seller, Client, Tax Id, IBAN, item tables (Description, Qty, UM, Net price, Net worth, VAT, Gross worth), and VAT/Total summary rows.

## 5. Performance Benchmarks

Measured on CPU (Python 3.13), 3 runs per image:

| File | Avg Time | Memory Delta | Lines |
|------|----------|--------------|-------|
| image (1).jpg | 12.07s | +1.59 MB | 65 |
| image (2).jpg | 15.04s | +0.84 MB | 106 |
| image.jpg | 12.83s | +0.14 MB | 86 |
| image.png | 8.63s | +2.28 MB | 165 |
| **Total** | **~48.6s** | | **422** |

**Throughput:** ~8.7 images/minute (single-threaded CPU)  
**Memory:** Minimal (<3 MB per image) — suitable for low-resource machines

## 6. Model Selection Justification

**RapidOCR (default):**
- CPU-only via ONNX Runtime — no GPU required
- Free, open-source, no per-page API cost
- 100% local — no document images leave the machine
- Fast and accurate for Latin-script documents (invoices, pick lists, forms)

**PaddleOCR (alternative, `--engine paddle`):**
- Available when RapidOCR's accuracy on a specific layout is insufficient
- Larger model download, slower startup, but different error profile

**Cloud OCR (AWS Textract, Azure Form Recognizer, Google Vision) was rejected because:**
- Per-page pricing adds up for batch processing
- Documents must be uploaded to external servers (privacy risk)
- Network latency is slower than local CPU OCR for small batches

## 7. Limitations

- Low-resolution scans (e.g., `image.png` at 524×381 px) produce lower confidence and occasional character substitutions.
- RapidOCR is tuned for Latin script; non-Latin languages need a different engine/model.
- PDFs are rendered as images first (no native text-layer extraction).
- No spell-checking or post-correction — output is exactly what the engine recognized.

## 8. Future Improvements

1. **Multi-engine voting** — Run RapidOCR and PaddleOCR on the same image, merge by text + box overlap, keep higher-confidence reading.
2. **Multi-pass preprocessing** — OCR each page through multiple variants (upscale, autocontrast, Otsu binarization, adaptive threshold, denoise) and merge unique lines.
3. **Confidence review sheet** — Already implemented; flag lines <0.6 for manual checking.
4. **Line deduplication** — Drop near-duplicate rows when merging engine passes.
5. **Higher-DPI PDF rendering** — 300 DPI + auto-rotate/deskew for scanned PDFs.
6. **Optional normalization toggle** — Already implemented (`--no-normalize`).
7. **Evaluation loop** — Ground-truth folder with Character Error Rate (CER) measurement after each change.

## 9. Repository

All source code, extracted results, model selection justification, and documentation are committed to:  
**https://github.com/Avantik-Nava/Avantik-OCR** (`main` branch)
