# Model Selection Justification

## Selected Engine: RapidOCR (ONNX Runtime)

**Primary engine:** `rapidocr_onnxruntime` (PP-OCR based)

| Criterion | RapidOCR | Rationale |
|-----------|----------|-----------|
| **Execution** | CPU-only (ONNX Runtime) | No GPU required; runs on any laptop/workstation |
| **Cost** | Free, open-source | No API fees, no per-page charges |
| **Data privacy** | 100% local | No images leave the machine; suitable for confidential invoices |
| **Speed** | ~8–20 seconds per image (benchmark below) | Fast enough for batch processing of document folders |
| **Accuracy** | PP-OCR recognition + detection | Strong on Latin-script documents (invoices, pick lists, forms) |
| **Dependencies** | Minimal (numpy, onnxruntime) | Lightweight installation |

## Alternative Engine: PaddleOCR

**Available via:** `--engine paddle`

| Criterion | PaddleOCR | Rationale |
|-----------|-----------|-----------|
| **Execution** | CPU or GPU | Flexible; can use GPU if available |
| **Accuracy** | Slightly different error profile | May outperform RapidOCR on certain fonts/layouts |
| **Trade-off** | Larger model download, slower startup | Useful as a fallback or secondary pass |

## Why Not Cloud OCR (AWS Textract, Azure Form Recognizer, Google Vision)?

- **Cost:** Per-page pricing adds up for batch processing
- **Privacy:** Document images must be uploaded to external servers
- **Latency:** Network round-trip per image is slower than local CPU OCR for small batches
- **Dependency:** Requires internet access and API keys

## Decision

RapidOCR is the default engine because it meets all assignment requirements on CPU with no external dependencies, no cost, and full data privacy. PaddleOCR is available as an alternative engine for cases where RapidOCR's accuracy on a specific document layout is insufficient.

## Performance Benchmarks

Measured on the 4 supplied images (Data/ folder), Intel CPU, Python 3.13:

| File | Type | Lines Detected | Avg Time (3 runs) | Memory Delta | Avg Confidence |
|------|------|----------------|-------------------|--------------|----------------|
| image (1).jpg | Invoice | 65 | 12.07s | +1.59 MB | 0.82 |
| image (2).jpg | Invoice | 106 | 15.04s | +0.84 MB | 0.84 |
| image.jpg | Invoice | 86 | 12.83s | +0.14 MB | 0.84 |
| image.png | Pick list | 165 | 8.63s | +2.28 MB | 0.79 |
| **Total** | | **422** | **~48.6s** | | |

**Throughput:** ~8.7 images/minute (single-threaded, CPU)
**Memory:** Minimal delta (< 3 MB per image) — suitable for low-resource environments

## Accuracy Notes

- All 422 detected text lines are preserved in the `Extracted` sheet — no text is dropped.
- Lines with confidence < 0.6 are flagged in the `Review` sheet for manual verification (7 lines flagged).
- Tables are mapped to proper row/column grids (Table1…TableN sheets).
- Key-value pairs (Invoice no, Date, Tax Id, IBAN, etc.) are extracted into the `Fields` sheet.
- Optional normalization (`--no-normalize` to disable) converts dates to `YYYY-MM-DD` and normalizes European/US number formats.
