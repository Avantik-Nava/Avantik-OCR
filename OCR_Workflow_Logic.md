# OCR Workflow & Logic — Personal Reference

**Project:** OCR Pipeline for Document Images & PDFs  
**Location:** `C:\Users\LENOVO\OneDrive\Desktop\OCR\`  
**Main script:** `ocr_pipeline.py`  
**Output:** `ocr_manager_output.xlsx`  
**Repository:** https://github.com/Avantik-Nava/Avantik-OCR

---

## 1. Why I Built It This Way

The assignment required:
- Extract ALL text from 4 document images (invoices + pick list)
- Structured tabular output (Excel)
- Open-source OCR, CPU or GPU
- Correct row/column mapping for tables
- Handle different layouts without hardcoding
- High throughput, high accuracy, minimal resources
- Model selection justification + performance benchmarks

I chose **RapidOCR** because it's CPU-only, free, local (no data leaves machine), and fast enough (~8-15s per image). **PaddleOCR** is included as a backup engine.

---

## 2. End-to-End Workflow

### Step 1 — Input Handling
```
User provides: image file, PDF file, or folder path
        │
        ▼
Script finds all image/PDF files recursively (.png, .jpg, .jpeg, .bmp, .tif, .tiff, .webp, .pdf)
        │
        ▼
For PDFs: render each page to image at --dpi (default 200) using PyMuPDF
        │
        ▼
Pass image array to OCR engine
```

### Step 2 — OCR Detection (RapidOCR)
RapidOCR scans the image and returns for each detected text region:
- `box`: quadrilateral coordinates [[x1,y1],[x2,y1],[x2,y2],[x1,y2]]
- `text`: recognized string
- `confidence`: score 0.0–1.0

**Critical limitation:** RapidOCR returns ONE box per TEXT LINE, not per word. A table row like `1.  10-Core Gaming Computer  1,00  each  618,49` arrives as a single box with no internal gaps.

### Step 3 — Word Reconstruction (The Key Fix)
Inside each line box, I reconstruct word positions using character-width estimation:

```
For each character in the line text:
  - narrow glyphs (i, l, t, r, f, punctuation) = 0.45 width
  - wide glyphs (m, w, @, £, €) = 1.6 width
  - digits and capitals = 1.1 width
  - space = 0.55 width
  - everything else = 1.0 width

Total width = sum of all character widths
Scale factor = box_x_range / total_width
Each character gets an x-position = cumulative scaled width
Words (space-delimited tokens) inherit the x-span of their characters
```

Result: Word-level boxes with real x-gaps between them, which makes column detection possible.

### Step 4 — Line Grouping
Words are sorted by vertical center (yc), then x-position (x1). Each word is placed into an existing line if its vertical overlap with the line is ≥40% of the smaller box height. Otherwise, a new line starts. Lines are sorted by top position (y1) for reading order.

### Step 5 — Cell Splitting (Column Detection)
- Collect all gaps between adjacent words in all lines across the page.
- Sort gaps and find a **bimodal split**: the point where normal word-spacing gaps end and column-spacing gaps begin.
- The threshold is the geometric mean of the two gaps with the highest ratio (≥1.8 ratio required).
- Words closer than threshold merge into one cell; wider gaps = column boundary.
- This is adaptive: works on different page widths and column counts without hardcoding.

### Step 6 — Table Detection
- A line with ≥3 cells = candidate table header.
- Following lines are absorbed if they:
  - Stay within the header's horizontal span
  - Have vertical gap < 2× median line height
  - Don't look like section headings or key-value lines
- New row starts when a line begins at column 0 or vertical gap is unusually large.
- Header text can wrap over multiple lines; continuation lines fold into the header.
- Output: proper row/column grid with detected headers → `Table1`, `Table2`, etc. sheets.

### Step 7 — Field Extraction (Key-Value)
- `Label: Value` pattern via regex → field
- Two cells with wide gap between them → field
- Label cell ending in `:` → field
- Key with empty value → section heading (e.g., `ITEMS`, `SUMMARY`)
- Section scope applies to following fields (e.g., `ITEMS/` prefix)

### Step 8 — Blocks
Any remaining text that isn't a field, table row, or section heading goes into sectioned free-text blocks.

### Step 9 — Export to Excel
| Sheet | What it contains |
|-------|------------------|
| Summary | Per-file stats: pages, lines, characters, avg confidence, counts |
| Extracted | Every detected line: file, page, line_no, text, confidence, y |
| Fields | Key-value pairs with section, label, value, confidence |
| Blocks | Free-text blocks grouped by section |
| Review | Lines with confidence < 0.6 (manual check needed) |
| Table1…TableN | Each table as row/column grid |

---

## 3. Logic Explained Simply (for Explanation to Manager)

**Q: How do you handle different layouts without hardcoding?**
A: I don't look for specific text like "Invoice No" in fixed positions. Instead, I look at spatial relationships between words:
- Words close together horizontally = same cell
- Words with big gaps = different columns
- Lines stacked vertically with overlap = same text line
- Lines with 3+ cells aligned = table
- Lines with `Label: Value` pattern = key-value field

This works on invoices, pick lists, and forms because it's based on geometry, not specific words.

**Q: How do you get columns from line-level OCR?**
A: RapidOCR gives me one box per line. I estimate where each character sits inside that box using character-width math, then group characters into words. The gaps between words reveal where columns are.

**Q: How do you know accuracy?**
A: Every line gets a confidence score (0–1) from the OCR engine. Lines below 0.6 go into a Review sheet for manual checking. Average confidence is reported per file in the Summary sheet.

**Q: Is it fast?**
A: ~8–15 seconds per image on CPU. Memory usage is minimal (<3 MB per image). No GPU needed.

---

## 4. Files Created/Modified

| File | Role |
|------|------|
| `ocr_pipeline.py` | Main OCR pipeline (detection → layout → export) |
| `ocr_manager_output.xlsx` | Sample output from Data/ images |
| `requirements.txt` | Python dependencies |
| `README.md` | Run instructions, output structure, requirement coverage |
| `MODEL_SELECTION.md` | Engine choice justification, benchmarks, alternatives |
| `OCR_Solution_Approach.md` | Professional solution document (this approach doc) |

---

## 5. How to Run (for Demo)

```bash
# Install dependencies
pip install -r requirements.txt
pip install paddleocr   # only for --engine paddle

# Extract all text from the 4 images
python ocr_pipeline.py Data -o ocr_results.xlsx

# See performance benchmarks
python ocr_pipeline.py Data -o ocr_results.xlsx --benchmark

# Use PaddleOCR instead
python ocr_pipeline.py Data -o ocr_results.xlsx --engine paddle

# Process a PDF
python ocr_pipeline.py document.pdf -o out.xlsx --dpi 300
```

---

## 6. Results Summary

| File | Type | Lines | Fields | Tables | Avg Confidence |
|------|------|-------|--------|--------|----------------|
| image (1).jpg | Invoice | 65 | 8 | 2 | ~0.82 |
| image (2).jpg | Invoice | 106 | 8 | 2 | ~0.84 |
| image.jpg | Invoice | 86 | 8 | 2 | ~0.84 |
| image.png | Pick list | 165 | 4 | 5 | ~0.79 |
| **Total** | | **422** | **28** | **11** | — |

---

## 7. Future Improvements (if I had more time)

1. **Multi-engine voting** — Run RapidOCR + PaddleOCR together, merge results, keep higher confidence
2. **Multi-pass preprocessing** — Try multiple image variants (upscale, binarize, denoise) and merge unique lines
3. **Better table merging** — Handle wrapped cells and multi-row headers more robustly
4. **CER evaluation** — Compare against ground truth to measure actual accuracy improvement
5. **PDF native text layer** — Try extracting embedded text from PDFs before falling back to OCR

---

## 8. Notes for Demo

- Everything runs locally — no API keys, no internet, no data upload
- RapidOCR models are already cached on this machine from earlier runs
- The Excel file opens in any standard spreadsheet application
- All code is in `ocr_pipeline.py` — single file, easy to review
