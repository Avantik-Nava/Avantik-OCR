"""Complete OCR extraction: RapidOCR or PaddleOCR, images + PDFs.
All techniques in one self-contained script: preprocessing, confidence gating,
line grouping, word reconstruction, column/table detection, key-value pairing,
section/block detection, optional normalization, Excel export."""
from __future__ import annotations

import argparse
import re
import sys
import tempfile
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import fitz
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from openpyxl.styles import Font

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
PDF_EXTS = {".pdf"}


# --------------------------------------------------------------------------- #
# preprocessing
# --------------------------------------------------------------------------- #
def preprocess(path: str | Path, upscale: float = 2.0, max_side: int = 2000) -> np.ndarray:
    im = Image.open(path).convert("L")
    if max(im.size) > max_side:
        s = max_side / max(im.size)
        im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
    im = ImageOps.autocontrast(im, cutoff=1)
    arr = np.asarray(im)
    # simple binarization via Otsu-like global threshold (mean-based fallback)
    thr = arr.mean()
    bw = (arr > thr).astype(np.uint8) * 255
    if upscale and upscale != 1.0:
        bw = Image.fromarray(bw).resize(
            (round(bw.shape[1] * upscale), round(bw.shape[0] * upscale)), Image.LANCZOS
        )
        bw = np.asarray(bw)
    return bw


# --------------------------------------------------------------------------- #
# engines
# --------------------------------------------------------------------------- #
@dataclass
class Word:
    text: str
    x1: float
    y1: float
    x2: float
    y2: float
    conf: float

    @property
    def xc(self) -> float:
        return (self.x1 + self.x2) / 2

    @property
    def yc(self) -> float:
        return (self.y1 + self.y2) / 2

    @property
    def h(self) -> float:
        return self.y2 - self.y1


_NARROW = set("iljtfrI.,;:'`|!()[]{}/\\-\u2019")
_WIDE = set("mwMW@%\u00a3\u20ac")
_SPACE_W = 0.55


def _char_widths(text: str) -> list[float]:
    out = []
    for ch in text:
        if ch.isspace():
            out.append(_SPACE_W)
        elif ch in _NARROW:
            out.append(0.45)
        elif ch in _WIDE:
            out.append(1.6)
        elif ch.isupper() or ch.isdigit():
            out.append(1.1)
        else:
            out.append(1.0)
    return out


def _token_spans(text: str) -> list[tuple[int, int]]:
    spans = []
    i, n = 0, len(text)
    while i < n:
        if text[i].isspace():
            i += 1
            continue
        j = i
        while j < n and not text[j].isspace():
            j += 1
        spans.append((i, j))
        i = j
    return spans


def box_to_words(text: str, x1: float, y1: float, x2: float, y2: float, conf: float) -> list[Word]:
    text = text.strip()
    if not text:
        return []
    widths = _char_widths(text)
    total = sum(widths)
    span = x2 - x1
    if total <= 0 or span <= 0:
        return [Word(text, x1, y1, x2, y2, conf)]
    starts, pos = [], x1
    for w in widths:
        starts.append(pos)
        pos += w / total * span
    words = []
    for a, b in _token_spans(text):
        words.append(Word(text[a:b], starts[a], y1, starts[b - 1] + widths[b - 1] / total * span, y2, conf))
    return words


def run_rapid(arr: np.ndarray) -> list[Word]:
    from rapidocr_onnxruntime import RapidOCR
    engine = RapidOCR()
    result, _ = engine(arr)
    words: list[Word] = []
    if result:
        for box, text, conf in result:
            xs = [p[0] for p in box]
            ys = [p[1] for p in box]
            words.extend(box_to_words(str(text), min(xs), min(ys), max(xs), max(ys), float(conf)))
    return words


def run_paddle(arr: np.ndarray) -> list[Word]:
    from paddleocr import PaddleOCR
    engine = PaddleOCR(use_angle_cls=True, lang="en", show_log=False)
    result = engine.ocr(arr, cls=True)
    words: list[Word] = []
    if result and result[0]:
        for box, (text, conf) in result[0]:
            xs = [p[0] for p in box]
            ys = [p[1] for p in box]
            words.extend(box_to_words(str(text), min(xs), min(ys), max(xs), max(ys), float(conf)))
    return words


ENGINES = {"rapid": run_rapid, "paddle": run_paddle}


def ocr_words(path: str | Path, engine_name: str, dpi: int) -> tuple[list[Word], tuple[int, int], list[tuple[int, np.ndarray]]]:
    """Return words, page_size, and list of (page_no, array) for PDFs."""
    suffix = Path(path).suffix.lower()
    if suffix in PDF_EXTS:
        doc = fitz.open(path)
        all_words: list[Word] = []
        max_w = max_h = 0
        arrays = []
        for i, page in enumerate(doc, start=1):
            pix = page.get_pixmap(dpi=dpi)
            tmp = Path(tempfile.mkdtemp(prefix="ocr_pdf_")) / f"p{i}.png"
            pix.save(tmp)
            arr = preprocess(tmp)
            arrays.append((i, arr))
            h, w = arr.shape
            max_w, max_h = max(max_w, w), max(max_h, h)
            all_words.extend(ENGINES[engine_name](arr))
        return all_words, (max_w, max_h), arrays
    arr = preprocess(path)
    return ENGINES[engine_name](arr), (arr.shape[1], arr.shape[0]), []


# --------------------------------------------------------------------------- #
# layout
# --------------------------------------------------------------------------- #
@dataclass
class Cell:
    text: str
    x1: float
    y1: float
    x2: float
    y2: float
    conf: float

    @property
    def xc(self) -> float:
        return (self.x1 + self.x2) / 2

    @property
    def yc(self) -> float:
        return (self.y1 + self.y2) / 2


@dataclass
class Line:
    cells: list[Cell]
    y1: float
    y2: float

    @property
    def yc(self) -> float:
        return (self.y1 + self.y2) / 2

    @property
    def h(self) -> float:
        return max(self.y2 - self.y1, 1.0)

    @property
    def text(self) -> str:
        return "  ".join(c.text for c in self.cells)

    @property
    def conf(self) -> float:
        return sum(c.conf for c in self.cells) / len(self.cells) if self.cells else 0.0


def group_lines(words: list[Word]) -> list[Line]:
    lines: list[Line] = []
    for w in sorted(words, key=lambda w: (w.yc, w.x1)):
        placed = False
        for ln in reversed(lines[-3:]):
            overlap = min(ln.y2, w.y2) - max(ln.y1, w.y1)
            if overlap >= 0.4 * min(w.h, ln.h):
                ln.cells.append(Cell(w.text, w.x1, w.y1, w.x2, w.y2, w.conf))
                ln.y1 = min(ln.y1, w.y1)
                ln.y2 = max(ln.y2, w.y2)
                placed = True
                break
        if not placed:
            lines.append(Line([Cell(w.text, w.x1, w.y1, w.x2, w.y2, w.conf)], w.y1, w.y2))
    for ln in lines:
        ln.cells.sort(key=lambda c: c.x1)
    lines.sort(key=lambda ln: ln.y1)
    return lines


def cell_split_threshold(lines: list[Line], page_w: int) -> float:
    gaps = []
    for ln in lines:
        for a, b in zip(ln.cells, ln.cells[1:]):
            g = b.x1 - a.x2
            if g > 1:
                gaps.append(g)
    if not gaps:
        return 0.02 * page_w
    gaps.sort()
    best_ratio, best_i = 1.0, -1
    for i in range(len(gaps) - 1):
        if gaps[i] <= 0:
            continue
        ratio = gaps[i + 1] / gaps[i]
        if ratio > best_ratio:
            best_ratio, best_i = ratio, i
    if best_ratio >= 1.8 and best_i >= 0:
        return (gaps[best_i] * gaps[best_i + 1]) ** 0.5
    med = gaps[len(gaps) // 2]
    return max(3 * med, 0.012 * page_w)


def split_cells(lines: list[Line], threshold: float) -> None:
    for ln in lines:
        merged = []
        for c in ln.cells:
            if merged and c.x1 - merged[-1].x2 >= threshold:
                merged.append(c)
            elif merged:
                prev = merged[-1]
                merged[-1] = Cell(f"{prev.text} {c.text}".strip(), prev.x1, min(prev.y1, c.y1), c.x2, max(prev.y2, c.y2), min(prev.conf, c.conf))
            else:
                merged.append(c)
        ln.cells = merged


def median_height(lines: list[Line]) -> float:
    hs = sorted(ln.h for ln in lines)
    return hs[len(hs) // 2] if hs else 10.0


def _col_lefts(header_cells: list[Cell], tol: float) -> list[float]:
    lefts = []
    for c in header_cells:
        if not lefts or c.x1 - lefts[-1] > tol:
            lefts.append(c.x1)
    return lefts


def _assign_col(x1: float, lefts: list[float], tol: float) -> int:
    best, best_d = 0, float("inf")
    for i, left in enumerate(lefts):
        d = abs(x1 - left)
        if d < best_d:
            best, best_d = i, d
    return best if best_d <= max(tol, 0.012 * (lefts[-1] + 300)) else best


def _is_section_like(ln: Line) -> bool:
    if len(ln.cells) != 1:
        return False
    t = ln.cells[0].text.strip()
    if len(t) > 60 or not t:
        return False
    letters = [ch for ch in t if ch.isalpha()]
    if len(letters) < 3:
        return False
    return sum(ch.isupper() for ch in letters) / len(letters) >= 0.8


def split_label_value(text: str):
    m = re.match(r"^(.{2,60}?):\s*(.+)$", text.strip())
    if m and m.group(2).strip():
        return m.group(1).strip(), m.group(2).strip()
    m = re.match(r"^(.{2,60}?):\s*$", text.strip())
    if m:
        return m.group(1).strip(), ""
    return None


def detect_tables(lines: list[Line], h_med: float, page_w: int):
    tol = max(0.012 * page_w, 8)
    spans, i = [], 0
    while i < len(lines):
        if len(lines[i].cells) < 3:
            i += 1
            continue
        header_line = lines[i]
        group_lines_ = [header_line]
        j = i + 1
        while j < len(lines):
            ln = lines[j]
            if not ln.cells:
                break
            gap = ln.y1 - group_lines_[-1].y2
            if gap >= 2.0 * h_med:
                break
            if len(ln.cells) <= 2 and (_is_kv_like(ln) or _is_section_like(ln)):
                break
            lefts = _col_lefts(header_line.cells, tol)
            span_r = max(c.x2 for c in header_line.cells)
            span_l = min(c.x1 for c in header_line.cells) - 3 * tol
            if not any(span_l <= c.xc <= span_r + 4 * tol for c in ln.cells):
                break
            group_lines_.append(ln)
            j += 1
        spans.append((i, j, header_line.cells, group_lines_))
        i = j
    return spans


def _is_kv_like(ln: Line) -> bool:
    if len(ln.cells) <= 2 and split_label_value(ln.cells[0].text):
        return True
    return False


def build_table(header_cells: list[Cell], body: list[Line], h_med: float, page_w: int, section: str):
    tol = max(0.012 * page_w, 8)
    header_lines = [body[0]] if body else []
    first_data = 1

    def starts_col0(ln: Line) -> bool:
        return any(c.x1 <= header_cells[0].x1 + tol for c in ln.cells)

    for k in range(1, len(body)):
        ln = body[k]
        if len(ln.cells) >= 3 or starts_col0(ln):
            first_data = k
            break
        header_lines.append(ln)
        first_data = k + 1

    if first_data >= len(body):
        first_data = 1
        header_lines = [body[0]]

    lefts = _col_lefts(header_cells, tol)
    headers = []
    for idx, hc in enumerate(header_cells):
        parts = [hc.text]
        for hl in header_lines[1:]:
            for c in hl.cells:
                if _assign_col(c.x1, lefts, tol) == idx:
                    parts.append(c.text)
        headers.append(" ".join(parts).strip())

    data = body[first_data:]
    if not data:
        return {"section": section, "headers": headers, "rows": [], "conf": 0.0}

    gaps = [data[k].y1 - data[k - 1].y2 for k in range(1, len(data))]
    g = sorted(gaps)
    best_ratio, best_i = 1.0, -1
    for i in range(len(g) - 1):
        if g[i] <= 0:
            continue
        ratio = g[i + 1] / g[i]
        if ratio > best_ratio:
            best_ratio, best_i = ratio, i
    if best_ratio >= 1.5 and best_i >= 0:
        gap_thresh = (g[best_i] * g[best_i + 1]) ** 0.5
    else:
        gap_thresh = max(1.25 * h_med, g[len(g) // 2]) if g else 1.25 * h_med

    rows, cur, prev = [], None, None
    for ln in data:
        gap = ln.y1 - prev.y2 if prev else 0.0
        new_row = cur is None or starts_col0(ln) or (gaps and gap > gap_thresh)
        if new_row:
            cur = [[] for _ in headers]
            rows.append(cur)
        for c in ln.cells:
            col = min(_assign_col(c.x1, lefts, tol), len(headers) - 1)
            if cur[col]:
                cur[col].append(c.text)
            else:
                cur[col] = [c.text]
        prev = ln

    str_rows = [[" ".join(parts).strip() for parts in row] for row in rows]
    vals = [ln.conf for ln in body if ln.cells]
    conf = round(sum(vals) / len(vals), 4) if vals else 0.0
    return {"section": section, "headers": headers, "rows": str_rows, "conf": conf}


# --------------------------------------------------------------------------- #
# normalization (optional)
# --------------------------------------------------------------------------- #
def normalize_number(raw: str):
    s = raw.strip()
    s = re.sub(r"[^\d.,\-\s]", "", s).replace(" ", "").replace("\u00a0", "")
    if not s or not re.search(r"\d", s):
        return None
    neg = s.startswith("-")
    s = s.lstrip("-")
    if "," in s and "." in s:
        s = s.replace(".", "").replace(",", ".") if s.rfind(",") > s.rfind(".") else s.replace(",", "")
    elif "," in s:
        head, _, tail = s.rpartition(",")
        s = head.replace(",", "") + "." + tail if head and len(tail) in (1, 2) else s.replace(",", "")
    elif s.count(".") > 1:
        parts = s.split(".")
        s = "".join(parts[:-1]) + "." + parts[-1]
    elif "." in s:
        head, _, tail = s.rpartition(".")
        if len(tail) == 3 and head and not head.startswith("0"):
            s = s.replace(".", "")
    try:
        val = float(s)
    except ValueError:
        return None
    return f"{-val if neg else val:.2f}"


def normalize_date(raw: str):
    for pat, order in [
        (re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b"), (1, 2, 3)),
        (re.compile(r"\b(\d{2})[/.](\d{2})[/.](\d{4})\b"), (3, 2, 1)),
    ]:
        m = pat.search(raw)
        if not m:
            continue
        parts = [m.group(i) for i in order]
        try:
            return datetime(int(parts[0]), int(parts[1]), int(parts[2])).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return None


def normalize_value(raw: str):
    if not raw:
        return raw
    date = normalize_date(raw)
    if date and re.fullmatch(r"[\d\s/.\-]+", raw.strip()):
        return date
    num = normalize_number(raw)
    if num and re.fullmatch(r"[\d\s.,\-]+", raw.strip()):
        return num
    return raw.strip()


# --------------------------------------------------------------------------- #
# document build
# --------------------------------------------------------------------------- #
@dataclass
class Field:
    section: str
    label: str
    value: str
    conf: float = 0.0


@dataclass
class Block:
    section: str
    lines: list[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n".join(self.lines)


def build_document(words: list[Word], page_size: tuple[int, int], filename: str, normalize: bool):
    lines = group_lines(words)
    if not lines:
        return {"file": filename, "page_size": page_size, "fields": [], "blocks": [], "tables": [], "raw": []}
    split_cells(lines, cell_split_threshold(lines, page_size[0]))
    h_med = median_height(lines)
    spans = detect_tables(lines, h_med, page_size[0])
    table_idx = {s[0]: k for k, s in enumerate(spans)}
    consume = {}
    for si, (a, b, _, _) in enumerate(spans):
        for k in range(a, b):
            consume[k] = (si, k)

    fields, blocks, tables, section = [], [], [], "document"
    pending_block = None

    def flush():
        nonlocal pending_block
        if pending_block and pending_block.lines:
            blocks.append(pending_block)
        pending_block = None

    k = 0
    while k < len(lines):
        if k in consume:
            si = consume[k][0]
            a, b, header_cells, body = spans[si]
            flush()
            tables.append(build_table(header_cells, body, h_med, page_size[0], section))
            k = b
            continue
        ln = lines[k]
        text = ln.text.strip()
        if not text:
            k += 1
            continue
        kv = None
        if len(ln.cells) == 1:
            kv = split_label_value(ln.cells[0].text)
        elif len(ln.cells) == 2:
            if split_label_value(ln.cells[0].text):
                kv = (split_label_value(ln.cells[0].text)[0], ln.cells[1].text)
            elif ln.cells[0].text.strip().endswith(":"):
                kv = (ln.cells[0].text.strip()[:-1], ln.cells[1].text)
            elif (ln.cells[1].x1 - ln.cells[0].x2) > 0.1 * page_size[0]:
                kv = (ln.cells[0].text.strip().rstrip(":"), ln.cells[1].text)
        if kv:
            label, value = kv
            flush()
            if not value:
                section = label
                pending_block = Block(section=section)
            else:
                prefix = f"{section}/" if section != "document" else ""
                val = normalize_value(value) if normalize else value
                fields.append(Field(section, f"{prefix}{label}", val, ln.conf))
            k += 1
            continue
        if _is_section_like(ln):
            flush()
            section = ln.cells[0].text.strip().rstrip(":")
            pending_block = Block(section=section)
            k += 1
            continue
        if pending_block is None:
            pending_block = Block(section=section)
        pending_block.lines.append(text)
        k += 1
    flush()

    raw = [
        {"line_no": i + 1, "text": ln.text, "y": round(ln.yc, 1), "confidence": round(ln.conf, 4)}
        for i, ln in enumerate(lines)
    ]
    return {
        "file": filename,
        "page_size": page_size,
        "fields": [{"section": f.section, "label": f.label, "value": f.value, "confidence": f.conf} for f in fields],
        "blocks": [{"section": b.section, "text": b.text} for b in blocks],
        "tables": tables,
        "raw": raw,
    }


# --------------------------------------------------------------------------- #
# export
# --------------------------------------------------------------------------- #
def export_excel(docs: list[dict], path: str, low_conf_threshold: float = 0.6) -> None:
    summary, fields, blocks, raw, review = [], [], [], [], []
    table_no = 0

    for d in docs:
        summary.append({
            "file": d["file"], "page_w": d["page_size"][0], "page_h": d["page_size"][1],
            "fields": len(d["fields"]), "tables": len(d["tables"]), "blocks": len(d["blocks"]),
            "lines": len(d["raw"]),
            "avg_confidence": round(sum(r["confidence"] for r in d["raw"]) / len(d["raw"]), 4) if d["raw"] else 0.0,
        })
        for f in d["fields"]:
            fields.append({"file": d["file"], "section": f["section"], "label": f["label"], "value": f["value"], "confidence": f["confidence"]})
        for b in d["blocks"]:
            for i, line in enumerate(b["text"].split("\n"), start=1):
                blocks.append({"file": d["file"], "section": b["section"], "line_no": i, "text": line})
        for r in d["raw"]:
            row = {"file": d["file"], "line_no": r["line_no"], "text": r["text"], "y": r["y"], "confidence": r["confidence"]}
            raw.append(row)
            if r["confidence"] < low_conf_threshold:
                review.append(row)
        for t in d["tables"]:
            table_no += 1
            name = f"Table{table_no}"[:31]
            # store as sheet later
            t["_sheet"] = name

    with pd.ExcelWriter(path, engine="openpyxl") as writer:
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

        write(pd.DataFrame(summary, columns=["file", "page_w", "page_h", "fields", "tables", "blocks", "lines", "avg_confidence"]), "Summary")
        write(pd.DataFrame(fields, columns=["file", "section", "label", "value", "confidence"]), "Fields")
        write(pd.DataFrame(blocks, columns=["file", "section", "line_no", "text"]), "Blocks")
        write(pd.DataFrame(raw, columns=["file", "line_no", "text", "y", "confidence"]), "Raw")
        if review:
            write(pd.DataFrame(review, columns=["file", "line_no", "text", "y", "confidence"]), "Review")
        for d in docs:
            for t in d["tables"]:
                header = ["file", "section", "row_no"] + t["headers"]
                rows = [[d["file"], t["section"], i + 1] + list(r) for i, r in enumerate(t["rows"])]
                write(pd.DataFrame(rows, columns=header), t["_sheet"])

    print(f"\nSaved {len(docs)} file(s) -> {path}")


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def find_files(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS | PDF_EXTS)


def main() -> int:
    parser = argparse.ArgumentParser(description="Complete OCR extraction: RapidOCR/PaddleOCR, images + PDFs -> Excel")
    parser.add_argument("input", nargs="?", default=".", help="image, pdf, or folder")
    parser.add_argument("-o", "--output", default="ocr_all.xlsx", help="output .xlsx path")
    parser.add_argument("--engine", choices=["rapid", "paddle"], default="rapid")
    parser.add_argument("--dpi", type=int, default=200, help="PDF render DPI")
    parser.add_argument("--no-normalize", action="store_true", help="keep raw values (default: off)")
    parser.add_argument("--low-conf", type=float, default=0.6, help="confidence threshold for Review sheet")
    args = parser.parse_args()

    src = Path(args.input)
    if not src.exists():
        print(f"Not found: {src}", file=sys.stderr)
        return 1

    targets = [src] if src.is_file() else find_files(src)
    if not targets:
        print("No images or PDFs found.", file=sys.stderr)
        return 1

    docs = []
    for idx, tgt in enumerate(targets, start=1):
        words, size, _ = ocr_words(tgt, args.engine, args.dpi)
        doc = build_document(words, size, tgt.name, normalize=not args.no_normalize)
        docs.append(doc)
        print(f"[{idx}/{len(targets)}] {tgt.name}: {len(doc['fields'])} fields, {len(doc['tables'])} tables, {len(doc['blocks'])} blocks, {len(doc['raw'])} lines")

    export_excel(docs, args.output, low_conf_threshold=args.low_conf)
    return 0


if __name__ == "__main__":
    sys.exit(main())
