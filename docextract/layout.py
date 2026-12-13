"""Layout analysis: lines, cells, tables, key-values, sections."""

from dataclasses import dataclass, field

from .normalize import split_label_value
from .ocr import Word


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
        return sum(c.conf for c in self.cells) / len(self.cells)


@dataclass
class Table:
    section: str
    headers: list[str]
    rows: list[list[str]]
    conf: float = 0.0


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
            lines.append(
                Line(
                    cells=[Cell(w.text, w.x1, w.y1, w.x2, w.y2, w.conf)],
                    y1=w.y1,
                    y2=w.y2,
                )
            )
    for ln in lines:
        ln.cells.sort(key=lambda c: c.x1)
    lines.sort(key=lambda ln: ln.y1)
    return lines


def cell_split_threshold(lines: list[Line], page_w: int) -> float:
    gaps: list[float] = []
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
        merged: list[Cell] = []
        for c in ln.cells:
            if merged and c.x1 - merged[-1].x2 >= threshold:
                merged.append(c)
            elif merged:
                prev = merged[-1]
                text = f"{prev.text} {c.text}".strip()
                merged[-1] = Cell(
                    text,
                    prev.x1,
                    min(prev.y1, c.y1),
                    c.x2,
                    max(prev.y2, c.y2),
                    min(prev.conf, c.conf),
                )
            else:
                merged.append(c)
        ln.cells = merged


def median_height(lines: list[Line]) -> float:
    hs = sorted(ln.h for ln in lines)
    return hs[len(hs) // 2] if hs else 10.0


def _col_lefts(header_cells: list[Cell], tol: float) -> list[float]:
    lefts: list[float] = []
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
    if split_label_value(t):
        return False
    letters = [ch for ch in t if ch.isalpha()]
    if len(letters) < 3:
        return False
    return sum(ch.isupper() for ch in letters) / len(letters) >= 0.8


def _is_kv_like(ln: Line) -> bool:
    if len(ln.cells) <= 2 and split_label_value(ln.cells[0].text):
        return True
    return False


def detect_tables(
    lines: list[Line], h_med: float, page_w: int
) -> list[tuple[int, int, list[Cell], list[Line]]]:
    tol = max(0.012 * page_w, 8)
    spans: list[tuple[int, int, list[Cell], list[Line]]] = []
    i = 0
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


def build_table(
    header_cells: list[Cell], body: list[Line], h_med: float, page_w: int, section: str
) -> Table:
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

    headers: list[str] = []
    lefts = _col_lefts(header_cells, tol)
    for idx, hc in enumerate(header_cells):
        parts = [hc.text]
        for hl in header_lines[1:]:
            for c in hl.cells:
                if _assign_col(c.x1, lefts, tol) == idx:
                    parts.append(c.text)
        headers.append(" ".join(parts).strip())

    data = body[first_data:]
    if not data:
        return Table(section, headers, [], _avg_conf(header_lines))

    gaps = [
        data[k].y1 - data[k - 1].y2 for k in range(1, len(data))
    ]
    gap_thresh = _bimodal_threshold(gaps, h_med)

    rows: list[list[list[str]]] = []
    cur: list[list[str]] | None = None
    prev: Line | None = None
    for ln in data:
        gap = ln.y1 - prev.y2 if prev else 0.0
        new_row = cur is None or starts_col0(ln) or (gaps and gap > gap_thresh)
        if new_row:
            cur = [[] for _ in headers]
            rows.append(cur)
        for c in ln.cells:
            col = _assign_col(c.x1, lefts, tol)
            col = min(col, len(headers) - 1)
            if cur[col]:
                cur[col].append(c.text)
            else:
                cur[col] = [c.text]
        prev = ln

    str_rows = [
        [" ".join(parts).strip() for parts in row] for row in rows
    ]
    return Table(section, headers, str_rows, _avg_conf(body))


def _bimodal_threshold(gaps: list[float], h_med: float) -> float:
    if not gaps:
        return 1.35 * h_med
    g = sorted(gaps)
    best_ratio, best_i = 1.0, -1
    for i in range(len(g) - 1):
        if g[i] <= 0:
            continue
        ratio = g[i + 1] / g[i]
        if ratio > best_ratio:
            best_ratio, best_i = ratio, i
    if best_ratio >= 1.5 and best_i >= 0:
        return (g[best_i] * g[best_i + 1]) ** 0.5
    return max(1.25 * h_med, sorted(gaps)[len(gaps) // 2])


def _avg_conf(lines: list[Line]) -> float:
    vals = [ln.conf for ln in lines if ln.cells]
    return round(sum(vals) / len(vals), 4) if vals else 0.0


@dataclass
class Document:
    file: str
    page_size: tuple[int, int]
    fields: list[Field]
    blocks: list[Block]
    tables: list[Table]
    raw_lines: list[dict]


def build_document(
    words: list[Word], page_size: tuple[int, int], filename: str
) -> Document:
    lines = group_lines(words)
    if not lines:
        return Document(filename, page_size, [], [], [], [])
    split_cells(lines, cell_split_threshold(lines, page_size[0]))
    h_med = median_height(lines)
    spans = detect_tables(lines, h_med, page_size[0])

    table_idx = {s[0]: k for k, s in enumerate(spans)}
    consume: dict[int, tuple[int, int]] = {}
    for si, (a, b, _, _) in enumerate(spans):
        for k in range(a, b):
            consume[k] = (si, k)

    fields: list[Field] = []
    blocks: list[Block] = []
    tables: list[Table] = []
    section = "document"
    pending_block: Block | None = None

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
            table = build_table(header_cells, body, h_med, page_size[0], section)
            tables.append(table)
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
                kv = (
                    split_label_value(ln.cells[0].text)[0],
                    ln.cells[1].text,
                )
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
                fields.append(
                    Field(section, f"{prefix}{label}", value, ln.conf)
                )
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
        {
            "line_no": i + 1,
            "text": ln.text,
            "y": round(ln.yc, 1),
            "confidence": round(ln.conf, 4),
        }
        for i, ln in enumerate(lines)
    ]
    return Document(filename, page_size, fields, blocks, tables, raw)
