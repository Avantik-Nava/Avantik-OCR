"""Value normalization: numbers, dates, labels."""

import re
from datetime import datetime

_DATE_PATTERNS = [
    (re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b"), (1, 2, 3)),
    (re.compile(r"\b(\d{2})[/.](\d{2})[/.](\d{4})\b"), (3, 2, 1)),
]


def normalize_number(raw: str) -> str | None:
    s = raw.strip()
    s = re.sub(r"[^\d.,\-\s]", "", s)
    s = s.replace(" ", "").replace("\u00a0", "")
    if not s or not re.search(r"\d", s):
        return None
    neg = s.startswith("-")
    s = s.lstrip("-")
    if "," in s and "." in s:
        if s.rfind(",") > s.rfind("."):
            s = s.replace(".", "").replace(",", ".")
        else:
            s = s.replace(",", "")
    elif "," in s:
        head, _, tail = s.rpartition(",")
        if len(tail) in (1, 2) and head:
            s = head.replace(",", "") + "." + tail
        else:
            s = s.replace(",", "")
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
    if neg:
        val = -val
    return f"{val:.2f}"


def normalize_date(raw: str) -> str | None:
    for pat, order in _DATE_PATTERNS:
        m = pat.search(raw)
        if not m:
            continue
        parts = [m.group(i) for i in order]
        try:
            return datetime(int(parts[0]), int(parts[1]), int(parts[2])).strftime(
                "%Y-%m-%d"
            )
        except ValueError:
            continue
    return None


def normalize_value(raw: str) -> str:
    if not raw:
        return raw
    date = normalize_date(raw)
    if date and re.fullmatch(r"[\d\s/.\-]+", raw.strip()):
        return date
    num = normalize_number(raw)
    if num and re.fullmatch(r"[\d\s.,\-]+", raw.strip()):
        return num
    return raw.strip()


def split_label_value(text: str) -> tuple[str, str] | None:
    m = re.match(r"^(.{2,60}?):\s*(.+)$", text.strip())
    if m and m.group(2).strip():
        return m.group(1).strip(), m.group(2).strip()
    m = re.match(r"^(.{2,60}?):\s*$", text.strip())
    if m:
        return m.group(1).strip(), ""
    return None
