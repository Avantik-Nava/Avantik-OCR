"""OCR engine wrapper: image preprocessing + RapidOCR word detection."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from rapidocr_onnxruntime import RapidOCR

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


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


def find_images(folder: Path) -> list[Path]:
    return sorted(
        p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )


_NARROW = set("iljtfrI.,;:'`|!()[]{}/\\-\u2019")
_WIDE = set("mwMW@%\u00a3\u20ac")
_SPACE_W = 0.55


def _char_widths(text: str) -> list[float]:
    out: list[float] = []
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
    spans: list[tuple[int, int]] = []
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


def box_to_words(
    text: str, x1: float, y1: float, x2: float, y2: float, conf: float
) -> list[Word]:
    """Split a detected text-line box into word boxes.

    RapidOCR detection returns one box per text line, so intra-line whitespace
    has to be recovered by allocating the box width across characters.
    """
    text = text.strip()
    if not text:
        return []
    widths = _char_widths(text)
    total = sum(widths)
    span = x2 - x1
    if total <= 0 or span <= 0:
        return [Word(text, x1, y1, x2, y2, conf)]

    starts: list[float] = []
    pos = x1
    for w in widths:
        starts.append(pos)
        pos += w / total * span

    words: list[Word] = []
    for a, b in _token_spans(text):
        wx1 = starts[a]
        wx2 = starts[b - 1] + widths[b - 1] / total * span
        words.append(Word(text[a:b], wx1, y1, wx2, y2, conf))
    return words



def load_array(path: str | Path, max_side: int = 2000) -> np.ndarray:
    im = Image.open(path).convert("RGB")
    if max(im.size) > max_side:
        scale = max_side / max(im.size)
        im = im.resize(
            (round(im.width * scale), round(im.height * scale)), Image.LANCZOS
        )
    return np.asarray(im)


class OcrEngine:
    def __init__(self, max_side: int = 2000):
        self.max_side = max_side
        self._engine = RapidOCR()

    def run(self, path: str | Path) -> tuple[list[Word], tuple[int, int]]:
        arr = load_array(path, self.max_side)
        result, _ = self._engine(arr)
        words: list[Word] = []
        for box, text, conf in result or []:
            xs = [p[0] for p in box]
            ys = [p[1] for p in box]
            words.extend(
                box_to_words(
                    str(text), min(xs), min(ys), max(xs), max(ys), float(conf)
                )
            )
        return words, (int(arr.shape[1]), int(arr.shape[0]))
