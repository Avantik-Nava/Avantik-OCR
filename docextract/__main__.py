"""CLI: python -m docextract <image-or-folder> [-o out.xlsx|.json]"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .ocr import find_images
from .pipeline import EXCEL_EXTS, Extractor, extract_all, save


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="docextract",
        description="Extract structured fields, blocks and tables from document images.",
    )
    p.add_argument("input", nargs="?", default=".", help="image file or folder")
    p.add_argument(
        "-o",
        "--output",
        default=None,
        help="output path; .xlsx for Excel, .json otherwise (default: extracted.xlsx)",
    )
    p.add_argument(
        "--max-side",
        type=int,
        default=2000,
        help="resize images so the longest side is at most this many pixels",
    )
    p.add_argument(
        "--no-normalize",
        action="store_true",
        help="keep raw field values instead of normalizing numbers/dates",
    )
    p.add_argument("--no-pretty", action="store_true", help="compact JSON output")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    src = Path(args.input)
    if not src.exists():
        print(f"Not found: {src}", file=sys.stderr)
        return 1

    images = [src] if src.is_file() else find_images(src)
    if not images:
        print("No images found.", file=sys.stderr)
        return 1

    out = Path(args.output) if args.output else Path("extracted.xlsx")
    if not out.suffix:
        out = out.with_suffix(".xlsx")

    docs = extract_all(
        images, Extractor(max_side=args.max_side, normalize=not args.no_normalize)
    )
    if not any(d.raw_lines for d in docs):
        print("No text detected.", file=sys.stderr)
        return 1

    save(docs, out, pretty=not args.no_pretty)
    kind = "Excel" if out.suffix.lower() in EXCEL_EXTS else "JSON"
    print(f"\nSaved {len(docs)} image(s) -> {out} ({kind})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
