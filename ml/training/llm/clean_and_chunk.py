"""Clean and chunk raw medical guideline/corpus files for RAG + SFT.

Usage:
  python -m ml.training.llm.clean_and_chunk --raw-dir knowledge/sources/dermatology_guides --out-dir data/knowledge_base_clean
"""

from __future__ import annotations

import argparse
import glob
import re
from pathlib import Path
from typing import Iterable


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Clean and chunk raw text files")
    parser.add_argument("--raw-dir", type=Path, required=True, help="Directory of raw .md/.txt files")
    parser.add_argument("--out-dir", type=Path, default=Path("data/knowledge_base_clean"))
    parser.add_argument("--chunk-size", type=int, default=900, help="Approx char chunk size")
    parser.add_argument("--overlap", type=int, default=150, help="Char overlap between chunks")
    return parser.parse_args()


def clean_text(t: str) -> str:
    t = t.replace("\r\n", "\n")
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


def chunk_text(text: str, chunk_size: int, overlap: int) -> Iterable[str]:
    i = 0
    total = len(text)
    while i < total:
        chunk = text[i : i + chunk_size]
        if chunk.strip():
            yield chunk
        if i + chunk_size >= total:
            break
        i += max(1, chunk_size - overlap)


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    files = [fp for fp in glob.glob(str(args.raw_dir / "**/*.*"), recursive=True) if Path(fp).is_file()]
    for fp in files:
        raw = Path(fp).read_text(encoding="utf-8", errors="ignore")
        cleaned = clean_text(raw)
        if len(cleaned) < 200:
            continue
        rel = Path(fp).relative_to(args.raw_dir)
        out_file = args.out_dir / (str(rel).replace("/", "__") + ".json")
        out_file.parent.mkdir(parents=True, exist_ok=True)
        items = []
        for idx, ch in enumerate(chunk_text(cleaned, args.chunk_size, args.overlap)):
            items.append({"source": str(rel), "chunk_id": idx, "text": ch})
        out_file.write_text(
            __import__("json").dumps(items, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    print(f"✅ Cleaned+chunked docs saved to {args.out_dir}")


if __name__ == "__main__":
    main()
