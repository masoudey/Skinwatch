"""Create SFT (context-grounded) dataset from cleaned docs + seed QA.

Usage:
  python -m ml.training.llm.make_sft_from_docs \
    --clean-dir data/knowledge_base_clean \
    --seed-qa data/seed_qa.json \
    --out data/sft.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build SFT dataset from docs and seed QA")
    parser.add_argument("--clean-dir", type=Path, required=True)
    parser.add_argument("--seed-qa", type=Path, required=True, help="JSON list of {question, answer}")
    parser.add_argument("--out", type=Path, default=Path("data/sft.jsonl"))
    parser.add_argument("--max-context", type=int, default=4, help="Number of chunks to sample per example")
    return parser.parse_args()


def load_chunks(clean_dir: Path) -> dict[tuple[str, int], str]:
    chunk_map: dict[tuple[str, int], str] = {}
    for fp in clean_dir.glob("*.json"):
        items = json.loads(fp.read_text(encoding="utf-8"))
        for it in items:
            chunk_map[(it["source"], it["chunk_id"])] = it["text"]
    return chunk_map


def main() -> None:
    args = parse_args()
    chunk_map = load_chunks(args.clean_dir)
    meta = [{"source": src, "chunk_id": cid} for (src, cid) in chunk_map.keys()]
    seed = json.loads(args.seed_qa.read_text(encoding="utf-8"))

    def build_example(q: str, a: str) -> dict[str, Any]:
        sampled = random.sample(meta, k=min(args.max_context, len(meta)))
        ctx_blocks = []
        for i, m in enumerate(sampled, 1):
            txt = chunk_map.get((m["source"], m["chunk_id"]), "")
            if txt:
                ctx_blocks.append(f"[{i}] Source: {m['source']}#{m['chunk_id']}\n{txt}")
        prompt = (
            "You are SkinWatch, a safety-first clinical assistant.\n"
            "Use ONLY the provided context. If insufficient, say what is missing and ask 1–2 clarifying questions.\n"
            "Return: (1) likely cause/triage rationale, (2) what to do now, (3) watch-outs, (4) citations like [1], [2].\n\n"
            f"Context:\n{chr(10).join(ctx_blocks)}\n\n"
            f"Question: {q}\nAnswer:"
        )
        return {"prompt": prompt, "response": a}

    with args.out.open("w", encoding="utf-8") as f:
        for ex in seed:
            item = build_example(ex["question"], ex["answer"])
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"✅ Wrote SFT dataset to {args.out}")


if __name__ == "__main__":
    main()
