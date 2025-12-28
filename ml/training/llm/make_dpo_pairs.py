"""Create DPO pairs (prompt, chosen, rejected) for alignment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build DPO pairs file from two-answer generations")
    parser.add_argument("--candidates", type=Path, required=True, help="JSONL with prompt, answer_a, answer_b")
    parser.add_argument("--out", type=Path, default=Path("data/dpo.jsonl"))
    parser.add_argument("--policy", type=str, default="prefer_a", help="prefer_a|prefer_b or 'longer' heuristic")
    return parser.parse_args()


def choose_answer(rec: dict, policy: str) -> tuple[str, str]:
    if policy == "prefer_b":
        return rec["answer_b"], rec["answer_a"]
    if policy == "longer":
        return (rec["answer_a"], rec["answer_b"]) if len(rec["answer_a"]) >= len(rec["answer_b"]) else (rec["answer_b"], rec["answer_a"])
    return rec["answer_a"], rec["answer_b"]


def main() -> None:
    args = parse_args()
    with args.candidates.open() as f_in, args.out.open("w", encoding="utf-8") as f_out:
        for line in f_in:
            if not line.strip():
                continue
            rec = json.loads(line)
            chosen, rejected = choose_answer(rec, args.policy)
            out = {"prompt": rec["prompt"], "chosen": chosen, "rejected": rejected}
            f_out.write(json.dumps(out, ensure_ascii=False) + "\n")
    print(f"✅ Wrote DPO pairs to {args.out}")


if __name__ == "__main__":
    main()
