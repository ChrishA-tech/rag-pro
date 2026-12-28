"""Does the pipeline refuse near-miss questions?  python -m evaluation.refusals [--min-refused 0.7]"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from rag_pro import RAGPipeline

from .run_eval import build_pipeline


def score(pipe: RAGPipeline, questions: dict[str, list[str]]) -> dict[str, Any]:
    refused = {k: [q for q in qs if pipe.query(q).abstained] for k, qs in questions.items()}
    return {
        "covered_answered": len(questions["covered"]) - len(refused["covered"]),
        "covered": len(questions["covered"]),
        "not_covered_refused": len(refused["not_covered"]),
        "not_covered": len(questions["not_covered"]),
        "wrongly_refused": refused["covered"],
        "wrongly_answered": [q for q in questions["not_covered"] if q not in refused["not_covered"]],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-refused", type=float, default=0.0)
    a = ap.parse_args()
    data = json.loads(Path(__file__).with_name("refusals.json").read_text(encoding="utf-8"))
    pipe = build_pipeline()
    report = {split: score(pipe, data[split]) for split in ("development", "held_out")}
    print(json.dumps(report, indent=2))
    held = report["held_out"]
    if held["not_covered_refused"] / held["not_covered"] < a.min_refused:
        sys.exit("refusal regression on the held-out questions")


if __name__ == "__main__":
    main()
