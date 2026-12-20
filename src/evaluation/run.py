"""
Évaluation MaintiDoc (~150 scénarios réels) — rapport reports/EVALUATION_REPORT.md
et data/eval/evaluation_report.json.

Usage :
    python -m src.evaluation.run [--limit N] [--skip-llm]
"""

from __future__ import annotations

import argparse
import json
import sys

from src.evaluation.evaluate import run_all


def main() -> int:
    parser = argparse.ArgumentParser(description="Évaluation MaintiDoc (~150 scénarios)")
    parser.add_argument("--limit", type=int, default=None, help="Nombre de scénarios (test rapide)")
    parser.add_argument("--skip-llm", action="store_true", help="Sans les scénarios qui appellent Qwen3")
    args = parser.parse_args()
    report = run_all(limit=args.limit, skip_llm=args.skip_llm)
    print(json.dumps({k: report[k] for k in ("total_scenarios", "passed", "failed", "success_rate",
                                             "duration_s", "by_category")}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
