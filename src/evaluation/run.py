"""
Script d'exécution de l'évaluation MaintiDoc (Étape 9).

Usage :
    python -m src.evaluation.run [--limit N]

Génère un rapport JSON sous data/evaluation/evaluation_report.json.
"""

from __future__ import annotations

import argparse
import json
import sys

from src.evaluation.evaluate import run_all


def main() -> int:
    parser = argparse.ArgumentParser(description="Évaluation MaintiDoc (~150 scénarios)")
    parser.add_argument("--limit", type=int, default=None,
                        help="Nombre de scénarios à exécuter (test rapide)")
    args = parser.parse_args()

    report = run_all(limit=args.limit)
    print(json.dumps({
        "total": report["total_scenarios"],
        "passed": report["passed"],
        "failed": report["failed"],
        "success_rate": report["success_rate"],
        "latency_mean_s": report["latency_mean_s"],
        "latency_p95_s": report["latency_p95_s"],
        "search_metrics": report["search_metrics"],
        "by_category": report["by_category"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
