"""Scoring and metrics aggregation."""

from __future__ import annotations

import json
import os
import re
from datetime import datetime
from typing import Optional

from cab.core import DEFAULT_WEIGHTS, DIMENSIONS, BenchmarkResult, validate_weights

__all__ = [
    "DEFAULT_WEIGHTS",
    "aggregate_results",
    "compare_models",
    "compute_cas",
    "results_filename",
    "save_results",
]


def compute_cas(result: BenchmarkResult, weights: Optional[dict] = None) -> float:
    """Compute Cognitive Automaton Score for a single benchmark."""
    return result.compute_cas(weights)


def aggregate_results(results: list[BenchmarkResult], weights: Optional[dict] = None) -> dict:
    """Aggregate multiple benchmark results into a summary.

    The summary has the same keys whether or not there are results, so
    callers can read ``overall_cas`` and ``dimensions`` without checking.
    """
    w = validate_weights(weights)

    scores: dict[str, list[float]] = {d: [] for d in DIMENSIONS}
    scores["cas"] = []
    by_category: dict[str, list[float]] = {}
    by_difficulty: dict[str, list[float]] = {}

    for r in results:
        r.compute_cas(w)
        for d in DIMENSIONS:
            scores[d].append(getattr(r, d))
        scores["cas"].append(r.cas)
        by_category.setdefault(r.category.value, []).append(r.cas)
        by_difficulty.setdefault(r.difficulty.value, []).append(r.cas)

    def avg(lst):
        return sum(lst) / len(lst) if lst else 0.0

    return {
        "count": len(results),
        "completed": sum(1 for r in results if r.completed),
        "overall_cas": round(avg(scores["cas"]), 4),
        "dimensions": {k: round(avg(v), 4) for k, v in scores.items()},
        "by_category": {k: round(avg(v), 4) for k, v in by_category.items()},
        "by_difficulty": {k: round(avg(v), 4) for k, v in by_difficulty.items()},
        "total_tokens": sum(r.total_tokens for r in results),
        "total_latency_ms": round(sum(r.total_latency_ms for r in results), 1),
    }


_UNSAFE_FILENAME_CHARS = re.compile(r"[^A-Za-z0-9._-]+")


def results_filename(model: str, timestamp: str) -> str:
    """File name for a run: the model name made safe for any file system."""
    safe = _UNSAFE_FILENAME_CHARS.sub("_", model).strip("._") or "model"
    return f"{safe}_{timestamp}.json"


def save_results(
    results: list[BenchmarkResult],
    model: str,
    output_dir: str = "results",
    weights: Optional[dict] = None,
) -> str:
    """Save results to a new JSON file and return its path.

    An existing file is never overwritten: a second run of the same model
    in the same second gets a ``_2`` (``_3``, ...) suffix.
    """
    os.makedirs(output_dir, exist_ok=True)
    now = datetime.now()
    base = results_filename(model, now.strftime("%Y%m%d_%H%M%S"))

    summary = aggregate_results(results, weights)
    data = {
        "model": model,
        "timestamp": now.isoformat(),
        "summary": summary,
        "benchmarks": [r.to_dict() for r in results],
    }

    stem = base[: -len(".json")]
    n = 1
    while True:
        name = base if n == 1 else f"{stem}_{n}.json"
        filepath = os.path.join(output_dir, name)
        try:
            with open(filepath, "x", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
            return filepath
        except FileExistsError:
            n += 1


def compare_models(
    result_sets: dict[str, list[BenchmarkResult]],
    weights: Optional[dict] = None,
) -> str:
    """Generate a comparison table across models."""
    rows = []
    for model, results in result_sets.items():
        summary = aggregate_results(results, weights)
        rows.append({
            "Model": model,
            "CAS": summary["overall_cas"],
            "Fitness": summary["dimensions"]["fitness"],
            "Efficiency": summary["dimensions"]["efficiency"],
            "Emergence": summary["dimensions"]["emergence"],
            "Robustness": summary["dimensions"]["robustness"],
            "Fidelity": summary["dimensions"]["fidelity"],
            "Benchmarks": summary["count"],
            "Tokens": summary["total_tokens"],
        })

    # Sort by CAS descending
    rows.sort(key=lambda r: r["CAS"], reverse=True)

    from tabulate import tabulate
    return tabulate(rows, headers="keys", tablefmt="github", floatfmt=".4f")
