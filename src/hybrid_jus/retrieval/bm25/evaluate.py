#!/usr/bin/env python3
"""Evaluate BM25 run files against prepared qrels."""

from __future__ import annotations

from hybrid_jus.evaluation.evaluate_runs import DEFAULT_BM25_REPORT, DEFAULT_BM25_RUNS_DIR, main as evaluate_main


DEFAULT_RUNS_DIR = DEFAULT_BM25_RUNS_DIR
DEFAULT_REPORT = DEFAULT_BM25_REPORT


def main() -> None:
    evaluate_main(default_runs=DEFAULT_RUNS_DIR, default_report=DEFAULT_REPORT)


if __name__ == "__main__":
    main()
