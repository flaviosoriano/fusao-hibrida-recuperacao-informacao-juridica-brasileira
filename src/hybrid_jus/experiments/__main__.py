#!/usr/bin/env python3
"""Distributed experiment runner for JurisRank-BR baselines."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from hybrid_jus.experiments.archive import import_archive, pack_run
from hybrid_jus.experiments.config import (
    build_evaluate_command,
    build_run_command,
    build_stats_command,
    load_config,
    run_root,
)
from hybrid_jus.experiments.manifest import write_manifest
from hybrid_jus.experiments.validate import validate_run


PROJECT_ROOT = Path(__file__).resolve().parents[3]
SRC_DIR = PROJECT_ROOT / "src"


def env() -> dict[str, str]:
    values = os.environ.copy()
    current = values.get("PYTHONPATH")
    values["PYTHONPATH"] = f"{SRC_DIR}{os.pathsep}{current}" if current else str(SRC_DIR)
    return values


def run_command(command: list[str], dry_run: bool) -> None:
    printable = " ".join(command)
    print(printable, flush=True)
    if dry_run:
        return
    executable = sys.executable if command[0] == "python" else command[0]
    subprocess.run([executable, *command[1:]], check=True, env=env())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("experiments/jua_paper_baselines.yaml"))
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", type=Path, default=argparse.SUPPRESS)
    subparsers = parser.add_subparsers(dest="command", required=True)

    plan = subparsers.add_parser("plan", parents=[common], help="List configured runs and commands.")
    plan.add_argument("--json", action="store_true")

    run = subparsers.add_parser("run", parents=[common], help="Run a single configured baseline.")
    run.add_argument("--run-id", required=True)
    run.add_argument("--dry-run", action="store_true")

    pack = subparsers.add_parser("pack", parents=[common], help="Pack one run-id into artifacts/exports/{run-id}.tar.gz.")
    pack.add_argument("--run-id", required=True)
    pack.add_argument("--export-dir", type=Path, default=Path("artifacts/exports"))

    import_cmd = subparsers.add_parser("import", parents=[common], help="Import a run tarball into the repository root.")
    import_cmd.add_argument("archive", type=Path)
    import_cmd.add_argument("--destination", type=Path, default=Path("."))

    subparsers.add_parser("validate", parents=[common], help="Validate configured run artifacts.")

    evaluate = subparsers.add_parser("evaluate", parents=[common], help="Evaluate configured runs with available outputs.")
    evaluate.add_argument("--dry-run", action="store_true")

    stats = subparsers.add_parser("stats", parents=[common], help="Run configured paired statistical tests.")
    stats.add_argument("--dry-run", action="store_true")

    collect = subparsers.add_parser("collect", parents=[common], help="Validate, evaluate, and run stats.")
    collect.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    runs_by_id = {run.run_id: run for run in config.runs}

    if args.command == "plan":
        rows = [
            {
                "run_id": run.run_id,
                "kind": run.kind,
                "model": run.model,
                "run_root": str(run_root(run)),
                "command": build_run_command(run),
            }
            for run in config.runs
        ]
        if args.json:
            print(json.dumps(rows, indent=2, ensure_ascii=False))
            return
        for row in rows:
            print(f"{row['run_id']} [{row['kind']}] -> {row['run_root']}")
            print("  " + " ".join(row["command"]))
        return

    if args.command == "run":
        run = config.run_by_id(args.run_id)
        command = build_run_command(run)
        run_command(command, dry_run=args.dry_run)
        if not args.dry_run:
            write_manifest(run, command=command, datasets=config.datasets)
        return

    if args.command == "pack":
        run = config.run_by_id(args.run_id)
        archive_path = pack_run(run, datasets=config.datasets, export_dir=args.export_dir)
        print(archive_path)
        return

    if args.command == "import":
        paths = import_archive(args.archive, destination=args.destination)
        print(json.dumps([str(path) for path in paths], indent=2, ensure_ascii=False))
        return

    if args.command in {"validate", "collect"}:
        issues = [issue for run in config.runs for issue in validate_run(run, config.datasets)]
        if issues:
            for issue in issues:
                print(f"{issue.run_id}: {issue.path}: {issue.message}", file=sys.stderr)
            if args.command == "validate":
                raise SystemExit(1)
        elif args.command == "validate":
            print("All configured run artifacts are valid.")
            return
        if issues and args.command == "collect":
            print("Continuing collect with available run artifacts.", file=sys.stderr)

    if args.command in {"evaluate", "collect"}:
        for run in config.runs:
            if run.report is None or validate_run(run, config.datasets):
                continue
            run_command(build_evaluate_command(run), dry_run=args.dry_run)
        if args.command == "evaluate":
            return

    if args.command in {"stats", "collect"}:
        for comparison in config.comparisons:
            baseline = runs_by_id[comparison.baseline]
            treatment = runs_by_id[comparison.treatment]
            if validate_run(baseline, config.datasets) or validate_run(treatment, config.datasets):
                continue
            run_command(build_stats_command(comparison, runs_by_id), dry_run=args.dry_run)
        return


if __name__ == "__main__":
    main()
