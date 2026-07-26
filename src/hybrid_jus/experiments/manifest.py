"""Run manifest creation for distributed experiments."""

from __future__ import annotations

import json
import socket
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from hybrid_jus.experiments.config import RunSpec, expected_run_files, run_root


def manifest_path(run: RunSpec) -> Path:
    return Path("outputs/manifests") / f"{run.run_id}.json"


def git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip() or None


def manifest_payload(run: RunSpec, command: list[str], datasets: tuple[str, ...], status: str = "completed") -> dict[str, object]:
    return {
        "run_id": run.run_id,
        "kind": run.kind,
        "status": status,
        "model": run.model,
        "dataset": run.dataset,
        "output_root": str(run_root(run)),
        "expected_files": [str(path) for path in expected_run_files(run, datasets)],
        "command": command,
        "hostname": socket.gethostname(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit(),
    }


def write_manifest(run: RunSpec, command: list[str], datasets: tuple[str, ...], status: str = "completed") -> Path:
    path = manifest_path(run)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(manifest_payload(run, command=command, datasets=datasets, status=status), indent=2, ensure_ascii=False)
        + "\n",
        encoding="utf-8",
    )
    return path
