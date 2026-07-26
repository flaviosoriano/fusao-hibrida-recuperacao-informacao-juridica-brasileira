"""Archive import/export helpers for distributed experiment runs."""

from __future__ import annotations

import tarfile
from pathlib import Path

from hybrid_jus.experiments.config import RunSpec, run_root
from hybrid_jus.experiments.manifest import manifest_path, write_manifest


DEFAULT_EXPORT_DIR = Path("artifacts/exports")


def pack_run(run: RunSpec, datasets: tuple[str, ...], export_dir: Path = DEFAULT_EXPORT_DIR) -> Path:
    root = run_root(run)
    if not root.exists():
        raise FileNotFoundError(f"Run output does not exist: {root}")

    manifest = manifest_path(run)
    if not manifest.exists():
        write_manifest(run, command=[], datasets=datasets, status="packed_existing")

    export_dir.mkdir(parents=True, exist_ok=True)
    archive_path = export_dir / f"{run.run_id}.tar.gz"
    with tarfile.open(archive_path, "w:gz") as archive:
        archive.add(root, arcname=str(root))
        archive.add(manifest, arcname=str(manifest))
    return archive_path


def import_archive(archive_path: Path, destination: Path = Path(".")) -> list[Path]:
    extracted: list[Path] = []
    destination = destination.resolve()
    with tarfile.open(archive_path, "r:gz") as archive:
        for member in archive.getmembers():
            target = (destination / member.name).resolve()
            if destination not in (target, *target.parents):
                raise ValueError(f"Refusing to extract unsafe archive member: {member.name}")
            archive.extract(member, path=destination, filter="data")
            extracted.append(target)
    return extracted
