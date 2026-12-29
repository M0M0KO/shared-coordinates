#!/usr/bin/env python3
"""Check that a proposed code release contains only intended files."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_DIRS = {
    "data",
    "datasets",
    "models",
    "checkpoints",
    "cache",
    "results",
    "logs",
    "artifacts",
    "manuscript",
    "paper",
    "submissions",
    "private_materials",
    "outputs",
}
FORBIDDEN_SUFFIXES = {
    ".doc",
    ".docx",
    ".safetensors",
    ".bin",
    ".pt",
    ".pth",
    ".ckpt",
    ".npy",
    ".npz",
    ".parquet",
    ".arrow",
}
PRIVATE_PATH_MARKERS = (
    b"/private_nas/",
    b"/data1/",
    b"C:\\Users\\",
    b"D:\\Software\\",
    b"X:\\Work\\",
)
TEXT_SUFFIXES = {".py", ".md", ".yaml", ".json", ".csv", ".toml", ".txt", ".lock"}


def tracked_files() -> list[Path]:
    names = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).split(b"\0")
    return [ROOT / name.decode("utf-8") for name in names if name]


def archive_files(root: Path) -> list[Path]:
    """Check a freshly extracted download without Git or an enclosing checkout."""
    files = []
    for base, dirs, names in os.walk(root):
        for name in dirs:
            path = Path(base) / name
            if path.is_symlink() or not path.resolve().is_relative_to(root):
                raise ValueError(f"Unsafe archive directory: {name}")
            if name in {".git", ".venv", ".venv-o8", "venv"}:
                raise ValueError("Use a fresh archive before installing or generating files")
        files.extend(Path(base) / name for name in names)
    return files


def check(root: Path, files: list[Path], verify_snapshot: bool) -> tuple[int, int]:
    failures: list[str] = []
    for path in files:
        if path.is_symlink() or not path.resolve().is_relative_to(root):
            raise ValueError(f"Unsafe release entry: {path.name}")
    for name in ("source_inventory.json", "source_data/manifest.json"):
        if root / name not in files:
            raise ValueError(f"Missing inventory: {name}")
    source_manifest = json.loads((root / "source_data/manifest.json").read_text(encoding="utf-8"))
    source_files = source_manifest["files"]
    for name in source_files:
        relative_data = Path(name)
        if (
            relative_data.is_absolute()
            or relative_data.parts[:1] != ("analysis_tables",)
            or ".." in relative_data.parts
        ):
            failures.append(f"Invalid source-data manifest path: {name}")
    allowed_source_files = {"source_data/README.md", "source_data/manifest.json"}
    allowed_source_files.update(f"source_data/{name}" for name in source_files)
    for path in files:
        relative = path.relative_to(root)
        relative_posix = relative.as_posix()
        if (
            relative.parts[0].lower() in FORBIDDEN_DIRS
            or relative_posix.startswith("manifests/private/")
            or relative_posix == "configs/original/splits.json"
        ):
            failures.append(f"Excluded entry: {relative}")
        if relative.parts[0] == "source_data" and relative_posix not in allowed_source_files:
            failures.append(f"Unlisted source-data file: {relative}")
        if path.suffix.lower() in FORBIDDEN_SUFFIXES and relative_posix not in allowed_source_files:
            failures.append(f"Excluded file type: {relative}")
        if not path.is_file():
            failures.append(f"Missing file: {relative}")
            continue
        if path.suffix.lower() in TEXT_SUFFIXES and relative_posix != "scripts/check_release.py":
            content = path.read_bytes()
            if any(marker in content for marker in PRIVATE_PATH_MARKERS):
                failures.append(f"Machine-specific path appears in: {relative}")

    inventory = json.loads((root / "source_inventory.json").read_text(encoding="utf-8"))
    for base, records in ((root, inventory), (root / "source_data", source_files)):
        if not records:
            failures.append("Empty file inventory")
        for name, expected in records.items():
            path = base / name
            if path not in files or not path.is_file() or not path.resolve().is_relative_to(base):
                failures.append(f"Missing or unsafe inventory entry: {name}")
            elif verify_snapshot and hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                failures.append(f"Snapshot digest mismatch: {name}")

    if failures:
        raise ValueError("\n".join(failures))
    return len(inventory), len(source_files)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", action="store_true", help="Inspect an unpacked source ZIP")
    parser.add_argument(
        "--verify-snapshot",
        action="store_true",
        help="Also compare inventoried files to their archived SHA-256 digests",
    )
    args = parser.parse_args()
    try:
        archive = args.archive or not (ROOT / ".git").exists()
        files = archive_files(ROOT) if archive else tracked_files()
        sources, tables = check(ROOT, files, args.verify_snapshot)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        raise SystemExit(str(exc)) from exc
    mode = "archive" if archive else "Git"
    level = "SHA-256 checked" if args.verify_snapshot else "present"
    print(
        f"Release boundary OK ({mode}): {len(files)} files, "
        f"{sources} sources and {tables} tables {level}"
    )


if __name__ == "__main__":
    main()
