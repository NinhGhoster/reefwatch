#!/usr/bin/env python3
"""
Disk Cleanup & Quota Management Utility for ReefWatch
Prevents disk quota exceeded errors on HPC runners (Spartan) and CI systems:
1. Enforces a maximum storage cap on raw NISAR HDF5 files (.h5).
2. Prunes HDF5 files older than the retention threshold.
3. Prunes GitHub Actions runner diagnostic logs (_diag/*.log).
4. Prunes runner temporary work directories (_work/_temp/*).
5. Cleans broken symlinks in imagery_history/.
6. Cleans pip and earthaccess download caches.
"""
from __future__ import annotations

import argparse
import glob
import os
import shutil
import sys
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
BASE_DIR = SCRIPT_DIR.parent
IMAGERY_DIR = BASE_DIR / "imagery_history"


def clean_h5_storage(retention_days: float = 7.0, max_gb: float = 15.0) -> tuple[int, int]:
    """Clean raw HDF5 files based on age and maximum storage quota."""
    if not IMAGERY_DIR.exists():
        return 0, 0

    now = time.time()
    retention_seconds = retention_days * 86400
    max_bytes = max_gb * (1024**3)

    deleted_count = 0
    freed_bytes = 0

    h5_entries: list[dict[str, any]] = []

    # Scan all .h5 files
    for entry in IMAGERY_DIR.glob("*.h5"):
        try:
            is_sym = entry.is_symlink()
            if is_sym:
                if not entry.exists():  # Broken symlink
                    entry.unlink()
                    deleted_count += 1
                    print(f"  [DELETED] Broken symlink: {entry.name}")
                continue

            stat = entry.stat()
            h5_entries.append({
                "path": entry,
                "name": entry.name,
                "mtime": stat.st_mtime,
                "size": stat.st_size,
            })
        except Exception as e:
            print(f"  [WARN] Failed to stat {entry.name}: {e}", file=sys.stderr)

    # 1. Prune files older than retention_days
    remaining_entries: list[dict[str, any]] = []
    for item in h5_entries:
        age_sec = now - item["mtime"]
        if age_sec > retention_seconds:
            try:
                item["path"].unlink()
                deleted_count += 1
                freed_bytes += item["size"]
                print(f"  [DELETED OLD] {item['name']} ({(item['size'] / 1024**2):.1f} MB, age: {age_sec/86400:.1f}d)")
            except Exception as e:
                print(f"  [WARN] Could not delete {item['name']}: {e}", file=sys.stderr)
        else:
            remaining_entries.append(item)

    # 2. Enforce max_gb quota: if total remaining exceeds max_gb, delete oldest first
    total_size = sum(item["size"] for item in remaining_entries)
    if total_size > max_bytes:
        print(f"⚠️ HDF5 total size ({(total_size / 1024**3):.2f} GB) exceeds quota ({max_gb:.1f} GB). Evicting oldest files...")
        # Sort oldest first
        remaining_entries.sort(key=lambda x: x["mtime"])
        for item in remaining_entries:
            if total_size <= max_bytes:
                break
            try:
                item["path"].unlink()
                deleted_count += 1
                freed_bytes += item["size"]
                total_size -= item["size"]
                print(f"  [DELETED QUOTA] {item['name']} ({(item['size'] / 1024**2):.1f} MB)")
            except Exception as e:
                print(f"  [WARN] Could not delete {item['name']}: {e}", file=sys.stderr)

    return deleted_count, freed_bytes


def clean_runner_logs() -> int:
    """Clean GitHub Actions runner diagnostic logs and temporary directories."""
    now = time.time()
    deleted = 0

    # Potential runner directories relative to repo
    candidate_runner_dirs = [
        BASE_DIR.parent / "actions-runner",
        BASE_DIR.parent.parent / "actions-runner",
        Path("/data/gpfs/projects/punim1990/haninhn/ReefWatch/actions-runner"),
        Path("/data/gpfs/projects/punim1990/haninhn/actions-runner"),
    ]

    for r_dir in candidate_runner_dirs:
        if not r_dir.exists():
            continue

        # Clean _diag/*.log older than 2 days
        diag_dir = r_dir / "_diag"
        if diag_dir.exists():
            for log_file in diag_dir.glob("*.log"):
                try:
                    if (now - log_file.stat().st_mtime) > (2 * 86400):
                        log_file.unlink()
                        deleted += 1
                except Exception:
                    pass

        # Clean _work/_temp
        temp_dir = r_dir / "_work" / "_temp"
        if temp_dir.exists():
            for tf in temp_dir.glob("*"):
                try:
                    if (now - tf.stat().st_mtime) > (1 * 86400):
                        if tf.is_file() or tf.is_symlink():
                            tf.unlink()
                            deleted += 1
                        elif tf.is_dir():
                            shutil.rmtree(tf, ignore_errors=True)
                            deleted += 1
                except Exception:
                    pass

    # Clean local runner caches if any
    for cache_path in [Path.home() / ".cache" / "earthaccess", Path.home() / ".cache" / "pip"]:
        if cache_path.exists():
            for f in cache_path.glob("**/*"):
                try:
                    if f.is_file() and (now - f.stat().st_mtime) > (7 * 86400):
                        f.unlink()
                        deleted += 1
                except Exception:
                    pass

    return deleted


def main():
    parser = argparse.ArgumentParser(description="ReefWatch Disk Cleanup & Quota Manager")
    parser.add_argument("--days", type=float, default=7.0, help="Maximum age in days for raw HDF5 files (default: 7.0)")
    parser.add_argument("--max-gb", type=float, default=15.0, help="Maximum storage cap for raw HDF5 files in GB (default: 15.0)")
    parser.add_argument("--skip-runner-logs", action="store_true", help="Skip runner log pruning")
    args = parser.parse_args()

    print(f"🧹 ReefWatch Storage Cleanup: retention={args.days}d, max_quota={args.max_gb}GB")
    deleted_h5, freed_bytes = clean_h5_storage(retention_days=args.days, max_gb=args.max_gb)
    print(f"   • HDF5 cleanup: {deleted_h5} files removed, {(freed_bytes / 1024**3):.2f} GB freed.")

    if not args.skip_runner_logs:
        logs_cleaned = clean_runner_logs()
        if logs_cleaned > 0:
            print(f"   • Runner diag/temp cleanup: {logs_cleaned} files removed.")

    print("✅ Cleanup complete.")


if __name__ == "__main__":
    main()
