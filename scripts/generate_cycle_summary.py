#!/usr/bin/env python3
"""
Generate GitHub Actions Step Summary for ReefWatch workflows.
Safe, robust, and resilient against missing files or schema variations.
Never raises uncaught exceptions (always exits 0).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
BASE_DIR = SCRIPT_DIR.parent
DERIVED_DIR = BASE_DIR / "derived"


def generate_summary(title: str, run_id: str | None = None) -> str:
    lines = [f"## {title}"]
    if run_id:
        lines.append(f"**Run ID**: {run_id}")

    overview_file = DERIVED_DIR / "overview.json"
    health_file = DERIVED_DIR / "source_health.json"

    if overview_file.exists():
        try:
            with open(overview_file) as f:
                o = json.load(f)
            counts = o.get("counts", {})
            lines.append(f"**Features**: {counts.get('features', 0)}")
            lines.append(f"**Scenes**: {counts.get('scenes', 0)} ({counts.get('recentScenes72h', 0)} recent in 72h)")
            lines.append(f"**Changes Detected**: {counts.get('changes', 0)} ({counts.get('pendingChanges', 0)} pending review)")
        except Exception as e:
            lines.append(f"ℹ️ Note: overview.json present but failed to parse: {e}")
    else:
        lines.append("ℹ️ Note: No overview snapshot was generated in this run.")

    if health_file.exists():
        try:
            with open(health_file) as f:
                h = json.load(f)
            sources = h.get("sources", {})
            for src_key in ["sentinel2", "nisar_gcov", "nisar_gslc"]:
                if src_key in sources:
                    src = sources[src_key]
                    status = src.get("status", "unknown")
                    scene_count = src.get("sceneCount", 0)
                    recent = src.get("recentSceneCount72h", 0)
                    changes = src.get("changeCount")
                    change_str = f", {changes} changes" if changes is not None else ""
                    lines.append(f"**{src_key.upper()}**: {status} ({scene_count} total, {recent} recent{change_str})")
        except Exception as e:
            lines.append(f"ℹ️ Note: source_health.json present but failed to parse: {e}")

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Generate workflow step summary")
    parser.add_argument("--title", default="NISAR 12-Day Cycle Complete", help="Title for summary")
    parser.add_argument("--run-id", default="", help="Workflow run ID")
    args = parser.parse_args()

    try:
        summary = generate_summary(title=args.title, run_id=args.run_id or os.getenv("GITHUB_RUN_ID"))
        print(summary)
    except Exception as e:
        print(f"## {args.title}\nℹ️ Run completed. (Summary error: {e})")

    sys.exit(0)


if __name__ == "__main__":
    main()
