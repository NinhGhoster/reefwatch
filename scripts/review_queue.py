#!/usr/bin/env python3
"""Analyst Review Queue CLI for ReefWatch.

Provides an interactive CLI for human analysts to review candidate change detections,
confirm or dismiss observations, add assessments, and manage the review workflow.

Decisions and analyst notes are recorded to analyst_notes.jsonl, and the normalized
MVP snapshot is automatically refreshed.

Usage:
    python3 scripts/review_queue.py --list
    python3 scripts/review_queue.py --view change:fiery_cross_reef:2026-06-25:2026-06-27
    python3 scripts/review_queue.py --confirm change:... --note "Confirmed runway extension"
    python3 scripts/review_queue.py --dismiss change:... --note "Cloud artifact"
    python3 scripts/review_queue.py --defer change:... --note "Need clear optical pass"
    python3 scripts/review_queue.py --interactive
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent.parent
DERIVED_DIR = BASE_DIR / "derived"
REVIEW_QUEUE_FILE = DERIVED_DIR / "review_queue.json"
ANALYST_NOTES_LOG = BASE_DIR / "analyst_notes.jsonl"
S2_REPORT_FILE = DERIVED_DIR / "s2_correlation_report.json"
OSINT_REPORT_FILE = DERIVED_DIR / "osint_crossref_report.json"

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))


def now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def load_review_queue() -> list[dict[str, Any]]:
    if not REVIEW_QUEUE_FILE.exists():
        return []
    try:
        with open(REVIEW_QUEUE_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data.get("items", [])
    except Exception as e:
        print(f"Error loading review queue: {e}", file=sys.stderr)
        return []


def load_all_notes() -> list[dict[str, Any]]:
    if not ANALYST_NOTES_LOG.exists():
        return []
    notes = []
    with open(ANALYST_NOTES_LOG, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    notes.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return notes


def append_analyst_note(
    change_id: str,
    feature_key: str,
    action: str,
    text: str,
    author: str = "analyst",
) -> dict[str, Any]:
    timestamp = now_iso()
    note_id = f"note:{feature_key}:{timestamp[:10]}:{int(datetime.now(timezone.utc).timestamp())}"
    
    note_entry = {
        "id": note_id,
        "featureId": f"feature:{feature_key}",
        "feature": feature_key,
        "relatedChangeId": change_id,
        "createdAt": timestamp,
        "author": author,
        "kind": action,  # confirmation, dismissal, deferral, assessment
        "reviewStatus": action if action in ("confirmed", "dismissed", "deferred") else "pending",
        "text": text,
        "source": "cli_review_queue",
    }
    
    with open(ANALYST_NOTES_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(note_entry, ensure_ascii=False) + "\n")
    
    return note_entry


def refresh_snapshot():
    """Run export_mvp_snapshot.py and generate_dashboard.py to sync derived state."""
    import export_mvp_snapshot
    export_mvp_snapshot.main()
    try:
        import generate_dashboard
        dashboard_path = generate_dashboard.build_dashboard_html()
        print(f"📊 Dashboard regenerated: {dashboard_path}")
    except Exception as e:
        print(f"⚠️ Warning: failed to rebuild dashboard HTML: {e}", file=sys.stderr)


def list_queue():
    items = load_review_queue()
    if not items:
        print("✅ Review queue is clean! No items pending review.")
        return

    print(f"\n📋 ReefWatch Pending Review Queue ({len(items)} items)")
    print("=" * 80)
    print(f"{'#':<3} {'PRI':<4} {'FEATURE':<22} {'CLASSIFICATION':<20} {'CONF':<6} {'CHANGE ID'}")
    print("-" * 80)
    
    for idx, item in enumerate(items, 1):
        pri = f"P{item.get('priority', 3)}"
        name = item.get("featureKey", "")[:21]
        cls_name = item.get("classification", "")[:19]
        conf = f"{item.get('confidence', 0):.0%}" if item.get("confidence") is not None else "N/A"
        cid = item.get("changeId", "")
        print(f"{idx:<3} {pri:<4} {name:<22} {cls_name:<20} {conf:<6} {cid}")
    print("=" * 80)
    print("Use: python3 scripts/review_queue.py --view <change_id> or --interactive\n")


def print_summary() -> dict[str, Any]:
    """Print an executive triage breakdown and summary of the review queue."""
    items = load_review_queue()
    all_notes = load_all_notes()

    # Read changes.jsonl for all status and source counts
    total_changes = 0
    status_counts = {"pending": 0, "confirmed": 0, "deferred": 0, "dismissed": 0}
    source_counts: dict[str, int] = {}
    changes_file = DERIVED_DIR / "changes.jsonl"
    if changes_file.exists():
        with open(changes_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    c = json.loads(line)
                    total_changes += 1
                    status = c.get("reviewStatus", "pending")
                    status_counts[status] = status_counts.get(status, 0) + 1
                    src = c.get("source", "unknown")
                    source_counts[src] = source_counts.get(src, 0) + 1
                except Exception:
                    continue

    # Priority and classification breakdown for pending items
    pri_counts = {1: 0, 2: 0, 3: 0}
    class_counts: dict[str, int] = {}
    feature_counts: dict[str, int] = {}
    for item in items:
        p = item.get("priority", 3)
        pri_counts[p] = pri_counts.get(p, 0) + 1
        cls = item.get("classification", "unknown")
        class_counts[cls] = class_counts.get(cls, 0) + 1
        feat = item.get("featureKey", "unknown")
        feature_counts[feat] = feature_counts.get(feat, 0) + 1

    summary_data: dict[str, Any] = {
        "totalChanges": total_changes,
        "pendingCount": len(items),
        "statusCounts": status_counts,
        "priorityCounts": pri_counts,
        "sourceCounts": source_counts,
        "classificationCounts": class_counts,
        "totalNotes": len(all_notes),
    }

    print("\n========================================================================")
    print("                REEFWATCH ANALYST TRIAGE SUMMARY                ")
    print("========================================================================")
    print(f"Total Detected Changes:  {total_changes}")
    print(f"  • Pending Review:      {len(items):<5} (P1: {pri_counts.get(1, 0)}, P2: {pri_counts.get(2, 0)}, P3: {pri_counts.get(3, 0)})")
    print(f"  • Confirmed Detections:{status_counts.get('confirmed', 0):<5}")
    print(f"  • Deferred Items:      {status_counts.get('deferred', 0):<5}")
    print(f"  • Dismissed (False+):  {status_counts.get('dismissed', 0):<5}")
    print(f"Total Analyst Notes:     {len(all_notes)}")

    if source_counts:
        print("\n📡 Detections by Sensor / Source:")
        for src, count in sorted(source_counts.items(), key=lambda x: x[1], reverse=True):
            print(f"   • {src:<16}: {count}")

    if class_counts:
        print("\n🏷️ Pending by Classification:")
        for cls, count in sorted(class_counts.items(), key=lambda x: x[1], reverse=True):
            print(f"   • {cls:<20}: {count}")

    if feature_counts:
        print("\n🏝️ Top Features Requiring Review:")
        top_feats = sorted(feature_counts.items(), key=lambda x: x[1], reverse=True)[:5]
        for feat, count in top_feats:
            print(f"   • {feat:<24}: {count} pending")

    if all_notes:
        print("\n📝 Recent Analyst Actions:")
        for n in all_notes[-3:]:
            created = n.get("createdAt", "")[:16].replace("T", " ")
            print(f"   [{created}] {n.get('kind', '').upper()} on {n.get('feature', 'N/A')}: {n.get('text', '')[:50]}")

    print("========================================================================\n")
    return summary_data


def view_change(change_id: str):
    items = load_review_queue()
    matched = [item for item in items if item.get("changeId") == change_id]
    if not matched:
        # Check if it was already reviewed in derived/changes.jsonl
        changes_file = DERIVED_DIR / "changes.jsonl"
        if changes_file.exists():
            with open(changes_file, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        c = json.loads(line)
                        if c.get("id") == change_id:
                            fkey = c.get("featureId", "").replace("feature:", "")
                            if not fkey:
                                fkey = c.get("raw", {}).get("feature", "")
                            c["featureKey"] = fkey
                            c["featureName"] = c.get("raw", {}).get("feature_name", fkey)
                            c["claimant"] = c.get("raw", {}).get("country", "Unknown")
                            raw = c.get("raw", {})
                            if "beforeScene" not in c:
                                c["beforeScene"] = {
                                    "capturedAt": raw.get("date_previous", "N/A"),
                                    "source": c.get("source", "N/A"),
                                    "path": f"imagery_history/{raw.get('image1', 'N/A')}" if raw.get("image1") else "N/A",
                                }
                            if "afterScene" not in c:
                                c["afterScene"] = {
                                    "capturedAt": raw.get("date_current", "N/A"),
                                    "source": c.get("source", "N/A"),
                                    "path": f"imagery_history/{raw.get('image2', 'N/A')}" if raw.get("image2") else "N/A",
                                }
                            matched = [c]
                            break
                    except Exception:
                        continue
    
    if not matched:
        print(f"❌ Change not found: {change_id}")
        return

    item = matched[0]
    print(f"\n🔍 Change Details: {change_id}")
    print("=" * 70)
    print(f"Feature:        {item.get('featureName', item.get('featureKey', ''))} ({item.get('featureKey', '')})")
    print(f"Claimant:       {item.get('claimant', 'Unknown')} | Priority: P{item.get('priority', 3)}")
    print(f"Classification: {item.get('classification', 'Unknown')}")
    print(f"Confidence:     {item.get('confidence', 'N/A')}")
    print(f"Detected At:    {item.get('detectedAt', 'N/A')}")
    print(f"Review Status:  {item.get('reviewStatus', 'pending')}")

    metrics = item.get("metrics", {})
    if metrics:
        print("\n📊 Detection Metrics:")
        for k, v in metrics.items():
            if v is not None:
                print(f"   • {k}: {v}")

    before_scene = item.get("beforeScene", {})
    after_scene = item.get("afterScene", {})
    print("\n🛰️ Scene Evidence:")
    print(f"   Before: {before_scene.get('capturedAt', 'N/A')} ({before_scene.get('source', 'N/A')}) -> {before_scene.get('path', 'N/A')}")
    print(f"   After:  {after_scene.get('capturedAt', 'N/A')} ({after_scene.get('source', 'N/A')}) -> {after_scene.get('path', 'N/A')}")

    # Prior analyst notes
    all_notes = load_all_notes()
    change_notes = [n for n in all_notes if n.get("relatedChangeId") == change_id]
    if change_notes:
        print("\n📝 Analyst History:")
        for n in change_notes:
            print(f"   [{n.get('createdAt')}] ({n.get('author')}) [{n.get('kind')}]: {n.get('text')}")
    print("=" * 70 + "\n")


def apply_decision(change_id: str, action: str, note_text: str = "", author: str = "analyst"):
    items = load_review_queue()
    feature_key = "unknown"
    for item in items:
        if item.get("changeId") == change_id:
            feature_key = item.get("featureKey", "unknown")
            break

    if feature_key == "unknown":
        # Check derived/changes.jsonl
        changes_file = DERIVED_DIR / "changes.jsonl"
        if changes_file.exists():
            try:
                with open(changes_file, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        c = json.loads(line)
                        if c.get("id") == change_id:
                            feature_key = c.get("featureId", "").replace("feature:", "") or c.get("raw", {}).get("feature", "unknown")
                            break
            except Exception:
                pass

    if feature_key == "unknown":
        # Extract feature from change_id pattern
        # e.g. change:sentinel2:subi_reef:... or change:fiery_cross_reef:...
        parts = change_id.split(":")
        if len(parts) >= 3 and parts[1] in ("sentinel2", "planet", "nisar", "modis"):
            feature_key = parts[2]
        elif len(parts) >= 2:
            feature_key = parts[1]

    note = append_analyst_note(change_id, feature_key, action, note_text, author)
    print(f"✅ Recorded {action.upper()} for {change_id}")
    if note_text:
        print(f"   Note: \"{note_text}\"")

    refresh_snapshot()
    print("🔄 Derived snapshot refreshed.")


def run_interactive():
    items = load_review_queue()
    if not items:
        print("✅ No pending items to review.")
        return

    print(f"\n🚀 Interactive Review Mode ({len(items)} items)")
    print("Keys: [c]onfirm, [d]ismiss, [w]ait/defer, [a]nnotate, [s]kip, [q]uit\n")

    for idx, item in enumerate(items, 1):
        cid = item.get("changeId")
        print("-" * 70)
        print(f"[{idx}/{len(items)}] P{item.get('priority', 3)} | {item.get('featureName', item.get('featureKey'))}")
        print(f"Classification: {item.get('classification')} | Conf: {item.get('confidence', 'N/A')}")
        metrics = item.get("metrics", {})
        metric_str = ", ".join(f"{k}={v}" for k, v in metrics.items() if v is not None)
        print(f"Metrics: {metric_str}")
        print(f"Before: {item.get('beforeScene', {}).get('capturedAt')} ({item.get('beforeScene', {}).get('source')})")
        print(f"After:  {item.get('afterScene', {}).get('capturedAt')} ({item.get('afterScene', {}).get('source')})")

        try:
            choice = input("\nAction [c/d/w/a/s/q]: ").strip().lower()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting.")
            break

        if choice == "q":
            print("Exiting interactive review.")
            break
        elif choice == "s":
            continue
        elif choice in ("c", "confirm"):
            note = input("Add note (optional): ").strip()
            apply_decision(cid, "confirmed", note or "Analyst confirmed change.")
        elif choice in ("d", "dismiss"):
            note = input("Reason/note (optional): ").strip()
            apply_decision(cid, "dismissed", note or "Analyst dismissed as noise/cloud.")
        elif choice in ("w", "defer", "wait"):
            note = input("Reason/note (optional): ").strip()
            apply_decision(cid, "deferred", note or "Deferred for follow-up imagery.")
        elif choice in ("a", "annotate"):
            note = input("Assessment note: ").strip()
            if note:
                apply_decision(cid, "assessment", note)
        else:
            print("Invalid input, skipping.")

    print("\nReview session complete.")


def main():
    parser = argparse.ArgumentParser(description="ReefWatch Analyst Review Queue")
    parser.add_argument("-l", "--list", action="store_true", help="List all pending review items")
    parser.add_argument("-s", "--summary", action="store_true", help="Print executive triage summary breakdown")
    parser.add_argument("-v", "--view", help="View full details of a specific change ID")
    parser.add_argument("--confirm", help="Confirm a change ID as true detection")
    parser.add_argument("--dismiss", help="Dismiss a change ID as false positive")
    parser.add_argument("--defer", help="Defer a change ID for follow-up")
    parser.add_argument("--annotate", help="Add an assessment note to a change ID")
    parser.add_argument("-n", "--note", default="", help="Note text to attach with decision")
    parser.add_argument("-i", "--interactive", action="store_true", help="Run interactive review triage")

    args = parser.parse_args()

    if args.summary:
        print_summary()
    elif args.list:
        list_queue()
    elif args.view:
        view_change(args.view)
    elif args.confirm:
        apply_decision(args.confirm, "confirmed", args.note or "Confirmed by analyst")
    elif args.dismiss:
        apply_decision(args.dismiss, "dismissed", args.note or "Dismissed by analyst")
    elif args.defer:
        apply_decision(args.defer, "deferred", args.note or "Deferred by analyst")
    elif args.annotate:
        apply_decision(args.annotate, "assessment", args.note)
    elif args.interactive:
        run_interactive()
    else:
        list_queue()


if __name__ == "__main__":
    main()
