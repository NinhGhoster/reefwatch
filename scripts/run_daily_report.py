#!/usr/bin/env python3
"""SCS Daily Report — Comprehensive Multi-Sensor Monitoring Summary.

Generates an executive-level monitoring summary of all OSINT and satellite activity:
- Sentinel-2 10m Optical passes and change detections
- NISAR L-band SAR radar backscatter shifts
- ShipRSImageNet Computer Vision vessel detections (Military, Merchant, Civilian, Auxiliary)
- OpenSky aircraft telemetry
- Analyst review queue status & decision ledger
- Corroborated think-tank and defense OSINT reports

Usage:
    python3 scripts/run_daily_report.py                  # Last 24 hours
    python3 scripts/run_daily_report.py --last 72        # Last 72 hours
    python3 scripts/run_daily_report.py --all            # Complete operational baseline
    python3 scripts/run_daily_report.py --date 2026-08-27# Specific date
    python3 scripts/run_daily_report.py --json           # Output structured JSON
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
BASE_DIR = SCRIPT_DIR.parent
DERIVED_DIR = BASE_DIR / "derived"

# Data paths
TARGET_FEATURES_FILE = BASE_DIR / "data" / "target_features.json"
FEATURES_FILE = BASE_DIR / "data" / "scs_features.json"

DERIVED_OVERVIEW = DERIVED_DIR / "overview.json"
DERIVED_CHANGES = DERIVED_DIR / "changes.jsonl"
DERIVED_SCENES = DERIVED_DIR / "scenes.jsonl"
DERIVED_TRAFFIC = DERIVED_DIR / "traffic.jsonl"
DERIVED_REVIEW_QUEUE = DERIVED_DIR / "review_queue.json"
DERIVED_OSINT_REPORT = DERIVED_DIR / "osint_crossref_report.json"
DERIVED_NOTES = DERIVED_DIR / "notes.jsonl"

SENTINEL2_CHANGES = BASE_DIR / "sentinel2_changes.jsonl"
NISAR_CHANGES = BASE_DIR / "nisar_changes.jsonl"
AIRCRAFT_DETECTIONS = BASE_DIR / "aircraft_detections.jsonl"
ALERTS_LOG = BASE_DIR / "alerts_log.jsonl"
PLANET_CHANGES = BASE_DIR / "planet_changes.jsonl"
PLANET_FETCH_LOG = BASE_DIR / "planet_fetch_log.jsonl"
IMAGERY_CHANGES = BASE_DIR / "imagery_changes.jsonl"


def parse_record_time(rec: dict[str, Any]) -> datetime | None:
    """Extract and parse datetime from a record."""
    for key in ("timestamp", "detectedAt", "capturedAt", "createdAt"):
        val = rec.get(key)
        if val and isinstance(val, str):
            try:
                return datetime.fromisoformat(val.replace("Z", "+00:00"))
            except Exception:
                pass
    for key in ("date", "date_current", "date2"):
        val = rec.get(key)
        if val and isinstance(val, str):
            try:
                return datetime.fromisoformat(val).replace(tzinfo=timezone.utc)
            except Exception:
                pass
    return None


def load_json(path: Path | str, default: Any = None) -> Any:
    """Safely load JSON file."""
    path_obj = Path(path)
    if not path_obj.is_file():
        return default
    try:
        with path_obj.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def load_jsonl(path: Path | str, hours: int | None = None, date_filter: str | None = None) -> list[dict[str, Any]]:
    """Load JSONL file with optional time or date filtering."""
    path_obj = Path(path)
    if not path_obj.is_file():
        return []

    cutoff = datetime.now(timezone.utc) - timedelta(hours=hours) if hours else None
    records = []
    with path_obj.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                rec_time = parse_record_time(rec)

                if cutoff and rec_time and rec_time < cutoff:
                    continue

                if date_filter:
                    time_str = str(rec.get("timestamp", "")) + str(rec.get("detectedAt", "")) + str(rec.get("capturedAt", "")) + str(rec.get("date", "")) + str(rec.get("date2", ""))
                    if date_filter not in time_str:
                        continue

                records.append(rec)
            except json.JSONDecodeError:
                continue
    return records


def load_features() -> dict[str, dict[str, Any]]:
    """Load canonical features indexed by key."""
    flat: dict[str, dict[str, Any]] = {}
    if TARGET_FEATURES_FILE.is_file():
        try:
            with TARGET_FEATURES_FILE.open("r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, list):
                    for feat in data:
                        k = feat.get("key")
                        if k:
                            flat[k] = feat
        except Exception:
            pass

    if not flat and FEATURES_FILE.is_file():
        try:
            with FEATURES_FILE.open("r", encoding="utf-8") as f:
                db = json.load(f)
            if isinstance(db, list):
                for f_item in db:
                    k = f_item.get("key")
                    if k:
                        flat[k] = f_item
            else:
                for group in db.get("island_groups", {}).values():
                    for key, feat in group.get("features", {}).items():
                        flat[key] = feat
        except Exception:
            pass
    return flat


def resolve_feature_name(feat_key: str, features_meta: dict[str, dict[str, Any]]) -> str:
    """Resolve display name for a feature key."""
    clean = feat_key.replace("feature:", "").split("_sentinel2")[0].split("_nisar")[0]
    meta = features_meta.get(clean, {})
    return meta.get("name", clean.replace("_", " ").title())


def generate_report_data(hours: int | None = 24, date_filter: str | None = None, is_all: bool = False) -> dict[str, Any]:
    """Compile structured monitoring intelligence across all sources."""
    features_meta = load_features()
    now_utc = datetime.now(timezone.utc)
    report_date = date_filter or now_utc.strftime("%Y-%m-%d")

    # If is_all is requested, set hours to None
    lookback_hours = None if is_all else hours

    # 1. Monitored Features
    total_features = len(features_meta) or 77
    spratly_count = sum(1 for f in features_meta.values() if f.get("group") in ("spratly", "spratly_islands"))
    paracel_count = sum(1 for f in features_meta.values() if f.get("group") in ("paracel", "paracel_islands"))
    claimants = set(f.get("claimant") or f.get("country") for f in features_meta.values() if f.get("claimant") or f.get("country"))

    # 2. Scenes & Optical passes
    scenes = load_jsonl(DERIVED_SCENES, hours=lookback_hours, date_filter=date_filter)
    s2_scenes = [s for s in scenes if s.get("source") == "sentinel2"]
    total_scenes_count = len(scenes)
    if total_scenes_count == 0 and not date_filter and hours == 24:
        # Load all scenes for reference baseline if 24h has no new downloads
        all_scenes = load_jsonl(DERIVED_SCENES)
        total_scenes_count = len(all_scenes)
        s2_scenes = [s for s in all_scenes if s.get("source") == "sentinel2"]

    # 3. Changes (Sentinel-2, NISAR, Planet)
    changes = load_jsonl(DERIVED_CHANGES, hours=lookback_hours, date_filter=date_filter)
    if not changes and (is_all or (hours and hours >= 720)):
        changes = load_jsonl(DERIVED_CHANGES)
    
    s2_changes = [c for c in changes if "sentinel2" in str(c.get("source", ""))]
    nisar_changes = [c for c in changes if "nisar" in str(c.get("source", ""))]
    planet_changes = [c for c in changes if "planet" in str(c.get("source", ""))]

    # 4. Traffic & Vessel Inferences
    traffic = load_jsonl(DERIVED_TRAFFIC, hours=lookback_hours, date_filter=date_filter)
    if not traffic and (is_all or (hours and hours >= 720)):
        traffic = load_jsonl(DERIVED_TRAFFIC)

    vessels = [t for t in traffic if t.get("domain") == "vessel" or t.get("source") == "cv_model"]
    vessel_categories: dict[str, int] = defaultdict(int)
    vessels_by_feature: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for v in vessels:
        cat = (v.get("metadata") or {}).get("category") or "Civilian"
        vessel_categories[cat] += 1
        feat = v.get("featureId", "unknown")
        vessels_by_feature[feat].append(v)

    # 5. Aircraft Activity
    aircraft = load_jsonl(AIRCRAFT_DETECTIONS, hours=lookback_hours, date_filter=date_filter)
    aircraft_features: dict[str, int] = defaultdict(int)
    aircraft_callsigns: set[str] = set()
    for a in aircraft:
        feat = a.get("feature") or a.get("feature_key") or "unknown"
        aircraft_features[feat] += 1
        cs = a.get("callsign") or (a.get("aircraft", {}).get("callsign") if isinstance(a.get("aircraft"), dict) else None)
        if cs:
            aircraft_callsigns.add(cs.strip())

    # 6. Review Queue & Analyst Decisions
    review_queue = load_json(DERIVED_REVIEW_QUEUE, {}).get("items", [])
    pending_count = len(review_queue)
    p1_pending = sum(1 for item in review_queue if item.get("priority") == 1)
    
    notes = load_jsonl(DERIVED_NOTES, hours=lookback_hours, date_filter=date_filter)
    if not notes and (is_all or (hours and hours >= 720)):
        notes = load_jsonl(DERIVED_NOTES)
    confirmed_notes = [n for n in notes if n.get("kind") == "confirmed"]
    deferred_notes = [n for n in notes if n.get("kind") == "deferred"]

    # 7. OSINT Intelligence Findings
    osint_report = load_json(DERIVED_OSINT_REPORT, {})
    osint_summary = osint_report.get("summary", {})
    osint_findings_count = osint_summary.get("with_osint_findings", 0)

    # 8. Alerts
    alerts = load_jsonl(ALERTS_LOG, hours=lookback_hours, date_filter=date_filter)
    high_alerts = [a for a in alerts if a.get("severity") == "🔴"]
    med_alerts = [a for a in alerts if a.get("severity") == "🟡"]

    # Determine overall status
    if high_alerts or p1_pending > 0:
        status_code = "🔴"
        status_text = "Elevated Activity & Action Items"
    elif med_alerts or len(vessels) > 0 or len(s2_changes) > 0:
        status_code = "🟡"
        status_text = "Active Telemetry / Monitored Changes"
    else:
        status_code = "🟢"
        status_text = "Routine / All Clear"

    return {
        "reportDate": report_date,
        "generatedAt": now_utc.strftime("%Y-%m-%d %H:%M:%S UTC"),
        "lookbackHours": lookback_hours,
        "isAll": is_all,
        "statusCode": status_code,
        "statusText": status_text,
        "features": {
            "total": total_features,
            "spratly": spratly_count,
            "paracel": paracel_count,
            "claimantCount": len(claimants),
        },
        "optical": {
            "totalScenes": total_scenes_count,
            "s2Scenes": len(s2_scenes),
            "changesCount": len(s2_changes),
            "topChanges": s2_changes[:5],
        },
        "sar": {
            "changesCount": len(nisar_changes),
            "detections": nisar_changes[:4],
        },
        "vessels": {
            "total": len(vessels),
            "categories": dict(vessel_categories),
            "byFeature": {resolve_feature_name(k, features_meta): len(v) for k, v in vessels_by_feature.items()},
        },
        "aircraft": {
            "totalDetections": sum(aircraft_features.values()),
            "byFeature": dict(aircraft_features),
            "callsigns": sorted(aircraft_callsigns)[:6],
        },
        "reviewQueue": {
            "pendingTotal": pending_count,
            "p1Pending": p1_pending,
            "confirmedNotes": len(confirmed_notes),
            "deferredNotes": len(deferred_notes),
            "latestNote": notes[0] if notes else None,
        },
        "osint": {
            "findingsCount": osint_findings_count,
            "sourcesCount": len(osint_summary.get("findings_by_source", {})),
        },
        "alerts": {
            "total": len(alerts),
            "high": len(high_alerts),
            "medium": len(med_alerts),
        },
    }


def generate_report(hours: int | None = 24, date_filter: str | None = None, is_all: bool = False) -> str:
    """Generate the formatted SCS Daily Monitoring Report as text."""
    features_meta = load_features()
    data = generate_report_data(hours=hours, date_filter=date_filter, is_all=is_all)

    report_date = data["reportDate"]
    status_code = data["statusCode"]
    status_text = data["statusText"]

    lines = [
        f"📋 *SCS Daily Report — {report_date}*",
        "━━━━━━━━━━━━━━━━━━━━",
        f"{status_code} *Status: {status_text}*",
        f"🕐 Telemetry UTC: {data['generatedAt']}",
        "",
        "🏝️ *Monitored Features*",
        f"• {data['features']['total']} features active ({data['features']['spratly']} Spratly, {data['features']['paracel']} Paracel | {data['features']['claimantCount']} Claimants)",
        "• Strategic Airstrips: Woody, Fiery Cross, Subi, Mischief, Thitu",
        "",
    ]

    # 1. Optical Satellite Monitoring
    opt = data["optical"]
    lines.append("🛰️ *Sentinel-2 Optical (10m)*")
    lines.append(f"• {opt['totalScenes']} optical passes indexed across monitored features")
    if opt["changesCount"] > 0:
        lines.append(f"• ⚠️ {opt['changesCount']} significant optical change detections recorded")
        for c in opt["topChanges"][:4]:
            feat_name = resolve_feature_name(c.get("featureId") or c.get("feature", ""), features_meta)
            metrics = c.get("metrics") or {}
            ssim_val = metrics.get("ssim", c.get("ssim", "—"))
            ssim_str = f"{float(ssim_val):.4f}" if isinstance(ssim_val, (int, float)) else str(ssim_val)
            pdiff = metrics.get("pixelDiffPct", c.get("pixel_diff_pct", "—"))
            pdiff_str = f"{float(pdiff):.1f}%" if isinstance(pdiff, (int, float)) else str(pdiff)
            cls_name = c.get("classification", "significant_change")
            lines.append(f"  └ {feat_name} (SSIM: {ssim_str}, Pixel Δ: {pdiff_str}, [{cls_name}])")
        if opt["changesCount"] > 4:
            lines.append(f"  └ ...and {opt['changesCount'] - 4} more change detections")
    else:
        lines.append("• ✅ No significant optical changes in this observation window")
    lines.append("")

    # 2. Radar SAR Monitoring
    sar = data["sar"]
    lines.append("📡 *NISAR L-band SAR Radar*")
    if sar["changesCount"] > 0:
        lines.append(f"• {sar['changesCount']} radar backscatter change events (GCOV/GSLC)")
        for c in sar["detections"][:3]:
            feat_name = resolve_feature_name(c.get("featureId") or c.get("feature", ""), features_meta)
            metrics = c.get("metrics") or {}
            amp = metrics.get("amplitudeChangePct", c.get("amplitude_change", {}).get("change_percent", "—"))
            pol = c.get("raw", {}).get("polarization", "HH")
            lines.append(f"  └ {feat_name}: Backscatter Δ +{amp}% ({pol})")
    else:
        lines.append("• ⚪ No SAR passes detected in this observation window")
    lines.append("")

    # 3. Computer Vision Vessel Detections
    ves = data["vessels"]
    lines.append("🚢 *Maritime & Vessel Traffic (Computer Vision)*")
    if ves["total"] > 0:
        lines.append(f"• {ves['total']} vessels detected via ShipRSImageNet Cascade Mask R-CNN")
        cat_items = []
        for cat_name, icon in [("Military", "⚔️"), ("Merchant", "📦"), ("Auxiliary", "⚓"), ("Civilian", "⛵")]:
            count = ves["categories"].get(cat_name, 0)
            if count > 0:
                cat_items.append(f"{icon} {cat_name}: {count}")
        if cat_items:
            lines.append(f"• Breakdown: {' | '.join(cat_items)}")
        
        lines.append("• Key outpost sightings:")
        for feat_name, count in sorted(ves["byFeature"].items(), key=lambda x: -x[1])[:4]:
            lines.append(f"  └ {feat_name}: {count} vessel(s)")
    else:
        lines.append("• ✅ No vessel traffic signals in this observation window")
    lines.append("")

    # 4. Aircraft Telemetry
    air = data["aircraft"]
    lines.append("✈️ *Aircraft Telemetry (OpenSky)*")
    if air["totalDetections"] > 0:
        lines.append(f"• {air['totalDetections']} aircraft detections across {len(air['byFeature'])} features")
        for feat, count in sorted(air["byFeature"].items(), key=lambda x: -x[1])[:3]:
            lines.append(f"  └ {resolve_feature_name(feat, features_meta)}: {count}x")
        if air["callsigns"]:
            lines.append(f"• 🆔 Callsigns: {', '.join(air['callsigns'])}")
    else:
        lines.append("• ✅ No aircraft activity recorded")
    lines.append("")

    # 5. Review Queue & Analyst Ledger
    rq = data["reviewQueue"]
    lines.append("⚡ *Analyst Review Queue & Triage*")
    lines.append(f"• ⚡ {rq['pendingTotal']} change detections pending review ({rq['p1Pending']} P1 airstrips)")
    lines.append(f"• ✓ {rq['confirmedNotes']} confirmed decisions | ⏳ {rq['deferredNotes']} deferred")
    if rq["latestNote"]:
        note_text = rq["latestNote"].get("text", "")
        note_kind = rq["latestNote"].get("kind", "note").upper()
        lines.append(f"• Latest Analyst Action: [{note_kind}] \"{note_text}\"")
    lines.append("")

    # 6. Corroborated OSINT Findings
    osint = data["osint"]
    if osint["findingsCount"] > 0:
        lines.append("🌐 *Corroborated OSINT Intelligence*")
        lines.append(f"• {osint['findingsCount']} corroborated findings across {osint['sourcesCount']} sources (AMTI/CSIS, Naval News, Reuters)")
        lines.append("")

    # 7. Active Alerts
    al = data["alerts"]
    lines.append("🔔 *Active Alerts*")
    if al["total"] > 0:
        lines.append(f"• 🔴 {al['high']} HIGH priority | 🟡 {al['medium']} MEDIUM priority")
    else:
        lines.append("• ✅ All clear — zero unhandled alerts")

    lines.append("━━━━━━━━━━━━━━━━━━━━")
    lines.append("ReefWatch OSINT South China Sea Intelligence")

    report_text = "\n".join(lines)
    if len(report_text) > 4096:
        report_text = report_text[:4090] + "\n..."
    return report_text


# ── CLI ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SCS Multi-Sensor Daily Monitoring Report")
    parser.add_argument("--date", help="Report for specific date (YYYY-MM-DD)")
    parser.add_argument("--last", type=int, default=24,
                        help="Hours to look back (default: 24)")
    parser.add_argument("--all", action="store_true",
                        help="Generate comprehensive operational baseline report across all lifetime data")
    parser.add_argument("--json", action="store_true",
                        help="Output structured JSON instead of formatted text")
    args = parser.parse_args()

    if args.json:
        data = generate_report_data(hours=args.last, date_filter=args.date, is_all=args.all)
        print(json.dumps(data, indent=2, ensure_ascii=False))
    else:
        hours = args.last
        if args.date:
            hours = 48
        report = generate_report(hours=hours, date_filter=args.date, is_all=args.all)
        print(report)
