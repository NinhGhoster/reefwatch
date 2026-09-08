#!/usr/bin/env python3
"""SCS Alert Engine — Multi-Sensor Telegram-formatted alert generation.

Ingests Sentinel-2 optical changes, NISAR L-band SAR radar changes,
Computer Vision vessel detections, and OpenSky aircraft activity.
Generates severity-rated alerts formatted for Telegram delivery.

Usage:
    python3 scripts/alert_engine.py                  # Generate alerts from latest data
    python3 scripts/alert_engine.py --print-only     # Print without saving
    python3 scripts/alert_engine.py --last 72        # Look back specified hours
    python3 scripts/alert_engine.py --last 720       # Monthly / broad retrospective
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
IMAGERY_CHANGES = BASE_DIR / "imagery_changes.jsonl"
SENTINEL2_CHANGES = BASE_DIR / "sentinel2_changes.jsonl"
NISAR_CHANGES = BASE_DIR / "nisar_changes.jsonl"
AIRCRAFT_DETECTIONS = BASE_DIR / "aircraft_detections.jsonl"
SHIPS_LOG = BASE_DIR / "ships_log.jsonl"
DERIVED_CHANGES = DERIVED_DIR / "changes.jsonl"
DERIVED_TRAFFIC = DERIVED_DIR / "traffic.jsonl"
ALERTS_LOG = BASE_DIR / "alerts_log.jsonl"

TARGET_FEATURES_FILE = BASE_DIR / "data" / "target_features.json"
FEATURES_FILE = BASE_DIR / "data" / "scs_features.json"

MAX_ALERT_LENGTH = 600

# Severity levels
HIGH = "🔴"
MEDIUM = "🟡"
LOW = "🟢"

PRIORITY_1_KEYS = {
    "woody_island",
    "fiery_cross_reef",
    "subi_reef",
    "mischief_reef",
    "thitu_island",
}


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


def load_jsonl(path: Path | str, hours: int | None = None) -> list[dict[str, Any]]:
    """Load JSONL file, optionally filtering to entries within the cutoff window."""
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
                if cutoff:
                    rec_time = parse_record_time(rec)
                    if rec_time and rec_time < cutoff:
                        continue
                records.append(rec)
            except json.JSONDecodeError:
                continue
    return records


def load_features() -> dict[str, dict[str, Any]]:
    """Load features database indexed by key."""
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


def resolve_feature_meta(feat_str: str, features_meta: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Clean feature identifier and resolve metadata."""
    if not feat_str:
        return {}
    clean = feat_str.replace("feature:", "").strip().lower()
    for suffix in ("_sentinel2", "_nisar", "_planet", "_modis"):
        if clean.endswith(suffix):
            clean = clean[:-len(suffix)]
            break
    clean = clean.replace("-", "_").replace(" ", "_")
    return features_meta.get(clean, {})


def truncate(text: str, maxlen: int = MAX_ALERT_LENGTH) -> str:
    """Truncate text to maximum Telegram length."""
    if len(text) <= maxlen:
        return text
    return text[: maxlen - 3] + "..."


def get_facility_icons(meta: dict[str, Any]) -> str:
    """Return facility emoji icons for feature metadata."""
    icons = ""
    if meta.get("has_airport") or meta.get("airport"):
        icons += "✈️"
    if meta.get("has_helipad") or meta.get("helipad"):
        icons += "🚁"
    if meta.get("port") or meta.get("harbor"):
        icons += "⚓"
    if meta.get("key", "").startswith("dk1_"):
        icons += "🏗️"
    return icons


def format_sentinel2_alert(record: dict[str, Any], features_meta: dict[str, dict[str, Any]]) -> tuple[str, str] | None:
    """Generate Telegram alert for a Sentinel-2 optical change detection."""
    raw = record.get("raw") or record
    feat_key = record.get("featureId", "") or raw.get("feature", "")
    meta = resolve_feature_meta(feat_key, features_meta)
    
    clean_key = feat_key.replace("feature:", "").split("_sentinel2")[0]
    name = meta.get("name", clean_key.replace("_", " ").title())
    country = meta.get("country") or meta.get("claimant", "Disputed")
    priority = meta.get("priority", 1 if clean_key in PRIORITY_1_KEYS else 2)
    icons = get_facility_icons(meta)

    classification = record.get("classification") or raw.get("change_level", "significant_change")
    confidence = float(record.get("confidence") or raw.get("confidence") or 0.7)
    metrics = record.get("metrics") or {}
    ssim = metrics.get("ssim", raw.get("ssim"))
    pixel_diff = metrics.get("pixelDiffPct", raw.get("pixel_diff_pct"))
    ndvi = metrics.get("ndviChange", raw.get("ndvi_change"))

    date1 = raw.get("date1") or (record.get("beforeSceneId", "").split(":")[-1] if ":" in record.get("beforeSceneId", "") else "Previous")
    date2 = raw.get("date2") or (record.get("afterSceneId", "").split(":")[-1] if ":" in record.get("afterSceneId", "") else "Current")

    # Severity determination
    p_diff_val = float(pixel_diff) if pixel_diff is not None else 0.0
    if priority == 1 and (classification in ("new_construction", "major_change") or p_diff_val >= 40.0):
        severity = HIGH
        alert_type = "High-Priority Optical Change"
    elif classification in ("new_construction", "major_change") or p_diff_val >= 50.0:
        severity = HIGH
        alert_type = "Major Optical Alteration"
    elif p_diff_val >= 25.0 or classification == "significant_change":
        severity = MEDIUM
        alert_type = "Significant Optical Change"
    else:
        severity = LOW
        alert_type = "Minor Optical Variation"

    lines = [
        f"{severity} *Sentinel-2 (10m): {alert_type}*",
        "",
        f"📍 *{name}* ({country}) {icons} [P{priority}]",
        f"📅 Pass Comparison: {date1} → {date2}",
    ]
    
    metric_items = []
    if ssim is not None:
        metric_items.append(f"SSIM: {float(ssim):.4f}")
    if pixel_diff is not None:
        metric_items.append(f"Pixel Δ: {float(pixel_diff):.1f}%")
    if ndvi is not None:
        metric_items.append(f"NDVI Δ: {float(ndvi):.4f}")
    if metric_items:
        lines.append(f"📊 {' | '.join(metric_items)}")

    lines.append(f"🎯 Classification: {classification.replace('_', ' ').title()} (Conf: {confidence:.0%})")
    
    diff_img = metrics.get("diffImage") or raw.get("visualization")
    if diff_img:
        lines.append("🔥 Difference heatmap recorded for analyst review")

    return truncate("\n".join(lines)), severity


def format_nisar_alert(record: dict[str, Any], features_meta: dict[str, dict[str, Any]]) -> tuple[str, str] | None:
    """Generate Telegram alert for a NISAR L-band SAR change detection."""
    raw = record.get("raw") or record
    feat_key = record.get("featureId", "") or raw.get("feature", "")
    meta = resolve_feature_meta(feat_key, features_meta)

    clean_key = feat_key.replace("feature:", "").split("_nisar")[0]
    name = meta.get("name", clean_key.replace("_", " ").title())
    country = meta.get("country") or meta.get("claimant", "Disputed")
    priority = meta.get("priority", 1 if clean_key in PRIORITY_1_KEYS else 2)

    confidence = float(record.get("confidence") or raw.get("confidence") or 0.85)
    metrics = record.get("metrics") or {}
    amp_change = metrics.get("amplitudeChangePct") or raw.get("amplitude_change", {}).get("change_percent")
    inc_db = metrics.get("amplitudeMeanIncreaseDb") or raw.get("amplitude_change", {}).get("mean_increase_db")
    pol = raw.get("polarization", "HH")

    date_prev = raw.get("date_previous", "Previous")
    date_curr = raw.get("date_current", "Current")

    amp_val = float(amp_change) if amp_change is not None else 0.0
    if priority == 1 and amp_val >= 25.0:
        severity = HIGH
        alert_type = "Strategic Radar Backscatter Spike"
    elif amp_val >= 35.0:
        severity = HIGH
        alert_type = "Major SAR Radar Change"
    elif amp_val >= 15.0:
        severity = MEDIUM
        alert_type = "Moderate SAR Backscatter Change"
    else:
        severity = LOW
        alert_type = "Routine SAR Variation"

    lines = [
        f"{severity} *NISAR L-band SAR: {alert_type}*",
        "",
        f"📍 *{name}* ({country}) [P{priority}]",
        f"📅 Pass Interval: {date_prev} → {date_curr} (Pol: {pol})",
    ]

    metric_items = []
    if amp_change is not None:
        metric_items.append(f"Amplitude Δ: +{float(amp_change):.1f}%")
    if inc_db is not None:
        metric_items.append(f"Mean Inc: +{float(inc_db):.1f} dB")
    if metric_items:
        lines.append(f"📡 {' | '.join(metric_items)}")

    lines.append(f"🎯 Confidence: {confidence:.0%}")
    lines.append("🏗️ Radar backscatter increase indicates new metallic or vertical structure")

    return truncate("\n".join(lines)), severity


def format_vessel_alerts(records: list[dict[str, Any]], features_meta: dict[str, dict[str, Any]]) -> list[tuple[str, str]]:
    """Generate Telegram alerts for Computer Vision vessel detections grouped by feature."""
    if not records:
        return []

    by_feature: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        feat = r.get("featureId") or r.get("feature") or r.get("feature_key") or "unknown"
        by_feature[feat].append(r)

    alerts = []
    for feat_raw, recs in by_feature.items():
        meta = resolve_feature_meta(feat_raw, features_meta)
        clean_key = feat_raw.replace("feature:", "")
        name = meta.get("name", clean_key.replace("_", " ").title())
        country = meta.get("country") or meta.get("claimant", "Disputed")
        priority = meta.get("priority", 1 if clean_key in PRIORITY_1_KEYS else 2)

        count = len(recs)
        categories = defaultdict(int)
        classes = set()
        dates = set()
        for r in recs:
            meta_inner = r.get("metadata") or {}
            cat = meta_inner.get("category") or r.get("category", "Civilian")
            cls_name = meta_inner.get("class_name") or r.get("class_name") or r.get("identity", {}).get("name", "Vessel")
            categories[cat] += 1
            classes.add(cls_name)
            cap_at = r.get("capturedAt") or r.get("date") or r.get("timestamp")
            if cap_at:
                dates.add(cap_at.split("T")[0])

        has_military = categories.get("Military", 0) > 0
        has_auxiliary = categories.get("Auxiliary", 0) > 0

        if has_military:
            severity = HIGH
            alert_type = "⚔️ Military Vessel Detected"
        elif count >= 3 or (priority == 1 and count >= 2):
            severity = HIGH
            alert_type = "⚓ Multi-Vessel Flotilla / Cluster"
        elif has_auxiliary or categories.get("Merchant", 0) > 0:
            severity = MEDIUM
            alert_type = "🚢 Vessel Presence Near Outpost"
        else:
            severity = LOW
            alert_type = "⛵ Civilian / Craft Detection"

        date_str = ", ".join(sorted(dates)[-2:]) if dates else "Recent Pass"
        class_preview = ", ".join(sorted(classes)[:4])
        cat_breakdown = ", ".join(f"{k}: {v}" for k, v in categories.items())

        lines = [
            f"{severity} *CV Vessel Alert: {alert_type}*",
            "",
            f"📍 *{name}* ({country}) [P{priority}]",
            f"🚢 {count} vessel(s) detected via ShipRSImageNet Cascade Mask R-CNN",
            f"⚓ Classes: {class_preview}",
            f"🛡️ Breakdown: {cat_breakdown}",
            f"📅 Detection Date: {date_str} (Sentinel-2 10m Optical)",
        ]

        text = truncate("\n".join(lines))
        alerts.append((text, severity))

    return alerts


def format_aircraft_alert(records: list[dict[str, Any]], features_meta: dict[str, dict[str, Any]]) -> list[tuple[str, str]]:
    """Generate Telegram alert for aircraft detections."""
    if not records:
        return []

    by_feature: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        feat = r.get("feature") or r.get("feature_key") or r.get("featureId") or "unknown"
        by_feature[feat].append(r)

    alerts = []
    for feat, recs in by_feature.items():
        meta = resolve_feature_meta(feat, features_meta)
        name = meta.get("name", feat.replace("_", " ").title())
        count = len(recs)
        callsigns = set()
        for r in recs:
            cs = r.get("callsign") or (r.get("aircraft", {}).get("callsign") if isinstance(r.get("aircraft"), dict) else None)
            if cs:
                callsigns.add(cs.strip())

        if count >= 3:
            severity = HIGH
            alert_type = "Multiple Aircraft Activity"
        elif count == 1 and not any(recs[0].get(f) for f in ("seen_recently", "routine")):
            severity = MEDIUM
            alert_type = "New Aircraft Track Detected"
        else:
            severity = LOW
            alert_type = "Routine Aircraft Transit"

        lines = [
            f"{severity} *Aircraft Telemetry: {alert_type}*",
            "",
            f"📍 *{name}*",
            f"✈️ {count} aircraft detected in feature bounding box",
        ]

        if callsigns:
            cs_list = ", ".join(sorted(callsigns)[:5])
            lines.append(f"🆔 Callsigns: {cs_list}")

        latest_time = recs[-1].get("timestamp") or recs[-1].get("capturedAt", "Recent")
        lines.append(f"🕐 Telemetry Time: {latest_time[:16].replace('T', ' ')}")

        text = truncate("\n".join(lines))
        alerts.append((text, severity))

    return alerts


def format_legacy_imagery_alert(record: dict[str, Any], features_meta: dict[str, dict[str, Any]]) -> tuple[str, str] | None:
    """Generate Telegram alert for legacy MODIS imagery change."""
    feature = record.get("feature", "unknown")
    meta = resolve_feature_meta(feature, features_meta)
    name = meta.get("name", feature.replace("_", " ").title())
    country = meta.get("country", "unknown")

    change_types = record.get("change_types", [])
    ssim = record.get("ssim_score", "?")
    pixel_diff = record.get("pixel_diff_pct", "?")
    confidence = record.get("confidence", 0)
    date_prev = record.get("date_previous", "?")
    date_curr = record.get("date_current", "?")

    severity = LOW
    alert_type = "Imagery Change"

    if "new_construction" in change_types:
        severity = HIGH
        alert_type = "New Construction Detected"
    elif "new_vessel" in change_types:
        severity = MEDIUM
        alert_type = "New Vessel Detected"
    elif "major_change" in change_types:
        severity = HIGH
        alert_type = "Major Structural Change"
    elif "significant_change" in change_types:
        severity = MEDIUM
        alert_type = "Significant Imagery Change"
    elif record.get("cloud_interference"):
        severity = LOW
        alert_type = "Cloud Interference"

    if meta.get("airport") or meta.get("sam") or meta.get("radar"):
        if severity == MEDIUM:
            severity = HIGH

    icons = get_facility_icons(meta)
    lines = [
        f"{severity} *{alert_type}*",
        "",
        f"📍 *{name}* ({country}) {icons}",
        f"📅 {date_prev} → {date_curr}",
        f"📊 SSIM: {ssim} | Pixel Δ: {pixel_diff}%",
        f"🎯 Confidence: {confidence:.0%}",
    ]

    return truncate("\n".join(lines)), severity


def generate_all_alerts(hours: int | None = 24, print_only: bool = False, min_severity: str | None = None) -> list[dict[str, Any]]:
    """Generate multi-sensor alerts from recent observation logs."""
    features_meta = load_features()
    all_alerts: list[dict[str, Any]] = []
    seen_alert_keys: set[tuple[str, str]] = set()

    # 1. Sentinel-2 Optical Changes
    s2_records = []
    if DERIVED_CHANGES.is_file():
        s2_records = [r for r in load_jsonl(DERIVED_CHANGES, hours=hours) if "sentinel2" in str(r.get("source", ""))]
    if not s2_records and SENTINEL2_CHANGES.is_file():
        s2_records = load_jsonl(SENTINEL2_CHANGES, hours=hours)

    for rec in s2_records:
        res = format_sentinel2_alert(rec, features_meta)
        if res:
            text, severity = res
            feat = str(rec.get("featureId") or rec.get("feature") or "unknown")
            key = ("sentinel2", rec.get("id") or feat)
            if key not in seen_alert_keys:
                seen_alert_keys.add(key)
                all_alerts.append({
                    "text": text,
                    "severity": severity,
                    "type": "sentinel2_optical",
                    "feature": feat,
                    "timestamp": rec.get("detectedAt") or rec.get("timestamp") or datetime.now(timezone.utc).isoformat(),
                })

    # 2. NISAR L-band SAR Changes
    nisar_records = []
    if DERIVED_CHANGES.is_file():
        nisar_records = [r for r in load_jsonl(DERIVED_CHANGES, hours=hours) if "nisar" in str(r.get("source", ""))]
    if not nisar_records and NISAR_CHANGES.is_file():
        nisar_records = load_jsonl(NISAR_CHANGES, hours=hours)

    for rec in nisar_records:
        res = format_nisar_alert(rec, features_meta)
        if res:
            text, severity = res
            feat = str(rec.get("featureId") or rec.get("feature") or "unknown")
            key = ("nisar", rec.get("id") or feat)
            if key not in seen_alert_keys:
                seen_alert_keys.add(key)
                all_alerts.append({
                    "text": text,
                    "severity": severity,
                    "type": "nisar_sar",
                    "feature": feat,
                    "timestamp": rec.get("detectedAt") or rec.get("timestamp") or datetime.now(timezone.utc).isoformat(),
                })

    # 3. Computer Vision Vessel Detections
    vessel_records = []
    if DERIVED_TRAFFIC.is_file():
        vessel_records = [r for r in load_jsonl(DERIVED_TRAFFIC, hours=hours) if r.get("domain") == "vessel" or r.get("source") == "cv_model"]
    if not vessel_records and SHIPS_LOG.is_file():
        vessel_records = load_jsonl(SHIPS_LOG, hours=hours)

    vessel_alerts = format_vessel_alerts(vessel_records, features_meta)
    for text, severity in vessel_alerts:
        key = ("vessel", text[:40])
        if key not in seen_alert_keys:
            seen_alert_keys.add(key)
            all_alerts.append({
                "text": text,
                "severity": severity,
                "type": "vessel_cv",
                "timestamp": datetime.now(timezone.utc).isoformat(),
            })

    # 4. Aircraft Detections
    aircraft_records = load_jsonl(AIRCRAFT_DETECTIONS, hours=hours)
    aircraft_alerts = format_aircraft_alert(aircraft_records, features_meta)
    for text, severity in aircraft_alerts:
        key = ("aircraft", text[:40])
        if key not in seen_alert_keys:
            seen_alert_keys.add(key)
            all_alerts.append({
                "text": text,
                "severity": severity,
                "type": "aircraft",
                "timestamp": datetime.now(timezone.utc).isoformat(),
            })

    # 5. Legacy MODIS Imagery Changes
    legacy_records = load_jsonl(IMAGERY_CHANGES, hours=hours)
    for rec in legacy_records:
        if rec.get("changed") and not rec.get("cloud_interference"):
            res = format_legacy_imagery_alert(rec, features_meta)
            if res:
                text, severity = res
                feat = str(rec.get("feature", "unknown"))
                key = ("modis", feat + str(rec.get("date_current", "")))
                if key not in seen_alert_keys:
                    seen_alert_keys.add(key)
                    all_alerts.append({
                        "text": text,
                        "severity": severity,
                        "type": "modis_imagery",
                        "feature": feat,
                        "timestamp": rec.get("timestamp") or datetime.now(timezone.utc).isoformat(),
                    })

    # Severity ordering
    severity_order = {HIGH: 0, MEDIUM: 1, LOW: 2}
    all_alerts.sort(key=lambda a: severity_order.get(a["severity"], 3))

    if min_severity:
        min_rank = severity_order.get(min_severity, 3)
        all_alerts = [a for a in all_alerts if severity_order.get(a["severity"], 3) <= min_rank]

    # Console display
    if all_alerts:
        print(f"🔔 {len(all_alerts)} alert(s) generated\n")
        for i, alert in enumerate(all_alerts, 1):
            print(f"--- Alert {i} [{alert['type']}] ---")
            print(alert["text"])
            print()
    else:
        print("✅ No alerts to generate — all clear.")

    # Save to ALERTS_LOG
    if not print_only and all_alerts:
        existing_signatures = set()
        if ALERTS_LOG.is_file():
            try:
                with ALERTS_LOG.open("r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            try:
                                old_entry = json.loads(line)
                                sig = (old_entry.get("type"), old_entry.get("feature"), old_entry.get("text", "")[:40])
                                existing_signatures.add(sig)
                            except json.JSONDecodeError:
                                pass
            except Exception:
                pass

        new_count = 0
        with ALERTS_LOG.open("a", encoding="utf-8") as f:
            for alert in all_alerts:
                sig = (alert["type"], alert.get("feature"), alert["text"][:40])
                if sig not in existing_signatures:
                    entry = {
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "severity": alert["severity"],
                        "type": alert["type"],
                        "feature": alert.get("feature"),
                        "text": alert["text"],
                    }
                    f.write(json.dumps(entry, ensure_ascii=False) + "\n")
                    existing_signatures.add(sig)
                    new_count += 1
        if new_count > 0:
            print(f"📝 {new_count} new alert(s) appended to {ALERTS_LOG}")

    return all_alerts


# ── CLI ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SCS Multi-Sensor Telegram Alert Engine")
    parser.add_argument("--last", type=int, default=24,
                        help="Hours to look back (default: 24, use 720 for monthly evaluation)")
    parser.add_argument("--print-only", action="store_true",
                        help="Print alerts without saving to log")
    parser.add_argument("--high-only", action="store_true",
                        help="Output only HIGH severity alerts")
    args = parser.parse_args()

    min_sev = HIGH if args.high_only else None
    generate_all_alerts(hours=args.last, print_only=args.print_only, min_severity=min_sev)
