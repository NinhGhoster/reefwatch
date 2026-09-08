#!/usr/bin/env python3
"""Generate a standalone interactive HTML analyst dashboard with visual evidence and raw data explorer.

Renders 6 core screens:
1. 📊 Overview & Daily Brief (KPIs, active alerts, optical confirmation rate)
2. 🏝️ Features Registry (77 features, strategic facilities, search/filter)
3. ⚡ Change Review Queue (interactive triage deck)
4. 🔬 Evidence & Telemetry Tracker (Raw optical SSIM matrix, SAR metrics, and audit ledger)
5. 🖼️ Visual Imagery & Diff Viewer (Before vs After optical scenes and diff heatmaps)
6. 🛰️ Source Health (secret-safe operational status of all sensor feeds)

Outputs to derived/dashboard.html (zero external JS/CSS dependencies).

Usage:
    python3 scripts/generate_dashboard.py
    python3 scripts/generate_dashboard.py --open  # Open in default browser
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import webbrowser
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent.parent
DERIVED_DIR = BASE_DIR / "derived"
IMAGERY_DIR = BASE_DIR / "imagery_history"
DASHBOARD_HTML = DERIVED_DIR / "dashboard.html"
ALERTS_LOG = BASE_DIR / "alerts_log.jsonl"
NISAR_CHANGES = BASE_DIR / "nisar_changes.jsonl"
S2_LOG = BASE_DIR / "s2_correlation.jsonl"
ANALYST_NOTES = BASE_DIR / "analyst_notes.jsonl"

if str(BASE_DIR / "scripts") not in sys.path:
    sys.path.insert(0, str(BASE_DIR / "scripts"))

from cloud_filter import calculate_cloud_cover


def load_json(path: Path) -> Any:
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return rows


def build_image_catalog() -> dict[str, list[dict[str, Any]]]:
    """Catalog all images in imagery_history/ grouped by feature with cloud cover analysis."""
    catalog: dict[str, list[dict[str, Any]]] = {}
    if not IMAGERY_DIR.exists():
        return catalog

    for p in IMAGERY_DIR.glob("*.png"):
        fname = p.name
        # Match pattern: {feature}_sentinel2_{date}.png or {feature}_diff_{date1}_vs_{date2}.png
        if "_ships.png" in fname:
            feature_key = fname.split("_sentinel2_")[0]
            date_str = fname.split("_sentinel2_")[1].replace("_ships.png", "")
            catalog.setdefault(feature_key, []).append({
                "type": "ships",
                "filename": fname,
                "path": f"../imagery_history/{fname}",
                "date": date_str,
                "label": f"🚢 Vessels ({date_str})",
                "cloudPct": None,
                "isCloudy": False,
            })
        elif "_sentinel2_" in fname:
            feature_key = fname.split("_sentinel2_")[0]
            date_str = fname.split("_sentinel2_")[1].replace(".png", "")
            cloud_pct = calculate_cloud_cover(str(p))
            catalog.setdefault(feature_key, []).append({
                "type": "sentinel2",
                "filename": fname,
                "path": f"../imagery_history/{fname}",
                "date": date_str,
                "label": f"Optical {date_str}",
                "cloudPct": cloud_pct,
                "isCloudy": cloud_pct > 30.0,
            })
        elif "_composite" in fname:
            feature_key = fname.split("_composite")[0]
            cloud_pct = calculate_cloud_cover(str(p))
            catalog.setdefault(feature_key, []).append({
                "type": "composite",
                "filename": fname,
                "path": f"../imagery_history/{fname}",
                "date": "Reference Baseline",
                "label": "☀️ Cloud-Free Baseline Composite",
                "cloudPct": cloud_pct,
                "isCloudy": False,
            })
        elif "_diff_" in fname:
            feature_key = fname.split("_diff_")[0]
            diff_part = fname.split("_diff_")[1].replace(".png", "")
            catalog.setdefault(feature_key, []).append({
                "type": "diff",
                "filename": fname,
                "path": f"../imagery_history/{fname}",
                "date": diff_part,
                "label": f"Diff Heatmap ({diff_part})",
                "cloudPct": None,
                "isCloudy": False,
            })

    # Sort each feature's images chronologically
    for fkey in catalog:
        catalog[fkey].sort(key=lambda x: x["date"], reverse=True)
    return catalog


def parse_optical_alerts(alerts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Extract structured data rows from alerts_log.jsonl to prove optical calculations."""
    parsed = []
    seen = set()
    for raw in alerts:
        text = raw.get("text", "")
        feature = raw.get("feature", "").replace("_sentinel2", "")
        # Parse SSIM, Pixel Δ, Dates from alert text
        dates = "Unknown"
        ssim = None
        pixel_diff = None
        cls_type = "Structural Change"

        lines = text.split("\n")
        for line in lines:
            line_str = line.strip()
            if "📅" in line_str:
                dates = line_str.replace("📅", "").strip()
            elif "SSIM:" in line_str:
                parts = line_str.split("|")
                for p in parts:
                    if "SSIM:" in p:
                        try:
                            ssim = float(p.split("SSIM:")[1].strip())
                        except ValueError:
                            pass
                    if "Pixel Δ:" in p:
                        try:
                            pixel_diff = float(p.split("Pixel Δ:")[1].replace("%", "").strip())
                        except ValueError:
                            pass
            elif "New Construction" in line_str:
                cls_type = "New Construction"
            elif "Major Structural Change" in line_str:
                cls_type = "Major Structural Change"

        dedup_key = (feature, dates, ssim)
        if dedup_key not in seen:
            seen.add(dedup_key)
            parsed.append({
                "feature": feature,
                "timestamp": raw.get("timestamp"),
                "dates": dates,
                "ssim": ssim,
                "pixelDiffPct": pixel_diff,
                "classification": cls_type,
                "severity": raw.get("severity", "🔴"),
            })
    return parsed


def build_dashboard_html() -> str:
    # Load all derived datasets
    overview = load_json(DERIVED_DIR / "overview.json")
    review_queue = load_json(DERIVED_DIR / "review_queue.json")
    source_health = load_json(DERIVED_DIR / "source_health.json")
    s2_report = load_json(DERIVED_DIR / "s2_correlation_report.json")
    osint_report = load_json(DERIVED_DIR / "osint_crossref_report.json")

    features = load_jsonl(DERIVED_DIR / "features.jsonl")
    feature_status = load_jsonl(DERIVED_DIR / "feature_status.jsonl")
    scenes = load_jsonl(DERIVED_DIR / "scenes.jsonl")
    changes = load_jsonl(DERIVED_DIR / "changes.jsonl")
    traffic = load_jsonl(DERIVED_DIR / "traffic.jsonl")
    notes = load_jsonl(DERIVED_DIR / "notes.jsonl")

    # Load raw telemetry / proof datasets
    raw_alerts = load_jsonl(ALERTS_LOG)
    optical_tracking = parse_optical_alerts(raw_alerts)
    raw_nisar = load_jsonl(NISAR_CHANGES)
    raw_notes = load_jsonl(ANALYST_NOTES)
    image_catalog = build_image_catalog()

    feature_options = ['<option value="">🔍 All Features</option>']
    for f in sorted(image_catalog.keys()):
        feature_options.append(f'<option value="{f.lower()}">{f.replace("_", " ").title()}</option>')
    feature_options_html = "\n          ".join(feature_options)

    # Embed data as JSON payload
    data_payload = {
        "overview": overview,
        "reviewQueue": review_queue.get("items", []),
        "sourceHealth": source_health,
        "s2Report": s2_report,
        "osintReport": osint_report,
        "features": features,
        "featureStatus": feature_status,
        "scenes": scenes,
        "changes": changes,
        "traffic": traffic,
        "notes": notes,
        "rawNotes": raw_notes,
        "opticalTracking": optical_tracking,
        "rawNisar": raw_nisar,
        "imageCatalog": image_catalog,
        "totalImages": sum(len(v) for v in image_catalog.values()),
        "generatedAt": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
    }

    html = f"""<!DOCTYPE html>
<html lang="en" class="dark">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>ReefWatch — South China Sea Monitoring & Evidence Intelligence</title>
      <style>
    @import url('https://fonts.googleapis.com/css2?family=Fira+Code:wght@400;500;600&family=Inter:wght@400;500;600;700&display=swap');
    
    :root {{
      --bg: #0F172A;
      --card-bg: #1B2336;
      --card-border: #334155;
      --card-hover: #1E293B;
      --text: #F8FAFC;
      --text-muted: #94A3B8;
      --primary: #3B82F6;
      --accent: #22C55E;
      --success: #10B981;
      --warning: #F59E0B;
      --danger: #EF4444;
      --grid-gap: 16px;
      --card-radius: 16px;
    }}
    
    * {{ box-sizing: border-box; margin: 0; padding: 0; font-family: 'Inter', sans-serif; }}
    body {{ background: var(--bg); color: var(--text); min-height: 100vh; display: flex; flex-direction: column; }}
    
    /* Layout */
    header {{ background: rgba(15, 23, 42, 0.85); backdrop-filter: blur(12px); border-bottom: 1px solid var(--card-border); padding: 14px 28px; display: flex; justify-content: space-between; align-items: center; position: sticky; top: 0; z-index: 50; }}
    .logo {{ display: flex; align-items: center; gap: 12px; font-weight: 700; font-size: 1.3rem; color: #fff; letter-spacing: -0.02em; }}
    .logo-badge {{ background: linear-gradient(135deg, #3B82F6, #22C55E); color: white; padding: 4px 10px; border-radius: 8px; font-size: 0.75rem; font-weight: 700; letter-spacing: 0.5px; box-shadow: 0 0 12px rgba(34,197,94,0.3); }}
    nav {{ display: flex; gap: 8px; flex-wrap: wrap; }}
    .nav-btn {{ background: transparent; border: 1px solid transparent; color: var(--text-muted); padding: 8px 16px; border-radius: 8px; font-size: 0.85rem; font-weight: 500; cursor: pointer; transition: all 0.2s ease; display: flex; align-items: center; gap: 8px; font-family: 'Inter', sans-serif; }}
    .nav-btn:hover {{ background: var(--card-hover); color: #fff; }}
    .nav-btn.active {{ background: #1E293B; color: #3B82F6; border-color: #334155; font-weight: 600; box-shadow: 0 4px 12px rgba(0,0,0,0.1); }}
    .badge {{ background: var(--primary); color: white; border-radius: 9999px; padding: 2px 8px; font-size: 0.75rem; font-weight: 700; }}
    
    main {{ flex: 1; padding: 32px; max-width: 1600px; margin: 0 auto; width: 100%; }}
    .screen {{ display: none; animation: fadeIn 0.3s ease; }}
    .screen.active {{ display: block; }}
    
    @keyframes fadeIn {{ from {{ opacity: 0; transform: translateY(10px); }} to {{ opacity: 1; transform: translateY(0); }} }}
    
    /* Typography & Utilities */
    h1 {{ font-size: 1.75rem; font-weight: 700; margin-bottom: 8px; letter-spacing: -0.02em; }}
    h2 {{ font-size: 1.25rem; font-weight: 600; margin-bottom: 16px; color: #fff; }}
    h3 {{ font-size: 1.1rem; font-weight: 600; margin-bottom: 12px; }}
    .subtitle {{ color: var(--text-muted); font-size: 0.95rem; margin-bottom: 24px; font-weight: 400; }}
    
    /* Stats Row - Bento Grid Style */
    .stats-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: var(--grid-gap); margin-bottom: 32px; }}
    @media (max-width: 1024px) {{ .stats-grid {{ grid-template-columns: repeat(2, 1fr); }} }}
    @media (max-width: 600px) {{ .stats-grid {{ grid-template-columns: 1fr; }} }}
    .stat-card {{ background: var(--card-bg); border: 1px solid var(--card-border); padding: 24px; border-radius: var(--card-radius); cursor: pointer; transition: all 0.2s cubic-bezier(0.16, 1, 0.3, 1); box-shadow: 0 4px 6px rgba(0,0,0,0.05); }}
    .stat-card:hover {{ border-color: var(--primary); transform: translateY(-4px) scale(1.02); box-shadow: 0 12px 24px rgba(0,0,0,0.15); }}
    .stat-card .label {{ color: var(--text-muted); font-size: 0.75rem; font-weight: 700; text-transform: uppercase; letter-spacing: 1px; }}
    .stat-card .value {{ font-size: 2.2rem; font-weight: 700; margin: 8px 0; color: #fff; font-family: 'Fira Code', monospace; letter-spacing: -1px; }}
    .stat-card .subtext {{ font-size: 0.85rem; color: var(--text-muted); }}
    
    /* Cards & Containers */
    .card {{ background: var(--card-bg); border: 1px solid var(--card-border); border-radius: var(--card-radius); padding: 24px; margin-bottom: var(--grid-gap); box-shadow: 0 4px 6px rgba(0,0,0,0.05); }}
    .grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: var(--grid-gap); }}
    @media (max-width: 900px) {{ .grid-2 {{ grid-template-columns: 1fr; }} }}

    /* Filters */
    .filter-bar {{ display: flex; flex-wrap: wrap; gap: 10px; margin-bottom: 16px; align-items: center; background: #0f172a; padding: 12px 16px; border-radius: 8px; border: 1px solid #1e293b; }}
    .search-input {{ background: #1e293b; border: 1px solid #334155; color: #fff; padding: 8px 12px; border-radius: 6px; font-size: 0.9rem; min-width: 240px; outline: none; }}
    .search-input:focus {{ border-color: var(--primary); }}
    .filter-select {{ background: #1e293b; border: 1px solid #334155; color: #fff; padding: 8px 12px; border-radius: 6px; font-size: 0.85rem; outline: none; cursor: pointer; }}
    .filter-chip {{ background: #1e293b; border: 1px solid #334155; color: var(--text-muted); padding: 6px 12px; border-radius: 20px; font-size: 0.8rem; cursor: pointer; transition: all 0.15s; }}
    .filter-chip.active {{ background: #2563eb; color: #fff; border-color: #3b82f6; }}
    
        /* Tables */
    .table-container {{ overflow-x: auto; background: var(--card-bg); border: 1px solid var(--card-border); border-radius: 12px; }}
    table {{ width: 100%; border-collapse: separate; border-spacing: 0; text-align: left; }}
    th {{ background: #0F172A; color: var(--text-muted); font-size: 0.75rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.5px; padding: 14px 16px; border-bottom: 1px solid var(--card-border); position: sticky; top: 0; }}
    td {{ padding: 14px 16px; border-bottom: 1px solid #1E293B; font-size: 0.9rem; font-weight: 500; }}
    td[style*="monospace"] {{ font-family: 'Fira Code', monospace !important; font-size: 0.85rem !important; }}
    tr:last-child td {{ border-bottom: none; }}
    tr {{ transition: background 0.15s ease; }}
    tbody tr:hover {{ background: #1E293B; }}
    .status-badge {{ display: inline-flex; align-items: center; justify-content: center; padding: 4px 10px; border-radius: 9999px; font-size: 0.75rem; font-weight: 700; letter-spacing: 0.5px; }}

    /* Status Pills & Priority Badges */
    .status-pill {{ display: inline-flex; align-items: center; padding: 3px 9px; border-radius: 9999px; font-size: 0.75rem; font-weight: 700; letter-spacing: 0.3px; border: 1px solid transparent; }}
    .status-confirmed {{ background: rgba(16, 185, 129, 0.2); color: #34d399; border-color: #10b981; }}
    .status-pending {{ background: rgba(234, 179, 8, 0.2); color: #facc15; border-color: #eab308; }}
    .status-deferred {{ background: rgba(249, 115, 22, 0.2); color: #fb923c; border-color: #f97316; }}
    .status-dismissed {{ background: rgba(148, 163, 184, 0.15); color: #94a3b8; border-color: #475569; }}
    
    .priority-badge {{ display: inline-flex; align-items: center; justify-content: center; padding: 2px 7px; border-radius: 4px; font-size: 0.72rem; font-weight: 700; margin-left: 6px; }}
    .priority-1 {{ background: rgba(239, 68, 68, 0.25); color: #f87171; border: 1px solid #ef4444; }}
    .priority-2 {{ background: rgba(245, 158, 11, 0.2); color: #fbbf24; border: 1px solid #f59e0b; }}
    .priority-3 {{ background: rgba(59, 130, 246, 0.2); color: #60a5fa; border: 1px solid #3b82f6; }}
    
    .code-snippet {{ background: #090d16; border: 1px solid #1e293b; border-radius: 6px; padding: 8px 12px; font-family: 'Fira Code', monospace; font-size: 0.8rem; color: #38bdf8; display: flex; justify-content: space-between; align-items: center; margin-top: 8px; }}

    /* Modal & Lightbox */
    .modal-overlay {{ display: none; position: fixed; inset: 0; background: rgba(15,23,42,0.85); z-index: 100; backdrop-filter: blur(8px); justify-content: center; align-items: center; padding: 24px; animation: fadeIn 0.2s ease; }}
    .modal-overlay.open {{ display: flex; }}
    .modal-content {{ background: var(--card-bg); border: 1px solid var(--card-border); border-radius: 16px; width: 100%; max-width: 900px; max-height: 90vh; overflow-y: auto; padding: 32px; position: relative; box-shadow: 0 24px 48px rgba(0,0,0,0.3); }}
    .modal-close {{ position: absolute; top: 16px; right: 24px; background: transparent; border: none; color: var(--text-muted); font-size: 2rem; cursor: pointer; transition: color 0.15s; line-height: 1; }}
    .modal-close:hover {{ color: #fff; }}
    
    .lightbox-img {{ max-width: 100%; max-height: 70vh; object-fit: contain; margin: 0 auto; display: block; border-radius: 8px; box-shadow: 0 8px 16px rgba(0,0,0,0.2); }}
  </style>
</head>
<body>

  <header>
    <div class="logo">
      <span>ReefWatch</span>
      <span class="logo-badge">OSINT SCS INTELLIGENCE</span>
    </div>
    <nav>
      <button class="nav-btn active" onclick="switchScreen('overview')">📊 Overview</button>
      <button class="nav-btn" onclick="switchScreen('evidence')">🔬 Evidence & Proof Data <span class="badge" id="nav-evidence-badge">39</span></button>
      <button class="nav-btn" onclick="switchScreen('gallery')">🖼️ Imagery & Diff Maps <span class="badge" style="background:#059669;" id="nav-images-badge">1090</span></button>
            <button class="nav-btn" onclick="switchScreen('features')">🏝️ Features (77)</button>
      <button class="nav-btn" onclick="switchScreen('ships')">🚢 Ship Detections (CV) <span class="badge" id="nav-ships-badge" style="background:#8b5cf6;">0</span></button>
      <button class="nav-btn" onclick="switchScreen('queue')">⚡ Review Queue <span class="badge" id="nav-queue-badge" style="background:#f59e0b;">39</span></button>
      <button class="nav-btn" onclick="switchScreen('health')">🛰️ Source Health</button>
    </nav>
  </header>

  <main>
    <!-- SCREEN SHIPS -->
    <section id="screen-ships" class="screen">
      <div class="card">
        <h2 style="margin-top: 0;">🚢 Computer Vision Ship Detections</h2>
        <p class="text-muted">Inferences powered by ShipRSImageNet Cascade Mask R-CNN across Sentinel-2 optical imagery.</p>
        
        <div class="filter-bar" style="margin-top: 14px;">
          <select id="ships-feature-filter" class="search-input filter-select" onchange="renderShipsTable()">
            {feature_options_html}
          </select>
          <select id="ships-category-filter" class="filter-select" onchange="renderShipsTable()">
            <option value="all">All Vessel Categories</option>
            <option value="Military">⚔️ Military Vessels</option>
            <option value="Merchant">📦 Merchant / Cargo</option>
            <option value="Civilian">⛵ Civilian Crafts</option>
            <option value="Auxiliary">⚓ Auxiliary / Support</option>
          </select>
        </div>

        <div class="table-container" style="margin-top: 16px;">
          <table>
            <thead>
              <tr>
                <th>Date (UTC)</th>
                <th>Feature</th>
                <th>Vessel Class</th>
                <th>Category</th>
                <th>Confidence</th>
                <th>Bounding Box (xyxy)</th>
                <th>Actions</th>
              </tr>
            </thead>
            <tbody id="ships-table-body">
            </tbody>
          </table>
        </div>
      </div>
    </section>

    <!-- SCREEN 1: OVERVIEW -->
    <section id="screen-overview" class="screen active">
      <h1>Intelligence Overview & Daily Brief</h1>
      <p class="subtitle" id="overview-timestamp">Operational situational brief</p>

      <div class="stats-grid">
        <div class="stat-card" onclick="switchScreen('features')">
          <div class="label">Monitored Features</div>
          <div class="value" id="stat-features">77</div>
          <div class="subtext">5 Claimant Nations →</div>
        </div>
        <div class="stat-card" onclick="switchScreen('evidence')">
          <div class="label">Optical Change Detections</div>
          <div class="value" id="stat-optical" style="color: var(--danger);">39</div>
          <div class="subtext">SSIM & Pixel Δ Proof Data →</div>
        </div>
        <div class="stat-card" onclick="switchScreen('gallery')">
          <div class="label">Satellite Images & Diffs</div>
          <div class="value" id="stat-images" style="color: #60a5fa;">1,090</div>
          <div class="subtext">Optical passes & difference masks →</div>
        </div>
        <div class="stat-card" onclick="switchScreen('evidence', 'tab-notes')">
          <div class="label">Analyst Audit Records</div>
          <div class="value" id="stat-notes" style="color: var(--success);">10</div>
          <div class="subtext">6 Confirmed, 4 Deferred →</div>
        </div>
      </div>

      <div class="grid-2">
        <div class="card">
          <h3>🎯 High-Confidence Activity (Multi-Sensor Confirmed)</h3>
          <p style="font-size: 0.85rem; color: var(--text-muted); margin-bottom: 12px;">SAR Backscatter Surge verified with Sentinel-2 10m Optical Passes</p>
          <div id="overview-confirmed-list" style="display: flex; flex-direction: column; gap: 10px;"></div>
        </div>

        <div class="card">
          <h3>🛰️ Verification Ratios & Sensor Breakdown</h3>
          <div style="background: #0f172a; padding: 14px; border-radius: 8px; border: 1px solid #1e293b; margin-bottom: 12px;">
            <div style="display: flex; justify-content: space-between; font-weight: 600; margin-bottom: 6px;">
              <span>Sentinel-2 Optical Confirmation Rate</span>
              <span style="color: var(--success);" id="s2-confirm-rate">81.8%</span>
            </div>
            <div style="font-size: 0.85rem; color: var(--text-muted);">9 of 11 NISAR SAR detections independently corroborated with 10m optical imagery.</div>
          </div>

          <div style="background: #0f172a; padding: 14px; border-radius: 8px; border: 1px solid #1e293b; margin-bottom: 12px;">
            <div style="display: flex; justify-content: space-between; font-weight: 600; margin-bottom: 6px;">
              <span>Optical SSIM Change Score Range</span>
              <span style="color: #fbbf24;">0.0223 – 0.4616</span>
            </div>
            <div style="font-size: 0.85rem; color: var(--text-muted);">Significant structural change threshold is SSIM &lt; 0.80.</div>
          </div>

          <button class="btn btn-outline" style="width: 100%;" onclick="switchScreen('evidence')">🔬 Inspect Raw Detection Telemetry & Evidence →</button>
        </div>
      </div>
    </section>

    <!-- SCREEN 2: EVIDENCE & RAW PROOF DATA -->
    <section id="screen-evidence" class="screen">
      <h1>Evidence & Detection Telemetry Tracker</h1>
      <p class="subtitle">Complete proof datasets: Optical SSIM matrix, SAR radar backscatter changes, and analyst decisions</p>

      <div class="sub-tabs">
        <button id="btn-tab-optical" class="sub-tab-btn active" onclick="switchEvidenceTab('tab-optical')">📸 Optical Detection Matrix (39)</button>
        <button id="btn-tab-sar" class="sub-tab-btn" onclick="switchEvidenceTab('tab-sar')">📡 Radar SAR Metrics (NISAR)</button>
        <button id="btn-tab-validation" class="sub-tab-btn" onclick="switchEvidenceTab('tab-validation')">🛰️ Multi-Sensor Correlation (81.8%)</button>
        <button id="btn-tab-osint" class="sub-tab-btn" onclick="switchEvidenceTab('tab-osint')">🌐 OSINT Cross-Reference (6)</button>
        <button id="btn-tab-notes" class="sub-tab-btn" onclick="switchEvidenceTab('tab-notes')">📝 Analyst Audit Trail (10)</button>
      </div>

      <!-- TAB 1: OPTICAL SSIM -->
      <div id="tab-optical" class="evidence-tab-pane">
        <div class="table-container">
          <table>
            <thead>
              <tr>
                <th>Severity</th>
                <th>Feature</th>
                <th>Comparison Dates</th>
                <th>SSIM Score</th>
                <th>Pixel Δ (%)</th>
                <th>Classification</th>
                <th>Visual Evidence</th>
              </tr>
            </thead>
            <tbody id="optical-table-body"></tbody>
          </table>
        </div>
      </div>

      <!-- TAB 2: SAR METRICS -->
      <div id="tab-sar" class="evidence-tab-pane" style="display: none;">
        <div class="table-container">
          <table>
            <thead>
              <tr>
                <th>Feature</th>
                <th>Pass Dates</th>
                <th>Product</th>
                <th>Pol</th>
                <th>Backscatter Inc. (dB)</th>
                <th>Backscatter Dec. (dB)</th>
                <th>Amplitude Δ (%)</th>
                <th>Coherence Decorr (%)</th>
                <th>Confidence</th>
              </tr>
            </thead>
            <tbody id="sar-table-body"></tbody>
          </table>
        </div>
      </div>

      <!-- TAB 3: VALIDATION MATRIX -->
      <div id="tab-validation" class="evidence-tab-pane" style="display: none;">
        <div class="table-container">
          <table>
            <thead>
              <tr>
                <th>Feature</th>
                <th>SAR Detection Date</th>
                <th>Optical Pass Date</th>
                <th>Optical SSIM</th>
                <th>Mean Pixel Δ</th>
                <th>Correlation Status</th>
              </tr>
            </thead>
            <tbody id="validation-table-body"></tbody>
          </table>
        </div>
      </div>

      <!-- TAB 4: AUDIT NOTES -->
      <div id="tab-notes" class="evidence-tab-pane" style="display: none;">
        <div class="table-container">
          <table>
            <thead>
              <tr>
                <th>Timestamp</th>
                <th>Feature</th>
                <th>Change ID</th>
                <th>Decision</th>
                <th>Analyst Note & Rationale</th>
              </tr>
            </thead>
            <tbody id="notes-table-body"></tbody>
          </table>
        </div>
      </div>

      <!-- TAB 5: OSINT CROSS-REFERENCE -->
      <div id="tab-osint" class="evidence-tab-pane" style="display: none;">
        <div style="margin-bottom: 14px; color: var(--text-muted); font-size: 0.88rem;">
          Corroborated intelligence findings cross-referencing SAR/optical detections against international think tanks (AMTI/CSIS), naval defense journalists (Naval News), and regional OSINT observers.
        </div>
        <div class="table-container">
          <table>
            <thead>
              <tr>
                <th>Feature</th>
                <th>Detection Window</th>
                <th>OSINT Source</th>
                <th>Reliability</th>
                <th>Intelligence Finding / Report Title</th>
                <th>Report Date</th>
                <th>Relevance</th>
              </tr>
            </thead>
            <tbody id="osint-table-body"></tbody>
          </table>
        </div>
      </div>
    </section>

    <!-- SCREEN 3: VISUAL IMAGERY & DIFF VIEWER -->
    <section id="screen-gallery" class="screen">
      <h1>Visual Imagery & Difference Heatmaps</h1>
      <div class="filter-bar">
        <select id="gallery-search" class="search-input filter-select" onchange="renderImageGallery()">
          {feature_options_html}
        </select>
        <select id="gallery-type-filter" class="filter-select" onchange="renderImageGallery()">
          <option value="all">All Image Types (Composites, Passes & Diffs)</option>
          <option value="composite">☀️ Cloud-Free Baselines Only</option>
          <option value="sentinel2">🛰️ Sentinel-2 Optical Passes Only</option>
          <option value="diff">🎨 Difference Heatmaps Only</option>
          <option value="ships">🚢 Vessel Detections (CV)</option>
        </select>
        <select id="gallery-cloud-filter" class="filter-select" onchange="renderImageGallery()">
          <option value="all">☁️ All Cloud Levels</option>
          <option value="clear">☀️ Clear Only (&lt; 20% Cloud)</option>
          <option value="moderate">⛅ Low-to-Moderate (&lt; 35% Cloud)</option>
          <option value="obscured">☁️ Cloud Obscured (&gt; 35% Cloud)</option>
        </select>
      </div>

      <!-- HEATMAP INTERPRETATION & COLOR SCALE GUIDE -->
      <div style="background: #0f172a; border: 1px solid #1e293b; border-radius: 8px; padding: 14px 18px; margin-bottom: 16px;">
        <div style="font-weight: 700; font-size: 0.9rem; margin-bottom: 8px; display: flex; align-items: center; gap: 8px;">
          <span>🎨 Ground Difference Heatmap Key (Trained Cloud & Reef Separation):</span>
        </div>
        <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; font-size: 0.82rem;">
          <div style="display: flex; align-items: center; gap: 8px;">
            <span style="display:inline-block; width: 14px; height: 14px; background: #ff1e1e; border-radius: 3px; box-shadow: 0 0 6px rgba(255,30,30,0.6);"></span>
            <span><strong>Red / Crimson (&Delta; &ge; 85)</strong>: Major Ground Construction, Runway Paving, Dredged Land</span>
          </div>
          <div style="display: flex; align-items: center; gap: 8px;">
            <span style="display:inline-block; width: 14px; height: 14px; background: #ffd700; border-radius: 3px; box-shadow: 0 0 6px rgba(255,215,0,0.5);"></span>
            <span><strong>Yellow / Amber (45 &le; &Delta; &lt; 85)</strong>: Moderate Ground Alteration, Harbor/Seawall Shift</span>
          </div>
          <div style="display: flex; align-items: center; gap: 8px;">
            <span style="display:inline-block; width: 14px; height: 14px; background: #a855f7; border-radius: 3px; box-shadow: 0 0 6px rgba(168,85,247,0.5);"></span>
            <span><strong>Purple / Slate</strong>: ☁️ Cloud & Shadow Excluded (Filtered out, not counted as ground change)</span>
          </div>
          <div style="display: flex; align-items: center; gap: 8px;">
            <span style="display:inline-block; width: 14px; height: 14px; background: #32ff32; border-radius: 3px; box-shadow: 0 0 6px rgba(50,255,50,0.5);"></span>
            <span><strong>Lime Green</strong>: 🚢 Vessel on Open Water</span>
          </div>
        </div>
      </div>

      <div class="gallery-grid" id="gallery-grid"></div>
    </section>

    <!-- SCREEN 4: FEATURE REGISTRY -->
    <section id="screen-features" class="screen">
      <h1>Monitored South China Sea Features</h1>
      <p class="subtitle">Canonical registry of 77 reefs, islands, cays, and platforms</p>

      <div class="filter-bar">
        <select id="feature-search" class="search-input filter-select" onchange="renderFeaturesTable()">
          {feature_options_html}
        </select>
        <select id="group-filter" class="filter-select" onchange="renderFeaturesTable()">
          <option value="all">All Groups (77)</option>
          <option value="spratly">Spratly Islands</option>
          <option value="paracel">Paracel Islands</option>
        </select>
        <select id="claimant-filter" class="filter-select" onchange="renderFeaturesTable()">
          <option value="all">All Claimants</option>
          <option value="China">China</option>
          <option value="Vietnam">Vietnam</option>
          <option value="Philippines">Philippines</option>
          <option value="Malaysia">Malaysia</option>
          <option value="Taiwan">Taiwan</option>
        </select>
        <select id="priority-filter" class="filter-select" onchange="renderFeaturesTable()">
          <option value="all">All Priorities</option>
          <option value="1">Priority 1 (Airstrips)</option>
          <option value="2">Priority 2 (Helipads/Harbors)</option>
          <option value="3">Priority 3 (Reefs/DK1)</option>
        </select>
      </div>

      <div class="table-container">
        <table>
          <thead>
            <tr>
              <th>Priority</th>
              <th>Feature Name</th>
              <th>Group</th>
              <th>Claimant</th>
              <th>Strategic Facilities</th>
              <th>Latest Imagery</th>
              <th>Review Status</th>
              <th>Scenes</th>
            </tr>
          </thead>
          <tbody id="features-table-body"></tbody>
        </table>
      </div>
    </section>

    <!-- SCREEN 5: REVIEW / TRIAGE LOG -->
    <section id="screen-queue" class="screen">
      <h1>Analyst Triage & Review Queue</h1>
      <p class="subtitle">Human-in-the-loop review workflow: verify candidate change detections, inspect optical diff heatmaps, and execute review actions</p>

      <div class="filter-bar" style="margin-bottom: 16px; justify-content: space-between; gap: 12px;">
        <div style="display: flex; gap: 8px; flex-wrap: wrap;" id="queue-status-buttons">
          <button class="sub-tab-btn active" id="queue-filter-all" onclick="setQueueStatusFilter('all')">All Changes (<span id="count-all">0</span>)</button>
          <button class="sub-tab-btn" id="queue-filter-pending" onclick="setQueueStatusFilter('pending')" style="color: #facc15;">⚡ Pending Review (<span id="count-pending">0</span>)</button>
          <button class="sub-tab-btn" id="queue-filter-confirmed" onclick="setQueueStatusFilter('confirmed')" style="color: #34d399;">✓ Confirmed (<span id="count-confirmed">0</span>)</button>
          <button class="sub-tab-btn" id="queue-filter-deferred" onclick="setQueueStatusFilter('deferred')" style="color: #fb923c;">⏳ Deferred (<span id="count-deferred">0</span>)</button>
          <button class="sub-tab-btn" id="queue-filter-dismissed" onclick="setQueueStatusFilter('dismissed')" style="color: #94a3b8;">Dismissed (<span id="count-dismissed">0</span>)</button>
        </div>
        <div style="display: flex; gap: 8px; flex-wrap: wrap;">
          <select id="queue-feature-filter" class="search-input filter-select" onchange="renderReviewQueue()" style="min-width: 200px;">
            {feature_options_html}
          </select>
          <select id="queue-sensor-filter" class="filter-select" onchange="renderReviewQueue()">
            <option value="all">All Sensors (Optical + SAR)</option>
            <option value="sentinel2">🛰️ Sentinel-2 (10m)</option>
            <option value="nisar">📡 NISAR SAR</option>
          </select>
        </div>
      </div>

      <div class="triage-deck" id="triage-deck"></div>
    </section>

    <!-- SCREEN 6: SOURCE HEALTH -->
    <section id="screen-health" class="screen">
      <h1>Source Health & Ingestion Matrix</h1>
      <p class="subtitle">Secret-safe operational status of satellite and traffic telemetry pipelines</p>

      <div class="stats-grid" id="health-grid"></div>
    </section>
  </main>

  <!-- MODAL: FEATURE DETAIL & LIGHTBOX -->
  <div id="feature-modal" class="modal-overlay" onclick="closeModalOnBg(event)">
    <div class="modal-content">
      <button class="modal-close" onclick="closeModal()">&times;</button>
      <div id="modal-body"></div>
    </div>
  </div>

  <script>
    const DATA = {json.dumps(data_payload, ensure_ascii=False)};

    function switchScreen(screenId, subTabId) {{
      document.querySelectorAll('.screen').forEach(el => el.classList.remove('active'));
      document.querySelectorAll('.nav-btn').forEach(el => el.classList.remove('active'));
      
      const target = document.getElementById('screen-' + screenId);
      if (target) target.classList.add('active');
      
      const btn = Array.from(document.querySelectorAll('.nav-btn')).find(b => b.getAttribute('onclick')?.includes(screenId));
      if (btn) btn.classList.add('active');

      if (subTabId) {{
        switchEvidenceTab(subTabId);
      }}
    }}

    function switchEvidenceTab(tabId) {{
      document.querySelectorAll('.evidence-tab-pane').forEach(el => el.style.display = 'none');
      document.querySelectorAll('.sub-tab-btn').forEach(el => el.classList.remove('active'));
      
      const pane = document.getElementById(tabId);
      if (pane) pane.style.display = 'block';

      const btn = document.getElementById('btn-' + tabId);
      if (btn) btn.classList.add('active');
    }}

    function initDashboard() {{
      // Update header badges and counters
      document.getElementById('overview-timestamp').textContent = 'Snapshot generated: ' + DATA.generatedAt;
      document.getElementById('stat-features').textContent = DATA.features.length;
      document.getElementById('stat-optical').textContent = DATA.opticalTracking.length;
      document.getElementById('stat-images').textContent = DATA.totalImages.toLocaleString();
      document.getElementById('stat-notes').textContent = DATA.notes.length;
      document.getElementById('nav-evidence-badge').textContent = DATA.opticalTracking.length;
      document.getElementById('nav-images-badge').textContent = DATA.totalImages.toLocaleString();

      renderOverviewConfirmed();
      renderOpticalTable();
      renderSarTable();
      renderValidationTable();
      renderOsintTable();
      renderShipsTable();
      renderNotesTable();
      renderImageGallery();
      renderFeaturesTable();
      renderReviewQueue();
      renderHealthGrid();
    }}

    function renderOverviewConfirmed() {{
      const container = document.getElementById('overview-confirmed-list');
      container.innerHTML = '';

      const confirmedChanges = DATA.changes.filter(c => c.reviewStatus === 'confirmed');
      if (confirmedChanges.length === 0) {{
        container.innerHTML = '<div style="color: var(--text-muted);">No confirmed changes recorded yet.</div>';
        return;
      }}

      confirmedChanges.forEach(c => {{
        const div = document.createElement('div');
        div.style.cssText = 'background: #0f172a; padding: 12px; border-radius: 8px; border: 1px solid #1e293b; display: flex; justify-content: space-between; align-items: center;';
        const f = DATA.features.find(item => item.id === c.featureId) || {{ name: c.featureId }};
        div.innerHTML = `
          <div>
            <div style="font-weight: 700; font-size: 0.95rem;">${{f.name}} <span class="status-pill status-confirmed">✓ CONFIRMED</span></div>
            <div style="font-size: 0.8rem; color: var(--text-muted); margin-top: 4px;">
              ${{c.classification}} • Confidence: <strong>${{Math.round((c.confidence || 0.85) * 100)}}%</strong>
              ${{c.metrics?.amplitudeChangePct ? `• Backscatter Δ: <strong>+${{c.metrics.amplitudeChangePct}}%</strong>` : ''}}
            </div>
          </div>
          <button class="btn btn-outline" style="font-size: 0.75rem; padding: 4px 10px;" onclick="viewFeature('${{f.key}}')">View Proof</button>
        `;
        container.appendChild(div);
      }});
    }}

    function renderOpticalTable() {{
      const tbody = document.getElementById('optical-table-body');
      tbody.innerHTML = '';

      DATA.opticalTracking.forEach(row => {{
        const tr = document.createElement('tr');
        const ssimClass = (row.ssim !== null && row.ssim < 0.2) ? 'color: #f87171; font-weight:700;' : 'color: #fbbf24; font-weight:700;';
        
        tr.innerHTML = `
          <td style="font-size: 1.1rem;">${{row.severity}}</td>
          <td style="font-weight: 600; text-transform: capitalize;">${{row.feature.replace(/_/g, ' ')}}</td>
          <td>${{row.dates}}</td>
          <td style="${{ssimClass}}">${{row.ssim !== null ? row.ssim.toFixed(4) : 'N/A'}}</td>
          <td style="font-weight: 600;">${{row.pixelDiffPct !== null ? row.pixelDiffPct.toFixed(2) + '%' : 'N/A'}}</td>
          <td><span class="tag" style="color: #cbd5e1;">${{row.classification}}</span></td>
          <td><button class="btn btn-outline" style="font-size: 0.75rem; padding: 3px 8px;" onclick="openFeatureImages('${{row.feature}}')">Inspect Diffs →</button></td>
        `;
        tbody.appendChild(tr);
      }});
    }}

    function renderSarTable() {{
      const tbody = document.getElementById('sar-table-body');
      tbody.innerHTML = '';

      DATA.rawNisar.forEach(row => {{
        const tr = document.createElement('tr');
        const amp = row.amplitude_change || {{}};
        const coh = row.coherence_change || {{}};

        tr.innerHTML = `
          <td style="font-weight: 600;">${{row.feature_name || row.feature}}</td>
          <td>${{row.date_previous}} → ${{row.date_current}}</td>
          <td><span class="tag">${{row.product_type || 'GSLC'}}</span></td>
          <td><strong>${{row.polarization || 'HH'}}</strong></td>
          <td style="color: #34d399; font-weight: 700;">${{amp.mean_increase_db ? '+' + amp.mean_increase_db.toFixed(2) + ' dB' : '—'}}</td>
          <td style="color: #f87171;">${{amp.mean_decrease_db ? amp.mean_decrease_db.toFixed(2) + ' dB' : '—'}}</td>
          <td><strong>${{amp.change_percent ? amp.change_percent.toFixed(1) + '%' : '—'}}</strong></td>
          <td style="color: #60a5fa; font-weight: 700;">${{coh.significant_decorrelated_percent ? coh.significant_decorrelated_percent.toFixed(1) + '%' : '—'}}</td>
          <td>${{Math.round((row.confidence || 0.85) * 100)}}%</td>
        `;
        tbody.appendChild(tr);
      }});
    }}

    function renderValidationTable() {{
      const tbody = document.getElementById('validation-table-body');
      tbody.innerHTML = '';

      const details = DATA.s2Report?.details || [];
      details.forEach(item => {{
        const tr = document.createElement('tr');
        const nisar = item.nisar_change || {{}};
        const s2 = item.s2_correlation?.s2_comparison || {{}};
        const isCorrelated = item.correlated;

        tr.innerHTML = `
          <td style="font-weight: 600; text-transform: capitalize;">${{item.feature.replace(/_/g, ' ')}}</td>
          <td>${{nisar.date_previous || '—'}} → ${{nisar.date_current || '—'}}</td>
          <td>${{item.s2_correlation?.s2_previous_date || '—'}} → ${{item.s2_correlation?.s2_current_date || '—'}}</td>
          <td style="font-weight: 700; color: #fbbf24;">${{s2.ssim_score !== undefined ? s2.ssim_score.toFixed(4) : '—'}}</td>
          <td>${{s2.mean_pixel_diff !== undefined ? s2.mean_pixel_diff.toFixed(2) : '—'}}</td>
          <td>${{isCorrelated ? '<span class="status-pill status-confirmed">✓ Confirmed Optical</span>' : '<span class="status-pill status-dismissed">No Optical Δ</span>'}}</td>
        `;
        tbody.appendChild(tr);
      }});
    }}

    function renderOsintTable() {{
      const tbody = document.getElementById('osint-table-body');
      if (!tbody) return;
      tbody.innerHTML = '';

      const details = DATA.osintReport?.details || [];
      let rowCount = 0;

      details.forEach(item => {{
        const featName = (item.feature || '').replace(/_/g, ' ');
        const nisar = item.nisar_change || {{}};
        const dateWindow = `${{nisar.date_previous || '—'}} &rarr; ${{nisar.date_current || '—'}}`;
        const osintResults = item.osint_results || [];

        osintResults.forEach(src => {{
          const findings = src.findings || [];
          findings.forEach(f => {{
            rowCount++;
            const tr = document.createElement('tr');
            
            const relBadge = f.relevance === 'high' 
              ? '<span class="status-pill" style="background:rgba(239, 68, 68, 0.2); color:#f87171; border:1px solid #ef4444;">High Match</span>'
              : '<span class="status-pill status-deferred">Moderate</span>';

            const reliabilityBadge = src.reliability === 'high'
              ? '<span style="color:#34d399; font-weight:600;">Tier-1 High</span>'
              : '<span style="color:#fbbf24;">Tier-2 Medium</span>';

            tr.innerHTML = `
              <td style="font-weight: 600; text-transform: capitalize;">${{featName}}</td>
              <td style="font-size: 0.85rem; color: #94a3b8; white-space: nowrap;">${{dateWindow}}</td>
              <td><strong>${{src.source_name}}</strong><br><span style="font-size:0.75rem; color:var(--text-muted); text-transform:capitalize;">${{(src.source_type || '').replace('_', ' ')}}</span></td>
              <td>${{reliabilityBadge}}</td>
              <td>
                <a href="${{f.url}}" target="_blank" rel="noopener noreferrer" style="color:#60a5fa; text-decoration:none; font-weight:600; display:block; margin-bottom:4px;">${{f.title}} &nearr;</a>
                <div style="font-size: 0.8rem; color: var(--text-muted); line-height: 1.3;">${{f.snippet || ''}}</div>
              </td>
              <td style="font-size: 0.85rem; white-space: nowrap;">${{f.date || '—'}}</td>
              <td>${{relBadge}}</td>
            `;
            tbody.appendChild(tr);
          }});
        }});
      }});

      if (rowCount === 0) {{
        tbody.innerHTML = '<tr><td colspan="7" style="text-align:center; color:var(--text-muted); padding:24px;">No OSINT intelligence report findings recorded.</td></tr>';
      }}
    }}

    function renderNotesTable() {{
      const tbody = document.getElementById('notes-table-body');
      if (!tbody) return;
      tbody.innerHTML = '';

      DATA.rawNotes.forEach(n => {{
        const tr = document.createElement('tr');
        const decisionClass = n.kind === 'confirmed' ? 'status-confirmed' : (n.kind === 'deferred' ? 'status-deferred' : 'status-dismissed');

        tr.innerHTML = `
          <td>${{n.createdAt.replace('T', ' ').replace('Z', '')}}</td>
          <td style="font-weight: 600; text-transform: capitalize;">${{(n.feature || '').replace(/_/g, ' ')}}</td>
          <td style="font-family: monospace; font-size: 0.75rem; color: #94a3b8;">${{n.relatedChangeId || '—'}}</td>
          <td><span class="status-pill ${{decisionClass}}">${{n.kind.toUpperCase()}}</span></td>
          <td>${{n.text}}</td>
        `;
        tbody.appendChild(tr);
      }});
    }}

    function renderImageGallery() {{
      const grid = document.getElementById('gallery-grid');
      grid.innerHTML = '';

      const query = (document.getElementById('gallery-search').value || '').toLowerCase();
      const typeFilter = document.getElementById('gallery-type-filter').value;
      const cloudFilter = document.getElementById('gallery-cloud-filter')?.value || 'all';

      let rendered = 0;
      let limitHit = false;
      for (const [featureKey, images] of Object.entries(DATA.imageCatalog)) {{
        if (limitHit) break;
        if (query && !featureKey.toLowerCase().includes(query)) continue;

        for (const img of images) {{
          if (typeFilter !== 'all' && img.type !== typeFilter) continue;

          // Cloud filtering
          if (img.type === 'sentinel2' && img.cloudPct !== null) {{
            if (cloudFilter === 'clear' && img.cloudPct >= 20.0) continue;
            if (cloudFilter === 'moderate' && img.cloudPct >= 35.0) continue;
            if (cloudFilter === 'obscured' && img.cloudPct < 35.0) continue;
          }}

          if (rendered >= 200) {{
            const warning = document.createElement('div');
            warning.style = "grid-column: 1 / -1; padding: 20px; text-align: center; color: var(--warning); background: rgba(245, 158, 11, 0.1); border-radius: 8px; border: 1px solid rgba(245, 158, 11, 0.3); font-weight: 500; margin-top: 10px;";
            warning.innerHTML = "⚠️ Displaying the first 200 images to maintain performance. <strong>Please use the search bar above</strong> to filter and view imagery for specific features (e.g., 'woody island').";
            grid.appendChild(warning);
            limitHit = true;
            break;
          }}

          let cloudBadge = '';
          if (img.type === 'composite') {{
            cloudBadge = `<span style="background: rgba(16,185,129,0.3); color:#34d399; padding: 2px 6px; border-radius: 4px; font-size: 0.7rem; font-weight:700; border: 1px solid rgba(16,185,129,0.5);">☀️ BASELINE (${{img.cloudPct}}% cloud)</span>`;
          }} else if (img.type === 'ships') {{
            cloudBadge = `<span style="background: rgba(139,92,246,0.3); color:#a78bfa; padding: 2px 6px; border-radius: 4px; font-size: 0.7rem; font-weight:700;">🚢 CV DETECTION</span>`;
          }} else if (img.cloudPct !== null && img.cloudPct !== undefined) {{
            if (img.cloudPct < 20) {{
              cloudBadge = `<span style="background: rgba(16,185,129,0.2); color:#34d399; padding: 2px 6px; border-radius: 4px; font-size: 0.7rem;">☀️ ${{img.cloudPct}}% cloud</span>`;
            }} else if (img.cloudPct < 35) {{
              cloudBadge = `<span style="background: rgba(245,158,11,0.2); color:#fbbf24; padding: 2px 6px; border-radius: 4px; font-size: 0.7rem;">⛅ ${{img.cloudPct}}% cloud</span>`;
            }} else {{
              cloudBadge = `<span style="background: rgba(239,68,68,0.2); color:#f87171; padding: 2px 6px; border-radius: 4px; font-size: 0.7rem; font-weight:700;">☁️ ${{img.cloudPct}}% (OBSCURED)</span>`;
            }}
          }}

          const card = document.createElement('div');
          card.className = 'image-card';
          card.innerHTML = `
            <img src="${{img.path}}" alt="${{img.label}}" loading="lazy" class="image-preview" onclick="openLightbox('${{img.path}}', '${{featureKey}} - ${{img.label}}')">
            <div class="image-caption">
              <div style="display: flex; justify-content: space-between; align-items: center;">
                <div style="font-weight: 700; text-transform: capitalize;">${{featureKey.replace(/_/g, ' ')}}</div>
                ${{cloudBadge}}
              </div>
              <div style="color: var(--text-muted); font-size: 0.75rem; margin-top: 4px;">${{img.label}}</div>
            </div>
          `;
          grid.appendChild(card);
          rendered++;
        }}
      }}
    }}

    function renderFeaturesTable() {{
      const tbody = document.getElementById('features-table-body');
      tbody.innerHTML = '';

      const query = (document.getElementById('feature-search').value || '').toLowerCase();
      const groupVal = document.getElementById('group-filter').value;
      const claimantVal = document.getElementById('claimant-filter').value;
      const priorityVal = document.getElementById('priority-filter').value;

      const statusMap = {{}};
      DATA.featureStatus.forEach(fs => {{ statusMap[fs.featureKey] = fs; }});

      const filtered = DATA.features.filter(f => {{
        if (query && !f.name.toLowerCase().includes(query) && !f.key.toLowerCase().includes(query) && !f.country.toLowerCase().includes(query)) return false;
        if (groupVal !== 'all' && f.group !== groupVal) return false;
        if (claimantVal !== 'all' && f.country !== claimantVal && f.claimant !== claimantVal) return false;
        if (priorityVal !== 'all' && f.priority != priorityVal) return false;
        return true;
      }});

      filtered.forEach(f => {{
        const status = statusMap[f.key] || {{}};
        const tr = document.createElement('tr');
        tr.onclick = () => viewFeature(f.key);

        let tagsHtml = '';
        if (f.tags?.includes('airstrip') || f.airport) tagsHtml += '<span class="tag tag-airport">✈️ Airstrip</span>';
        if (f.tags?.includes('sam') || f.sam) tagsHtml += '<span class="tag tag-sam">🚀 SAM</span>';
        if (f.tags?.includes('radar') || f.radar) tagsHtml += '<span class="tag tag-radar">📡 Radar</span>';
        if (f.tags?.includes('port') || f.port) tagsHtml += '<span class="tag tag-port">⚓ Port</span>';
        if (f.tags?.includes('helipad') || f.helipad) tagsHtml += '<span class="tag">🚁 Heli</span>';

        const sceneDate = status.latestScene?.capturedAt ? status.latestScene.capturedAt.split('T')[0] : '—';
        const reviewStatus = status.latestChange?.reviewStatus || 'clear';
        const statusBadge = reviewStatus === 'confirmed' ? '<span class="status-pill status-confirmed">✓ Confirmed</span>' : (reviewStatus === 'deferred' ? '<span class="status-pill status-deferred">⏳ Deferred</span>' : '<span class="status-pill status-dismissed">Normal</span>');

        tr.innerHTML = `
          <td><span class="priority-badge priority-${{f.priority}}">P${{f.priority}}</span></td>
          <td style="font-weight: 600;">${{f.name}}</td>
          <td style="text-transform: capitalize;">${{f.group}}</td>
          <td>${{f.country || f.claimant}}</td>
          <td>${{tagsHtml || '—'}}</td>
          <td>${{sceneDate}}</td>
          <td>${{statusBadge}}</td>
          <td>${{status.counts?.scenes || 0}}</td>
        `;
        tbody.appendChild(tr);
      }});
    }}

    let currentQueueStatusFilter = 'all';

    function setQueueStatusFilter(status) {{
      currentQueueStatusFilter = status;
      document.querySelectorAll('#queue-status-buttons button').forEach(b => b.classList.remove('active'));
      const activeBtn = document.getElementById('queue-filter-' + status);
      if (activeBtn) activeBtn.classList.add('active');
      renderReviewQueue();
    }}

    function copyCliCommand(cmd, btn) {{
      navigator.clipboard.writeText(cmd).then(() => {{
        const orig = btn.innerText;
        btn.innerText = '✓ Copied!';
        setTimeout(() => {{ btn.innerText = orig; }}, 2000);
      }}).catch(() => {{
        prompt('Copy CLI command:', cmd);
      }});
    }}

    function renderReviewQueue() {{
      const deck = document.getElementById('triage-deck');
      if (!deck) return;
      deck.innerHTML = '';

      const featureFilter = (document.getElementById('queue-feature-filter')?.value || '').toLowerCase();
      const sensorFilter = document.getElementById('queue-sensor-filter')?.value || 'all';

      // Deduplicate DATA.changes by item.id so repeated passes don't duplicate cards
      const seenIds = new Set();
      const allChanges = [];
      (DATA.changes || []).forEach(item => {{
        if (!seenIds.has(item.id)) {{
          seenIds.add(item.id);
          allChanges.push(item);
        }}
      }});

      // Tally status counts
      let countAll = allChanges.length;
      let countPending = 0;
      let countConfirmed = 0;
      let countDeferred = 0;
      let countDismissed = 0;

      allChanges.forEach(item => {{
        const st = item.reviewStatus || 'pending';
        if (st === 'pending') countPending++;
        else if (st === 'confirmed') countConfirmed++;
        else if (st === 'deferred') countDeferred++;
        else if (st === 'dismissed') countDismissed++;
      }});

      // Update counters in UI
      const elAll = document.getElementById('count-all');
      if (elAll) elAll.innerText = countAll;
      const elPending = document.getElementById('count-pending');
      if (elPending) elPending.innerText = countPending;
      const elConfirmed = document.getElementById('count-confirmed');
      if (elConfirmed) elConfirmed.innerText = countConfirmed;
      const elDeferred = document.getElementById('count-deferred');
      if (elDeferred) elDeferred.innerText = countDeferred;
      const elDismissed = document.getElementById('count-dismissed');
      if (elDismissed) elDismissed.innerText = countDismissed;

      const navBadge = document.getElementById('nav-queue-badge');
      if (navBadge) navBadge.innerText = countPending;

      // Filter changes
      const filtered = allChanges.filter(item => {{
        const st = item.reviewStatus || 'pending';
        if (currentQueueStatusFilter !== 'all' && st !== currentQueueStatusFilter) return false;

        if (featureFilter) {{
          const featId = (item.featureId || '').toLowerCase();
          if (!featId.includes(featureFilter)) return false;
        }}

        if (sensorFilter !== 'all') {{
          const src = item.source || '';
          if (sensorFilter === 'sentinel2' && !src.includes('sentinel2')) return false;
          if (sensorFilter === 'nisar' && !src.includes('nisar')) return false;
        }}

        return true;
      }});

      // Sort: Pending first (P1 -> P2 -> P3, then confidence desc), then confirmed, then deferred
      filtered.sort((a, b) => {{
        const statusOrder = {{ 'pending': 0, 'deferred': 1, 'confirmed': 2, 'dismissed': 3 }};
        const stA = statusOrder[a.reviewStatus || 'pending'] ?? 4;
        const stB = statusOrder[b.reviewStatus || 'pending'] ?? 4;
        if (stA !== stB) return stA - stB;

        const fA = DATA.features.find(f => f.id === a.featureId) || {{ priority: 2 }};
        const fB = DATA.features.find(f => f.id === b.featureId) || {{ priority: 2 }};
        const pA = fA.priority || 2;
        const pB = fB.priority || 2;
        if (pA !== pB) return pA - pB;

        return (b.confidence || 0) - (a.confidence || 0);
      }});

      if (filtered.length === 0) {{
        deck.innerHTML = `
          <div style="background: #111827; border: 1px dashed #334155; border-radius: 8px; padding: 40px; text-align: center; color: var(--text-muted);">
            <div style="font-size: 2rem; margin-bottom: 12px;">✅</div>
            <div style="font-size: 1.1rem; font-weight: 600; color: #f8fafc; margin-bottom: 6px;">No Change Detections in this View</div>
            <div style="font-size: 0.85rem;">All candidate detections matching filter <code>${{currentQueueStatusFilter}}</code> have been processed or none were found.</div>
          </div>
        `;
        return;
      }}

      filtered.forEach(item => {{
        const card = document.createElement('div');
        card.style.cssText = 'background: #111827; border: 1px solid #1f293b; border-radius: 10px; padding: 20px; margin-bottom: 16px; transition: border-color 0.2s;';
        
        const f = DATA.features.find(feat => feat.id === item.featureId) || {{ name: item.featureId, key: item.featureId.replace('feature:', ''), claimant: 'Disputed', priority: 2 }};
        const status = item.reviewStatus || 'pending';

        let statusPill = '';
        if (status === 'confirmed') {{
          statusPill = '<span class="status-pill status-confirmed">✓ CONFIRMED</span>';
        }} else if (status === 'deferred') {{
          statusPill = '<span class="status-pill status-deferred">⏳ DEFERRED</span>';
        }} else if (status === 'dismissed') {{
          statusPill = '<span class="status-pill status-dismissed">DISMISSED</span>';
        }} else {{
          statusPill = '<span class="status-pill status-pending">⚡ PENDING REVIEW</span>';
        }}

        const isS2 = (item.source || '').includes('sentinel2');
        const sensorBadge = isS2 
          ? '<span style="background: rgba(16, 185, 129, 0.2); color: #34d399; padding: 2px 8px; border-radius: 4px; font-size: 0.75rem; font-weight: 600;">🛰️ Sentinel-2 (10m Optical)</span>'
          : '<span style="background: rgba(59, 130, 246, 0.2); color: #60a5fa; padding: 2px 8px; border-radius: 4px; font-size: 0.75rem; font-weight: 600;">📡 NISAR L-band SAR</span>';

        const confPct = Math.round((item.confidence || 0.8) * 100);
        const datesStr = item.raw?.date1 && item.raw?.date2 
          ? `${{item.raw.date1}} &rarr; ${{item.raw.date2}}`
          : (item.raw?.date_previous && item.raw?.date_current 
              ? `${{item.raw.date_previous}} &rarr; ${{item.raw.date_current}}` 
              : (item.detectedAt ? item.detectedAt.split('T')[0] : 'Recent'));

        // Metric badges
        let metricsHtml = '';
        if (isS2) {{
          const pDiff = item.metrics?.pixelDiffPct !== undefined ? item.metrics.pixelDiffPct.toFixed(1) + '%' : '—';
          const ssimVal = item.metrics?.ssim !== undefined ? item.metrics.ssim.toFixed(4) : '—';
          const ndviVal = item.metrics?.ndviChange !== undefined ? item.metrics.ndviChange.toFixed(4) : '—';
          metricsHtml = `
            <div>Pixel Alteration &Delta;: <strong style="color: #f87171;">${{pDiff}}</strong></div>
            <div>Optical SSIM: <strong style="color: #fbbf24;">${{ssimVal}}</strong></div>
            <div>NDVI Change: <strong>${{ndviVal}}</strong></div>
          `;
        }} else {{
          const ampPct = item.metrics?.amplitudeChangePct !== undefined ? '+' + item.metrics.amplitudeChangePct.toFixed(1) + '%' : '—';
          const pol = item.raw?.polarization || 'HH';
          const incDb = item.metrics?.amplitudeMeanIncreaseDb !== undefined ? '+' + item.metrics.amplitudeMeanIncreaseDb.toFixed(1) + ' dB' : '—';
          metricsHtml = `
            <div>Backscatter &Delta;: <strong style="color: #60a5fa;">${{ampPct}}</strong></div>
            <div>Polarization: <strong>${{pol}}</strong></div>
            <div>Mean Inc: <strong>${{incDb}}</strong></div>
          `;
        }}

        // Visual links / buttons
        let actionsHtml = `<button class="btn btn-outline" style="font-size: 0.78rem; padding: 4px 10px; color:#60a5fa; border-color:rgba(59,130,246,0.5);" onclick="viewFeature('${{f.key || item.featureId.replace('feature:', '')}}')">🏝️ View Feature Proof</button>`;
        
        const diffImg = item.metrics?.diffImage;
        if (diffImg) {{
          actionsHtml = `<button class="btn btn-outline" style="font-size: 0.78rem; padding: 4px 10px; color:#f87171; border-color:rgba(239,68,68,0.6);" onclick="openLightbox('../imagery_history/${{diffImg}}', '🔥 Optical Diff Heatmap: ${{f.name}}'); return false;">🔥 Diff Heatmap</button> ` + actionsHtml;
        }}

        // If before/after optical scenes exist
        if (item.raw?.image1 && item.raw?.date1) {{
          const img1Rel = item.raw.image1.split('imagery_history/').pop();
          const img2Rel = item.raw.image2?.split('imagery_history/').pop();
          if (img1Rel && img2Rel) {{
            actionsHtml = `<button class="btn btn-outline" style="font-size: 0.78rem; padding: 4px 10px; color:#38bdf8; border-color:rgba(56,189,248,0.4);" onclick="openLightbox('../imagery_history/${{img1Rel}}', 'Before Scene (${{item.raw.date1}}): ${{f.name}}'); return false;">📷 ${{item.raw.date1}}</button> `
              + `<button class="btn btn-outline" style="font-size: 0.78rem; padding: 4px 10px; color:#34d399; border-color:rgba(52,211,153,0.4);" onclick="openLightbox('../imagery_history/${{img2Rel}}', 'After Scene (${{item.raw.date2}}): ${{f.name}}'); return false;">📷 ${{item.raw.date2}}</button> `
              + actionsHtml;
          }}
        }}

        // Match existing note if any
        const existingNote = (DATA.notes || []).find(n => n.relatedChangeId === item.id || n.featureId === item.featureId);
        let noteHtml = '';
        if (existingNote) {{
          noteHtml = `
            <div style="background: rgba(15, 23, 42, 0.7); border-left: 3px solid #3b82f6; padding: 8px 12px; margin-top: 12px; font-size: 0.85rem; border-radius: 0 6px 6px 0;">
              <span style="color: #94a3b8; font-size: 0.75rem; text-transform: uppercase; font-weight:600;">Analyst Assessment (${{existingNote.createdAt?.slice(0, 10)}}):</span>
              <div style="color: #e2e8f0; margin-top: 2px;">"${{existingNote.text}}"</div>
            </div>
          `;
        }}

        // CLI review helper snippet for pending items
        let cliHelperHtml = '';
        if (status === 'pending') {{
          const safeId = item.id;
          const confirmCmd = `python3 scripts/review_queue.py --confirm ${{safeId}} --note "Confirmed observation"`;
          cliHelperHtml = `
            <div class="code-snippet">
              <span>CLI: <code>python3 scripts/review_queue.py --confirm "${{safeId}}" --note "..."</code></span>
              <button class="btn btn-outline" style="font-size: 0.72rem; padding: 3px 8px;" onclick="copyCliCommand('${{confirmCmd}}', this)">📋 Copy Confirm CLI</button>
            </div>
          `;
        }}

        card.innerHTML = `
          <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px;">
            <div style="font-weight: 700; font-size: 1.1rem; display: flex; align-items: center; gap: 8px;">
              <span>${{f.name}}</span>
              <span class="priority-badge priority-${{f.priority || 2}}">P${{f.priority || 2}}</span>
              <span style="font-size: 0.8rem; color: var(--text-muted); font-weight: 400;">(${{f.claimant || 'Disputed'}})</span>
            </div>
            <div style="display: flex; gap: 8px; align-items: center;">
              ${{sensorBadge}}
              ${{statusPill}}
            </div>
          </div>
          <div style="font-size: 0.85rem; color: var(--text-muted); margin-bottom: 12px; display: flex; gap: 16px; flex-wrap: wrap;">
            <div>Change ID: <code style="color: #60a5fa;">${{item.id}}</code></div>
            <div>Pass Range: <strong>${{datesStr}}</strong></div>
          </div>
          <div style="background: #0f172a; padding: 12px 16px; border-radius: 8px; font-size: 0.85rem; display: flex; gap: 20px; flex-wrap: wrap; align-items: center; justify-content: space-between;">
            <div style="display: flex; gap: 20px; flex-wrap: wrap;">
              <div>Classification: <strong style="text-transform: capitalize;">${{(item.classification || '').replace('_', ' ')}}</strong></div>
              <div>Confidence: <strong style="color: ${{confPct >= 70 ? '#34d399' : '#fbbf24'}};">${{confPct}}%</strong></div>
              ${{metricsHtml}}
            </div>
            <div style="display: flex; gap: 8px; flex-wrap: wrap; margin-top: 4px;">
              ${{actionsHtml}}
            </div>
          </div>
          ${{noteHtml}}
          ${{cliHelperHtml}}
        `;
        deck.appendChild(card);
      }});
    }}

    function renderShipsTable() {{
      const tbody = document.getElementById('ships-table-body');
      if (!tbody) return;
      tbody.innerHTML = '';

      const featureFilter = (document.getElementById('ships-feature-filter')?.value || '').toLowerCase();
      const categoryFilter = document.getElementById('ships-category-filter')?.value || 'all';

      const allVessels = (DATA.traffic || []).filter(t => t.domain === 'vessel' || t.source === 'cv_model');
      
      const badge = document.getElementById('nav-ships-badge');
      if (badge) {{
        badge.innerText = allVessels.length;
      }}

      const filtered = allVessels.filter(t => {{
        if (featureFilter) {{
          const feat = (t.featureId || '').replace('feature:', '').toLowerCase();
          if (!feat.includes(featureFilter)) return false;
        }}
        const cat = t.metadata?.category || 'Unknown';
        if (categoryFilter !== 'all' && cat !== categoryFilter) return false;
        return true;
      }});

      if (filtered.length === 0) {{
        tbody.innerHTML = '<tr><td colspan="7" style="text-align:center; color:var(--text-muted); padding:24px;">No vessel detections matching the selected filters.</td></tr>';
        return;
      }}

      filtered.forEach(t => {{
        const tr = document.createElement('tr');
        const dateStr = t.capturedAt ? t.capturedAt.replace('T', ' ').slice(0, 16) : '—';
        const rawKey = (t.featureId || '').replace('feature:', '');
        const featureStr = rawKey.replace(/_/g, ' ');
        const vName = t.identity?.name || t.metadata?.class_name || 'Vessel';
        const category = t.metadata?.category || 'Unknown';
        const conf = Math.round((t.metadata?.confidence || t.confidence || 0.8) * 100);
        const bbox = t.metadata?.bbox;
        const bboxStr = bbox ? `[${{bbox.map(x => Math.round(x)).join(', ')}}]` : '—';
        
        let catBadge = '<span class="status-pill status-dismissed">Civilian</span>';
        if (category === 'Military') {{
          catBadge = '<span class="status-pill status-confirmed" style="background:rgba(239, 68, 68, 0.2); color:#f87171; border-color:#ef4444;">⚔️ MILITARY</span>';
        }} else if (category === 'Merchant') {{
          catBadge = '<span class="status-pill" style="background:rgba(59, 130, 246, 0.2); color:#60a5fa; border:1px solid #3b82f6;">📦 MERCHANT</span>';
        }} else if (category === 'Auxiliary') {{
          catBadge = '<span class="status-pill status-deferred" style="background:rgba(249, 115, 22, 0.2); color:#fb923c; border-color:#f97316;">⚓ AUXILIARY</span>';
        }}

        const visRel = t.metadata?.visualization_rel;
        const visPath = visRel ? `../imagery_history/${{visRel}}` : null;

        let actionHtml = `<a href="#" onclick="viewFeature('${{rawKey}}'); return false;" style="color:#60a5fa; text-decoration:none; font-weight:500;">🏝️ Feature</a>`;
        if (visPath) {{
          actionHtml = `<a href="#" onclick="openLightbox('${{visPath}}', '🚢 ${{vName}} (${{category}}) at ${{featureStr}}'); return false;" style="color:#a78bfa; text-decoration:none; font-weight:600; margin-right:12px;">🖼️ View Box</a> ` + actionHtml;
        }}

        tr.innerHTML = `
          <td>${{dateStr}}</td>
          <td style="font-weight: 600; text-transform: capitalize;">${{featureStr}}</td>
          <td style="font-weight: 600; color:#f8fafc;">${{vName}}</td>
          <td>${{catBadge}}</td>
          <td><span style="font-weight:600; color:${{conf >= 70 ? '#34d399' : '#facc15'}};">${{conf}}%</span></td>
          <td style="font-family: monospace; color: #94a3b8; font-size: 0.85em;">${{bboxStr}}</td>
          <td>${{actionHtml}}</td>
        `;
        tbody.appendChild(tr);
      }});
    }}

    function renderHealthGrid() {{
      const grid = document.getElementById('health-grid');
      grid.innerHTML = '';
      const sources = DATA.sourceHealth?.sources || {{}};

      for (const [key, s] of Object.entries(sources)) {{
        const card = document.createElement('div');
        card.className = 'stat-card';
        card.innerHTML = `
          <div class="label">${{key.replace('_', ' ')}}</div>
          <div class="value" style="font-size: 1.3rem;">${{s.sceneCount ?? s.totalObservations ?? '—'}} Scenes</div>
          <div class="subtext">Status: <span style="color: #34d399; font-weight:700;">${{s.status}}</span> • Secret Safe: ✓</div>
        `;
        grid.appendChild(card);
      }}
    }}

    function viewFeature(featureKey) {{
      const feature = DATA.features.find(f => f.key === featureKey);
      if (!feature) return;

      const featureImages = DATA.imageCatalog[featureKey] || [];
      const featureNotes = DATA.rawNotes.filter(n => n.feature === featureKey || n.relatedChangeId?.includes(featureKey));

      const modalBody = document.getElementById('modal-body');
      modalBody.innerHTML = `
        <h2 style="margin-bottom: 4px;">${{feature.name}}</h2>
        <div style="color: var(--text-muted); font-size: 0.9rem; margin-bottom: 16px;">
          Claimant: <strong>${{feature.country || feature.claimant}}</strong> • Group: <strong>${{feature.group}}</strong> • Coordinates: ${{feature.lat}}°N, ${{feature.lon}}°E
        </div>

        <div style="background: #0f172a; padding: 14px; border-radius: 8px; border: 1px solid #1e293b; margin-bottom: 16px;">
          <h4 style="font-size: 0.85rem; color: #94a3b8; text-transform: uppercase; margin-bottom: 6px;">Strategic Attributes</h4>
          <div>${{feature.tags?.map(t => `<span class="tag">${{t}}</span>`).join('') || 'None listed'}}</div>
        </div>

        <h3>🖼️ Visual Evidence & Diff Maps (${{featureImages.length}} files)</h3>
        <div style="display: grid; grid-template-columns: repeat(auto-fill, minmax(200px, 1fr)); gap: 10px; max-height: 280px; overflow-y: auto; background: #0f172a; padding: 12px; border-radius: 8px; margin-bottom: 16px;">
          ${{featureImages.map(img => `
            <div style="background: #111827; border-radius: 6px; overflow: hidden; border: 1px solid #1e293b;">
              <img src="${{img.path}}" alt="${{img.label}}" style="width:100%; height:120px; object-fit:cover; cursor:pointer;" onclick="openLightbox('${{img.path}}', '${{feature.name}} - ${{img.label}}')">
              <div style="padding: 6px; font-size: 0.75rem; text-align: center;">${{img.label}}</div>
            </div>
          `).join('') || '<div style="color: var(--text-muted); font-size: 0.85rem;">No visual images on disk.</div>'}}
        </div>

        <h3>📝 Analyst Decision History</h3>
        <div style="background: #0f172a; padding: 10px; border-radius: 8px;">
          ${{featureNotes.map(n => `
            <div style="font-size: 0.85rem; padding: 6px 0; border-bottom: 1px solid #1e293b;">
              <span style="color: #60a5fa;">[${{n.createdAt.split('T')[0]}}]</span> <strong>${{n.kind.toUpperCase()}}</strong>: ${{n.text}}
            </div>
          `).join('') || '<div style="color: var(--text-muted); font-size: 0.85rem;">No analyst notes recorded.</div>'}}
        </div>
      `;

      document.getElementById('feature-modal').classList.add('open');
    }}

    function openFeatureImages(featureKey) {{
      switchScreen('gallery');
      document.getElementById('gallery-search').value = featureKey;
      renderImageGallery();
    }}

    function openLightbox(imageSrc, caption) {{
      const modalBody = document.getElementById('modal-body');
      modalBody.innerHTML = `
        <h3 style="margin-bottom: 12px;">${{caption}}</h3>
        <img src="${{imageSrc}}" class="lightbox-img" alt="${{caption}}">
        <div style="margin-top: 14px; text-align: center; color: var(--text-muted); font-size: 0.85rem;">
          File location: <code style="color: #60a5fa;">${{imageSrc}}</code>
        </div>
      `;
      document.getElementById('feature-modal').classList.add('open');
    }}

    function closeModal() {{
      document.getElementById('feature-modal').classList.remove('open');
    }}

    function closeModalOnBg(e) {{
      if (e.target.id === 'feature-modal') closeModal();
    }}

    window.onload = initDashboard;
  </script>
</body>
</html>
"""

    DERIVED_DIR.mkdir(parents=True, exist_ok=True)
    with open(DASHBOARD_HTML, "w", encoding="utf-8") as f:
        f.write(html)

    return str(DASHBOARD_HTML)


def main():
    parser = argparse.ArgumentParser(description="Generate ReefWatch HTML Analyst Dashboard")
    parser.add_argument("--open", action="store_true", help="Open generated dashboard in default browser")
    args = parser.parse_args()

    out_path = build_dashboard_html()
    print(f"✅ ReefWatch HTML Dashboard generated at:\n   {out_path}")

    if args.open:
        webbrowser.open(f"file://{out_path}")


if __name__ == "__main__":
    main()
