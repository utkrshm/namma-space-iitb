"""Validate comparison outputs and write a retry report and optional archive."""

from __future__ import annotations

import json
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path


def finalize(run: Path) -> dict:
    comparison = run / "comparison"
    manifest_path = comparison / "camera_manifest.json"
    if not manifest_path.is_file() or manifest_path.stat().st_size == 0:
        raise RuntimeError(f"missing comparison manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text())
    captured = manifest.get("captured_views", [])
    novel = manifest.get("novel_views", [])
    if len(captured) != 5 or len(novel) != 5:
        raise RuntimeError(f"expected 5 captured and 5 novel views; got {len(captured)} and {len(novel)}")

    required_panels = [
        comparison / view["panel"] for view in (*captured, *novel)
    ] + [comparison / "overview/top_down.png", comparison / "overview/outside.png"]
    for panel in required_panels:
        if not panel.is_file() or panel.stat().st_size == 0:
            raise RuntimeError(f"missing or empty comparison panel: {panel}")

    report = {
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "source_run": str(Path("/home/utkarsh/namma-space-iitb-vyas/outputs/openings/"
                                "new-home-mvsa-silica-originalrgb-20261127T051323Z")),
        "mesh_output": str(run / "mesh"),
        "comparison_output": str(comparison),
        "captured_views": len(captured),
        "novel_views": len(novel),
        "overview_panels": ["overview/top_down.png", "overview/outside.png"],
        "volume_parameters": {
            "voxel_m": 0.05,
            "truncation_m": 0.15,
            "max_range_m": 8.0,
            "margin_m": 0.5,
            "render_long_side_px": 320,
            "web_face_budget": 100000,
            "device": "cuda:0",
        },
        "comparison_manifest": "comparison/camera_manifest.json",
    }
    report_path = run / "report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")

    archive_path = run / "comparison.zip"
    if not archive_path.exists():
        with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(comparison.rglob("*")):
                if path.is_file():
                    archive.write(path, path.relative_to(run))
        report["comparison_archive"] = str(archive_path)
        report_path.write_text(json.dumps(report, indent=2) + "\n")
    else:
        report["comparison_archive"] = None

    return {
        "report": str(report_path),
        "captured_views": len(captured),
        "novel_views": len(novel),
        "archive": str(archive_path) if archive_path.is_file() else None,
    }


if __name__ == "__main__":
    print(json.dumps(finalize(Path(sys.argv[1]))))
