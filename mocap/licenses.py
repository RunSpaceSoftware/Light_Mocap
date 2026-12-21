"""Model licence summary for the GUI About box (and docs).

Research-only weights (trained on Human3.6M) must be flagged in the UI.
"""
from __future__ import annotations

RESEARCH_ONLY = ("MotionBERT", "VideoPose3D", "Human3.6M")


def license_entries() -> list[dict]:
    """Entries for the models known to the app (name, licence, warning)."""
    return [
        {"name": "MediaPipe Pose Landmarker", "license": "Apache-2.0 code; Google weights, check model card",
         "research_only": False},
        {"name": "RTMPose (Halpe-26)", "license": "Apache-2.0 (rtmlib/MMPose); COCO+Halpe/body7 weights",
         "research_only": False},
        {"name": "MediaPipe Hand Landmarker", "license": "Apache-2.0 code; Google hand weights, check model card",
         "research_only": False},
        {"name": "MediaPipe Face Landmarker", "license": "Apache-2.0 code; Google face weights, check model card",
         "research_only": False},
        {"name": "RTMPose hand (optional)", "license": "Apache-2.0 (rtmlib/MMPose); AIC-COCO hand weights",
         "research_only": False},
        {"name": "YOLOX-tiny", "license": "Apache-2.0; Human-Art weights", "research_only": False},
        {"name": "MotionBERT-Lite (lifter)", "license": "MIT code; weights trained on Human3.6M - RESEARCH ONLY",
         "research_only": True},
        {"name": "VideoPose3D (lifter)", "license": "MIT code; weights trained on Human3.6M - RESEARCH ONLY",
         "research_only": True},
    ]


APP_LICENSE = "Apache-2.0"


def license_summary() -> str:
    rows = []
    for e in license_entries():
        warn = "<b style='color:#e05a5a'>RESEARCH ONLY (Human3.6M)</b> - " if e["research_only"] else ""
        rows.append(f"<li>{warn}{e['name']}: {e['license']}</li>")
    return ("<b>Light Mocap</b>: Apache-2.0 (see LICENSE).<br>"
            "<b>Models</b><ul>" + "".join(rows) + "</ul>"
            "<i>Research-only weights are for evaluation only; do not use them commercially "
            "without a licence.</i>")
