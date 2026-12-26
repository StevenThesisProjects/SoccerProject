"""P2 Homography: pitch template, calibration theo shot, H động theo frame, pixel -> mét, đánh giá.

Toạ độ detections: `from soccer_tracking.homography.project import add_pitch_coords`.
Quy ước: H luôn ánh xạ PIXEL ẢNH -> MÉT TRÊN SÂN (image -> pitch).
"""

from .geometry import (
    apply_h,
    dlt_homography,
    estimate_homography,
    meter2pixel,
    pixel2meter,
    reprojection_errors,
)
from .pitch import Minimap, PitchTemplate, draw_template_on_frame

__all__ = [
    "Minimap", "PitchTemplate", "apply_h", "dlt_homography", "draw_template_on_frame",
    "estimate_homography", "meter2pixel", "pixel2meter", "reprojection_errors",
]
