"""Camera-to-map ground-plane homography, calibration loader, and safe clean-zone projection.

Uses pure Python stdlib math so roborock-agent installs cleanly without heavy numerical
or ML dependencies.

Coordinate conventions (matching mapviz.py and vacuum_map_parser_base):
  - Image pixels: (u, v) with origin top-left, +u right, +v down.
  - Robot-local floor: (forward_mm, left_mm) on z = 0, +forward straight ahead, +left CCW.
  - World map: (x_mm, y_mm, heading_deg) with +x right, +y up, heading 0 deg = +x,
    90 deg = +y, and positive turn / omega rotating CCW (left).
"""

from __future__ import annotations

import json
import math
import os
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from . import config

MAX_CALIBRATION_BYTES = 65_536
MIN_RANGE_MM = 150.0
MAX_DIRECT_RANGE_MM = 1800.0
MAX_REAPPROACH_RANGE_MM = 2800.0
DEFAULT_MARGIN_MM = 300
MIN_ZONE_SIDE_MM = 300
DEFAULT_MIN_ZONE_SIDE_MM = 600
REAPPROACH_STANDOFF_MM = 1000.0
_HORIZON_W_EPS = 1e-6

# Default Qrevo-class low-mounted wide-angle bumper camera profile (uncalibrated).
# Extrinsics match a live Qrevo Edge 3 Pro (roborock.vacuum.a296) on flat floor: the
# floor horizon sits ~58% down a 960x540 frame (v ~= 314), so the bumper camera is
# ~65 mm up and tilted ~6 deg down. A calibration.json always replaces this profile.
DEFAULT_IMAGE_SIZE = (1280, 720)
DEFAULT_INTRINSICS = {
    "fx": 560.0,
    "fy": 560.0,
    "cx": 640.0,
    "cy": 360.0,
}
DEFAULT_EXTRINSICS = {
    "height_mm": 65.0,
    "pitch_deg": -6.0,
    "roll_deg": 0.0,
    "yaw_deg": 0.0,
    "forward_offset_mm": 165.0,
    "left_offset_mm": 0.0,
}


class CalibrationError(ValueError):
    """Raised when a calibration file or point set is invalid or corrupt."""


class ProjectionError(ValueError):
    """Raised when a pixel box cannot be safely projected onto the floor plane."""


def _is_finite_number(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def _wrap_deg(angle: float) -> float:
    wrapped = (angle + 180.0) % 360.0 - 180.0
    return 180.0 if wrapped == -180.0 else wrapped


def angle_diff_deg(target_deg: float, reference_deg: float) -> float:
    """Signed angular difference (target - reference) wrapped to (-180, 180]."""
    return _wrap_deg(target_deg - reference_deg)


# ---- 3x3 matrix & linear algebra helpers ------------------------------------
Matrix3 = tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]


def _mat3_mul(a: Matrix3, b: Matrix3) -> Matrix3:
    return tuple(
        tuple(sum(a[r][k] * b[k][c] for k in range(3)) for c in range(3))
        for r in range(3)
    )  # type: ignore[return-value]


def _mat3_det(m: Matrix3) -> float:
    return (
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    )


def _mat3_inv(m: Matrix3) -> Matrix3:
    det = _mat3_det(m)
    if not math.isfinite(det) or abs(det) < 1e-12:
        raise CalibrationError("Homography matrix is singular or non-invertible.")
    adj = (
        (
            (m[1][1] * m[2][2] - m[1][2] * m[2][1]) / det,
            (m[0][2] * m[2][1] - m[0][1] * m[2][2]) / det,
            (m[0][1] * m[1][2] - m[0][2] * m[1][1]) / det,
        ),
        (
            (m[1][2] * m[2][0] - m[1][0] * m[2][2]) / det,
            (m[0][0] * m[2][2] - m[0][2] * m[2][0]) / det,
            (m[0][2] * m[1][0] - m[0][0] * m[1][2]) / det,
        ),
        (
            (m[1][0] * m[2][1] - m[1][1] * m[2][0]) / det,
            (m[0][1] * m[2][0] - m[0][0] * m[2][1]) / det,
            (m[0][0] * m[1][1] - m[0][1] * m[1][0]) / det,
        ),
    )
    if any(not math.isfinite(v) for row in adj for v in row):
        raise CalibrationError("Homography inverse contains non-finite values.")
    return adj


def _apply_h(h: Matrix3, x: float, y: float) -> tuple[float, float, float]:
    return (
        h[0][0] * x + h[0][1] * y + h[0][2],
        h[1][0] * x + h[1][1] * y + h[1][2],
        h[2][0] * x + h[2][1] * y + h[2][2],
    )


def _solve_linear(matrix: list[list[float]], rhs: list[float]) -> list[float]:
    """Solve square linear system A x = b via Gaussian elimination with partial pivoting."""
    n = len(rhs)
    aug = [row[:] + [rhs[i]] for i, row in enumerate(matrix)]
    for col in range(n):
        pivot_row = max(range(col, n), key=lambda r: abs(aug[r][col]))
        pivot = aug[pivot_row][col]
        if not math.isfinite(pivot) or abs(pivot) < 1e-12:
            raise CalibrationError("Calibration correspondences are degenerate or collinear.")
        if pivot_row != col:
            aug[col], aug[pivot_row] = aug[pivot_row], aug[col]
        inv_pivot = 1.0 / aug[col][col]
        for j in range(col, n + 1):
            aug[col][j] *= inv_pivot
        for r in range(n):
            if r == col:
                continue
            factor = aug[r][col]
            if factor != 0.0:
                for j in range(col, n + 1):
                    aug[r][j] -= factor * aug[col][j]
    sol = [aug[i][n] for i in range(n)]
    if any(not math.isfinite(v) for v in sol):
        raise CalibrationError("Linear solver produced non-finite homography parameters.")
    return sol


def _hartley_norm(points: Sequence[tuple[float, float]]) -> tuple[Matrix3, list[tuple[float, float]]]:
    cx = sum(p[0] for p in points) / len(points)
    cy = sum(p[1] for p in points) / len(points)
    mean_d = sum(math.hypot(p[0] - cx, p[1] - cy) for p in points) / len(points)
    if not math.isfinite(mean_d) or mean_d < 1e-9:
        raise CalibrationError("Calibration points are coincident.")
    s = math.sqrt(2.0) / mean_d
    t: Matrix3 = (
        (s, 0.0, -s * cx),
        (0.0, s, -s * cy),
        (0.0, 0.0, 1.0),
    )
    normed = [((p[0] - cx) * s, (p[1] - cy) * s) for p in points]
    return t, normed


def _check_non_collinear(points: Sequence[tuple[float, float]], label: str) -> None:
    n = len(points)
    for i in range(n):
        for j in range(i + 1, n):
            for k in range(j + 1, n):
                x1, y1 = points[i]
                x2, y2 = points[j]
                x3, y3 = points[k]
                twice_area = abs((x2 - x1) * (y3 - y1) - (y2 - y1) * (x3 - x1))
                if twice_area < 1e-2:
                    raise CalibrationError(f"Three or more {label} calibration points are collinear.")


def solve_homography(
    pixel_points: Sequence[tuple[float, float]],
    floor_points: Sequence[tuple[float, float]],
) -> tuple[Matrix3, Matrix3, float]:
    """Solve planar homography H mapping image pixels (u, v) -> robot floor (forward_mm, left_mm).

    Returns (H_px_to_floor, H_floor_to_px, max_reprojection_error_mm).
    """
    if len(pixel_points) != len(floor_points) or len(pixel_points) < 4:
        raise CalibrationError("At least 4 pixel-to-floor point pairs are required.")
    src = [(float(p[0]), float(p[1])) for p in pixel_points]
    dst = [(float(p[0]), float(p[1])) for p in floor_points]
    if any(not (_is_finite_number(x) and _is_finite_number(y)) for x, y in (*src, *dst)):
        raise CalibrationError("Calibration points must contain finite numbers.")
    _check_non_collinear(src[:4], "pixel")
    _check_non_collinear(dst[:4], "floor")

    t_src, s_norm = _hartley_norm(src)
    t_dst, d_norm = _hartley_norm(dst)

    rows: list[list[float]] = []
    rhs: list[float] = []
    for (u, v), (x, y) in zip(s_norm, d_norm):
        rows.append([u, v, 1.0, 0.0, 0.0, 0.0, -x * u, -x * v])
        rhs.append(x)
        rows.append([0.0, 0.0, 0.0, u, v, 1.0, -y * u, -y * v])
        rhs.append(y)

    if len(rows) == 8:
        params = _solve_linear(rows, rhs)
    else:
        ata = [[sum(rows[k][i] * rows[k][j] for k in range(len(rows))) for j in range(8)] for i in range(8)]
        atb = [sum(rows[k][i] * rhs[k] for k in range(len(rows))) for i in range(8)]
        params = _solve_linear(ata, atb)

    h_norm: Matrix3 = (
        (params[0], params[1], params[2]),
        (params[3], params[4], params[5]),
        (params[6], params[7], 1.0),
    )
    h = _mat3_mul(_mat3_inv(t_dst), _mat3_mul(h_norm, t_src))
    if any(not math.isfinite(v) for row in h for v in row):
        raise CalibrationError("Solved homography contains non-finite values.")

    # Orient H so calibration points lie strictly on the positive-w side (below horizon).
    _, _, w0 = _apply_h(h, src[0][0], src[0][1])
    if abs(w0) < 1e-12:
        raise CalibrationError("Calibration points lie on the vanishing line.")
    scale = 1.0 / abs(w0)
    sign = -1.0 if w0 < 0 else 1.0
    h = tuple(tuple(v * sign * scale for v in row) for row in h)  # type: ignore[assignment]

    h_inv = _mat3_inv(h)

    max_err = 0.0
    for (u, v), (fx_true, ly_true) in zip(src, dst):
        rx, ry, rw = _apply_h(h, u, v)
        if rw <= _HORIZON_W_EPS:
            raise CalibrationError("Calibration points straddle the horizon or form a twisted quadrilateral.")
        err = math.hypot(rx / rw - fx_true, ry / rw - ly_true)
        max_err = max(max_err, err)
    if not math.isfinite(max_err) or max_err > 5.0:
        raise CalibrationError(f"Calibration fit error too large ({max_err:.2f} mm).")
    return h, h_inv, max_err


def homography_from_pinhole(
    *,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    height_mm: float,
    pitch_deg: float,
    roll_deg: float = 0.0,
    yaw_deg: float = 0.0,
    forward_offset_mm: float = 165.0,
    left_offset_mm: float = 0.0,
) -> tuple[Matrix3, Matrix3]:
    """Build exact ground-plane ray-intersection homography from camera intrinsics/extrinsics."""
    vals = (fx, fy, cx, cy, height_mm, pitch_deg, roll_deg, yaw_deg, forward_offset_mm, left_offset_mm)
    if any(not _is_finite_number(v) for v in vals):
        raise CalibrationError("Camera intrinsics/extrinsics must be finite numbers.")
    if fx <= 0 or fy <= 0:
        raise CalibrationError("Focal lengths fx and fy must be positive.")
    if height_mm <= 0:
        raise CalibrationError("Camera height_mm must be positive.")
    if not -45.0 < pitch_deg < 85.0:
        raise CalibrationError("Camera pitch_deg must be between -45 and 85 degrees.")
    if not -45.0 < roll_deg < 45.0 or not -45.0 < yaw_deg < 45.0:
        raise CalibrationError("Camera roll_deg and yaw_deg must be between -45 and 45 degrees.")

    cr, sr = math.cos(math.radians(roll_deg)), math.sin(math.radians(roll_deg))
    cp, sp = math.cos(math.radians(pitch_deg)), math.sin(math.radians(pitch_deg))
    cyw, syw = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))

    # Map basis vectors of camera frame (Xc right, Yc down, Zc optical) into robot frame (Xr fwd, Yr left, Zr up).
    def cam_to_robot(xc: float, yc: float, zc: float) -> tuple[float, float, float]:
        x1 = xc * cr - yc * sr
        y1 = xc * sr + yc * cr
        z1 = zc
        x0, y0, z0 = z1, -x1, -y1
        x2 = x0 * cp + z0 * sp
        y2 = y0
        z2 = -x0 * sp + z0 * cp
        xr = x2 * cyw - y2 * syw
        yr = x2 * syw + y2 * cyw
        zr = z2
        return xr, yr, zr

    c0 = cam_to_robot(1.0, 0.0, 0.0)
    c1 = cam_to_robot(0.0, 1.0, 0.0)
    c2 = cam_to_robot(0.0, 0.0, 1.0)
    r_mat: Matrix3 = (
        (c0[0], c1[0], c2[0]),
        (c0[1], c1[1], c2[1]),
        (c0[2], c1[2], c2[2]),
    )
    k_inv: Matrix3 = (
        (1.0 / fx, 0.0, -cx / fx),
        (0.0, 1.0 / fy, -cy / fy),
        (0.0, 0.0, 1.0),
    )
    m = _mat3_mul(r_mat, k_inv)
    h: Matrix3 = (
        tuple(height_mm * m[0][j] - forward_offset_mm * m[2][j] for j in range(3)),  # type: ignore[misc]
        tuple(height_mm * m[1][j] - left_offset_mm * m[2][j] for j in range(3)),  # type: ignore[misc]
        tuple(-m[2][j] for j in range(3)),  # type: ignore[misc]
    )
    return h, _mat3_inv(h)


@dataclass(frozen=True)
class CameraModel:
    """Ground-plane projection model for a robot front camera."""

    h_px_to_floor: Matrix3
    h_floor_to_px: Matrix3
    image_size: tuple[int, int]
    calibrated: bool
    source: str
    reprojection_error_mm: float = 0.0

    def _to_ref(self, u: float, v: float, image_size: tuple[int, int] | None) -> tuple[float, float]:
        if image_size is None or image_size == self.image_size:
            return u, v
        w, h = image_size
        if w <= 0 or h <= 0:
            raise ProjectionError("Image dimensions must be positive.")
        return u * (self.image_size[0] / w), v * (self.image_size[1] / h)

    def _from_ref(self, u_ref: float, v_ref: float, image_size: tuple[int, int] | None) -> tuple[float, float]:
        if image_size is None or image_size == self.image_size:
            return u_ref, v_ref
        w, h = image_size
        return u_ref * (w / self.image_size[0]), v_ref * (h / self.image_size[1])

    def horizon_y(self, u: float | None = None, image_size: tuple[int, int] | None = None) -> float | None:
        """Pixel y coordinate of the floor vanishing line at horizontal position u."""
        w_img, h_img = image_size or self.image_size
        u_px = w_img / 2.0 if u is None else u
        u_ref, _ = self._to_ref(u_px, 0.0, (w_img, h_img))
        h20, h21, h22 = self.h_px_to_floor[2]
        if abs(h21) < 1e-12:
            return None
        v_ref = -(h20 * u_ref + h22) / h21
        _, v_px = self._from_ref(u_ref, v_ref, (w_img, h_img))
        return v_px

    def pixel_w(self, u: float, v: float, image_size: tuple[int, int] | None = None) -> float:
        u_ref, v_ref = self._to_ref(u, v, image_size)
        _, _, w = _apply_h(self.h_px_to_floor, u_ref, v_ref)
        return w

    def pixel_to_floor(
        self,
        u: float,
        v: float,
        image_size: tuple[int, int] | None = None,
    ) -> tuple[float, float]:
        """Project image pixel (u, v) to robot-local floor (forward_mm, left_mm)."""
        u_ref, v_ref = self._to_ref(u, v, image_size)
        rx, ry, rw = _apply_h(self.h_px_to_floor, u_ref, v_ref)
        if not math.isfinite(rw) or rw <= _HORIZON_W_EPS:
            raise ProjectionError("Pixel lies at or above the camera horizon.")
        forward_mm = rx / rw
        left_mm = ry / rw
        if not (math.isfinite(forward_mm) and math.isfinite(left_mm)):
            raise ProjectionError("Projection produced non-finite coordinates.")
        return forward_mm, left_mm

    def floor_to_pixel(
        self,
        forward_mm: float,
        left_mm: float,
        image_size: tuple[int, int] | None = None,
    ) -> tuple[float, float]:
        """Project robot-local floor point (forward_mm, left_mm) into image pixel (u, v)."""
        px, py, pw = _apply_h(self.h_floor_to_px, forward_mm, left_mm)
        if not math.isfinite(pw) or abs(pw) < 1e-12:
            raise ProjectionError("Floor point cannot be projected into the camera plane.")
        u_ref, v_ref = px / pw, py / pw
        # Verify forward visibility (floor point must project onto the below-horizon side).
        if self.pixel_w(u_ref, v_ref, self.image_size) <= _HORIZON_W_EPS:
            raise ProjectionError("Floor point lies behind the camera.")
        return self._from_ref(u_ref, v_ref, image_size)


def default_camera_model(image_size: tuple[int, int] = DEFAULT_IMAGE_SIZE) -> CameraModel:
    """Default uncalibrated Qrevo-class wide-angle bumper camera profile."""
    h, h_inv = homography_from_pinhole(**DEFAULT_INTRINSICS, **DEFAULT_EXTRINSICS)
    return CameraModel(
        h_px_to_floor=h,
        h_floor_to_px=h_inv,
        image_size=DEFAULT_IMAGE_SIZE if image_size == DEFAULT_IMAGE_SIZE else (int(image_size[0]), int(image_size[1])),
        calibrated=False,
        source="default_qrevo_profile",
    )


def _validate_image_size(raw: Any) -> tuple[int, int]:
    if (
        not isinstance(raw, (list, tuple))
        or len(raw) != 2
        or any(isinstance(v, bool) or not isinstance(v, int) or not 64 <= v <= 8192 for v in raw)
    ):
        raise CalibrationError("image_size must be a [width, height] pair of integers in 64..8192.")
    return int(raw[0]), int(raw[1])


def model_from_dict(data: Any, *, source: str = "calibration.json") -> CameraModel:
    """Validate and construct a CameraModel from a parsed calibration JSON dictionary."""
    if not isinstance(data, dict):
        raise CalibrationError("Calibration JSON must be an object.")
    image_size = _validate_image_size(data.get("image_size", list(DEFAULT_IMAGE_SIZE)))

    if "points" in data:
        raw_points = data["points"]
        if not isinstance(raw_points, list) or len(raw_points) < 4 or len(raw_points) > 64:
            raise CalibrationError("Calibration 'points' must be a list of 4 to 64 point pairs.")
        pixel_pts: list[tuple[float, float]] = []
        floor_pts: list[tuple[float, float]] = []
        for idx, item in enumerate(raw_points):
            if not isinstance(item, dict) or "pixel" not in item or "floor_mm" not in item:
                raise CalibrationError(f"Calibration point {idx} must have 'pixel' and 'floor_mm'.")
            px = item["pixel"]
            fl = item["floor_mm"]
            if (
                not isinstance(px, (list, tuple)) or len(px) != 2
                or not isinstance(fl, (list, tuple)) or len(fl) != 2
                or not all(_is_finite_number(v) for v in (*px, *fl))
            ):
                raise CalibrationError(f"Calibration point {idx} contains invalid coordinates.")
            u, v = float(px[0]), float(px[1])
            fwd, left = float(fl[0]), float(fl[1])
            if not (0.0 <= u <= image_size[0] and 0.0 <= v <= image_size[1]):
                raise CalibrationError(f"Calibration point {idx} pixel lies outside image_size.")
            if fwd <= 0.0 or math.hypot(fwd, left) > 10_000.0:
                raise CalibrationError(f"Calibration point {idx} floor_mm is out of plausible floor range.")
            pixel_pts.append((u, v))
            floor_pts.append((fwd, left))
        h, h_inv, max_err = solve_homography(pixel_pts, floor_pts)
        return CameraModel(
            h_px_to_floor=h,
            h_floor_to_px=h_inv,
            image_size=image_size,
            calibrated=True,
            source=source,
            reprojection_error_mm=round(max_err, 4),
        )

    if "intrinsics" in data and "extrinsics" in data:
        intr = data["intrinsics"]
        extr = data["extrinsics"]
        if not isinstance(intr, dict) or not isinstance(extr, dict):
            raise CalibrationError("Calibration 'intrinsics' and 'extrinsics' must be objects.")
        for key in ("fx", "fy", "cx", "cy"):
            if key not in intr:
                raise CalibrationError(f"Calibration intrinsics missing '{key}'.")
        for key in ("height_mm", "pitch_deg"):
            if key not in extr:
                raise CalibrationError(f"Calibration extrinsics missing '{key}'.")
        h, h_inv = homography_from_pinhole(
            fx=float(intr["fx"]),
            fy=float(intr["fy"]),
            cx=float(intr["cx"]),
            cy=float(intr["cy"]),
            height_mm=float(extr["height_mm"]),
            pitch_deg=float(extr["pitch_deg"]),
            roll_deg=float(extr.get("roll_deg", 0.0)),
            yaw_deg=float(extr.get("yaw_deg", 0.0)),
            forward_offset_mm=float(extr.get("forward_offset_mm", DEFAULT_EXTRINSICS["forward_offset_mm"])),
            left_offset_mm=float(extr.get("left_offset_mm", 0.0)),
        )
        return CameraModel(
            h_px_to_floor=h,
            h_floor_to_px=h_inv,
            image_size=image_size,
            calibrated=True,
            source=source,
        )

    raise CalibrationError("Calibration must specify either 'points' (4 pairs) or 'intrinsics'+'extrinsics'.")


def load_camera_model(path: Path | None = None) -> CameraModel:
    """Load ~/.roborock-agent/calibration.json if present; return default profile if absent.

    Refuses symlinks, non-regular files, oversized files, invalid JSON, or degenerate
    homographies by raising CalibrationError rather than silently falling back.
    """
    target = config.CALIBRATION_FILE if path is None else Path(path)
    try:
        st = os.lstat(target)
    except FileNotFoundError:
        return default_camera_model()
    except OSError as exc:
        raise CalibrationError(f"Cannot inspect calibration file: {exc}") from exc

    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        raise CalibrationError("Calibration file must be a regular file (not a symlink or directory).")
    if st.st_size > MAX_CALIBRATION_BYTES:
        raise CalibrationError(f"Calibration file exceeds maximum size ({MAX_CALIBRATION_BYTES} bytes).")

    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(target, flags)
        try:
            fst = os.fstat(fd)
            if not stat.S_ISREG(fst.st_mode) or fst.st_size > MAX_CALIBRATION_BYTES:
                raise CalibrationError("Calibration file failed regular-file or size check.")
            with os.fdopen(fd, "rb") as f:
                fd = -1
                raw = f.read(MAX_CALIBRATION_BYTES + 1)
        finally:
            if fd >= 0:
                os.close(fd)
    except OSError as exc:
        raise CalibrationError(f"Cannot read calibration file: {exc}") from exc

    if len(raw) > MAX_CALIBRATION_BYTES:
        raise CalibrationError(f"Calibration file exceeds maximum size ({MAX_CALIBRATION_BYTES} bytes).")
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CalibrationError(f"Calibration file is not valid JSON: {exc}") from exc

    return model_from_dict(data, source="calibration.json")


def save_calibration_points(
    pairs: Sequence[tuple[tuple[float, float], tuple[float, float]]],
    *,
    image_size: tuple[int, int] = DEFAULT_IMAGE_SIZE,
    path: Path | None = None,
) -> CameraModel:
    """Validate 4+ pixel-to-floor pairs, write calibration.json (0600), and return the fitted model."""
    payload = {
        "version": 1,
        "image_size": [int(image_size[0]), int(image_size[1])],
        "points": [
            {"pixel": [float(px[0]), float(px[1])], "floor_mm": [float(fl[0]), float(fl[1])]}
            for px, fl in pairs
        ],
    }
    model = model_from_dict(payload, source="calibration.json")
    target = config.CALIBRATION_FILE if path is None else Path(path)
    if target.is_symlink():
        raise CalibrationError("Refusing to overwrite a symlink calibration file.")
    text = json.dumps(payload, indent=2) + "\n"
    if path is None:
        config.write_private(target, text)
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
        os.chmod(target, 0o600)
    return model


def parse_calibration_pair(spec: str) -> tuple[tuple[float, float], tuple[float, float]]:
    """Parse 'U,V=FWD,LEFT' into ((u, v), (forward_mm, left_mm))."""
    if "=" not in spec:
        raise CalibrationError(f"Expected 'U,V=FWD,LEFT', got {spec!r}.")
    left_s, right_s = spec.split("=", 1)
    p_parts = left_s.split(",")
    f_parts = right_s.split(",")
    if len(p_parts) != 2 or len(f_parts) != 2:
        raise CalibrationError(f"Expected 'U,V=FWD,LEFT', got {spec!r}.")
    try:
        u, v = float(p_parts[0]), float(p_parts[1])
        fwd, left = float(f_parts[0]), float(f_parts[1])
    except ValueError as exc:
        raise CalibrationError(f"Non-numeric calibration pair {spec!r}.") from exc
    if not all(math.isfinite(x) for x in (u, v, fwd, left)):
        raise CalibrationError(f"Non-finite calibration pair {spec!r}.")
    return (u, v), (fwd, left)


# ---- World-frame coordinate transforms & box projection ----------------------
def robot_local_to_world(
    forward_mm: float,
    left_mm: float,
    pose_x_mm: float,
    pose_y_mm: float,
    heading_deg: float,
) -> tuple[float, float]:
    """Transform robot-local floor (forward_mm, left_mm) into world map (x_mm, y_mm)."""
    theta = math.radians(heading_deg)
    c, s = math.cos(theta), math.sin(theta)
    wx = pose_x_mm + forward_mm * c - left_mm * s
    wy = pose_y_mm + forward_mm * s + left_mm * c
    return wx, wy


def world_to_robot_local(
    world_x_mm: float,
    world_y_mm: float,
    pose_x_mm: float,
    pose_y_mm: float,
    heading_deg: float,
) -> tuple[float, float]:
    """Transform world map (x_mm, y_mm) into robot-local floor (forward_mm, left_mm)."""
    theta = math.radians(heading_deg)
    c, s = math.cos(theta), math.sin(theta)
    dx = world_x_mm - pose_x_mm
    dy = world_y_mm - pose_y_mm
    return dx * c + dy * s, -dx * s + dy * c


def project_box(
    model: CameraModel,
    box_px: Sequence[float],
    pose_x_mm: float,
    pose_y_mm: float,
    heading_deg: float,
    image_size: tuple[int, int] | None = None,
    *,
    margin_mm: int = DEFAULT_MARGIN_MM,
    min_range_mm: float = MIN_RANGE_MM,
    max_range_mm: float = MAX_DIRECT_RANGE_MM,
    reapproach_max_mm: float = MAX_REAPPROACH_RANGE_MM,
    allow_reapproach: bool = False,
    standoff_mm: float = REAPPROACH_STANDOFF_MM,
) -> dict[str, Any]:
    """Project a camera pixel bounding box [left, top, right, bottom] to world map mm & clean-zone.

    Refuses malformed boxes, out-of-bounds boxes, boxes at/above the horizon, points inside
    the bumper blind zone (< 150 mm), and points beyond max_range_mm (unless allow_reapproach
    is True and the sighting falls in the 1800..2800 mm reapproach band).
    """
    if not isinstance(box_px, (list, tuple)) or len(box_px) != 4:
        raise ProjectionError("box must be a 4-element sequence [left, top, right, bottom].")
    if any(not _is_finite_number(v) for v in box_px):
        raise ProjectionError("box coordinates must be finite numbers.")
    if any(not _is_finite_number(v) for v in (pose_x_mm, pose_y_mm, heading_deg)):
        raise ProjectionError("Robot pose must contain finite numbers.")
    if not _is_finite_number(margin_mm) or not 0 <= margin_mm <= 1500:
        raise ProjectionError("margin_mm must be between 0 and 1500.")

    img_w, img_h = image_size or model.image_size
    if img_w <= 0 or img_h <= 0:
        raise ProjectionError("Image dimensions must be positive.")

    left, top, right, bottom = (float(v) for v in box_px)
    if not (0.0 <= left < right <= img_w and 0.0 <= top < bottom <= img_h):
        raise ProjectionError(
            f"box [{left}, {top}, {right}, {bottom}] is malformed or outside image size {img_w}x{img_h}."
        )

    u_mid = (left + right) / 2.0
    v_mid = (top + bottom) / 2.0

    # Refuse boxes whose top, center, or bottom reaches the horizon line or above.
    for u_check, v_check in ((u_mid, top), (u_mid, v_mid), (u_mid, bottom)):
        if model.pixel_w(u_check, v_check, (img_w, img_h)) <= _HORIZON_W_EPS:
            raise ProjectionError("box lies at or above the camera horizon.")

    forward_mm, left_mm = model.pixel_to_floor(u_mid, v_mid, (img_w, img_h))
    range_mm = math.hypot(forward_mm, left_mm)
    if forward_mm < min_range_mm or range_mm < min_range_mm:
        raise ProjectionError(
            f"Projected target ({round(forward_mm)} mm forward, range {round(range_mm)} mm) "
            f"is inside the {int(min_range_mm)} mm bumper blind zone."
        )

    wx, wy = robot_local_to_world(forward_mm, left_mm, pose_x_mm, pose_y_mm, heading_deg)
    target_mm = {"x": round(wx), "y": round(wy)}
    robot_local_mm = {
        "forward_mm": round(forward_mm),
        "left_mm": round(left_mm),
        "range_mm": round(range_mm),
    }

    if range_mm > max_range_mm:
        if allow_reapproach and range_mm <= reapproach_max_mm:
            dx = wx - pose_x_mm
            dy = wy - pose_y_mm
            dist = math.hypot(dx, dy)
            travel = max(0.0, dist - standoff_mm)
            rx = round(pose_x_mm + (dx / dist) * travel) if dist > 1e-6 else round(pose_x_mm)
            ry = round(pose_y_mm + (dy / dist) * travel) if dist > 1e-6 else round(pose_y_mm)
            return {
                "box_px": [round(left), round(top), round(right), round(bottom)],
                "target_mm": target_mm,
                "robot_local_mm": robot_local_mm,
                "zone_mm": None,
                "reapproach_only": True,
                "reapproach_mm": {"x": rx, "y": ry},
                "margin_mm": int(margin_mm),
                "calibrated": model.calibrated,
            }
        raise ProjectionError(
            f"Projected range {round(range_mm)} mm exceeds maximum direct range ({int(max_range_mm)} mm)."
        )

    # Estimate projected ground footprint span from corners (capped against horizon stretch).
    corner_world: list[tuple[float, float]] = []
    for cu, cv in ((left, top), (right, top), (left, bottom), (right, bottom)):
        try:
            cf, cl = model.pixel_to_floor(cu, cv, (img_w, img_h))
        except ProjectionError:
            continue
        if cf >= min_range_mm and math.hypot(cf, cl) <= max_range_mm + 400.0:
            corner_world.append(robot_local_to_world(cf, cl, pose_x_mm, pose_y_mm, heading_deg))

    if len(corner_world) == 4:
        span_x = min(800.0, max(p[0] for p in corner_world) - min(p[0] for p in corner_world))
        span_y = min(800.0, max(p[1] for p in corner_world) - min(p[1] for p in corner_world))
    else:
        span_x = span_y = 0.0

    min_side = DEFAULT_MIN_ZONE_SIDE_MM if margin_mm >= DEFAULT_MARGIN_MM else MIN_ZONE_SIDE_MM
    half_x = max(min_side / 2.0, span_x / 2.0 + float(margin_mm))
    half_y = max(min_side / 2.0, span_y / 2.0 + float(margin_mm))
    cx = round(wx)
    cy = round(wy)
    hx = math.ceil(half_x)
    hy = math.ceil(half_y)
    zone_mm = [cx - hx, cy - hy, cx + hx, cy + hy]

    return {
        "box_px": [round(left), round(top), round(right), round(bottom)],
        "target_mm": target_mm,
        "robot_local_mm": robot_local_mm,
        "zone_mm": zone_mm,
        "reapproach_only": False,
        "reapproach_mm": None,
        "margin_mm": int(margin_mm),
        "calibrated": model.calibrated,
    }
